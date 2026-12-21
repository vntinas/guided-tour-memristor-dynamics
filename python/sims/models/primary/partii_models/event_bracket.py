"""Failure-path repair of the event root bracket of ``scipy.integrate.solve_ivp`` (S7-C3 repair
round, 29 Nov 2026, second pass; report ``reports/s7/c3repair_primary.md``).

The defect. ``solve_ivp`` decides that an event fired in a step from the event values on the
step states, ``g(t_old, y_old)`` and ``g(t, y)``, and then locates the root with
``brentq(lambda s: event(s, sol(s)), t_old, t)`` on the step's dense output ``sol``. The dense
output does not reproduce both step states to the last bit. LSODA's Nordsieck interpolant is
centred at ``t`` (exact there) and is evaluated at ``x = (t_old - t)/h``; the float difference
``t - t_old`` is not the step LSODA took (``t`` is rounded after each step), so ``sol(t_old)`` is the
solution about half an ulp of ``t`` away in time (S7-C3 records: 0.49 ulp, i.e. 3.7e-14 in ``F``
for a 2e-10 s step at t = 0.05 s). Radau's collocation polynomial is evaluated at
``x = (t - t_old)/h`` from ``y_old``: exact at ``t_old``, shifted in the same way at ``t``. If the event
surface lies between ``y_old`` and ``sol(t_old)`` (or between ``sol(t)`` and ``y``), the detection
sees a sign change and brentq sees none, and brentq raises
``ValueError("f(a) and f(b) must have different signs")``. In the S7-C3 pilot this happens for
N4-FLR(rho = 1), where the EV-FLR surface ``Rd_S4(x) = rho Ron`` is the EV-X surface ``x = 1``
(S07 A.3: ``x_1 = 1``), so after a restart at one of the two the other starts within root-finder
residue of its zero.

The repair is used only after ``solve_ivp`` has raised exactly that error (see
:func:`partii_models.neuron.simulate`): the call is repeated, unchanged, inside
:class:`BracketRepair`, which wraps scipy's module-level ``find_active_events`` (pass-through: it
keeps a copy of the step-state event values ``g``, ``g_new`` and reads the two accepted step states
from ``solve_ivp``'s own locals) and ``solve_event_equation`` (calls scipy's function and returns its
result unchanged; only when that raises the bracket error does it apply the rule of
:func:`decide_repair`). A run in which no ``solve_ivp`` call raises never enters this module.

The rule (:func:`decide_repair`). The root is a solver node, ``t_old`` or ``t``, never a point taken
from a sampled trace (S07 4.4). It is accepted only when

* M1: the failing event, evaluated on the step's dense output at interior points of the step
  (:func:`interior_times`: at least 32, including points 1e-6 and 1e-3 of the step from each end,
  or every float inside a step that holds 256 or fewer), has the same strict sign ``s`` as at both
  ends of the dense output. So the dense output does not cross the surface inside the step, and
  the crossing the detection saw lies between the two state representations at one node.
* M2: at that node ``e`` the dense-output state ``sol(e)`` and the accepted step state ``y_e`` agree
  within the solver's own tolerance, ``|sol(e)_i - y_e_i| <= atol_i + rtol |y_e_i|`` for every
  component (the tolerances ``solve_ivp`` was given; in ``simulate``'s reduced two-state paths the
  reduced ``atol``). The two representations are then the same solution point to solver
  accuracy, and the crossing between them is at the node within the solver's accuracy.

The implied time error ``|mismatch in g| / |secant slope of g|`` and scipy's root tolerance
``4 EPS (1 + |t|)`` (the acceptance bound of the first pass) are recorded as diagnostics only.
Any refusal re-raises the original error with a note naming the reason.

Nothing here runs at import (no patching at import).
"""
from __future__ import annotations

import inspect
import math
import os
import sys
import threading

import numpy as np
import scipy
import scipy.integrate._ivp.ivp as _ivp

#: The message of scipy's brentq (C ``_zeros._brentq``) for a bracket without a sign change.
BRENTQ_SIGN_MESSAGE = "f(a) and f(b) must have different signs"

#: scipy versions whose ``solve_ivp`` event path was checked: 1.17.0 from source on the laptop;
#: 1.17.1 (simulation machine) by diffing its Python sources ``integrate/_ivp/{ivp, common, lsoda,
#: radau, bdf, base}.py`` and ``optimize/_zeros_py.py`` against 1.17.0 (byte-identical, 29 Nov 2026,
#: local env Python 3.13.13 / numpy 2.4.3) and by running the repair tests there. Any other
#: version: the repair is not applied and the original error is raised, as before the repair.
SCIPY_VERSIONS_CHECKED = ("1.17.0", "1.17.1")

#: Code given to the terminal stop event that ``simulate`` appends for ``stop_after_observers``.
STOP_EVENT_CODE = "STOP-AFTER-OBSERVERS"

#: M1: at least this many interior samples of the failing event (or every float inside the step).
N_INTERIOR_MIN = 32
#: Fractions of the step at which the event is sampled: 1e-6 and 1e-3 of the step from each end,
#: and 32 equispaced points k/33.
INTERIOR_FRACTIONS = tuple(sorted({1e-6, 1e-3, 1.0 - 1e-3, 1.0 - 1e-6,
                                   *(k / 33.0 for k in range(1, 33))}))
#: A step holding at most this many floats strictly inside is sampled at every one of them. Above
#: it the 32 equispaced fractions lie at least 256/33 > 7 floats apart (more than 3 even across a
#: binade boundary), so they stay distinct after rounding.
EXHAUSTIVE_MAX_FLOATS = 256

#: The ``solve_ivp`` locals read by :meth:`BracketRepair.find_active_events` (checked by the guard).
SOLVE_IVP_LOCALS = ("ts", "ys", "t", "y")

_EPS = float(np.finfo(float).eps)        # scipy.integrate._ivp.common.EPS
_LOCK = threading.Lock()


def root_time_bound(t_old: float, t: float) -> float:
    """scipy's own root-time tolerance in ``solve_event_equation``: ``brentq(xtol = 4 EPS,
    rtol = 4 EPS)`` stops on a bracket of width ``xtol + rtol |t|`` [s]. Recorded as a diagnostic
    (``old_time_bound_s``); it is not an acceptance criterion."""
    return 4.0 * _EPS + 4.0 * _EPS * max(abs(float(t_old)), abs(float(t)))


def _solve_ivp_code():
    return inspect.unwrap(_ivp.solve_ivp).__code__


def scipy_guard() -> tuple[bool, list[str]]:
    """Check that the installed scipy has the event path the repair relies on. Returns
    ``(ok, problems)``; the repair is applied only when ``ok``."""
    problems = []
    if scipy.__version__ not in SCIPY_VERSIONS_CHECKED:
        problems.append(f"scipy {scipy.__version__} is not in the checked versions {SCIPY_VERSIONS_CHECKED}")
    try:
        if list(inspect.signature(_ivp.solve_event_equation).parameters) != ["event", "sol", "t_old", "t"]:
            problems.append("solve_event_equation signature changed")
        if list(inspect.signature(_ivp.find_active_events).parameters) != ["g", "g_new", "direction"]:
            problems.append("find_active_events signature changed")
        if "solve_event_equation" not in _ivp.handle_events.__code__.co_names:
            problems.append("handle_events no longer calls the module-level solve_event_equation")
        code = _solve_ivp_code()
        for name in ("find_active_events", "handle_events"):
            if name not in code.co_names:
                problems.append(f"solve_ivp no longer calls the module-level {name}")
        for name in SOLVE_IVP_LOCALS:
            if name not in code.co_varnames:
                problems.append(f"solve_ivp has no local {name!r}")
    except (AttributeError, TypeError, ValueError) as exc:     # structure not as checked
        problems.append(f"scipy event path not inspectable: {exc!r}")
    return not problems, problems


def is_bracket_error(exc: BaseException) -> bool:
    """True only for brentq's sign error raised inside scipy's ``solve_event_equation``."""
    if type(exc) is not ValueError or str(exc) != BRENTQ_SIGN_MESSAGE:
        return False
    target = os.path.normcase(os.path.abspath(_ivp.__file__))
    tb = exc.__traceback__
    while tb is not None:
        co = tb.tb_frame.f_code
        if co.co_name == "solve_event_equation" and \
                os.path.normcase(os.path.abspath(co.co_filename)) == target:
            return True
        tb = tb.tb_next
    return False


def _sgn(v: float) -> float:
    return 0.0 if v == 0.0 else math.copysign(1.0, v)


def interior_times(t_old: float, t: float) -> tuple[list[float], bool]:
    """The interior sample times of the step for M1, distinct and strictly inside ``(t_old, t)``.

    If the step holds at most :data:`EXHAUSTIVE_MAX_FLOATS` floats strictly inside, all of them
    (``exhaustive = True``; possibly none, for adjacent floats). Otherwise ``t_old + u (t - t_old)``
    for ``u`` in :data:`INTERIOR_FRACTIONS`, a time that rounds onto an end being replaced by the
    float next to that end; at least :data:`N_INTERIOR_MIN` distinct times then remain (the 32
    equispaced fractions lie several floats apart). Returns ``(times, exhaustive)``."""
    t_old, t = float(t_old), float(t)
    if t == t_old:
        return [], True
    inside = []
    s = t_old
    for _ in range(EXHAUSTIVE_MAX_FLOATS + 1):
        s = float(np.nextafter(s, t))
        if s == t:
            return inside, True
        inside.append(s)
    lo, hi = float(np.nextafter(t_old, t)), float(np.nextafter(t, t_old))
    h = t - t_old
    out = []
    for u in INTERIOR_FRACTIONS:
        s = t_old + u * h
        if (s - t_old) * h <= 0.0:
            s = lo
        elif (t - s) * h <= 0.0:
            s = hi
        out.append(s)
    out = sorted(set(out), reverse=h < 0.0)
    return out, False


def decide_repair(ga: float, gb: float, g_old: float, g_new: float, t_old: float, t: float, *,
                  g_interior, y_interp, y_step, rtol, atol,
                  interior_exhaustive: bool = False) -> tuple[dict | None, str]:
    """Root of one event in a step where brentq found no bracket (pure function).

    ``ga = g(t_old, sol(t_old))`` and ``gb = g(t, sol(t))`` are the dense-output values brentq used,
    ``g_old`` and ``g_new`` the values on the step states with which ``solve_ivp`` detected the
    event, ``g_interior`` the event on the dense output at the interior times
    (:func:`interior_times`; at least :data:`N_INTERIOR_MIN` of them unless
    ``interior_exhaustive``, i.e. they are every float inside the step),
    ``y_interp = (sol(t_old), sol(t))`` and ``y_step = (y_old, y)`` the dense-output and accepted
    step states at the two nodes, ``rtol`` and ``atol`` the solver's tolerances (``atol`` scalar or
    per component).

    brentq raised, so ``ga`` and ``gb`` have the same strict sign ``s``. The sign change the
    detection saw is then between a step state and the dense output at the same node:

    * at ``t_old`` if ``g_old`` is not on side ``s`` (LSODA, whose interpolant is exact at ``t``);
    * at ``t`` if ``g_new`` is not on side ``s`` (Radau, exact at ``t_old``);
    * if both (one step value is exactly 0): the end whose step value is 0 (``t_old`` first).

    Accepted only if (M1) every interior value is on side ``s`` (strict, finite) and (M2)
    ``|sol(e) - y_e| <= atol + rtol |y_e|`` componentwise at that node ``e``. Returns
    ``(record, "accepted")`` or ``(None, reason)``; on ``None`` the caller re-raises the original
    error, so a real event is never mislocated silently.
    """
    try:
        ga, gb, g_old, g_new, t_old, t = (float(v) for v in (ga, gb, g_old, g_new, t_old, t))
        gi = np.asarray(g_interior, dtype=float).reshape(-1)
        ya, yb = (np.asarray(v, dtype=float).reshape(-1) for v in y_interp)
        y_old, y_new = (np.asarray(v, dtype=float).reshape(-1) for v in y_step)
        rtol = float(rtol)
        atol_v = np.broadcast_to(np.asarray(atol, dtype=float), ya.shape).astype(float)
    except (TypeError, ValueError) as exc:
        return None, f"inputs not usable: {exc!r}"
    if not all(math.isfinite(v) for v in (ga, gb, g_old, g_new, t_old, t, rtol)):
        return None, "non-finite event value, time or rtol"
    if not (ga * gb > 0.0):
        return None, "brentq had a bracket on the dense output: nothing to repair"
    s = _sgn(ga)
    left, right = _sgn(g_old) != s, _sgn(g_new) != s
    if left and right:
        end = "t_old" if g_old == 0.0 else "t"
    elif left:
        end = "t_old"
    elif right:
        end = "t"
    else:
        return None, "no sign change on the step states either"
    h = t - t_old
    if h == 0.0:
        return None, "zero-length step"
    # ---- M1: the dense output does not cross the surface inside the step ----------------------
    if not interior_exhaustive and gi.size < N_INTERIOR_MIN:
        return None, f"M1: only {gi.size} interior samples (at least {N_INTERIOR_MIN} required)"
    bad = [v for v in gi.tolist() if not (math.isfinite(v) and _sgn(v) == s)]
    if bad:
        return None, (f"M1: the event changes sign (or is not finite) inside the step on the dense "
                      f"output ({len(bad)} of {gi.size} interior samples off side {s:+.0f}): a crossing "
                      "inside the step, not at a node")
    # ---- M2: the two state representations at the node agree within solver tolerance ---------
    y_i, y_s = (ya, y_old) if end == "t_old" else (yb, y_new)
    if y_i.shape != y_s.shape or y_i.shape != atol_v.shape:
        return None, "M2: state shapes differ"
    mismatch = np.abs(y_i - y_s)
    tol = atol_v + rtol * np.abs(y_s)
    if not (np.all(np.isfinite(mismatch)) and np.all(np.isfinite(tol)) and np.all(mismatch <= tol)):
        return None, ("M2: the dense-output state and the accepted step state at the node differ "
                      f"beyond the solver tolerance (mismatch {mismatch.tolist()}, tolerance {tol.tolist()})")
    # ---- diagnostics: implied time error and the first pass's bound ---------------------------
    g_mismatch = abs(ga - g_old) if end == "t_old" else abs(gb - g_new)
    implied = g_mismatch * abs(h) / abs(gb - ga) if gb != ga else None
    bound = root_time_bound(t_old, t)
    rep = dict(root=t_old if end == "t_old" else t, end=end, t_old=t_old, t=t, g_interp_t_old=ga,
               g_interp_t=gb, g_step_old=g_old, g_step_new=g_new,
               node_state_interp=y_i.tolist(), node_state_step=y_s.tolist(),
               node_state_mismatch=mismatch.tolist(), node_state_tolerance=tol.tolist(),
               node_state_ratio_max=float(np.max(mismatch / tol)) if mismatch.size else 0.0,
               solver_rtol=rtol, solver_atol=atol_v.tolist(),
               n_interior_samples=int(gi.size), interior_exhaustive=bool(interior_exhaustive),
               min_abs_g_interior=float(np.min(np.abs(gi))) if gi.size else None,
               implied_time_error_s=implied, old_time_bound_s=bound,
               old_time_bound_met=bool(implied is not None and implied <= bound))
    return rep, "accepted"


#: Readout events located inside the step when M1 fails (A07.19.18 fix, Vasilis 30 Nov 2026): EV-PK
#: is the non-terminal peak observer (dV/dt = 0, direction -1, action "record"). A switching,
#: restart or terminal event is never relocated here; for those M1 still refuses.
INTERIOR_LOCATE_CODES = ("EV-PK",)


def locate_interior_crossing(event, sol, t_old, t, times, g_interior, gb, g_old, g_new):
    """Root of a readout event whose crossing lies inside the step on the dense output (M1 failed).

    The detection saw ``g_old`` -> ``g_new`` with opposite strict signs; the dense output disagrees at
    one node (brentq had no bracket) and crosses the surface inside the step. The root is the last
    crossing in the detected direction on the dense output: the last sampled point (interior times,
    then ``t``) on the side of ``g_old``, followed by the first later sample not on that side; brentq
    with scipy's own tolerances on ``event(s, sol(s))`` between the two. Returns ``(record, reason)``
    or ``(None, reason)``."""
    s_old, s_new = _sgn(float(g_old)), _sgn(float(g_new))
    if not (s_old != 0.0 and s_new != 0.0 and s_old != s_new):
        return None, "interior locate: the step-state values have no strict sign change"
    pts = [(float(s), float(g)) for s, g in zip(times, g_interior)] + [(float(t), float(gb))]
    if not all(math.isfinite(g) for _, g in pts):
        return None, "interior locate: non-finite event value on the dense output"
    last = max((k for k, (_, g) in enumerate(pts) if _sgn(g) == s_old), default=None)
    if last is None or last + 1 >= len(pts):
        return None, "interior locate: no sampled point on the start side followed by the end side"
    (ta, ga), (tb, gb2) = pts[last], pts[last + 1]
    if gb2 == 0.0:
        root = tb
    else:
        from scipy.optimize import brentq
        root = float(brentq(lambda s: float(event(s, sol(s))), ta, tb, xtol=4 * _EPS, rtol=4 * _EPS))
    n_changes = sum(1 for (_, a), (_, b) in zip(pts[:-1], pts[1:]) if _sgn(a) != _sgn(b))
    return dict(root=root, end="interior", t_old=float(t_old), t=float(t), g_step_old=float(g_old),
                g_step_new=float(g_new), bracket=[ta, tb], bracket_g=[ga, gb2],
                n_interior_samples=len(pts) - 1, n_sign_changes_sampled=n_changes,
                rule="A07.19.18: readout event located inside the step on the dense output "
                     "(last crossing in the detected direction)"), "accepted"


def repair_root(ga, gb, g_old, g_new, t_old, t, **kw) -> dict | None:
    """:func:`decide_repair` without the reason: the record, or ``None`` if refused."""
    return decide_repair(ga, gb, g_old, g_new, t_old, t, **kw)[0]


class BracketRepair:
    """Context manager for one repeated ``solve_ivp`` call (see the module docstring).

    ``events``: the event callables passed to ``solve_ivp`` (in order); ``codes``: their event codes;
    ``rtol``, ``atol``: the tolerances passed to ``solve_ivp`` (M2). While active, in the owning
    thread only, scipy's module-level ``find_active_events`` and ``solve_event_equation`` are
    replaced by :meth:`find_active_events` (pass-through; records the step-state event values and,
    when called from ``solve_ivp``, the two accepted step states ``ys[-1]`` at ``ts[-1]`` and ``y``
    at ``t``) and :meth:`solve_event_equation` (scipy's result when scipy succeeds,
    :func:`decide_repair` when it raises the bracket error). Other threads get scipy's functions'
    results unchanged. ``log`` lists every repair of the call (index, code, root, end, values, node
    states, diagnostics). For a direct call outside ``solve_ivp`` (tests),
    :meth:`supply_step_states` gives the step states.
    """

    def __init__(self, events, codes, *, rtol, atol):
        self.events = list(events)
        self.codes = list(codes)
        self.rtol = rtol
        self.atol = atol
        self.log: list[dict] = []
        self.refusals: list[str] = []
        self._g = None
        self._g_new = None
        self._states = None              # (t_old, y_old, t, y) of the current step
        self._owner = None
        self._saved = None
        self._code = None

    def supply_step_states(self, t_old, y_old, t, y):
        """The accepted step states for a :meth:`find_active_events` call made outside
        ``solve_ivp`` (inside ``solve_ivp`` they are read from its locals)."""
        self._states = (float(t_old), np.array(y_old, dtype=float), float(t), np.array(y, dtype=float))

    # -- the two replacements ----------------------------------------------------------------------
    def find_active_events(self, g, g_new, direction):
        if threading.get_ident() == self._owner:
            self._g = [float(v) for v in g]
            self._g_new = [float(v) for v in g_new]
            fr = sys._getframe(1)
            if fr.f_code is self._code:
                try:
                    loc = fr.f_locals
                    ts, ys, t, y = (loc[k] for k in SOLVE_IVP_LOCALS)
                    self._states = (float(ts[-1]), np.array(ys[-1], dtype=float), float(t),
                                    np.array(y, dtype=float))
                except (KeyError, IndexError, TypeError, ValueError):
                    self._states = None
            del fr
        return self._saved[1](g, g_new, direction)

    def solve_event_equation(self, event, sol, t_old, t):
        try:
            return self._saved[0](event, sol, t_old, t)
        except ValueError as exc:
            if threading.get_ident() != self._owner or not is_bracket_error(exc):
                raise
            idx = [i for i, e in enumerate(self.events) if e is event]
            if len(idx) != 1 or self._g is None or len(self._g) != len(self.events):
                self._refuse(exc, "?", "event or step-state values not identified")
                raise
            i = idx[0]
            code = self.codes[i] if i < len(self.codes) else f"#{i}"
            if code == STOP_EVENT_CODE:
                # stateful event: never evaluated again here
                self._refuse(exc, code, f"event #{i} is the stateful stop-after-observers event")
                raise
            st = self._states
            if st is None or st[0] != float(t_old) or st[2] != float(t):
                self._refuse(exc, code, f"event #{i}: the accepted step states of this step are not known")
                raise
            ya = np.array(sol(t_old), dtype=float)     # the values brentq saw (pure event functions)
            yb = np.array(sol(t), dtype=float)
            ga = float(event(t_old, ya))
            gb = float(event(t, yb))
            times, exhaustive = interior_times(t_old, t)
            gi = [float(event(s, sol(s))) for s in times]
            rep, reason = decide_repair(ga, gb, self._g[i], self._g_new[i], t_old, t, g_interior=gi,
                                        y_interp=(ya, yb), y_step=(st[1], st[3]),
                                        rtol=self.rtol, atol=self.atol, interior_exhaustive=exhaustive)
            if rep is None and code in INTERIOR_LOCATE_CODES and reason.startswith("M1: the event changes sign"):
                rep, reason = locate_interior_crossing(event, sol, t_old, t, times, gi, gb, self._g[i],
                                                       self._g_new[i])
                if rep is not None:
                    reason = "accepted"
            if rep is None:
                self._refuse(exc, code, f"event #{i}: {reason}; g_step=({self._g[i]!r}, "
                             f"{self._g_new[i]!r}), g_interp=({ga!r}, {gb!r})")
                raise
            rep.update(index=i, code=code, interpolant=type(sol).__name__,
                       terminal=bool(getattr(event, "terminal", False)),
                       direction=float(getattr(event, "direction", 0.0)))
            self.log.append(rep)
            return rep["root"]

    def _refuse(self, exc, code, reason):
        msg = f"event-bracket repair refused ({code}): {reason}"
        self.refusals.append(msg)
        exc.add_note(msg)

    # -- install / restore -------------------------------------------------------------------------
    def __enter__(self):
        with _LOCK:
            cur = (_ivp.solve_event_equation, _ivp.find_active_events)
            if any(getattr(f, "__self__", None).__class__ is BracketRepair for f in cur):
                raise RuntimeError("BracketRepair is not re-entrant")
            self._saved = cur
            self._code = _solve_ivp_code()
            self._owner = threading.get_ident()
            _ivp.solve_event_equation = self.solve_event_equation
            _ivp.find_active_events = self.find_active_events
        return self

    def __exit__(self, *exc_info):
        with _LOCK:
            _ivp.solve_event_equation, _ivp.find_active_events = self._saved
            self._owner = None
        return False
