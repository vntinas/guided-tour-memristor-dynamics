"""CRS reduced ODE and its integration for unit s4crs (primary lineage).

Reduced state equations (EQ-CRS-4): ``dx_A/dt = f(U - w, x_A)``, ``dx_B/dt = f(-w, x_B)`` with ``w = w(x_A, x_B; U)``
from the node of EQ-CRS-2 (:mod:`node`, safeguarded Newton, IM-STATIC).  Two dynamic coordinates, no node capacitance
(S4-A05).  States stay in x coordinates, nothing is clipped (R2).

Integrators (DEC-METHOD-FAMILY; inventory.md 1.1.3 "independent method", Python cell):

* IM-CRS: ``scipy.integrate.solve_ivp(method="BDF")`` (variable-order BDF / NDF family) in ``s = ln t`` with
  ``dx/ds = t f(x)``, started at ``t0 = 1e-18 s`` by the first-order step ``x(t0) = x(0) + t0 f(x(0))`` (R2, R8,
  FEAS-2), with solver event location for the threshold crossings (R3).  Not Radau, not LSODA.
* IM-READ (weak reads, 0.1 V for 1 us, coupled pair): explicit DOP853 in physical time on the INCREMENT
  ``d = x - x(0)`` (``dd/dt = f(x(0) + d)``, ``d(0) = 0``), because the read moves the state by ~1e-14, below what a
  relative tolerance on ``x`` resolves; the Newton node is solved at every evaluation.

Events (R3_events): crossings of every level ``{0.1, ..., 0.9}`` by each device (direction recorded), optional extra
levels, and the rapid-mask boundary ``max(|f_A|, |f_B|) = 1e8 /s`` (EQ-LOC-1, S4-M18), all located by the solver's
own event mechanism on its dense output.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.integrate import solve_ivp, BDF, OdeSolution

from .common import jart, LEVELS, RAPID_RATE, T0_START, EPS
from . import devlaw, node


class CRSRhs:
    """Right-hand side ``(f_A, f_B)(x)`` of the CRS at constant source ``U`` with bookkeeping.

    Every evaluation solves the node (Newton, R1 acceptance |g| <= 1e-15 A enforced) and evaluates the guarded rates
    (``jart.f`` asserts |gamma| < 0.9999 and T >= T0).  ``guard_log`` covers all evaluations incl. solver trial
    states; accepted-sample extrema are computed separately by the analysis.
    """

    def __init__(self, U: float):
        self.U = float(U)
        self.nfev = 0
        self.max_abs_g = 0.0
        self.n_oor_region = 0
        self.guard_log = jart.GuardLog()
        self._cache_key = None
        self._cache_val = None

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        key = (float(x[0]), float(x[1]))
        if key == self._cache_key:
            return self._cache_val.copy()
        self.nfev += 1
        w, g = node.solve(self.U, key[0], key[1])
        self.max_abs_g = max(self.max_abs_g, abs(g))
        if np.any(jart.oor_regions(jart.N_of_x(x))["in_S14_zero_region"]):
            self.n_oor_region += 1
        v = np.array([self.U - w, -w])
        f = np.asarray(devlaw.port_rate(v, x, log=self.guard_log), dtype=float)
        self._cache_key, self._cache_val = key, f.copy()
        return f

    def counters(self) -> dict:
        return dict(nfev_rhs=self.nfev, max_abs_kcl_residual_rhs_A=self.max_abs_g,
                    n_rhs_with_state_in_legacy_zero_region=self.n_oor_region, guards_all_evaluations=self.guard_log.as_dict())


def ridders(fn, a: float, b: float, fa: float, fb: float, xtol: float, maxiter: int = 200) -> float:
    """Ridders' bracketed root of ``fn`` on ``[a, b]`` given end values of opposite sign (event location)."""
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if a > b:
        a, b, fa, fb = b, a, fb, fa
    for _ in range(maxiter):
        if b - a <= xtol:
            break
        m = 0.5 * (a + b)
        fm = fn(m)
        if fm == 0.0:
            return m
        sq = math.sqrt(fm * fm - fa * fb)
        if sq == 0.0:
            return m
        xn = m + (m - a) * (1.0 if fa > fb else -1.0) * fm / sq
        xn = min(max(xn, a), b)
        fnv = fn(xn)
        if fnv == 0.0:
            return xn
        if (fm > 0) != (fnv > 0):
            a, fa, b, fb = (m, fm, xn, fnv) if m < xn else (xn, fnv, m, fm)
        elif (fa > 0) != (fnv > 0):
            b, fb = xn, fnv
        else:
            a, fa = xn, fnv
    return a if abs(fa) <= abs(fb) else b


def _event_specs(rhs, levels, extra, rapid):
    """List of (label, function(y) -> value).  Level events ``y[j] - level``; rapid events ``log10|f_j| - 8``."""
    specs = []
    for j, dev in enumerate("AB"):
        for lev in tuple(levels) + tuple(extra):
            specs.append(((dev, float(lev)), (lambda y, j=j, lev=lev: y[j] - lev)))
    if rapid:
        lr = math.log10(RAPID_RATE)
        for j, dev in enumerate("AB"):
            specs.append(((dev, "rapid"), (lambda y, j=j: math.log10(max(abs(rhs(y)[j]), 1e-300)) - lr)))
    return specs


def _bdf_phase(fun, s0, y0, s1, specs, ev_vals, rtol, atol, first_step=None, max_step=np.inf,
               terminal=frozenset()) -> dict:
    """Drive the scipy ``BDF`` stepper from ``s0`` towards ``s1``; detect events on accepted states, locate them by
    Ridders on the step's own dense interpolant.  ``ev_vals`` are the event values at ``y0`` (continuity across
    phases).  If an event whose label is in ``terminal`` is located, the phase ends exactly there (``stopped_at``):
    the last stored point is the located event state and later events of that step are discarded."""
    kw = dict(rtol=rtol, atol=atol, max_step=max_step)
    if first_step is not None:
        kw["first_step"] = first_step
    solver = BDF(fun, s0, y0, s1, **kw)
    ts, ys, interps = [s0], [np.asarray(y0, dtype=float).copy()], []
    found = {lab: [] for lab, _ in specs}
    status, message, stopped = 0, "reached the end of the phase", None
    ev_vals = list(ev_vals)
    while True:
        msg = solver.step()
        if solver.status == "failed":
            status, message = -1, str(msg)
            break
        s_old, s_new = solver.t_old, solver.t
        y_new = solver.y.copy()
        dense = solver.dense_output()
        new_vals, hits = [], []
        for k, (lab, fn) in enumerate(specs):
            v_old, v_new = ev_vals[k], fn(y_new)
            new_vals.append(v_new)
            if v_old != 0.0 and ((v_old < 0.0 <= v_new) or (v_old > 0.0 >= v_new)):
                g = (lambda s, fn=fn, dense=dense: fn(dense(s)))
                xtol = 4.0 * EPS * max(abs(s_old), abs(s_new), 1e-300)
                sr = ridders(g, s_old, s_new, v_old, v_new, xtol=xtol)
                hits.append((sr, k, lab, 1.0 if v_new > v_old else -1.0))
        hits.sort(key=lambda h: h[0])
        # restart guard: a terminal event must lie a minimum advance beyond the phase start (no re-trigger at s0+ulp)
        min_adv = max(64.0 * float(np.spacing(abs(s0))) if s0 != 0.0 else 0.0, 1e-13 * abs(s1 - s0))
        term = [h for h in hits if h[2] in terminal and h[0] > s0 + min_adv]
        interps.append(dense)
        if term:
            s_stop, k_stop, lab_stop, d_stop = term[0]
            y_stop = dense(s_stop)
            for sr, k, lab, d in hits:
                if sr <= s_stop:
                    found[lab].append((sr, dense(sr), d))
            ts.append(s_stop)
            ys.append(y_stop)
            # event values at the stop state; the stopping event is placed on its "after" side
            ev_vals = [fn(y_stop) for _, fn in specs]
            ev_vals[k_stop] = d_stop * 1e-300
            stopped = dict(s=s_stop, label=lab_stop, direction=d_stop)
            message = f"stopped at terminal event {lab_stop}"
            break
        for sr, k, lab, d in hits:
            found[lab].append((sr, dense(sr), d))
        ts.append(s_new)
        ys.append(y_new)
        ev_vals = new_vals
        if solver.status == "finished":
            break
    return dict(s=np.asarray(ts), y=np.asarray(ys).T, interps=interps, found=found, ev_vals=ev_vals, status=status,
                message=message, nfev=int(solver.nfev), njev=int(solver.njev), nlu=int(solver.nlu),
                n_accepted=len(ts) - 1, stopped=stopped,
                sol=(OdeSolution(np.asarray(ts), interps) if interps else None))


class SegmentDense:
    """Dense output of one constant-source segment in physical time, assembled from its BDF instances: the
    first-order start line on [0, t0], ln-t parts (``sol(ln t)``) and local-time parts (``sol(t - origin)``)."""

    def __init__(self, x0, y_t0, t0, parts):
        self.x0, self.y_t0, self.t0 = np.asarray(x0, float), np.asarray(y_t0, float), float(t0)
        self.parts = parts                      # list of dict(kind, t_a, t_b, origin, sol)

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.full((2, t.size), np.nan)
        early = t < self.t0
        if early.any():
            out[:, early] = self.x0[:, None] + (self.y_t0 - self.x0)[:, None] * (t[early] / self.t0)[None, :]
        for k, p in enumerate(self.parts):
            last = k == len(self.parts) - 1
            m = (t >= p["t_a"]) & ((t <= p["t_b"]) if last else (t < p["t_b"])) & ~early
            if k == 0:
                m |= (t >= self.t0) & (t < p["t_a"])
            if not m.any():
                continue
            tt = np.clip(t[m], p["t_a"], p["t_b"])
            if p["kind"] == "log":
                out[:, m] = p["sol"](np.log(tt))
            else:
                out[:, m] = p["sol"](np.clip(tt - p["origin"], 0.0, p["tau_end"]))
        return out


def integrate_crs_bdf(U: float, x0, t_end: float, *, rtol: float = 1e-11, atol: float = 1e-16,
                      t0: float = T0_START, t_split: float | None = 1e-9, levels=LEVELS, extra_levels=(),
                      rapid: bool = True, restart_on_rapid: bool = True, max_restarts: int = 64) -> dict:
    """IM-CRS: integrate the CRS at constant ``U`` from ``x(0) = x0`` (t = 0) to ``t_end`` with BDF.

    * Part 1: BDF in ``s = ln t`` from the first-order start ``x(t0) = x0 + t0 f(x0)``, ``t0 = 1e-18 s`` (R2, R8 (i),
      FEAS-2), to ``t_split`` (default 1 ns).
    * Later parts (R8 (iii), event-located restarts): BDF in LOCAL physical time ``tau = t - t_r`` from the restart
      time ``t_r`` (``t_split`` or a located event), started from the located state.  Every boundary of the rapid mask
      (``|f_A|`` or ``|f_B|`` crossing 1e8 /s, EQ-LOC-1) is a terminal event that restarts a fresh BDF instance there
      (in ln t before ``t_split``, in local time after it).

    Why: at the late RESET edges (tens of ps at ~14 us) a step in ``s = ln t`` is ~1e-9 and is represented with only
    ~1e-6 relative precision at |s| ~ 11, and scipy's BDF then stalls ("required step size is less than spacing
    between numbers") for rtol <= 1e-11 (pilot logs).  The re-zeroed local time resolves the edge at full precision.
    ``t_split=None`` runs ln t to the end (the FEAS-2 route, used as a cross-check at rtol 1e-10).

    Events (level crossings of both devices, rapid boundaries) are detected on accepted states and located by Ridders
    on the step's dense interpolant.  Returns accepted times ``t`` (``t[0] = 0`` is the true initial state), states
    ``y`` (2, n), ``dense`` (callable in physical time), crossings with directions, restart list, counters, wall time.
    """
    x0 = np.asarray(x0, dtype=float)
    rhs = CRSRhs(U)
    f0 = rhs(x0)
    y0 = x0 + t0 * f0                                              # first-order start on [0, t0]
    lev_all = tuple(levels) + tuple(extra_levels)
    for j in range(2):
        for lev in lev_all:
            if (x0[j] - lev) * (y0[j] - lev) < 0.0:
                raise RuntimeError(f"level {lev} of device {'AB'[j]} crossed inside the first-order start step")
    specs = _event_specs(rhs, levels, extra_levels, rapid)
    terminal = frozenset(lab for lab, _ in specs if lab[1] == "rapid") if (rapid and restart_on_rapid) else frozenset()
    split = t_split if (t_split is not None and t0 < t_split < t_end) else t_end
    wall0 = time.perf_counter()
    found = {lab: [] for lab, _ in specs}
    parts, phases, restarts = [], [], []
    t_list, y_list = [np.array([0.0])], [x0.reshape(2, 1)]
    ev = [fn(y0) for _, fn in specs]
    status, message = 0, "reached t_end"
    # ---- part 1: ln t (with restarts in ln t) ----
    s_cur, y_cur = math.log(t0), y0.copy()
    first = True
    n_inst = 0
    while True:
        n_inst += 1
        if n_inst > max_restarts + 2:
            raise RuntimeError("too many event-located restarts")
        ph = _bdf_phase(lambda s, y: math.exp(s) * rhs(y), s_cur, y_cur, math.log(split), specs, ev, rtol, atol,
                        terminal=terminal)
        tt = np.exp(ph["s"])
        tt[0] = t0 if first else math.exp(s_cur)
        if ph["status"] == 0 and ph["stopped"] is None:
            tt[-1] = split
        first = False
        for lab, lst in ph["found"].items():
            found[lab].extend((math.exp(sr), yy, d) for sr, yy, d in lst)
        parts.append(dict(kind="log", t_a=float(tt[0]), t_b=float(tt[-1]), origin=0.0, sol=ph["sol"]))
        phases.append(dict(time_variable="s = ln t", t_start_s=float(tt[0]), t_end_s=float(tt[-1]),
                           status=ph["status"], message=ph["message"], n_accepted=ph["n_accepted"],
                           nfev_solver=ph["nfev"], njev=ph["njev"], nlu=ph["nlu"]))
        t_list.append(tt if len(t_list) == 1 else tt[1:])
        y_list.append(ph["y"] if len(y_list) == 1 else ph["y"][:, 1:])
        ev = ph["ev_vals"]
        status, message = ph["status"], ph["message"]
        if ph["status"] != 0:
            break
        if ph["stopped"] is None:
            break
        restarts.append(dict(t=float(tt[-1]), label=list(ph["stopped"]["label"]), direction=ph["stopped"]["direction"],
                             time_variable="s = ln t"))
        s_cur, y_cur = float(ph["s"][-1]), ph["y"][:, -1].copy()
    # ---- later parts: local physical time tau = t - t_r ----
    t_r = split
    y_cur = y_list[-1][:, -1].copy()
    while status == 0 and t_r < t_end:
        n_inst += 1
        if n_inst > max_restarts + 2:
            raise RuntimeError("too many event-located restarts")
        tau_end = t_end - t_r
        ph = _bdf_phase(lambda tau, y: rhs(y), 0.0, y_cur, tau_end, specs, ev, rtol, atol, terminal=terminal)
        tt = t_r + ph["s"]
        if ph["status"] == 0 and ph["stopped"] is None:
            tt[-1] = t_end
        for lab, lst in ph["found"].items():
            found[lab].extend((t_r + sr, yy, d) for sr, yy, d in lst)
        parts.append(dict(kind="lin", t_a=float(tt[0]), t_b=float(tt[-1]), origin=float(t_r), tau_end=float(ph["s"][-1]),
                          sol=ph["sol"]))
        phases.append(dict(time_variable="tau = t - t_r (local physical time)", t_start_s=float(t_r),
                           t_end_s=float(tt[-1]), status=ph["status"], message=ph["message"],
                           n_accepted=ph["n_accepted"], nfev_solver=ph["nfev"], njev=ph["njev"], nlu=ph["nlu"]))
        t_list.append(tt[1:])
        y_list.append(ph["y"][:, 1:])
        ev = ph["ev_vals"]
        status, message = ph["status"], ph["message"]
        if ph["status"] != 0 or ph["stopped"] is None:
            break
        restarts.append(dict(t=float(tt[-1]), label=list(ph["stopped"]["label"]), direction=ph["stopped"]["direction"],
                             time_variable="local time"))
        t_r = float(tt[-1])
        y_cur = ph["y"][:, -1].copy()
    wall = time.perf_counter() - wall0
    t = np.concatenate(t_list)
    y = np.hstack(y_list)
    crossings, rapid_cross = {}, {}
    for lab, _ in specs:
        lst = sorted(found[lab], key=lambda r: r[0])
        rec = dict(device=lab[0], t=[float(tt) for tt, _, _ in lst], states=[list(map(float, yy)) for _, yy, _ in lst],
                   direction=[d for _, _, d in lst])
        if lab[1] == "rapid":
            rec["meaning"] = "direction +1: |f| rises through 1e8 /s (enters rapid), -1: leaves"
            rapid_cross[lab[0]] = rec
        else:
            rec["level"] = lab[1]
            rec["meaning"] = "direction +1: x rising through the level, -1: falling"
            crossings[f"{lab[0]}@{lab[1]:.6g}"] = rec
    if rapid:
        rapid_cross["at_t0"] = dict(abs_fA=abs(float(f0[0])), abs_fB=abs(float(f0[1])),
                                    rapid=bool(max(abs(f0[0]), abs(f0[1])) > RAPID_RATE))
    dense = SegmentDense(x0, y0, t0, parts)
    return dict(U=float(U), x0=x0.tolist(), t_end=float(t_end),
                method="BDF (scipy.integrate.BDF stepper, variable order 1-5 NDF/BDF)",
                time_variable=("s = ln t on [t0, t_split]; local physical time tau = t - t_r after t_split and after every "
                               "event-located restart" if split < t_end else "s = ln t (restarts in ln t)"),
                first_order_start_t0_s=float(t0), t_split_s=float(split), rtol=float(rtol), atol=float(atol),
                status=status, message=message, phases=phases, restarts=restarts, n_bdf_instances=len(phases),
                n_accepted=int(t.size - 1), nfev_solver=int(sum(p["nfev_solver"] for p in phases)),
                njev=int(sum(p["njev"] for p in phases)), nlu=int(sum(p["nlu"] for p in phases)), wall_time_s=wall,
                t=t, y=y, dense=dense, crossings=crossings, rapid_crossings=rapid_cross, counters=rhs.counters(),
                f0=f0.tolist(), rhs=rhs,
                event_location="detected on accepted states, located by Ridders on the step dense interpolant")


# ---------------------------------------------------------------------------------------------
# IM-READ: weak reads of the coupled pair, increment form, DOP853
# ---------------------------------------------------------------------------------------------
def weak_read(x0, *, U: float = 0.1, duration: float = 1e-6, rtol: float = 1e-12, atol: float = 1e-30,
              method: str = "DOP853", n_out: int = 41) -> dict:
    """Coupled-pair weak read: integrate ``dd/dt = f(x0 + d)`` (node solved at ``x0 + d``) for ``duration`` at ``U``.

    Returns the end state ``x0 + d_end``, the increment, the end current ``i_cell = I(U - w, x_A)`` at the end state
    with the read source still applied, samples on ``n_out`` equally spaced times, counters.
    """
    x0 = np.asarray(x0, dtype=float)
    rhs = CRSRhs(U)

    def fun(t, d):
        return rhs(x0 + d)

    t_eval = np.linspace(0.0, duration, n_out)
    w0 = time.perf_counter()
    sol = solve_ivp(fun, (0.0, duration), np.zeros(2), method=method, rtol=rtol, atol=atol, t_eval=t_eval,
                    dense_output=False)
    wall = time.perf_counter() - w0
    if sol.status != 0:
        raise RuntimeError(f"weak read failed: {sol.message}")
    d_end = sol.y[:, -1]
    x_end = x0 + d_end
    w_end, g_end = node.solve(U, float(x_end[0]), float(x_end[1]))
    i_end = float(devlaw.port_current(U - w_end, float(x_end[0])))
    i_B = float(devlaw.port_current(-w_end, float(x_end[1])))
    return dict(U=float(U), duration_s=float(duration), method=method, formulation="increment d = x - x(0)",
                rtol=rtol, atol=atol, x0=x0.tolist(), increment=d_end.tolist(), x_end=x_end.tolist(),
                w_end=w_end, g_end=g_end, i_cell_end_A=i_end, i_B_end_A=i_B, t=sol.t, d=sol.y,
                nfev_solver=int(sol.nfev), wall_time_s=wall, counters=rhs.counters())


def weak_read_bdf_increment(x0, *, U: float = 0.1, duration: float = 1e-6, rtol: float = 1e-10,
                            atol: float = 1e-30) -> dict:
    """Cross-check of :func:`weak_read` with BDF in ``s = ln t`` on the increment (first-order start at 1e-18 s)."""
    x0 = np.asarray(x0, dtype=float)
    rhs = CRSRhs(U)
    t0 = T0_START
    d0 = t0 * rhs(x0)

    def fun(s, d):
        return math.exp(s) * rhs(x0 + d)

    sol = solve_ivp(fun, (math.log(t0), math.log(duration)), d0, method="BDF", rtol=rtol, atol=atol)
    if sol.status != 0:
        raise RuntimeError(f"BDF weak read failed: {sol.message}")
    d_end = sol.y[:, -1]
    return dict(increment=d_end.tolist(), x_end=(x0 + d_end).tolist(), nfev_solver=int(sol.nfev), rtol=rtol,
                atol=atol)


def zero_input_hold(x0, duration: float = 1e-4, rtol: float = 1e-10, atol: float = 1e-15) -> dict:
    """U = 0 segment integrated by the same BDF-in-ln(t) route (S4-B13): every rate is exactly 0, so the state must
    stay unchanged."""
    res = integrate_crs_bdf(0.0, x0, duration, rtol=rtol, atol=atol, rapid=False)
    y = res["y"]
    return dict(x0=list(map(float, x0)), x_end=y[:, -1].tolist(),
                max_abs_change=float(np.max(np.abs(y - np.asarray(x0, dtype=float)[:, None]))),
                n_accepted=res["n_accepted"], status=res["status"], nfev_rhs=res["counters"]["nfev_rhs"])
