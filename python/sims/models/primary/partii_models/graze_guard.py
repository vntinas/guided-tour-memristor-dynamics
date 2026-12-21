"""A07.19.11 graze guard of the primary ``simulate()``: a crossing of a switching surface that starts
and ends inside one accepted solver step (Vasilis, 29 Nov 2026, about 20:40;
``verify/amendments/A07_19_pilot_closure_rulings.md``, A07.19.11, "Primary").

**The defect.** ``solve_ivp`` tests an event function for a sign change between the two ends of an
accepted step (``find_active_events``) and only then root-finds it on the step's dense output. If
the solution crosses a switching surface and comes back inside one step, both ends lie on the same
side and the crossing is not seen. The recorded case is the LSODA pilot level of
``C3P_T1_DC0.8_N4-K4``: the step 86.347291643 - 86.347461507 ms has ``x - 1 < 0`` at both ends and
``x - 1 = +2.70e-8`` on its dense output at 86.347381815 ms, so the EV-X touch, the K4 hold and the
restart of S07 4.6 are missing there.

**The guard (this module, pure functions).** For each switching-surface event ``g`` that the
current mode arms, the time derivative of the surface along the current mode flow is an extremum
function ``h``. A zero of ``h`` inside a step marks a local extremum of the surface function. For
every accepted step of a ``solve_ivp`` call:

1. the sign of ``h`` is tested at the two step nodes, by the rule of scipy's own
   ``find_active_events`` with direction 0 (maxima and minima alike);
2. at such a step ``h`` is evaluated on the step's own dense output at both ends (the bracket of
   the root finder) and its root ``t_ext`` is located by scipy's own ``solve_event_equation``
   (``brentq``, ``xtol = rtol = 4 eps``) on that dense output;
3. the surface function (the one handed to ``solve_ivp``, restart guard included) is evaluated on
   the dense output at ``t_old`` and at ``t_ext``. The start side is the side of the node state at
   ``t_old`` (the side scipy's own test uses), and it must agree with the dense output at ``t_old``.
   Following scipy's ``find_active_events`` direction test and the start-side check, the extremum
   must lie beyond the A07.19.15 rounding band: 64 machine epsilons times the sum of the magnitudes
   of the surface-function terms at that state. Exact tangencies and excursions within this band
   are logged as ``within_rounding``;
4. the first crossing on ``[t_old, t_ext]`` is then located by ``solve_event_equation`` on the same
   dense output and returned, with the step index, the state there and the crossing direction.

The earliest crossing over the steps of the call is returned (ties: the lower event-table index,
the order of the event table). :func:`partii_models.neuron.simulate` then truncates the call at
that time and processes it exactly as the event's own located root would have been processed.

**Why after the call, and not as an extra event inside ``solve_ivp``.** The same detection could be
handed to ``solve_ivp`` as a further non-terminal event. That route is not taken, for two reasons
found in this code base:

* ``handle_events`` sorts every root found in a step with ``np.argsort`` (default kind). On the
  simulation machine that sort is not stable for tied roots
  (``data/s7/c3_pilot/tie_order_probe_homepower.json``: two equal roots come back in the order
  ``[3, 2, ...]`` against the stable ``[2, 3, ...]``). At rho = 1 EV-X and EV-FLR are the same
  surface and their roots can tie, so one more root in the array could change which of two tied
  terminal records survives, in a run without any graze;
* an extremum event would be root-found by ``brentq`` on scipy's own step bracket, which raises when
  the step-node and dense-output values disagree in sign (the event-bracket repair round). The
  repair path would then change the run's statistics, or the run would raise.

Evaluated after the call returns, the guard does not touch any argument of ``solve_ivp``, any of
its event functions or anything it returns. A run in which the guard finds nothing is therefore
bit-identical by construction (see :func:`partii_models.neuron.simulate`).

**Which surfaces can be grazed** (S07 4.4 / 4.6 switching surfaces of the primary):

* EV-X ``x - 1`` (free mode, every law): yes. Extremum function ``dx/dt`` (local maxima for a graze
  from below, local minima for a graze from above, e.g. LEG or FLR with ``x > 1``).
* EV-FLR ``Rd_S4(x) - rho Ron`` (free mode, FLR laws): yes, through ``x``. ``dRd_S4/dx < 0`` for
  ``x < 1 + lam ln(Roff/(Ron lam expm1(1/lam)))`` (about 3.08 for every S7 profile), which contains
  every ``x_rho`` with ``rho <= 1``, so the extrema of the EV-FLR function are the zeros of ``dx/dt``.
* EV-F0 ``F`` (free mode, N6F laws, the floor entry): yes. Extremum function ``dF/dt``.
* EV-REL ``H`` (hold mode, K4 laws): yes in principle. Extremum function ``dH/dt`` along the hold
  flow (A07.1.6). Along a hold segment at constant ``Vin`` both ``dV/dt`` and ``b = beta F - gamma2 R``
  decay exponentially, so ``dH/dt`` changes sign at most once and ``H`` has at most one extremum;
  a minimum of ``H`` below 0 inside one step would be a missed release.
* EV-GATE ``Vin - V`` (G field, every mode; also the floor exit): **no**. In every mode ``dV/dt``
  has the S5 form ``(Vin - V)/(Rd Cg) - V/(Rc Cg)`` with ``Rd > 0`` (``Rd_law``, ``Ron`` in hold,
  ``Rd_S4(R)`` in floor). On ``V = Vin`` it gives ``d(Vin - V)/dt = Vin/(Rc Cg)``: positive for
  ``Vin > 0``, so the surface is crossed in one direction only (``V`` falls through ``Vin``) and a
  crossing cannot be undone inside a step. For ``Vin = 0`` the surface is ``V = 0``, which the flow
  never crosses (``V`` decays towards 0; EV-DOM-V0 guards ``V < 0``). No graze is possible.
* EV-K4C (a record) and EV-DOM / EV-GUARD (terminal stops, S07 0.3 rule 1) are not switching
  surfaces and are not guarded (A07.19.11 names switching surfaces only).

Residual limits, the same as for any event function: two extrema of one surface function inside
one step (``h`` returns to its sign) are not seen, and an excursion smaller than the dense output's
own error cannot be told from rounding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np
import scipy.integrate._ivp.ivp as _ivp

#: scipy's own event tools, captured at import (the event-bracket repair swaps the module attributes
#: only inside its ``with`` block; the guard always uses the originals).
SOLVE_EVENT_EQUATION = _ivp.solve_event_equation
FIND_ACTIVE_EVENTS = _ivp.find_active_events

#: extremum-function keys
RATE_DXDT = "dx/dt"
RATE_DFDT = "dF/dt"
RATE_DHDT = "dH/dt (hold)"

_ROUNDING_FACTOR = 64.0 * np.finfo(float).eps


def _x_scale(F, R, V):
    return abs(F) + abs(R) + 1.0


@dataclass(frozen=True)
class Surface:
    """A guarded switching surface of one ``solve_ivp`` call.

    ``code``: event code; ``index``: its index in the call's event table; ``g``: the event function
    exactly as handed to ``solve_ivp`` (on the integrated vector, restart guard included);
    ``direction``: the event's direction; ``rate``: the key of its extremum function;
    ``scale``: sum of the magnitudes of its terms at ``(F, R, V)``, defaulting to EV-X."""

    code: str
    index: int
    g: Callable
    direction: float
    rate: str
    scale: Callable[[float, float, float], float] = _x_scale


# ---------------------------------------------------------------------------------------------
# extremum functions (vectorised; the same arithmetic as neuron.mode_rhs / contact_H_rate)
# ---------------------------------------------------------------------------------------------

def _field_E(x, V, Vin, p, law):
    """``neuron.field_E`` on arrays (same operations, same order)."""
    E = (Vin - V) / (p.alpha + np.abs(1.0 - x))
    if law == "G":
        E = np.where(Vin > V, E, 0.0)
    return E


def free_dFdt(F, R, V, Vin, p, v):
    """``dF/dt`` of the free flow (``neuron.mode_rhs``, mode free)."""
    F, R, V = (np.asarray(a, dtype=float) for a in (F, R, V))
    E = _field_E(F + R, V, Vin, p, v.field)
    return -(p.gamma1 + p.beta) * F + p.mu * E


def free_dxdt(F, R, V, Vin, p, v):
    """``dx/dt = dF/dt + dR/dt`` of the free flow (``neuron.mode_rhs``, mode free)."""
    F, R, V = (np.asarray(a, dtype=float) for a in (F, R, V))
    E = _field_E(F + R, V, Vin, p, v.field)
    dF = -(p.gamma1 + p.beta) * F + p.mu * E
    dR = -p.gamma2 * R + p.beta * F
    return dF + dR


def hold_dHdt(F, R, V, Vin, p, v):
    """``dH/dt`` along the hold flow (``neuron.hold_rhs`` and ``neuron.contact_H_rate``)."""
    F, R, V = (np.asarray(a, dtype=float) for a in (F, R, V))
    b = p.beta * F - p.gamma2 * R
    pos = F > 0.0
    dF = np.where(pos, -b, 0.0)
    dR = np.where(pos, b, 0.0)
    dV = (Vin - V) / (p.Ron * p.Cg) - V / (p.Rc * p.Cg)
    dE_dV = -1.0 / p.alpha                     # field_partials at x = 1 on the open piece
    if v.field == "G":
        dE_dV = np.where(Vin > V, dE_dV, 0.0)
    return p.mu * dE_dV * dV - p.gamma1 * dF - p.gamma2 * dR


RATE_FUNCTIONS = {RATE_DXDT: free_dxdt, RATE_DFDT: free_dFdt, RATE_DHDT: hold_dHdt}


def _flr_scale(F, R, V, *, p, v):
    x = F + R
    tunnel = p.Roff * math.expm1((1.0 - x) / p.lam) / math.expm1(1.0 / p.lam)
    return abs(p.Ron * x) + abs(tunnel) + v.rho * p.Ron


def _f0_scale(F, R, V):
    return abs(F)


def _rel_scale(F, R, V, *, Vin, p, v):
    E = float(_field_E(1.0, V, Vin, p, v.field))
    return abs(p.mu * E) + abs(p.gamma1 * F) + abs(p.gamma2 * R)


def surfaces_for_call(evs, ev_funcs, mode: str, *, Vin=None, p=None, v=None,
                      free="free", hold="hold") -> list[Surface]:
    """The guarded surfaces of one call (see the module docstring): EV-X and EV-FLR (``dx/dt``) and
    the EV-F0 floor entry (``dF/dt``) in free mode, EV-REL (``dH/dt``) in hold mode. ``evs`` are
    the ``neuron._Ev`` specifications, ``ev_funcs`` the functions handed to ``solve_ivp``.
    EV-FLR and EV-REL use the profile and variant for their scales, and EV-REL also uses ``Vin``.
    No model context is needed to inspect the active event table alone."""
    out = []
    for i, (e, fn) in enumerate(zip(evs, ev_funcs)):
        key = None
        if mode == free and e.code in ("EV-X", "EV-FLR") and e.terminal:
            key = RATE_DXDT
            scale = _x_scale if e.code == "EV-X" else partial(_flr_scale, p=p, v=v)
        elif mode == free and e.code == "EV-F0" and e.action == "floor_entry":
            key, scale = RATE_DFDT, _f0_scale
        elif mode == hold and e.code == "EV-REL":
            key, scale = RATE_DHDT, partial(_rel_scale, Vin=Vin, p=p, v=v)
        if key is not None:
            out.append(Surface(code=e.code, index=i, g=fn, direction=float(e.direction), rate=key, scale=scale))
    return out


# ---------------------------------------------------------------------------------------------
# the scan
# ---------------------------------------------------------------------------------------------

def _active(a: float, b: float, direction: float) -> bool:
    return FIND_ACTIVE_EVENTS(np.array([a]), np.array([b]), np.array([direction])).size > 0


def find_graze(ts, zs, interpolants, surfaces, rate_fns: dict, to3_cols=None) -> tuple[dict | None, dict]:
    """The first graze crossing among the accepted steps of one ``solve_ivp`` call.

    ``ts`` (n,), ``zs`` (m, n): the call's step times and node states (``sol.t``, ``sol.y``, in the
    integrated coordinates); ``interpolants``: the step dense outputs (``sol.sol.interpolants``,
    step ``k`` covers ``[ts[k], ts[k+1]]``); ``surfaces``: :class:`Surface` rows;
    ``rate_fns``: ``{key: h(F, R, V)}`` on arrays (the mode's ``Vin``, profile and law bound);
    ``to3_cols``: map from integrated columns to ``(F, R, V)`` rows (``None`` for free mode).

    Returns ``(hit, diag)``. ``hit`` is ``None`` or a dict: ``code``, ``index``, ``step`` (``k``),
    ``t_old``, ``t_new`` (the step ends), ``t_extremum``, ``g_at_extremum``, ``g_at_t_old``,
    ``t`` (the crossing), ``z`` (the dense-output state there, integrated coordinates),
    ``z_extremum`` (the dense-output state at the extremum),
    ``direction`` (+1 if ``g`` crosses upward), ``rate``.

    ``diag`` counts the candidates the scan could not resolve, and ``diag["dropped"]`` lists each one
    (never silent; :func:`partii_models.neuron.simulate` reports them):

    * ``unbracketed``: the node signs of ``h`` change but the dense-output signs at the step ends
      do not, so the extremum cannot be bracketed on the dense output;
    * ``start_side_mismatch``: the dense output at the extremum lies on the far side of the surface
      as seen from the node state at ``t_old`` (scipy's side), but the dense output at ``t_old``
      is not on that node's side (or is exactly on the surface), so ``[t_old, t_extremum]`` is no
      bracket on the dense output. This is the node/dense disagreement of the event-bracket repair
      round. A graze of this kind is possible and is not processed: it is listed for review;
    * ``within_rounding`` (count present when encountered): the start side agrees, the approach
      matches the event direction, and the extremum lies within the rounding tolerance of the
      surface. Same-side extrema qualify in the step interior;
    * ``crossing_at_t_old``: the located crossing is ``t_old`` itself."""
    diag = dict(unbracketed=0, start_side_mismatch=0, crossing_at_t_old=0, dropped=[])
    ts = np.asarray(ts, dtype=float)
    n = ts.size
    if n < 2 or not surfaces:
        return None, diag
    zs = np.asarray(zs, dtype=float)

    def three(z):
        return z if to3_cols is None else to3_cols(z)

    Y = three(zs)
    keys = sorted({s.rate for s in surfaces})
    cand = {}
    for key in keys:
        h = np.asarray(rate_fns[key](Y[0], Y[1], Y[2]), dtype=float)
        ha, hb = h[:-1], h[1:]
        act = ((ha <= 0) & (hb >= 0)) | ((ha >= 0) & (hb <= 0))       # find_active_events, direction 0
        act &= ts[1:] > ts[:-1]
        cand[key] = act
    steps = np.nonzero(np.logical_or.reduce([cand[k] for k in keys]))[0]
    for k in steps:
        ta, tb = float(ts[k]), float(ts[k + 1])
        sk = interpolants[k]
        za, zb = sk(ta), sk(tb)
        hits = []
        for key in keys:
            if not cand[key][k]:
                continue

            def h1(t, z, f=rate_fns[key]):
                y3 = three(np.asarray(z, dtype=float).reshape(-1, 1))
                return float(f(y3[0], y3[1], y3[2])[0])

            ha_d, hb_d = h1(ta, za), h1(tb, zb)
            if not (math.isfinite(ha_d) and math.isfinite(hb_d) and _active(ha_d, hb_d, 0.0)):
                diag["unbracketed"] += 1
                diag["dropped"].append(dict(reason="unbracketed", rate=key, step=int(k), t_old=ta, t_new=tb,
                                            h_dense_old=ha_d, h_dense_new=hb_d,
                                            codes=[s.code for s in surfaces if s.rate == key]))
                continue
            t_ext = float(SOLVE_EVENT_EQUATION(h1, sk, ta, tb))
            z_ext = sk(t_ext)
            for s in surfaces:
                if s.rate != key:
                    continue
                g_node = float(s.g(ta, zs[:, k]))
                g_a = float(s.g(ta, za))
                g_e = float(s.g(t_ext, z_ext))
                ref = g_node if g_node != 0.0 else g_a          # the start side: scipy's (node) view
                if ref == 0.0 or not _active(ref, 0.0, s.direction):
                    continue
                crossing_candidate = _active(ref, g_e, s.direction)
                if not crossing_candidate and not (ta < t_ext < tb):
                    continue
                info = dict(code=s.code, step=int(k), t_old=ta, t_new=tb, t_extremum=t_ext, g_node_t_old=g_node,
                            g_dense_t_old=g_a, g_at_extremum=g_e)
                if g_a == 0.0 or math.copysign(1.0, g_a) != math.copysign(1.0, ref):
                    if crossing_candidate:
                        diag["start_side_mismatch"] += 1
                        diag["dropped"].append(dict(reason="start_side_mismatch", **info))
                    continue
                y_ext = three(np.asarray(z_ext, dtype=float).reshape(-1, 1))[:, 0]
                rounding_tol = float(_ROUNDING_FACTOR * s.scale(*y_ext))
                if abs(g_e) <= rounding_tol:
                    diag["within_rounding"] = diag.get("within_rounding", 0) + 1
                    diag["dropped"].append(dict(reason="within_rounding", rounding_tol=rounding_tol, **info))
                    continue
                if not crossing_candidate:
                    continue
                t_c = float(SOLVE_EVENT_EQUATION(s.g, sk, ta, t_ext))
                if not (t_c > ta):
                    diag["crossing_at_t_old"] += 1
                    diag["dropped"].append(dict(reason="crossing_at_t_old", t_cross=t_c, **info))
                    continue
                hits.append(dict(code=s.code, index=s.index, step=int(k), t_old=ta, t_new=tb,
                                 t_extremum=t_ext, g_at_extremum=g_e, g_at_t_old=g_a, t=t_c,
                                 z=np.asarray(sk(t_c), dtype=float),
                                 z_extremum=np.asarray(z_ext, dtype=float),
                                 direction=-1 if g_a > 0.0 else 1, rate=key))
        if hits:
            return min(hits, key=lambda r: (r["t"], r["index"])), diag
    return None, diag
