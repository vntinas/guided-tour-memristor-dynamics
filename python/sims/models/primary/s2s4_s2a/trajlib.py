"""Shared trajectory pipeline of run_traj.py (S2-R-LOAD) and run_comp.py (S2-R-COMP).

For one cell at constant U from x_i = 0.1:
1. tanh-sinh clock t(z) = int_{0.1}^{z} dx/g on consecutive sub-intervals (cumulative), in x (loaded) or in
   s = -ln(1-x) (isolated, flight to 1 - 1e-8);
2. primary BDF trajectory (rtol 1e-12, atol 1e-14) with dense output, level crossings by Chandrupatla;
3. tol/10 BDF rerun (rtol 1e-13, atol 1e-15);
4. reversed-variable BDF dt/dx = 1/g (dt/ds in the mapped variable for the isolated flight);
5. 451 samples t = [0] + geomspace(1e-10, t_end, 450) from the dense output with the operating point re-solved;
6. for loaded cells, the end-state Newton correction  dx = (t_end - t_clock(x_end)) g(x_end).
A fresh :class:`cells.Flow` is used for every integration (per-run KCL and band bookkeeping).
"""
from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np

from . import cells, common, mpref, quad, traj

UE, OOR = common.USE_EXPM1, common.OOR
RTOL, ATOL = 1e-12, 1e-14
RTOL10, ATOL10 = 1e-13, 1e-15


def cumulative_clock(gvec, breaks, *, mapped: bool, rtol=1e-12, max_level=11):
    """Cumulative tanh-sinh clock at the breakpoints; returns (t at each break, per-interval records)."""
    vals, recs, acc = [0.0], [], 0.0
    for a, b in zip(breaks[:-1], breaks[1:]):
        q = traj.flight_time_quad(gvec, a, b, rtol=rtol, mapped=mapped, max_level=max_level)
        acc += q["value"]
        vals.append(acc)
        recs.append(dict(interval=[a, b], value=q["value"], rel_est_error=q["rel_est_error"], levels=q["levels"],
                         n_eval=q["n_eval"], converged=q["converged"]))
    return vals, recs


def run_cell(cell: cells.Cell, label: str, *, t_end: float | None, levels=common.EVENT_LEVELS, mp_ref=False) -> dict:
    """Full pipeline for one cell; ``t_end=None`` = isolated flight to X_TERM (terminal state)."""
    T0 = time.perf_counter()
    out = dict(label=label, cell=cell.label())
    x0 = common.X_INIT
    isolated = t_end is None
    if isolated:
        gvec = lambda x: np.asarray(common.jart.f(cell.U, x, use_expm1=UE, oor=OOR), float)  # noqa: E731
    else:
        fq = cells.Flow(cell, use_expm1=UE, oor=OOR)
        gvec = fq.vec
    # 1. quick primary BDF to know the reached range (loaded) -- the clock needs x_end
    flow = cells.Flow(cell, use_expm1=UE, oor=OOR)
    if isolated:
        q_tot = traj.flight_time_quad(gvec, x0, common.X_TERM, rtol=1e-12, mapped=True)
        # integrate just past the terminal time: beyond 1 - 1e-8 the float64 state 1 - x becomes coarse and the
        # mapped right-hand side noisy, which only costs steps (the crossing lies well inside this margin)
        t_int = (1.0 + 1e-4) * q_tot["value"]
    else:
        t_int = t_end
    ev_levels = list(levels) + ([common.X_TERM] if isolated else [])

    def integrate(fl, rtol, atol):
        """Primary BDF route.  Loaded cells: state x.  Isolated flight to 1 - 1e-8: state u = -ln(1-x) (an
        absolute tolerance on x cannot resolve 1 - x ~ 1e-8; see out['bdf_x_state'] for the x-state run)."""
        if not isolated:
            so, inf = traj.bdf_trajectory(fl, x0, t_int, rtol=rtol, atol=atol)
            return so, inf, traj.crossing_times(so, ev_levels), (lambda t: float(so.sol(t)[0])), so.y[0]

        def gu(u):
            x = -math.expm1(-u)
            return fl(x) / (1.0 - x)
        so, inf = traj.bdf_trajectory(gu, -math.log1p(-x0), t_int, rtol=rtol, atol=atol)
        cu = traj.crossing_times(so, [-math.log1p(-z) for z in ev_levels])
        cr = {f"{z}": cu[f"{-math.log1p(-z)}"] for z in ev_levels}
        inf["state_variable"] = "u = -ln(1 - x)"
        return so, inf, cr, (lambda t: -math.expm1(-float(so.sol(t)[0]))), -np.expm1(-so.y[0])

    sol, info, cross, xdense, x_acc = integrate(flow, RTOL, ATOL)
    info["flow"] = flow.stats()
    out["bdf"] = dict(info=info, crossings=cross)
    # 3. tol/10
    flow10 = cells.Flow(cell, use_expm1=UE, oor=OOR)
    sol10, info10, cross10, xdense10, _ = integrate(flow10, RTOL10, ATOL10)
    info10["flow"] = flow10.stats()
    out["bdf_tol10"] = dict(info=info10, crossings=cross10)
    if isolated:
        flx = cells.Flow(cell, use_expm1=UE, oor=OOR)
        solx, infx = traj.bdf_trajectory(flx, x0, t_int, rtol=RTOL, atol=ATOL)
        out["bdf_x_state"] = dict(info=infx, crossings=traj.crossing_times(solx, ev_levels),
                                  note="state x, absolute tolerance limits the resolution of 1 - x near 1 - 1e-8")
    reached = [z for z in ev_levels if cross[f"{z}"]["reached"]]
    x_end = None if isolated else float(sol.y[0, -1])
    # 2. tanh-sinh clock
    breaks = [x0] + [z for z in levels if z in reached] + ([common.X_TERM] if isolated else [x_end])
    breaks = sorted(set(breaks))
    if isolated:
        qv, qrec = cumulative_clock(gvec, breaks, mapped=True)
    else:
        qv, qrec = cumulative_clock(gvec, breaks, mapped=False, max_level=10)
    clock = {f"{b}": v for b, v in zip(breaks, qv)}
    out["quad_clock"] = dict(method=common.QUAD_TS + (" in s = -ln(1-x)" if isolated else " in x"),
                             t_at=clock, intervals=qrec)
    # 4. reversed variable
    t_scale = qv[-1]
    flowx = cells.Flow(cell, use_expm1=UE, oor=OOR)
    if isolated:
        rv = traj.flight_time_bdf(flowx, x0, common.X_TERM, rtol=RTOL, atol=1e-4 * RTOL * t_scale, mapped=True,
                                  levels=ev_levels)
    else:
        rv = traj.flight_time_bdf(flowx, x0, x_end, rtol=RTOL, atol=1e-4 * RTOL * t_scale, levels=reached + [x_end])
    rv["flow"] = flowx.stats()
    out["bdf_dt_dx"] = rv
    # mp reference (isolated only; the integrand needs no root)
    if mp_ref and isolated:
        with mp.workdps(30):
            def integrand(s):
                x = 1 - mp.exp(-s)
                return mp.exp(-s) / mpref._rate_x(cell.U, x)
            sb = [-mp.log(1 - mp.mpf(b)) for b in breaks]
            acc = mp.mpf(0)
            mpv = {f"{breaks[0]}": 0.0}
            for a, b, bb in zip(sb[:-1], sb[1:], breaks[1:]):
                acc += mp.quad(integrand, [a, b])
                mpv[f"{bb}"] = float(acc)
        out["mp30_clock"] = dict(method="mpmath.quad (tanh-sinh) at 30 digits in s = -ln(1-x), exact-formula rate",
                                 t_at=mpv)
    # summary per level
    summ = {}
    for z in ev_levels:
        key = f"{z}"
        if not cross[key]["reached"]:
            summ[key] = dict(reached=False)
            continue
        t_b = cross[key]["t"]
        rec = dict(reached=True, t_bdf_dense=t_b, t_bdf_tol10=cross10[key].get("t"),
                   t_quad=clock.get(key), t_bdf_dt_dx=rv["t_at"].get(key))
        if mp_ref and isolated:
            rec["t_mp30"] = out["mp30_clock"]["t_at"].get(key)
        if isolated:
            rec["t_bdf_x_state"] = out["bdf_x_state"]["crossings"][key].get("t")
        refs = [v for k2, v in rec.items() if k2.startswith("t_") and k2 not in ("t_bdf_dense", "t_bdf_x_state")
                and v is not None]
        rec["max_rel_vs_others"] = max(abs(t_b - r) / abs(r) for r in refs) if refs else None
        summ[key] = rec
    out["event_summary"] = summ
    # 6. end state (loaded)
    if not isolated:
        gx = float(cells.op_point(cell, x_end, use_expm1=UE, oor=OOR).rate)
        dx_q = (t_end - clock[f"{x_end}"]) * gx
        dx_b = (t_end - rv["t_at"][f"{x_end}"]) * gx
        out["end_state"] = dict(x_end_bdf=x_end, x_end_bdf_tol10=float(sol10.y[0, -1]),
                                diff_tol10=float(sol10.y[0, -1]) - x_end,
                                x_at_t_end_dense=xdense(t_end), x_at_t_end_dense_tol10=xdense10(t_end),
                                newton_corrected_by_quad_clock=x_end + dx_q, dx_quad=dx_q,
                                newton_corrected_by_dt_dx=x_end + dx_b, dx_dt_dx=dx_b, rate_at_x_end=gx,
                                t_clock_quad_at_x_end=clock[f"{x_end}"], t_dt_dx_at_x_end=rv["t_at"][f"{x_end}"])
        t_last = t_end
    else:
        t_last = cross[f"{common.X_TERM}"]["t"]
        out["end_state"] = dict(t_terminal_bdf_dense=t_last, t_terminal_tol10=cross10[f"{common.X_TERM}"]["t"],
                                t_terminal_quad=clock[f"{common.X_TERM}"], t_terminal_dt_ds=rv["t_total"],
                                t_terminal_mp30=out.get("mp30_clock", {}).get("t_at", {}).get(f"{common.X_TERM}"))
    # 5. samples
    ts = np.concatenate(([0.0], np.geomspace(1e-10, t_last, 450)))
    xs = np.array([xdense(t) for t in ts])
    xs[0] = x0
    pts = [cells.op_point(cell, float(x), use_expm1=UE, oor=OOR) for x in xs]
    out["samples"] = dict(t=ts, x=xs, vm=np.array([p.vm for p in pts]), i=np.array([p.i for p in pts]),
                          rate=np.array([p.rate for p in pts]))
    out["accepted"] = dict(t=sol.t, x=x_acc, x_min=float(np.min(x_acc)), x_max=float(np.max(x_acc)))
    out["wall_s"] = time.perf_counter() - T0
    return out


def band_from_run(res: dict) -> dict:
    fl = res["bdf"]["info"]["flow"]
    return common.band_record(f"trajectory {res['label']} (all BDF RHS calls)", fl["vm_min_V"], fl["vm_max_V"],
                              n_rhs_calls=fl["n_rhs_calls"],
                              fraction_of_samples_in_band=float(np.mean(common.in_fitted_band(res["samples"]["vm"]))))
