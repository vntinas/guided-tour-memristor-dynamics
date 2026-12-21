"""BDF drivers (new code of unit s2b): crossing times, fixed-window increments, reversed-variable clocks.

Family (claims_section02.md 7.3): variable-order BDF (scipy ``BDF``; ``solve_ivp(method='BDF')``) with rtol <= 1e-11,
plus the reversed independent variable dt/dx = 1/f on monotone segments, and increments Delta = x - x_start with
rtol <= 1e-12, atol <= 1e-17.  Crossing (event) times are located WITHOUT an interpolant and WITHOUT Brent: the BDF
stepper advances x(t) until a step passes the target, and the remaining time from the last accepted state before the
crossing, (t_k, x_k), is the exact endpoint of a BDF integration of dt/dx = 1/F over [x_k, x_target].
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import BDF, solve_ivp

from . import common

METHOD = "BDF"


def _check(rtol, atol):
    assert rtol <= 1e-11, "blind family requires rtol <= 1e-11"
    assert atol > 0.0


def dtdx(F, x0: float, x1: float, t0: float = 0.0, rtol: float = common.ODE_RTOL, atol: float | None = None) -> dict:
    """t(x1) - t(x0) by BDF integration of dt/dx = 1/F(x) from x0 to x1 (x is the independent variable).

    The time variable starts at ``t0`` (the elapsed time already accumulated, so that rtol acts on the total time);
    ``atol`` defaults to 1e-3 * rtol * max(|t0|, |x1 - x0| / |F(x0)|), i.e. far below the relative target.
    """
    if x1 == x0:
        return dict(t=0.0, nfev=0, nsteps=0, status=0, atol=None)
    if atol is None:
        f0 = abs(F(float(x0)))
        scale = max(abs(t0), abs(x1 - x0) / max(f0, 1e-300))
        atol = max(1e-300, 1e-3 * rtol * scale)
    _check(rtol, atol)
    sol = solve_ivp(lambda x, t: [1.0 / F(float(x))], (float(x0), float(x1)), [float(t0)], method=METHOD,
                    rtol=rtol, atol=atol)
    if sol.status == 0:
        return dict(t=float(sol.y[0, -1]) - float(t0), nfev=int(sol.nfev), nsteps=int(sol.t.size - 1),
                    status=int(sol.status), atol=atol, method="BDF dt/dx")
    # The interval is too short for the BDF step control at this x (e.g. a few 1e-12 just below x = 1): integrate the
    # remainder with the fixed tanh-sinh rule (level 4, its level-3 twin as the error indicator) instead.
    from .quad import ts_fixed
    lo, hi = min(x0, x1), max(x0, x1)
    I4, I3 = ts_fixed(lambda xx: np.vectorize(lambda z: 1.0 / abs(F(float(z))))(xx), [lo], [hi], level=4)
    return dict(t=float(I4[0]), nfev=None, nsteps=0, status=0, atol=atol,
                method=f"tanh-sinh remainder (BDF dt/dx failed: {sol.message})",
                rel_level_change=float(abs(I4[0] - I3[0]) / abs(I4[0])))


def crossing_times(F, x0: float, targets, rtol: float = common.ODE_RTOL, atol: float = common.ODE_ATOL_X,
                   t_bound: float = 1e9, first_step: float | None = None, max_steps: int = 2_000_000,
                   record_path: bool = False, fallback: bool = True) -> dict:
    """Times at which the solution of x' = F(x), x(0) = x0, crosses each target (monotone list in the direction of F).

    BDF stepper in t; at each crossing the remaining piece is integrated as dt/dx = 1/F (BDF) from the last accepted
    state before the crossing.  Returns times (nan where a target is not reached before t_bound), stats.

    scipy's BDF can stall ("step size below spacing") at rtol = 1e-12 on the steep SET edges; with ``fallback`` the run
    is repeated with rtol x3 and x10 (never above 1e-11, the family limit) and the rtol actually used is returned.
    """
    tried = []
    r = rtol
    while True:
        try:
            out = _crossing_times(F, x0, targets, r, atol, t_bound, first_step, max_steps, record_path)
            out["rtol_used"] = r
            out["rtol_tried_failed"] = tried
            return out
        except RuntimeError as exc:
            tried.append(dict(rtol=r, error=str(exc)))
            nxt = min(r * 3.0, 1e-11) if r < 1e-11 else None
            if not fallback or nxt is None or nxt == r:
                raise
            r = nxt


def _crossing_times(F, x0, targets, rtol, atol, t_bound, first_step, max_steps, record_path) -> dict:
    _check(rtol, atol)
    targets = [float(z) for z in np.atleast_1d(targets)]
    f0 = F(float(x0))
    direction = 1.0 if f0 > 0 else -1.0
    if f0 == 0.0:
        return dict(times=[math.nan] * len(targets), nsteps=0, nfev=1, direction=0.0)
    for z0, z1 in zip(targets[:-1], targets[1:]):
        assert direction * (z1 - z0) >= 0.0, "targets must be ordered along the motion"
    solver = BDF(lambda t, y: np.array([F(float(y[0]))]), 0.0, np.array([float(x0)]), t_bound,
                 rtol=rtol, atol=atol, first_step=first_step)
    times = [math.nan] * len(targets)
    j = 0
    nfev_extra = 0
    path_t, path_x = [0.0], [float(x0)]
    while j < len(targets) and direction * (targets[j] - x0) <= 0.0:   # target at or behind the start
        times[j] = 0.0
        j += 1
    nsteps = 0
    rem_methods = []
    while j < len(targets) and solver.status == "running":
        t_prev, x_prev = solver.t, float(solver.y[0])
        msg = solver.step()
        nsteps += 1
        if solver.status == "failed":
            raise RuntimeError(f"BDF failed: {msg}")
        x_new = float(solver.y[0])
        if record_path:
            path_t.append(solver.t)
            path_x.append(x_new)
        while j < len(targets) and direction * (x_new - targets[j]) >= 0.0:
            rem = dtdx(F, x_prev, targets[j], t0=t_prev, rtol=rtol)
            nfev_extra += rem["nfev"] or 0
            times[j] = t_prev + rem["t"]
            rem_methods.append(rem["method"])
            j += 1
        if nsteps > max_steps:
            raise RuntimeError("too many BDF steps")
    out = dict(times=times, nsteps=nsteps, nfev=int(solver.nfev) + nfev_extra, njev=int(solver.njev),
               nlu=int(solver.nlu), direction=direction, t_last=float(solver.t), x_last=float(solver.y[0]),
               remainder_methods=rem_methods)
    if record_path:
        out["path_t"] = np.asarray(path_t)
        out["path_x"] = np.asarray(path_x)
    return out


def trajectory(F, x0: float, t_end: float, t_eval=None, rtol: float = common.ODE_RTOL,
               atol: float = common.ODE_ATOL_X, fallback: bool = True) -> dict:
    """x(t) of x' = F(x) by BDF on [0, t_end]; samples by the BDF's own dense output (figure / state comparisons)."""
    r = rtol
    tried = []
    while True:
        _check(r, atol)
        sol = solve_ivp(lambda t, y: [F(float(y[0]))], (0.0, float(t_end)), [float(x0)], method=METHOD, rtol=r,
                        atol=atol, t_eval=t_eval, dense_output=False)
        if sol.status == 0:
            return dict(t=sol.t, x=sol.y[0], nfev=int(sol.nfev), x_end=float(sol.y[0, -1]), rtol_used=r,
                        rtol_tried_failed=tried)
        tried.append(dict(rtol=r, error=sol.message))
        if not fallback or r >= 1e-11:
            raise RuntimeError(f"BDF failed: {sol.message}")
        r = min(3.0 * r, 1e-11)


def increment(F, x_start: float, tau: float, fractions=None, rtol: float = common.ODE_RTOL,
              atol: float = common.ODE_ATOL_X) -> dict:
    """Window increment Delta(t) = x(t) - x_start of x' = F(x) over [0, tau] (BDF on Delta' = F(x_start + Delta)).

    With ``fractions`` (increasing, in [0, 1]) the window is integrated segment by segment, restarting the BDF at each
    fraction, so every reported increment is an integration endpoint (no interpolant).  If BDF refuses ``rtol`` the run
    is repeated at 3x the tolerance (never above 1e-11); the tolerance used is returned.
    """
    r, tried = rtol, []
    while True:
        try:
            out = _increment(F, x_start, tau, fractions, r, atol)
            out["rtol_used"] = r
            out["rtol_tried_failed"] = tried
            return out
        except RuntimeError as exc:
            tried.append(dict(rtol=r, error=str(exc)))
            if r >= 1e-11:
                raise
            r = min(3.0 * r, 1e-11)


def _increment(F, x_start, tau, fractions, rtol, atol) -> dict:
    _check(rtol, atol)
    xs = float(x_start)
    fun = lambda t, y: [F(xs + float(y[0]))]  # noqa: E731
    if fractions is None:
        sol = solve_ivp(fun, (0.0, float(tau)), [0.0], method=METHOD, rtol=rtol, atol=atol)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        return dict(delta=float(sol.y[0, -1]), nfev=int(sol.nfev))
    fr = np.asarray(fractions, dtype=float)
    deltas = np.empty(fr.size)
    d = 0.0
    t_prev = 0.0
    nfev = 0
    for k, q in enumerate(fr):
        t_k = q * float(tau)
        if t_k > t_prev:
            sol = solve_ivp(fun, (t_prev, t_k), [d], method=METHOD, rtol=rtol, atol=atol)
            if sol.status != 0:
                raise RuntimeError(sol.message)
            d = float(sol.y[0, -1])
            nfev += int(sol.nfev)
            t_prev = t_k
        deltas[k] = d
    return dict(delta=deltas, nfev=nfev)
