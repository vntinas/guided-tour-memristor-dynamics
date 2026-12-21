"""Trajectory routes of unit s2a (DEC-METHOD-FAMILY: variable-order BDF, tanh-sinh, Chandrupatla).

* :func:`bdf_trajectory` - ``x' = g(x)`` by scipy ``solve_ivp(method='BDF')`` with dense output.  The ``events``
  argument of ``solve_ivp`` is NOT used (its event location calls Brent); level crossings are located by
  :func:`roots.chandrupatla` on the dense output, see :func:`crossing_times`.
* :func:`flight_time_bdf` - the reversed independent variable ``dt/dx = 1/g(x)`` (claims_section02.md 7.3) by BDF,
  optionally in the mapped variable ``s = -ln(1 - x)`` (``dt/ds = (1 - x)/g(x)``) for flights that end near x = 1.
* :func:`flight_time_quad` - ``int dx / g(x)`` by tanh-sinh, in x or in the mapped variable ``s = -ln(1 - x)``.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.integrate import solve_ivp

from . import quad, roots


def bdf_trajectory(g, x0: float, t_end: float, *, rtol: float, atol: float, first_step: float | None = None,
                   max_step: float = np.inf):
    t0 = time.perf_counter()
    sol = solve_ivp(lambda t, y: np.array([g(float(y[0]))]), (0.0, float(t_end)), [float(x0)], method="BDF",
                    rtol=rtol, atol=atol, dense_output=True, first_step=first_step, max_step=max_step)
    wall = time.perf_counter() - t0
    if sol.status != 0:
        raise RuntimeError(f"BDF failed: {sol.message}")
    info = dict(method="scipy solve_ivp BDF (variable order 1-5, NDF-type), dense output", rtol=rtol, atol=atol,
                n_steps=int(sol.t.size - 1), nfev=int(sol.nfev), njev=int(sol.njev), nlu=int(sol.nlu),
                accepted_x_min=float(np.min(sol.y[0])), accepted_x_max=float(np.max(sol.y[0])),
                x_end=float(sol.y[0, -1]), t_end=float(sol.t[-1]), wall_s=wall)
    return sol, info


def crossing_times(sol, levels) -> dict:
    """First crossing time of each level z by Chandrupatla on the dense output (x increasing)."""
    ts, xs = sol.t, sol.y[0]
    out = {}
    for z in levels:
        idx = np.flatnonzero(xs >= z)
        if idx.size == 0:
            out[f"{z}"] = dict(reached=False)
            continue
        i = int(idx[0])
        if i == 0:
            out[f"{z}"] = dict(reached=True, t=float(ts[0]), note="initial state at or above level")
            continue
        a, b = float(ts[i - 1]), float(ts[i])
        rr = roots.chandrupatla(lambda t: float(sol.sol(t)[0]) - z, a, b, rtol=2 * roots.EPS, xtol=0.0)
        out[f"{z}"] = dict(reached=True, t=float(rr.x), step_bracket=[a, b], residual=float(rr.fx),
                           n_eval=rr.n_eval, converged=rr.converged)
    return out


def flight_time_bdf(g, x0: float, x1: float, *, rtol: float, atol: float, mapped: bool = False,
                    levels=()) -> dict:
    """t(x1) - t(x0) from dt/dx = 1/g(x) (or dt/ds = (1-x)/g(x), s = -ln(1-x)) by BDF; also t at ``levels``."""
    t0 = time.perf_counter()
    if mapped:
        s0, s1 = -math.log1p(-x0), -math.log1p(-x1)

        def rhs(s, y):
            x = -math.expm1(-s)
            return np.array([(1.0 - x) / g(x)])
        sol = solve_ivp(rhs, (s0, s1), [0.0], method="BDF", rtol=rtol, atol=atol, dense_output=True)
        conv = lambda z: -math.log1p(-z)  # noqa: E731
    else:
        sol = solve_ivp(lambda x, y: np.array([1.0 / g(float(x))]), (x0, x1), [0.0], method="BDF", rtol=rtol,
                        atol=atol, dense_output=True)
        conv = lambda z: z  # noqa: E731
    if sol.status != 0:
        raise RuntimeError(f"BDF (dt/dx) failed: {sol.message}")
    res = dict(method="scipy BDF on dt/dx = 1/f" + (" in s = -ln(1-x)" if mapped else ""), rtol=rtol, atol=atol,
               t_total=float(sol.y[0, -1]), n_steps=int(sol.t.size - 1), nfev=int(sol.nfev),
               wall_s=time.perf_counter() - t0)
    res["t_at"] = {f"{z}": float(sol.sol(conv(z))[0]) for z in levels if x0 < z <= x1}
    return res


def flight_time_quad(gvec, x0: float, x1: float, *, rtol: float = 1e-13, mapped: bool = False,
                     max_level: int = 12) -> dict:
    """int_{x0}^{x1} dx/g(x) by tanh-sinh; ``gvec`` vectorised.  mapped: s = -ln(1-x), integrand (1-x)/g(x)."""
    t0 = time.perf_counter()
    if mapped:
        s0, s1 = -math.log1p(-x0), -math.log1p(-x1)

        def h(s):
            x = -np.expm1(-s)
            return (1.0 - x) / gvec(x)
        r = quad.tanh_sinh(h, s0, s1, rtol=rtol, max_level=max_level)
    else:
        r = quad.tanh_sinh(lambda x: 1.0 / gvec(x), x0, x1, rtol=rtol, max_level=max_level)
    return dict(method="tanh-sinh" + (" in s = -ln(1-x)" if mapped else " in x"), value=r.value,
                est_error=r.est_error, rel_est_error=r.est_error / abs(r.value), levels=r.levels, n_eval=r.n_eval,
                converged=r.converged, wall_s=time.perf_counter() - t0)
