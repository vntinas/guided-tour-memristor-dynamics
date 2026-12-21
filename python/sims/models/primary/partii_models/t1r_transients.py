"""Reference transients of the loaded cells (inventory.md 2.3: RT-T1 .. RT-T4) for GATE-1T1R.

Every cell has the single state ``x`` and constant controls over a segment, so the circuit is the autonomous scalar
ODE ``dx/dt = g(x)`` with the reduced flow ``g`` of ``circuits_t1r.py`` (spec M 3.5 "reduced flow", claims02 4.1/4.2).
Three routes to the same numbers are provided (claims02 7.3 and claims03 R-A name the families):

* physical-time integration, ``scipy.integrate.solve_ivp`` (BDF primary, Radau / LSODA / DOP853 cross-checks), with
  crossing events at prescribed ``x`` and the protocol's terminal event ``x = 1 - 1e-8`` (claims02 5.1),
* time of flight by quadrature in the reversed independent variable, ``t(x0 -> x1) = int dx/g`` (``scipy.integrate.quad``),
* composite Gauss-Legendre time of flight with a bracketed Brent endpoint solve ``T(y) - T(x0) = tau``
  (claims03 R-A route (ii)).

All three feed the same :class:`circuits_t1r.FlowMonitor`, so every right-hand-side / integrand call contributes to the
"KCL residual at every call" statistic and to the JART guard log.

This module contains no model equation and no JART call: the arithmetic (A01.1) and the out-of-range policy (A01.5)
are fixed by the flow ``g`` that the caller builds with ``circuits_t1r`` (where both are passed explicitly).
"""
from __future__ import annotations

import math
import time
import warnings
from typing import Callable, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

#: Protocol terminal state near LRS (claims02 section 2 table: ``x_term = 0.99999999 = 1 - 1e-8``; 5.1).
X_TERMINAL = 1.0 - 1e-8
#: Smallest relative tolerance scipy accepts for solve_ivp (100 * eps).
RTOL_FLOOR = 100.0 * float(np.finfo(float).eps)
#: Bisection-depth cap of the adaptive composite Gauss-Legendre rule (one value for every caller and for the report).
GL_MAX_DEPTH = 8


def effective_rtol(rtol: float) -> float:
    """The rtol scipy really uses (it raises a request below ``100*eps`` to that floor and warns)."""
    return max(float(rtol), RTOL_FLOOR)


# ---------------------------------------------------------------------------------------------
# Physical-time integration
# ---------------------------------------------------------------------------------------------
def integrate_flow(g: Callable[[float], float], x0: float, t_end: float, *, method: str = "BDF", rtol: float = 1e-9,
                   atol: float = 1e-12, event_x: Sequence[float] = (), terminal_x: float | None = X_TERMINAL,
                   t_samples: Sequence[float] | None = None) -> dict:
    """Integrate ``dx/dt = g(x)`` from ``x0`` over ``[0, t_end]`` and locate the crossings of every ``x`` in ``event_x``.

    Events are non-terminal crossings (direction +1 for SET); ``terminal_x`` (default the protocol value ``1 - 1e-8``)
    is a terminal event.  Crossing times are located by ``solve_ivp`` on the dense output.  ``t_samples`` (optional) are
    times at which the dense solution is sampled for the trace.  Returns plain Python numbers.
    """
    def rhs(t, y):
        return [g(float(y[0]))]

    events = []
    for xe in event_x:
        def ev(t, y, xe=xe):
            return y[0] - xe
        ev.direction = 1.0
        ev.terminal = False
        events.append(ev)
    if terminal_x is not None:
        def ev_term(t, y):
            return y[0] - terminal_x
        ev_term.direction = 1.0
        ev_term.terminal = True
        events.append(ev_term)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = solve_ivp(rhs, (0.0, t_end), [x0], method=method, rtol=rtol, atol=atol, events=events or None,
                        dense_output=t_samples is not None)
    wall = time.perf_counter() - t0
    ev_times = {}
    for k, xe in enumerate(event_x):
        te = sol.t_events[k]
        ev_times[repr(float(xe))] = float(te[0]) if len(te) else None
    term_time = None
    if terminal_x is not None:
        te = sol.t_events[len(event_x)]
        term_time = float(te[0]) if len(te) else None
    out = dict(solver=method, rtol=rtol, atol=atol, rtol_effective=effective_rtol(rtol), t_end_s=t_end, x0=x0,
               event_x=[float(v) for v in event_x], event_times_s=ev_times,
               terminal_x=terminal_x, terminal_event_time_s=term_time,
               reached_terminal_event=term_time is not None,
               t_final_s=float(sol.t[-1]), x_final=float(sol.y[0, -1]), status=int(sol.status),
               message=str(sol.message), nfev=int(sol.nfev), njev=int(sol.njev), nlu=int(sol.nlu),
               n_steps=int(len(sol.t)), wall_time_s=wall, scipy_warnings=[str(w.message) for w in caught])
    if t_samples is not None:
        ts = np.asarray([t for t in t_samples if t <= sol.t[-1]], dtype=float)
        out["trace_t_s"] = ts
        out["trace_x"] = sol.sol(ts)[0]
    return out


def integrate_fixed_interval(g: Callable[[float], float], x0: float, duration: float, *, method: str, rtol: float,
                             atol: float) -> dict:
    """Plain integration of ``dx/dt = g(x)`` over ``[0, duration]`` without events (RT-T4 write segment)."""
    def rhs(t, y):
        return [g(float(y[0]))]

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = solve_ivp(rhs, (0.0, duration), [x0], method=method, rtol=rtol, atol=atol)
    wall = time.perf_counter() - t0
    return dict(solver=method, rtol=rtol, atol=atol, rtol_effective=effective_rtol(rtol), duration_s=duration, x0=x0,
                x_end=float(sol.y[0, -1]), t_final_s=float(sol.t[-1]), status=int(sol.status), nfev=int(sol.nfev),
                njev=int(sol.njev), n_steps=int(len(sol.t)), wall_time_s=wall,
                scipy_warnings=[str(w.message) for w in caught])


# ---------------------------------------------------------------------------------------------
# Time of flight by quadrature
# ---------------------------------------------------------------------------------------------
def flight_time_quad(g: Callable[[float], float], x_path: Sequence[float], *, epsrel: float = 1e-12,
                     limit: int = 500) -> dict:
    """``t_k = int_{x_0}^{x_k} dx / g(x)`` with ``scipy.integrate.quad`` (QUADPACK), ``epsabs = 0``, break points ``x_path``."""
    seg, errs, nev, flags = [], [], 0, 0
    for a, b in zip(x_path[:-1], x_path[1:]):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            val, err, info = quad(lambda x: 1.0 / g(x), a, b, epsabs=0.0, epsrel=epsrel, limit=limit, full_output=1)[:3]
        seg.append(val)
        errs.append(err)
        nev += int(info["neval"])
        flags += 1 if caught else 0
    cum = [math.fsum(seg[: k + 1]) for k in range(len(seg))]
    return dict(route="quadrature in x (scipy.integrate.quad)", x_path=[float(v) for v in x_path],
                t_cumulative_s=cum, t_total_s=cum[-1], segment_s=seg, abserr_sum_s=math.fsum(errs), epsrel=epsrel,
                limit=limit, n_integrand_evals=nev, quad_warnings=flags)


_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gl_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    if n not in _GL_CACHE:
        _GL_CACHE[n] = leggauss(n)
    return _GL_CACHE[n]


def gauss_legendre_integral(h: Callable[[float], float], a: float, b: float, *, nodes: int = 16, rtol: float = 1e-10,
                            max_depth: int = GL_MAX_DEPTH) -> tuple[float, int, int, int]:
    """Adaptive composite Gauss-Legendre integral ``int_a^b h`` (claims03 R-A route (ii)).

    Each panel carries an ``nodes``-point rule.  A panel is accepted when its value agrees with the sum of its two
    halves to ``rtol`` of the running total estimate (error budget shared in proportion to the panel width),
    otherwise it is bisected (geometric refinement toward wherever ``h`` varies), at most ``max_depth`` times.

    The depth cap is a safeguard: the circuit integrand ``1/g`` is evaluated through a float64 operating-point solve whose
    root carries a rounding noise (under the A01.1 expm1 arithmetic a few 1e-14 V on the GATE-1T1R grid, i.e. with
    ``d ln g/dv ~ 30 /V`` a relative noise of order 1e-12 in ``g``; the literal (C1) bracket gave a few 1e-12 V and about
    1e-10), and a tolerance below that noise can never be met and would refine forever.  Panels accepted at the cap are
    counted and reported.
    Returns (value, n_panels, n_evals, n_panels_at_depth_cap).
    """
    if b == a:
        return 0.0, 0, 0, 0
    xs, ws = _gl_nodes(nodes)
    n_eval = 0

    def rule(lo: float, hi: float) -> float:
        nonlocal n_eval
        c, hw = 0.5 * (hi + lo), 0.5 * (hi - lo)
        s = 0.0
        for xi, wi in zip(xs, ws):
            s += wi * h(c + hw * xi)
        n_eval += nodes
        return hw * s

    total_ref = rule(a, b)
    width = b - a
    panels: list[float] = []
    capped = [0]

    def refine(lo: float, hi: float, whole: float, depth: int) -> None:
        mid = 0.5 * (lo + hi)
        left, right = rule(lo, mid), rule(mid, hi)
        budget = rtol * abs(total_ref) * (hi - lo) / width
        if abs(left + right - whole) <= budget or depth >= max_depth:
            panels.append(left + right)
            capped[0] += int(depth >= max_depth and not abs(left + right - whole) <= budget)
            return
        refine(lo, mid, left, depth + 1)
        refine(mid, hi, right, depth + 1)

    refine(a, b, total_ref, 0)
    return math.fsum(panels), len(panels), n_eval, capped[0]


def flight_time_gl(g: Callable[[float], float], x0: float, y: float, *, nodes: int = 16, rtol: float = 1e-10,
                   max_depth: int = GL_MAX_DEPTH) -> float:
    """``T(y) - T(x0) = int_{x0}^{y} ds/g(s)`` by adaptive composite Gauss-Legendre."""
    val, _, _, _ = gauss_legendre_integral(lambda s: 1.0 / g(s), x0, y, nodes=nodes, rtol=rtol, max_depth=max_depth)
    return val


def advance_by_time_of_flight(g: Callable[[float], float], x0: float, tau: float, *, nodes: int = 16,
                              rtol: float = 1e-10, xtol: float = 1e-15, x_max: float = 1.0,
                              max_depth: int = GL_MAX_DEPTH) -> dict:
    """State after a duration ``tau`` by the time-of-flight identity: solve ``int_{x0}^{y} ds/g(s) = tau`` for ``y``.

    Bracket ``[x0, x0 + max(g(x0) tau, 1e-12)]`` doubled until the flight time reaches ``tau`` (claims03 R-A route (ii),
    claims03 3.4 bracket rule), then ``scipy.optimize.brentq`` (``xtol``) on ``T(y) - tau``.  Valid for ``g > 0`` on the
    path (SET).  Returns ``y`` and the bookkeeping of the solve.
    """
    g0 = g(x0)
    if not g0 > 0.0:
        raise ValueError("time-of-flight route needs g(x0) > 0")
    n_eval = [0]
    n_capped = [0]

    def F(y: float) -> float:
        val, _, ne, nc = gauss_legendre_integral(lambda s: 1.0 / g(s), x0, y, nodes=nodes, rtol=rtol,
                                                 max_depth=max_depth)
        n_eval[0] += ne
        n_capped[0] += nc
        return val - tau

    delta = max(g0 * tau, 1e-12)
    hi = min(x0 + delta, x_max)
    n_dbl = 0
    while F(hi) < 0.0:
        delta *= 2.0
        hi = x0 + delta
        n_dbl += 1
        if hi > x_max:
            raise RuntimeError("time-of-flight bracket left the state interval")
    y, info = brentq(F, x0, hi, xtol=xtol, rtol=4.0 * float(np.finfo(float).eps), full_output=True, disp=True)
    return dict(route="composite Gauss-Legendre time of flight + brentq", y=float(y), tau_s=tau, x0=x0,
                bracket_hi=hi, n_bracket_doublings=n_dbl, brent_iterations=int(info.iterations),
                gl_nodes=nodes, gl_rtol=rtol, gl_max_depth=max_depth, n_panels_at_depth_cap=n_capped[0], brent_xtol=xtol,
                n_integrand_evals=n_eval[0],
                residual_flight_time_s=float(F(float(y))))
