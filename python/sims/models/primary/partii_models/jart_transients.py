"""Isolated-device reference transients of the JART model (inventory.md 2.1: RT-J1, RT-J2, RT-J3).

The isolated device is driven by a constant ``v_m`` on the OE with the AE grounded (model_jart.md 5, "isolated"), so the
only state is ``x`` (or ``N``) and the dynamics are the autonomous scalar ODE ``dx/dt = f(v_m, x)`` of (P3).  Three
routes to the same numbers are provided:

* quadrature in ``x``:  ``t(x0 -> x1) = int dx / f(v_m, x)``                       (time of flight),
* quadrature in ``N``:  ``t(N0 -> N1) = int dN / F_J(-v_m, N)``                    (coordinate invariance, ``dN = N ln(2500) dx``),
* implicit ODE integration (``scipy.integrate.solve_ivp``, Radau by default) with events at prescribed ``x``.

All functions use only the device equations of ``jart.py``.  Every call can feed a :class:`jart.GuardLog`, so each run
reports max |gamma|, the T range and the device-voltage range (DEC-VALIDITY-BANDS).
"""
from __future__ import annotations

import math
import time
import warnings
from typing import Sequence

import numpy as np
from scipy.integrate import quad, solve_ivp

from . import jart


def _quad_segment(fun, a: float, b: float, epsrel: float, limit: int) -> tuple[float, float, int, int]:
    """One ``scipy.integrate.quad`` call with ``epsabs = 0``; returns (value, abserr, neval, ier)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val, err, info = quad(fun, a, b, epsabs=0.0, epsrel=epsrel, limit=limit, full_output=1)[:3]
    ier = 0 if not caught else 1
    return val, err, int(info["neval"]), ier


def flight_time_x(v_m: float, x_path: Sequence[float], *, epsrel: float = 1e-13, limit: int = 500,
                  log: jart.GuardLog | None = None) -> dict:
    """Time of flight by quadrature in ``x`` along the piecewise path ``x_path`` (monotone, e.g. ``[0.1, 0.2, ..., 0.9]``).

    Implements ``t_k = int_{x_0}^{x_k} dx / f(v_m, x)`` with ``f`` from (P3).  The path points are quadrature break points,
    so the cumulative times at every ``x_k`` come out of the same computation.  The result is positive when the motion
    goes in the direction of the path (SET: increasing x, RESET: decreasing x).
    """
    def integrand(x: float) -> float:
        return 1.0 / jart.f(v_m, x, log=log)

    seg, errs, nev, warn_flags = [], [], 0, 0
    for a, b in zip(x_path[:-1], x_path[1:]):
        v, e, n, ier = _quad_segment(integrand, a, b, epsrel, limit)
        seg.append(v)
        errs.append(e)
        nev += n
        warn_flags += ier
    cum = [math.fsum(seg[: k + 1]) for k in range(len(seg))]
    return dict(route="quadrature in x", x_path=list(map(float, x_path)), t_cumulative_s=cum, t_total_s=cum[-1],
                segment_s=seg, abserr_sum_s=math.fsum(errs), epsrel=epsrel, limit=limit, n_integrand_evals=nev,
                quad_warnings=warn_flags)


def flight_time_N(v_m: float, x_path: Sequence[float], *, epsrel: float = 1e-13, limit: int = 500,
                  log: jart.GuardLog | None = None) -> dict:
    """Time of flight by the concentration integral ``int dN / F_J(-v_m, N)`` between the same break points.

    ``N_k = N(x_k)`` from (P1); ``F_J`` is the native rate of (S15).  Mathematically equal to :func:`flight_time_x`
    because ``dN = N ln(20/0.008) dx`` (P3); numerically it is an independent quadrature (different integrand, different
    sub-division), which is the coordinate-invariance check.
    """
    V = -float(v_m)
    N_path = [float(jart.N_of_x(x)) for x in x_path]

    def integrand(N: float) -> float:
        return 1.0 / jart.F_J(V, N, log=log)

    seg, errs, nev, warn_flags = [], [], 0, 0
    for a, b in zip(N_path[:-1], N_path[1:]):
        v, e, n, ier = _quad_segment(integrand, a, b, epsrel, limit)
        seg.append(v)
        errs.append(e)
        nev += n
        warn_flags += ier
    cum = [math.fsum(seg[: k + 1]) for k in range(len(seg))]
    return dict(route="concentration integral int dN/F_J", N_path=N_path, t_cumulative_s=cum, t_total_s=cum[-1],
                segment_s=seg, abserr_sum_s=math.fsum(errs), epsrel=epsrel, limit=limit, n_integrand_evals=nev,
                quad_warnings=warn_flags)


def ode_event_times(v_m: float, x0: float, x_events: Sequence[float], *, t_end: float, method: str = "Radau",
                    rtol: float = 1e-8, atol: float = 1e-11, log: jart.GuardLog | None = None) -> dict:
    """Integrate ``dx/dt = f(v_m, x)`` from ``x0`` and locate the crossings of every ``x`` in ``x_events``.

    The last element of ``x_events`` is a terminal event (the run stops there).  Events are located by ``solve_ivp``
    on the dense output.  Radau with ``rtol = 1e-8`` and ``atol = 1e-11`` is the Part II choice (model_jart.md 7); the
    crossing direction is +1 for SET (x rising) and -1 for RESET.
    """
    direction = 1.0 if x_events[-1] > x0 else -1.0

    def rhs(t, y):
        return [jart.f(v_m, y[0], log=log)]

    events = []
    for k, xe in enumerate(x_events):
        def ev(t, y, xe=xe):
            return y[0] - xe
        ev.direction = direction
        ev.terminal = (k == len(x_events) - 1)
        events.append(ev)

    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, t_end), [x0], method=method, rtol=rtol, atol=atol, events=events)
    wall = time.perf_counter() - t0
    times = {}
    for xe, te in zip(x_events, sol.t_events):
        times[repr(float(xe))] = float(te[0]) if len(te) else None
    return dict(solver=method, rtol=rtol, atol=atol, t_end_s=t_end, event_x=list(map(float, x_events)),
                event_times_s=times, reached_terminal_event=bool(len(sol.t_events[-1]) > 0), status=int(sol.status),
                message=str(sol.message), nfev=int(sol.nfev), njev=int(sol.njev), nlu=int(sol.nlu),
                n_steps=int(len(sol.t)), t_last_s=float(sol.t[-1]), x_last=float(sol.y[0, -1]), wall_time_s=wall)


def ode_advance(v_m: float, x0: float, dt: float, *, method: str = "Radau", rtol: float = 1e-8, atol: float = 1e-30,
                log: jart.GuardLog | None = None) -> dict:
    """State advance ``x(dt) - x0`` of a weak read, integrated on the *increment* ``d = x - x0``.

    The advance of a 1 us read at 0.1 V is of order 1e-14, below the float64 resolution of ``x`` near 0.1 (1.4e-17 is the
    spacing, but ``rtol 1e-8`` / ``atol 1e-11`` on ``x`` itself cannot resolve it).  Integrating ``d`` with
    ``dd/dt = f(v_m, x0 + d)``, ``d(0) = 0`` and a tiny absolute tolerance keeps the advance to its relative accuracy.
    """
    def rhs(t, y):
        return [jart.f(v_m, x0 + y[0], log=log)]

    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, dt), [0.0], method=method, rtol=rtol, atol=atol)
    wall = time.perf_counter() - t0
    return dict(solver=method, rtol=rtol, atol=atol, advance=float(sol.y[0, -1]), status=int(sol.status),
                nfev=int(sol.nfev), n_steps=int(len(sol.t)), wall_time_s=wall)
