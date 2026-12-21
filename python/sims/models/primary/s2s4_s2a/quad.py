"""Float64 tanh-sinh (double-exponential) quadrature, new code of unit s2a (DEC-METHOD-FAMILY: no QUADPACK, no
Simpson, no Gauss-Legendre).

``int_a^b g(x) dx`` with ``x = c + h tanh(pi/2 sinh t)``, ``c = (a+b)/2``, ``h = (b-a)/2``, trapezoidal rule in ``t``
with step ``2^-k`` on ``|t| <= t_max``; each level halves the step and adds only the new (odd) nodes.  Abscissae near
the endpoints are formed from the complement ``1 - tanh(u) = 2/(exp(2u)+1)`` so that ``b - x`` is accurate.
Convergence: ``|S_k - S_{k-1}| <= rtol |S_k|`` (the difference of two consecutive levels; tanh-sinh roughly squares
the error per level, so the difference over-estimates the error of ``S_k``).  ``g`` must be vectorised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class QuadResult:
    value: float
    est_error: float
    levels: int
    n_eval: int
    converged: bool
    history: list = field(default_factory=list)


def _nodes(k_odd: np.ndarray, step: float, half: float):
    t = k_odd * step
    u = 0.5 * math.pi * np.sinh(t)
    w = 0.5 * math.pi * np.cosh(t) / np.cosh(u) ** 2
    comp = 2.0 / (np.exp(2.0 * np.abs(u)) + 1.0)          # 1 - tanh|u|
    return t, comp, w * half


def tanh_sinh(g: Callable[[np.ndarray], np.ndarray], a: float, b: float, *, rtol: float = 1e-13,
              atol: float = 0.0, t_max: float = 3.6, min_level: int = 3, max_level: int = 12) -> QuadResult:
    """Tanh-sinh quadrature of a vectorised ``g`` over [a, b] (a < b)."""
    a, b = float(a), float(b)
    if not b > a:
        raise ValueError("need a < b")
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)

    def xs(t, comp):
        # t > 0: x = b - half*comp ; t < 0: x = a + half*comp ; t = 0: mid
        x = np.where(t > 0, b - half * comp, np.where(t < 0, a + half * comp, mid))
        return x

    step = 1.0
    n_max = int(math.floor(t_max / step))
    k = np.arange(-n_max, n_max + 1, dtype=float)
    t, comp, w = _nodes(k, step, half)
    gx = np.asarray(g(xs(t, comp)), dtype=float)
    n_eval = gx.size
    acc = float(np.sum(w * gx))                      # sum of w*g over all nodes so far (without the step factor)
    S_prev = step * acc
    hist = [dict(level=0, step=step, S=S_prev, n_eval=n_eval)]
    est = math.inf
    for lev in range(1, max_level + 1):
        step *= 0.5
        n_max = int(math.floor(t_max / step))
        k = np.arange(-n_max, n_max + 1)
        k = k[k % 2 != 0].astype(float)
        t, comp, w = _nodes(k, step, half)
        gx = np.asarray(g(xs(t, comp)), dtype=float)
        if not np.all(np.isfinite(gx)):
            raise FloatingPointError("non-finite integrand value in tanh_sinh")
        n_eval += gx.size
        acc += float(np.sum(w * gx))
        S = step * acc
        est = abs(S - S_prev)
        hist.append(dict(level=lev, step=step, S=S, diff=est, n_eval=n_eval))
        if lev >= min_level and est <= max(atol, rtol * abs(S)):
            return QuadResult(S, est, lev, n_eval, True, hist)
        S_prev = S
    return QuadResult(S_prev, est, max_level, n_eval, False, hist)
