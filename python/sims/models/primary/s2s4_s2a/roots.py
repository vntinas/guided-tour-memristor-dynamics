"""Root and extremum finders of unit s2a (new code; DEC-METHOD-FAMILY: no bisection-only, Brent or TOMS748).

* :func:`chandrupatla` - Chandrupatla's (1997) bracketed method: inverse quadratic interpolation when the
  Chandrupatla criterion ``phi^2 < xi and (1-phi)^2 < 1-xi`` holds, otherwise the bracket midpoint.
* :func:`newton_chandrupatla` - Newton iteration with an ANALYTIC slope on a sign-change bracket; a Newton step is
  accepted only if it lands strictly inside the current bracket and at most halves... (see docstring); otherwise one
  Chandrupatla step is taken on the current bracket.  This is the operating-point solver of the Section 2 rows
  ("Newton with analytic dI/dv and a Chandrupatla safeguard", inventory.md 1.1.1; claims_section02.md 7.3).
* :func:`golden_section_max` - golden-section search for an interior maximum (rate and temperature peaks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

EPS = 2.220446049250313e-16
_INVPHI = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass
class RootResult:
    x: float
    fx: float
    n_iter: int
    n_eval: int
    n_newton: int
    n_safeguard: int
    bracket: tuple
    converged: bool
    reason: str


def _chandrupatla_t(a, fa, b, fb, c, fc, tlim):
    """Chandrupatla interpolation parameter: new point = a + t (b - a)."""
    t = 0.5
    if c is not None and fc is not None and c != b and fc != fb and fc != fa and fb != fa:
        xi = (a - b) / (c - b)
        phi = (fa - fb) / (fc - fb)
        if phi * phi < xi and (1.0 - phi) * (1.0 - phi) < 1.0 - xi:
            t = fa / (fb - fa) * fc / (fb - fc) + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb)
    return min(1.0 - tlim, max(tlim, t))


def chandrupatla(f: Callable[[float], float], x0: float, x1: float, *, f0: float | None = None,
                 f1: float | None = None, xtol: float = 0.0, rtol: float = 4 * EPS, ftol: float = 0.0,
                 maxiter: int = 200) -> RootResult:
    """Chandrupatla's bracketed root finder on [x0, x1] with f(x0) f(x1) <= 0.

    Stops when the bracket is below ``2*rtol*|x_best| + xtol`` (the Chandrupatla tolerance), when ``|f| <= ftol`` or
    when ``f == 0``.  Returns the endpoint with the smaller ``|f|``.
    """
    b, a = x0, x1
    fb = f(b) if f0 is None else f0
    fa = f(a) if f1 is None else f1
    n_eval = (f0 is None) + (f1 is None)
    if fa == 0.0:
        return RootResult(a, fa, 0, n_eval, 0, 0, (a, a), True, "f=0")
    if fb == 0.0:
        return RootResult(b, fb, 0, n_eval, 0, 0, (b, b), True, "f=0")
    if (fa > 0) == (fb > 0):
        raise ValueError(f"chandrupatla: no sign change on [{x0}, {x1}] (f = {fb}, {fa})")
    c, fc = None, None
    t = 0.5
    for it in range(1, maxiter + 1):
        xt = a + t * (b - a)
        ft = f(xt)
        n_eval += 1
        if (ft > 0) == (fa > 0) and ft != 0.0:
            c, fc = a, fa
            a, fa = xt, ft
        else:
            c, fc = b, fb
            b, fb = a, fa
            a, fa = xt, ft
        xm, fm = (a, fa) if abs(fa) < abs(fb) else (b, fb)
        if fm == 0.0 or abs(fm) <= ftol:
            return RootResult(xm, fm, it, n_eval, 0, it, (min(a, b), max(a, b)), True, "ftol")
        tol = 2.0 * rtol * abs(xm) + xtol
        tlim = tol / abs(b - c) if c is not None and b != c else 0.5
        if tlim > 0.5 or abs(b - a) <= tol:
            return RootResult(xm, fm, it, n_eval, 0, it, (min(a, b), max(a, b)), True, "xtol")
        t = _chandrupatla_t(a, fa, b, fb, c, fc, tlim)
    xm, fm = (a, fa) if abs(fa) < abs(fb) else (b, fb)
    return RootResult(xm, fm, maxiter, n_eval, 0, maxiter, (min(a, b), max(a, b)), False, "maxiter")


def newton_chandrupatla(F: Callable[[float], tuple[float, float]], lo: float, hi: float, *,
                        x0: float | None = None, F_lo: float | None = None, F_hi: float | None = None,
                        xtol: float = 1e-16, rtol: float = 2 * EPS, ftol: float = 0.0, patience: int = 4,
                        maxiter: int = 100) -> RootResult:
    """Safeguarded Newton on a sign-change bracket [lo, hi]; ``F(s) -> (R, dR/ds)`` with an analytic slope.

    Iteration: evaluate (R, R') at the iterate, shrink the bracket to the sub-interval with the sign change, then
    * Newton candidate ``s - R/R'``; accepted when R' is finite and nonzero and the candidate lies strictly inside the
      updated bracket and the step is not larger than half the previous bracket width (guarantees bracket contraction);
    * otherwise one Chandrupatla step on (latest point, opposite endpoint, previously replaced endpoint).
    Stops when ``|R| <= ftol`` or ``R == 0``, when the bracket width or the accepted step is below
    ``xtol + rtol*|s|``, or, once the bracket is below 1e-9 relative, after ``patience`` iterations without a 10 %
    reduction of the best ``|R|`` (float64 noise floor of R).  Returns the evaluated point with the smallest ``|R|``.
    """
    a, b = float(lo), float(hi)
    n_eval = 0
    if F_lo is None:
        F_lo = F(a)[0]
        n_eval += 1
    if F_hi is None:
        F_hi = F(b)[0]
        n_eval += 1
    fa, fb = float(F_lo), float(F_hi)
    if fa == 0.0:
        return RootResult(a, fa, 0, n_eval, 0, 0, (a, b), True, "endpoint lo")
    if fb == 0.0:
        return RootResult(b, fb, 0, n_eval, 0, 0, (a, b), True, "endpoint hi")
    if (fa > 0) == (fb > 0):
        raise ValueError(f"newton_chandrupatla: no sign change on [{lo}, {hi}] (R = {fa}, {fb})")
    best_x, best_f = (a, fa) if abs(fa) < abs(fb) else (b, fb)
    s = 0.5 * (a + b) if x0 is None or not (min(a, b) < x0 < max(a, b)) else float(x0)
    c, fc = None, None                       # previously replaced endpoint (third point of the Chandrupatla step)
    n_newton = n_safe = 0
    stale = 0
    width_prev = abs(b - a)
    for it in range(1, maxiter + 1):
        R, dR = F(s)
        n_eval += 1
        if not math.isfinite(R):
            raise FloatingPointError(f"non-finite residual at s={s}")
        improved = abs(R) < 0.9 * abs(best_f)
        if abs(R) < abs(best_f):
            best_x, best_f = s, R
        if R == 0.0 or abs(R) <= ftol:
            return RootResult(s, R, it, n_eval, n_newton, n_safe, (min(a, b), max(a, b)), True, "ftol")
        # shrink the bracket; keep the replaced endpoint as the third point
        if (R > 0) == (fa > 0):
            c, fc = a, fa
            a, fa = s, R
        else:
            c, fc = b, fb
            b, fb = a, fa
            a, fa = s, R
        width = abs(b - a)
        tol = xtol + rtol * abs(s)
        # noise-floor patience: counted only in the final-convergence region (bracket below 1e-9 relative)
        if width <= 1e-9 * max(1.0, abs(s)):
            stale = 0 if improved else stale + 1
        if width <= tol:
            return RootResult(best_x, best_f, it, n_eval, n_newton, n_safe, (min(a, b), max(a, b)), True, "bracket")
        if stale >= patience:
            return RootResult(best_x, best_f, it, n_eval, n_newton, n_safe, (min(a, b), max(a, b)), True,
                              "noise floor (patience)")
        s_new = None
        if dR != 0.0 and math.isfinite(dR):
            cand = s - R / dR
            lo_b, hi_b = min(a, b), max(a, b)
            if lo_b < cand < hi_b and abs(cand - s) <= 0.5 * width_prev:
                s_new = cand
                n_newton += 1
        if s_new is None:
            tlim = tol / abs(b - c) if (c is not None and b != c) else 0.0
            tlim = min(tlim, 0.25)
            t = _chandrupatla_t(a, fa, b, fb, c, fc, tlim)
            s_new = a + t * (b - a)
            n_safe += 1
        width_prev = width
        if abs(s_new - s) <= tol:
            # one more evaluation at the converged point is not needed: the step is below resolution
            if s_new != s:
                R2, _ = F(s_new)
                n_eval += 1
                if abs(R2) < abs(best_f):
                    best_x, best_f = s_new, R2
            return RootResult(best_x, best_f, it, n_eval, n_newton, n_safe, (min(a, b), max(a, b)), True, "step")
        s = s_new
    return RootResult(best_x, best_f, maxiter, n_eval, n_newton, n_safe, (min(a, b), max(a, b)), False, "maxiter")


def golden_section_max(f: Callable[[float], float], a: float, b: float, *, xtol: float = 1e-12,
                       maxiter: int = 500) -> tuple[float, float, int]:
    """Golden-section search for the maximum of a unimodal ``f`` on [a, b]; returns (x, f(x), n_eval)."""
    x1 = b - _INVPHI * (b - a)
    x2 = a + _INVPHI * (b - a)
    f1, f2 = f(x1), f(x2)
    n = 2
    for _ in range(maxiter):
        if abs(b - a) <= xtol:
            break
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + _INVPHI * (b - a)
            f2 = f(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - _INVPHI * (b - a)
            f1 = f(x1)
        n += 1
    return (x1, f1, n) if f1 >= f2 else (x2, f2, n)
