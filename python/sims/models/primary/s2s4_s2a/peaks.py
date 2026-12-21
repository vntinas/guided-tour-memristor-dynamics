"""Interior maxima of state profiles (rate peaks, temperature peaks): grid bracket, golden section, then the zero of
the 50-digit derivative located by Chandrupatla (claims_section02.md S2-J-05: "golden-section / Brent-free search on
analytic log-derivative zero").  New code of unit s2a.
"""
from __future__ import annotations

import numpy as np

from . import roots


def local_maxima(vals: np.ndarray) -> np.ndarray:
    """Indices k (1..n-2) with vals[k-1] < vals[k] >= vals[k+1] (interior local maxima of a sampled profile)."""
    v = np.asarray(vals, dtype=float)
    k = np.arange(1, v.size - 1)
    return k[(v[k] > v[k - 1]) & (v[k] >= v[k + 1])]


def find_peak(fvec, fscalar, dfun, x_lo: float, x_hi: float, n_grid: int, *, golden_xtol: float = 1e-12) -> dict:
    """Maximum of ``fvec`` (vectorised, float64) on [x_lo, x_hi].

    1. grid argmax on ``linspace(x_lo, x_hi, n_grid)`` and count of local maxima;
    2. golden section of ``fscalar`` on the +-2 grid cells around the grid argmax;
    3. zero of ``dfun`` (derivative of the maximised quantity or of its log, evaluated at 50 digits) by Chandrupatla on
       the +-1 grid cells (sign + to -).
    Returns all three locations, the float64 value at the refined location, and the bracket data.
    """
    xs = np.linspace(x_lo, x_hi, n_grid)
    vals = np.asarray(fvec(xs), dtype=float)
    k = int(np.argmax(vals))
    lm = local_maxima(vals)
    a, b = xs[max(k - 2, 0)], xs[min(k + 2, n_grid - 1)]
    xg, fg, ng = roots.golden_section_max(fscalar, float(a), float(b), xtol=golden_xtol)
    lo, hi = float(xs[max(k - 1, 0)]), float(xs[min(k + 1, n_grid - 1)])
    d_lo, d_hi = dfun(lo), dfun(hi)
    out = dict(grid=dict(n=n_grid, x_lo=x_lo, x_hi=x_hi, argmax_index=k, x=float(xs[k]), value=float(vals[k]),
                         n_local_maxima=int(lm.size), local_maxima_x=[float(xs[j]) for j in lm]),
               golden=dict(x=float(xg), value=float(fg), n_eval=ng, bracket=[float(a), float(b)], xtol=golden_xtol))
    if d_lo > 0 > d_hi:
        rr = roots.chandrupatla(dfun, lo, hi, f0=d_lo, f1=d_hi, rtol=2 * roots.EPS, xtol=0.0)
        xr = float(rr.x)
        out["refined"] = dict(x=xr, value=float(fscalar(xr)), derivative_at_root=float(rr.fx),
                              bracket=[lo, hi], derivative_at_bracket=[float(d_lo), float(d_hi)], n_eval=rr.n_eval,
                              method="Chandrupatla on the 50-digit derivative")
        out["x_peak"] = xr
    else:
        out["refined"] = dict(failed=True, derivative_at_bracket=[float(d_lo), float(d_hi)], bracket=[lo, hi])
        out["x_peak"] = float(xg)
    out["value_peak"] = float(fscalar(out["x_peak"]))
    out["golden_minus_refined_x"] = float(xg) - out["x_peak"]
    return out
