"""Flight-time quadrature by tanh-sinh on panels (new code of unit s2b).

Family (claims_section02.md 7.3, S2-I-04 blind family): tanh-sinh (double-exponential) quadrature of ``1/|f|`` in a
mapped variable, plus an independent evaluation in the concentration coordinate ``int dN/|F_J|`` (Eq. s2_chain) as a
coordinate-invariance check, and the variable ``s = -ln(1 - x)`` for approaches to ``x = 1``.  Never QUADPACK,
Simpson or Gauss-Legendre.

Implementation: an own tanh-sinh rule (``ts_fixed``): on each panel [a, b] the map x = mid + half*tanh(pi/2 sinh t),
t = k h, h = 2^-L, |t| <= 3.6, with the abscissae formed from the nearer panel end (``a + half*(1-|u|)``) so that the
node positions keep full relative precision.  ``ts_panels`` raises the level L until the panel sum changes by less
than ``rtol`` (relative) between consecutive levels.  (scipy.integrate.tanhsinh was tried first and found to carry a
systematic ~4e-13 relative bias on these integrands, see self_checks; it is not used.)
"""
from __future__ import annotations

import numpy as np

from . import common
from .common import USE_EXPM1, OOR
from partii_models import jart

TS_TMAX = 3.6


def _ts_nodes(level: int, tmax: float = TS_TMAX):
    """Fixed tanh-sinh rule on [-1, 1]: step h = 2^-level, |t| <= tmax.  Returns (1-|u|, sign(t), weight)."""
    h = 2.0 ** (-level)
    n = int(round(tmax / h))
    t = np.arange(-n, n + 1) * h
    y = 0.5 * np.pi * np.sinh(t)
    comp = 1.0 / (np.exp(np.abs(y)) * np.cosh(y))         # 1 - |tanh(y)|, written without cancellation
    w = h * 0.5 * np.pi * np.cosh(t) / np.cosh(y) ** 2
    return comp, np.sign(t), w


def ts_fixed(g, a, b, level: int = 3):
    """Fixed-level tanh-sinh on each interval [a_k, b_k] (vectorised): returns (I_level, I_{level-1}) per interval.

    ``g`` maps an array of abscissae of shape (m, n_nodes) to integrand values of the same shape.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    half = 0.5 * (b - a)
    out = []
    for L in (level, level - 1):
        comp, sgn, w = _ts_nodes(L)
        x = np.where(sgn < 0, a + half * comp, np.where(sgn > 0, b - half * comp, a + half))
        out.append(np.sum(g(x) * w, axis=1) * half[:, 0])
    return out[0], out[1]


def ts_panels(g, edges, rtol: float = common.QUAD_RTOL, level_start: int = 5, level_max: int = 10) -> dict:
    """Sum over panels edges[..., k] -> edges[..., k+1] of the tanh-sinh integral, level raised until converged.

    ``edges`` has shape (..., n_panels + 1); the result has shape ``edges.shape[:-1]``.  ``g(x, sl)`` receives the
    abscissae of the flights ``sl`` (a slice of the flattened flight index; work is chunked) with shape (m, panels, nodes).  Convergence test: relative change
    of every panel sum between consecutive levels <= rtol (each panel sum is a whole flight here).
    """
    edges = np.asarray(edges, dtype=float)
    shp = edges.shape[:-1]
    E = edges.reshape(-1, edges.shape[-1])
    m, npan = E.shape[0], E.shape[1] - 1
    nodes_max = _ts_nodes(level_max)[0].size
    chunk = max(1, int(2_000_000 // (npan * nodes_max)))
    vals = np.empty(m)
    levels, rels, conv, nfev = [], [], [], 0
    for c0 in range(0, m, chunk):
        Ec = E[c0:c0 + chunk]
        mc = Ec.shape[0]
        a, b = Ec[:, :-1].reshape(-1), Ec[:, 1:].reshape(-1)
        half = 0.5 * (b - a)[:, None]
        prev, rel, ok = None, np.inf, False
        for L in range(level_start, level_max + 1):
            comp, sgn, w = _ts_nodes(L)
            x = np.where(sgn < 0, a[:, None] + half * comp, np.where(sgn > 0, b[:, None] - half * comp, a[:, None] + half))
            gx = g(x.reshape(mc, npan, -1), slice(c0, c0 + mc)).reshape(mc * npan, -1)
            I = (np.sum(gx * w, axis=1) * half[:, 0]).reshape(mc, npan).sum(axis=1)
            nfev += x.size
            if prev is not None:
                rel = float(np.max(np.abs(I - prev) / np.abs(I)))
                if rel <= rtol:
                    ok = True
                    break
            prev = I
        vals[c0:c0 + mc] = I
        levels.append(L)
        rels.append(rel)
        conv.append(ok)
    return dict(value=vals.reshape(shp), level=int(max(levels)), rel_change=float(max(rels)), nfev=nfev,
                converged=bool(all(conv)))


# ---------------------------------------------------------------------------------------------
# Isolated device: x coordinate, N coordinate and s = -ln(1-x)
# ---------------------------------------------------------------------------------------------
def _inv_abs_f_x(x, v):
    return 1.0 / np.abs(jart.f(v, x, oor=OOR, use_expm1=USE_EXPM1))


def _vb(v, x):
    """Broadcast the voltage array (shape of the flights) against abscissae (flights, panels, nodes)."""
    v = np.asarray(v, dtype=float).reshape(-1)
    return v.reshape((-1,) + (1,) * (x.ndim - 1)) if v.size > 1 else v.reshape(())


def _edges(lo, hi, n_panels):
    k = np.arange(n_panels + 1) / n_panels
    return lo[..., None] + (hi - lo)[..., None] * k


def flight_x(v, xa, xb, n_panels: int = 64, rtol: float = common.QUAD_RTOL) -> dict:
    """t_f = int_{min}^{max} dx/|f(v,x)| (isolated device, constant v), tanh-sinh on n_panels uniform x panels.

    ``v``, ``xa``, ``xb`` broadcast (vectorised over voltages/targets).
    """
    v, xa, xb = np.broadcast_arrays(np.asarray(v, float), np.asarray(xa, float), np.asarray(xb, float))
    lo, hi = np.minimum(xa, xb), np.maximum(xa, xb)
    vf = v.reshape(-1)
    g = lambda x, sl: 1.0 / np.abs(jart.f(_vb(vf[sl], x), x, oor=OOR, use_expm1=USE_EXPM1))  # noqa: E731
    return ts_panels(g, _edges(lo.reshape(-1), hi.reshape(-1), n_panels).reshape(v.shape + (n_panels + 1,)), rtol=rtol)


def flight_N(v, xa, xb, n_panels: int = 512, rtol: float = common.QUAD_RTOL) -> dict:
    """Coordinate-invariance route: t_f = int dN/|F_J(-v, N)| over [N(xa), N(xb)], panels uniform in N."""
    v, xa, xb = np.broadcast_arrays(np.asarray(v, float), np.asarray(xa, float), np.asarray(xb, float))
    Na, Nb = jart.N_of_x(np.minimum(xa, xb)).reshape(-1), jart.N_of_x(np.maximum(xa, xb)).reshape(-1)
    vf = v.reshape(-1)
    g = lambda N, sl: 1.0 / np.abs(jart.F_J(-_vb(vf[sl], N), N, oor=OOR, use_expm1=USE_EXPM1))  # noqa: E731
    return ts_panels(g, _edges(Na, Nb, n_panels).reshape(v.shape + (n_panels + 1,)), rtol=rtol)


def flight_s(v, xa, xb, n_panels: int = 64, rtol: float = common.QUAD_RTOL) -> dict:
    """Approach-to-one route: t_f = int exp(-s)/|f(v, x(s))| ds, s = -ln(1-x), panels uniform in s."""
    v, xa, xb = np.broadcast_arrays(np.asarray(v, float), np.asarray(xa, float), np.asarray(xb, float))
    sa, sb = -np.log1p(-np.minimum(xa, xb)).reshape(-1), -np.log1p(-np.maximum(xa, xb)).reshape(-1)
    vf = v.reshape(-1)

    def g(s, sl):
        x = -np.expm1(-s)
        return np.exp(-s) / np.abs(jart.f(_vb(vf[sl], s), x, oor=OOR, use_expm1=USE_EXPM1))
    return ts_panels(g, _edges(sa, sb, n_panels).reshape(v.shape + (n_panels + 1,)), rtol=rtol)


def clock_on_grid(v: float, xgrid, level: int = 3) -> dict:
    """Cumulative clock t(x_k) = int_{x_0}^{x_k} dx/|f(v,x)| on an ordered grid (fixed tanh-sinh per grid interval)."""
    xg = np.asarray(xgrid, dtype=float)
    a, b = xg[:-1], xg[1:]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    I, I_lo = ts_fixed(lambda x: _inv_abs_f_x(x, float(v)), lo, hi, level=level)
    t = np.concatenate([[0.0], np.cumsum(I)])
    rel = np.abs(I - I_lo) / np.abs(I)
    return dict(t=t, max_rel_level_change=float(rel.max()), level=level,
                nfev=int(lo.size * (_ts_nodes(level)[0].size + _ts_nodes(level - 1)[0].size)))


# ---------------------------------------------------------------------------------------------
# Loaded circuits: integrand 1/F(x) with the KCL solved inside (vectorised operating points)
# ---------------------------------------------------------------------------------------------
def loaded_clock(circuit, xa, xb, n_panels: int = 32, rtol: float = 1e-12, stats=None) -> dict:
    """t = int_{xa}^{xb} dx/F(x) for a loaded circuit, vectorised over (xa, xb) pairs (F > 0 on the interval)."""
    from .opsolve import profile

    def inv_F(x, sl=None):
        p = profile(circuit, x.reshape(-1), stats=stats)
        return (1.0 / p["F"]).reshape(x.shape)

    xa, xb = np.broadcast_arrays(np.atleast_1d(np.asarray(xa, float)), np.atleast_1d(np.asarray(xb, float)))
    return ts_panels(inv_F, _edges(xa, xb, n_panels), rtol=rtol, level_start=4, level_max=9)


def loaded_clock_grid(circuit, xgrid, level: int = 3, stats=None) -> dict:
    """Cumulative loaded clock on an ordered grid (fixed tanh-sinh per grid interval, KCL vectorised)."""
    from .opsolve import profile
    xg = np.asarray(xgrid, dtype=float)

    def inv_F(x):
        p = profile(circuit, x.reshape(-1), stats=stats)
        return (1.0 / p["F"]).reshape(x.shape)
    I, I_lo = ts_fixed(inv_F, xg[:-1], xg[1:], level=level)
    return dict(t=np.concatenate([[0.0], np.cumsum(I)]), max_rel_level_change=float(np.max(np.abs(I - I_lo) / I)))
