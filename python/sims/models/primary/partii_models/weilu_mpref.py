"""mpmath (40-digit) transcription of the Wei Lu equations for reference checks of ``weilu.py``.

Written from ``specs/model_weilu_du2017.md`` sections 3.1, 3.2, 3.6, 3.7 only (equations as printed:
no ``expm1`` tricks, plain ``exp``).  This module checks the float64 implementation against a
high-precision evaluation of the same equations.  It is a transcription, not an external reference
(inventory.md 2: "NbO2, neuron and Wei Lu vectors are transcriptions of printed equations").
"""
from __future__ import annotations

import mpmath as mp

from .weilu import WLParams

mp.mp.dps = 40


def _m(x):
    """float -> mp via the shortest decimal repr (so 0.1 means 0.1, as the spec prints it); mp numbers pass through."""
    return x if isinstance(x, mp.mpf) else mp.mpf(repr(float(x)))


def conduction(x, V, p: WLParams):
    """(C1)  I = (1-x) alpha (1 - exp(-beta V)) + x gamma sinh(delta V)."""
    x, V = _m(x), _m(V)
    return ((1 - x) * _m(p.alpha) * (1 - mp.exp(-_m(p.beta) * V))
            + x * _m(p.gamma) * mp.sinh(_m(p.delta) * V))


def drift(V, p: WLParams):
    """D(V) = lambda (exp(eta1 V) - exp(-eta2 V))."""
    V = _m(V)
    return _m(p.lam) * (mp.exp(_m(p.eta1) * V) - mp.exp(-_m(p.eta2) * V))


def x_star(V, p: WLParams):
    return _m(p.tau) * drift(V, p)


def v_sat(p: WLParams):
    return mp.asinh(1 / (2 * _m(p.lam) * _m(p.tau))) / _m(p.eta1)


def segment(x0, V, dt, p: WLParams):
    """(E1) with the clamp (W:3.7)."""
    x0, dt, tau = _m(x0), _m(dt), _m(p.tau)
    xinf = tau * drift(V, p)
    if xinf > 1:
        if x0 >= 1:
            return mp.mpf(1)
        t_hit = tau * mp.log((xinf - x0) / (xinf - 1))
        if t_hit < dt:
            return mp.mpf(1)
    elif xinf < 0:
        if x0 <= 0:
            return mp.mpf(0)
        t_hit = tau * mp.log((x0 - xinf) / (-xinf))
        if t_hit < dt:
            return mp.mpf(0)
    return xinf + (x0 - xinf) * mp.exp(-dt / tau)


def train(p: WLParams, stages, n_periods, x0=0.0):
    """Chain of segments; returns a list (per period) of dicts of stage-end states."""
    x = _m(x0)
    out = []
    for _ in range(n_periods):
        rec = {}
        for name, V, dt in stages:
            x = segment(x, V, dt, p)
            rec[name] = x
        out.append(rec)
    return out


def loaded_vm(x, Vs, RL, p: WLParams):
    """Root of V_m + R_L I(x, V_m) - V_s = 0 by 40-digit bisection on [min(0,Vs), max(0,Vs)] then Newton."""
    Vs, RL = _m(Vs), _m(RL)
    lo, hi = min(mp.mpf(0), Vs), max(mp.mpf(0), Vs)
    g = lambda V: V + RL * conduction(x, V, p) - Vs                     # noqa: E731
    if hi == lo:
        return lo
    for _ in range(140):
        mid = (lo + hi) / 2
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def inverse_voltage(x, i_in, p: WLParams):
    """V with I(x, V) = i_in by 40-digit bisection (W:3.6a); None when x == 0 and i_in >= alpha."""
    i_in = _m(i_in)
    if _m(x) == 0 and i_in >= _m(p.alpha):
        return None
    sgn = 1 if i_in > 0 else -1
    edge = mp.mpf(1)
    while sgn * (conduction(x, sgn * edge, p) - i_in) < 0:
        edge *= 2
    lo, hi = (mp.mpf(0), edge) if sgn > 0 else (-edge, mp.mpf(0))
    for _ in range(160):
        mid = (lo + hi) / 2
        if conduction(x, mid, p) - i_in > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
