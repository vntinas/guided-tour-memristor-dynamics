"""50-digit reference solve of the cell node equations (the extended-precision route of A01.2 for GATE-1T1R).

Re-solves ``I(U - d, x) = h(d)`` of ``circuits_t1r.py`` with ``mpmath`` at 50 significant digits, using
``jart_mpmath.evaluate_mp`` for the memristor ((C1)-(C3), (S1)-(S15) of model_jart.md with the float64 constants of
``jart.py`` as exact inputs) and a fresh transcription of the square-law channel (model_mosfet.md 3.1, with the float64
``K`` and ``Vth`` as exact inputs) or of the resistor ``h(d) = d/R_s``.

The result is the *exact* root of the specified equations for the float64 inputs.

Arithmetic (Amendment A01): the literal bracket ``p2*(exp(u) - 1) + (L - p3)`` and the expm1 bracket of A01.1 are
algebraically identical, so at 50 digits they are the same number (the bracket cancels by at most ~1e3, which leaves
about 47 correct digits, above the >= 40 digits that A01.2 requires).  This route therefore anchors both float64
arithmetics: the float64 root of either differs from it by about ``noise / (I_v + h')``, which this module quantifies.
The state rate :func:`f_mp` applies the same out-of-range rule as the float64 circuit code (A01.5 ``legacy_zero``: (S6)
directional exit plus rate 0 for ``N`` outside ``[0.008(1-1e-4), 20(1+1e-4)]``, and the analytic SET zero at ``x = 1``);
on the GATE-1T1R grid every state is interior, so the rule never fires there.

It is not an independent check of the model logic (same author, same document).
"""
from __future__ import annotations

import mpmath as mp

from . import jart, jart_mpmath, mosfet

mp.mp.dps = 50

#: Working precision in significant decimal digits (A01.2: >= 40).
MP_DPS = 50


def i_m_mp(vm, x: float) -> "mp.mpf":
    """(P2) at 50 digits: ``i_m(v_m, x) = -I_J(-v_m, N(x))`` with the float64 value of ``N(x)`` as exact input."""
    N = float(jart.N_of_x(x))
    return -jart_mpmath.evaluate_mp(-vm, N)["I"]


def _rate_is_zero_by_policy(vm, x: float, N: float) -> bool:
    """(S6) + A01.5 legacy zero + DEC-JART-BOUNDS analytic SET zero at ``x >= 1``, on the Part II axis (``V = -v_m``)."""
    V = -mp.mpf(vm)
    nmin, nmax = jart.NOMINAL.Ndiscmin, jart.NOMINAL.Ndiscmax
    s6 = (N < nmin and V > 0) or (N > nmax and V < 0)
    legacy = (N < nmin * (1.0 - 1e-4)) or (N > nmax * (1.0 + 1e-4))
    return bool(s6 or legacy or (x >= 1.0 and mp.mpf(vm) > 0))


def f_mp(vm, x: float) -> "mp.mpf":
    """(P3) at 50 digits: ``dx/dt = F_J(-v_m, N)/(N ln(20/0.008))`` with the A01.5 out-of-range rule of :func:`f`."""
    N = float(jart.N_of_x(x))
    if mp.mpf(vm) == 0 or _rate_is_zero_by_policy(vm, x, N):
        return mp.mpf(0)
    return jart_mpmath.evaluate_mp(-vm, N)["dNdt_raw"] / (mp.mpf(N) * mp.mpf(jart.LN_RANGE))


def channel_current_mp(vg: float, d, K: float = mosfet.K_NOMINAL, vth: float = mosfet.VTH_NOMINAL) -> "mp.mpf":
    """model_mosfet.md 3.1 at 50 digits (float64 ``K``, ``Vth``, ``Vg`` exact)."""
    d = mp.mpf(d)
    if d == 0:
        return mp.mpf(0)
    a = mp.mpf(vg) - mp.mpf(vth) - min(d, mp.mpf(0))
    if a <= 0:
        return mp.mpf(0)
    w = abs(d)
    mag = mp.mpf(K) * (2 * a - w) * w if w < a else mp.mpf(K) * a * a
    return mag if d > 0 else -mag


def solve_exact(U: float, x: float, load, s_guess: float, *, half_width: float = 1e-8, iters: int = 80) -> dict:
    """Bisection (``iters`` halvings of a bracket around ``s_guess``) of ``R(s) = i_m(s, x) - load(U - s) = 0``.

    ``load(d)`` is an mp function of the node voltage.  The bracket is widened (up to ``[min(0,U), max(0,U)]``) until it
    contains a sign change; an exactly zero endpoint residual (cutoff: ``s = 0`` for ``U > 0``) is returned as is.
    Returns mp numbers ``s`` (= v_m), ``d``, ``I``, ``f`` and the residual.
    """
    U_mp = mp.mpf(U)
    lo_lim, hi_lim = min(mp.mpf(0), U_mp), max(mp.mpf(0), U_mp)

    def R(s):
        return i_m_mp(s, x) - load(U_mp - s)

    for end in (lo_lim, hi_lim):
        if R(end) == 0:
            s = end
            return dict(s=s, d=U_mp - s, I=i_m_mp(s, x), f=f_mp(s, x), residual=R(s))
    w = mp.mpf(half_width)
    while True:
        lo = max(lo_lim, mp.mpf(s_guess) - w)
        hi = min(hi_lim, mp.mpf(s_guess) + w)
        r_lo, r_hi = R(lo), R(hi)
        if r_lo < 0 < r_hi:
            break
        if lo == lo_lim and hi == hi_lim:
            raise RuntimeError("exact root not bracketed")
        w *= 100
    for _ in range(iters):
        mid = (lo + hi) / 2
        if R(mid) < 0:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    return dict(s=s, d=U_mp - s, I=i_m_mp(s, x), f=f_mp(s, x), residual=R(s))


def t1r_load_mp(vg: float, K: float = mosfet.K_NOMINAL, vth: float = mosfet.VTH_NOMINAL):
    """Channel load ``d -> T(V_g, d)`` at 50 digits."""
    return lambda d: channel_current_mp(vg, d, K, vth)


def resistor_load_mp(Rs: float):
    """Resistor load ``d -> d/R_s`` at 50 digits."""
    return lambda d: mp.mpf(d) / mp.mpf(Rs)


def solve_exact_t1r(U: float, vg: float, x: float, s_guess: float) -> dict:
    """Exact root of the 1T1R equation ``I(U - d, x) = T(V_g, d)``."""
    return solve_exact(U, x, t1r_load_mp(vg), s_guess)


def solve_exact_resistor(U: float, Rs: float, x: float, s_guess: float) -> dict:
    """Exact root of the series-resistor equation ``I(U - d, x) = d/R_s``."""
    return solve_exact(U, x, resistor_load_mp(Rs), s_guess)


def residual_at_float_root(U: float, x: float, load, d_float: float) -> float:
    """A01.2: the KCL residual ``I(U - d, x) - load(d)`` of a float64 root ``d``, evaluated at 50 digits [A].

    The float64 node voltage is taken as an exact input (``v_m = U - d`` formed in mp).  This is the extended-precision
    value of the within-code KCL identity at the returned point, free of the float64 evaluation noise of ``I``.
    """
    d = mp.mpf(d_float)
    return float(i_m_mp(mp.mpf(U) - d, x) - load(d))
