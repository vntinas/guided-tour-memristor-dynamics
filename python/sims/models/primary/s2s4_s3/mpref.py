"""50-digit references of unit s3 (Amendments A01.2 and A02.1).

* A02.1: every derivative this unit reports (``I_v``, ``I_x``, ``f_v``, ``f_x``, ``g'``, ``h'``) is compared with a
  reference derivative in >= 40-digit arithmetic.  The references here are ``mpmath.diff`` of the gate-passed 50-digit
  transcription ``partii_models.jart_mpmath.evaluate_mp`` ((C1)-(C3), (S1)-(S15) with the float64 constants of
  ``jart.py`` as exact inputs), composed through an mp Newton solve of the 1T1R current balance (this module) and the
  square-law channel of ``partii_models.t1r_mpref.channel_current_mp``.
* A01.2: exact within-code identities (zero rate at U = 0, KCL residual at a float64 root, y_n = h(x_n)) are judged on
  the 50-digit route.

``N(x)`` is formed in mp as ``0.008 * exp(x * LN_RANGE)`` (float64 constants as exact inputs) when x is a derivative
variable, and as ``mpf(float(jart.N_of_x(x)))`` (the float64 value) when a float64 result is reproduced.
"""
from __future__ import annotations

import mpmath as mp

from . import _PRIMARY  # noqa: F401
from partii_models import jart, jart_mpmath, mosfet, t1r_mpref

DPS = 50
mp.mp.dps = DPS


def N_mp(x) -> "mp.mpf":
    """(P1) in mp with x as an mp variable."""
    return mp.mpf(jart.N_MIN) * mp.exp(mp.mpf(x) * mp.mpf(jart.LN_RANGE))


def N_float_exact(x: float) -> "mp.mpf":
    """The float64 ``N(x)`` of ``jart.N_of_x`` taken as an exact mp input."""
    return mp.mpf(float(jart.N_of_x(x)))


def I_mp_N(v, N) -> "mp.mpf":
    """(P2) at 50 digits: ``I(v) = -I_J(-v, N)``."""
    return -jart_mpmath.evaluate_mp(-mp.mpf(v), N)["I"]


def f_mp_N(v, N) -> "mp.mpf":
    """(P3) at 50 digits from the (S15) formula; interior states only (no out-of-range rule fires there)."""
    if mp.mpf(v) == 0:
        # evaluate (S15) at V = 0 explicitly (no shortcut): the identity dWmin = dWmax gives exactly 0
        return jart_mpmath.evaluate_mp(mp.mpf(0), N)["dNdt_raw"] / (N * mp.mpf(jart.LN_RANGE))
    return jart_mpmath.evaluate_mp(-mp.mpf(v), N)["dNdt_raw"] / (N * mp.mpf(jart.LN_RANGE))


def T_mp(vg, d) -> "mp.mpf":
    """Channel current (spec M 3.1) at 50 digits (gate-passed transcription)."""
    return t1r_mpref.channel_current_mp(vg, d, mosfet.K_NOMINAL, mosfet.VTH_NOMINAL)


def Td_mp(vg, d) -> "mp.mpf":
    """Channel slope (spec M 3.3) at 50 digits."""
    K = mp.mpf(mosfet.K_NOMINAL)
    b = mp.mpf(vg) - mp.mpf(mosfet.VTH_NOMINAL)
    d = mp.mpf(d)
    if d >= 0:
        return 2 * K * (b - d) if (b > 0 and d < b) else mp.mpf(0)
    a = b - d
    return 2 * K * a if a > 0 else mp.mpf(0)


def solve_kcl_mp(U, vg, N, d0, *, tol_exp: int = 45, max_iter: int = 60) -> "mp.mpf":
    """Newton on ``I(U - d, N) - T(vg, d) = 0`` at 50 digits, from the float64 root ``d0`` (quadratic convergence).

    ``I_v`` from ``mp.diff`` of the explicit current; ``T_d`` analytic.  Stops when the step is below ``10**-tol_exp``.
    """
    U = mp.mpf(U)
    d = mp.mpf(d0)
    for _ in range(max_iter):
        v = U - d
        R = I_mp_N(v, N) - T_mp(vg, d)
        Iv = mp.diff(lambda vv: I_mp_N(vv, N), v)
        step = R / (Iv + Td_mp(vg, d))
        d = d + step
        if abs(step) < mp.mpf(10) ** (-tol_exp):
            return d
    raise RuntimeError("solve_kcl_mp did not converge")


def partials_mp(U, vg, x, d0):
    """At the 50-digit root for state ``x`` (x as an mp variable): ``I_v``, ``I_x``, ``T_d``, ``f``, ``f_v``, ``f_x``,
    ``g' = f_x + f_v dv/dx`` and ``h' = I_x T_d/(I_v + T_d)`` (all by ``mp.diff`` of explicit 50-digit functions)."""
    x = mp.mpf(x)
    N = N_mp(x)
    d = solve_kcl_mp(U, vg, N, d0)
    v = mp.mpf(U) - d
    Iv = mp.diff(lambda vv: I_mp_N(vv, N), v)
    Ix = mp.diff(lambda xx: I_mp_N(v, N_mp(xx)), x)
    Td = Td_mp(vg, d)
    f0 = f_mp_N(v, N)
    fv = mp.diff(lambda vv: f_mp_N(vv, N), v)
    fx = mp.diff(lambda xx: f_mp_N(v, N_mp(xx)), x)
    dvdx = -Ix / (Iv + Td)
    return dict(d=d, v=v, I=I_mp_N(v, N), Iv=Iv, Ix=Ix, Td=Td, f=f0, fv=fv, fx=fx, gprime=fx + fv * dvdx,
                hprime=Ix * Td / (Iv + Td), h=T_mp(vg, d))


def composite_derivative_mp(U, vg, x, d0, which: str, step: str = "1e-18"):
    """Direct check of the implicit formulas: 4th-order central difference (step ``step``) of the mp-solved
    composite ``g(x)`` (``which='g'``) or ``h(x)`` (``which='h'``) at 50 digits (truncation ~ step^4)."""
    hs = mp.mpf(step)

    def val(xx):
        N = N_mp(xx)
        d = solve_kcl_mp(U, vg, N, d0)
        return f_mp_N(mp.mpf(U) - d, N) if which == "g" else T_mp(vg, d)

    x = mp.mpf(x)
    return (val(x - 2 * hs) - 8 * val(x - hs) + 8 * val(x + hs) - val(x + 2 * hs)) / (12 * hs)


def native_partials_mp(V, N):
    """``dI_J/dV`` and ``dI_J/dL`` (L = ln(N/0.004)) at 50 digits by ``mp.diff`` of ``evaluate_mp``."""
    V = mp.mpf(V)
    N = mp.mpf(N)
    L0 = mp.log(N / mp.mpf(jart.NDMIN_FIT))
    dV = mp.diff(lambda vv: jart_mpmath.evaluate_mp(vv, N)["I"], V)
    dL = mp.diff(lambda ll: jart_mpmath.evaluate_mp(V, mp.mpf(jart.NDMIN_FIT) * mp.exp(ll))["I"], L0)
    return dV, dL


def kcl_residual_at_float_root(U: float, vg: float, x: float, d_float: float) -> float:
    """A01.2: 50-digit KCL residual ``I(U - d, x) - T(vg, d)`` at the float64 root (gate-passed routine)."""
    return t1r_mpref.residual_at_float_root(U, x, t1r_mpref.t1r_load_mp(vg), d_float)


def h_mp_at(x: float, d0: float, U_r: float, vg_r: float) -> "mp.mpf":
    """50-digit read function at the float64 state ``x`` (float64 N as exact input)."""
    N = N_float_exact(x)
    d = solve_kcl_mp(U_r, vg_r, N, d0)
    return T_mp(vg_r, d)


def g_mp_at(U: float, vg: float, x: float, d0: float) -> "mp.mpf":
    """50-digit reduced flow at the float64 state ``x`` (float64 N as exact input)."""
    N = N_float_exact(x)
    if U == 0.0:
        return f_mp_N(mp.mpf(0), N)
    d = solve_kcl_mp(U, vg, N, d0)
    return f_mp_N(mp.mpf(U) - d, N)
