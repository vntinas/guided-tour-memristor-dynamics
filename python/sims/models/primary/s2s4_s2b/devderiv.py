"""Analytic voltage derivative of the JART explicit conduction fit (new code of unit s2b).

``dIJ_dV(V, N)`` is the exact derivative of (C1)-(C3) of model_jart.md with respect to the native voltage ``V``,
written from the equations (coefficient values read from the gate-passed ``jart._effective_constants``).  The
current itself is never re-implemented here: callers take ``I`` from ``jart.current`` (gate-passed).

(C1)  I = p1 [p2 (exp(u) - 1) + (L - p3)] + p5 * base**(-1/p11),
      u = (L - p3)/p4,  base = p6 + p7 * Q,  Q = (p8 exp(L - p9))**(-p10),  L = ln(N/0.004).

Branch (C2): V < 0 negative coefficients, V >= 0 positive coefficients; at V = 0 the derivative is the
right-hand (V >= 0 branch) derivative.  Part II port: i_m(v, x) = -I_J(-v, N(x)) so di_m/dv = I_J'(-v, N).

A02.1: the derivative is checked against a 50-digit ``mpmath.diff`` of ``jart_mpmath.evaluate_mp`` (``mp_check``).
"""
from __future__ import annotations

import math

import numpy as np

from . import common  # noqa: F401  (sets sys.path)
from partii_models import jart


def _sg_and_d(a, b, c, d, V):
    e = np.exp((V - c) / d)
    s = a + (b - a) / (1.0 + e)
    ds = -(b - a) * e / (d * (1.0 + e) ** 2)
    return s, ds


def _coeffs_neg(V, c):
    one = np.ones_like(V)
    zero = np.zeros_like(V)
    num = c["n_p1_1"] * V + c["n_p1_2"] * V ** 2
    den = 1.0 + c["n_p1_3"] * V + c["n_p1_4"] * V ** 2
    dnum = c["n_p1_1"] + 2.0 * c["n_p1_2"] * V
    dden = c["n_p1_3"] + 2.0 * c["n_p1_4"] * V
    p1 = c["n_p1_0"] * num / den
    dp1 = c["n_p1_0"] * (dnum * den - num * dden) / den ** 2
    p2, dp2 = c["n_p2_0"] * one, zero
    p3, dp3 = c["n_p3_0"] + c["n_p3_1"] * V, c["n_p3_1"] * one
    ex4 = np.exp(-c["n_p4_2"] * V)
    p4, dp4 = c["n_p4_0"] - c["n_p4_1"] * ex4, c["n_p4_1"] * c["n_p4_2"] * ex4
    p5, dp5 = c["n_p5_1"] * V + c["n_p5_2"] * V ** 2, c["n_p5_1"] + 2.0 * c["n_p5_2"] * V
    p6, dp6 = one, zero
    p7, dp7 = c["n_p7_0"] * one, zero
    p8, dp8 = one, zero
    p9, dp9 = _sg_and_d(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], V)
    p10, dp10 = _sg_and_d(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], V)
    s11, ds11 = _sg_and_d(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V)
    p11, dp11 = 1.0 / s11, -ds11 / s11 ** 2
    return (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11), (dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, dp10, dp11)


def _coeffs_pos(V, c):
    one = np.ones_like(V)
    zero = np.zeros_like(V)
    ex5 = np.exp(-c["p_p5_2"] * V)
    p5, dp5 = c["p_p5_1"] - c["p_p5_1"] * ex5, c["p_p5_1"] * c["p_p5_2"] * ex5
    p6, dp6 = c["p_p6_0"] + c["p_p6_1"] * V, c["p_p6_1"] * one
    ex7 = np.exp(-c["p_p7_3"] * V)
    p7 = c["p_p7_0"] + c["p_p7_1"] * V + c["p_p7_2"] * ex7
    dp7 = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * ex7
    p8, dp8 = c["p_p8_0"] + c["p_p8_1"] * V, c["p_p8_1"] * one
    p10, dp10 = c["p_p10_0"] + c["p_p10_1"] * V + c["p_p10_2"] * V ** 2, c["p_p10_1"] + 2.0 * c["p_p10_2"] * V
    p11, dp11 = c["p_p11_0"] + c["p_p11_1"] * V + c["p_p11_2"] * V ** 2, c["p_p11_1"] + 2.0 * c["p_p11_2"] * V
    return ((zero, zero, zero, one, p5, p6, p7, p8, zero, p10, p11),
            (zero, zero, zero, zero, dp5, dp6, dp7, dp8, zero, dp10, dp11))


def dIJ_dV(V, N, prm: jart.JartParams = jart.NOMINAL):
    """Exact dI_J/dV [S] of (C1)-(C3) at native voltage V [V] and state N [1e26 m^-3] (vectorised)."""
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = np.ascontiguousarray(Va).reshape(-1)
    Nf = np.ascontiguousarray(Na).reshape(-1)
    c = jart._effective_constants(prm)
    neg = Vf < 0.0
    P = [np.empty_like(Vf) for _ in range(11)]
    D = [np.empty_like(Vf) for _ in range(11)]
    for mask, fn in ((neg, _coeffs_neg), (~neg, _coeffs_pos)):
        if mask.any():
            pv, dv = fn(Vf[mask], c)
            for k in range(11):
                P[k][mask] = pv[k]
                D[k][mask] = dv[k]
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = P
    dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, dp10, dp11 = D
    L = np.log(Nf / jart.NDMIN_FIT)
    u = (L - p3) / p4
    du = (-dp3 * p4 - (L - p3) * dp4) / p4 ** 2
    B1 = p2 * np.expm1(u) + (L - p3)
    dB1 = dp2 * np.expm1(u) + p2 * np.exp(u) * du - dp3
    lnq = np.log(p8) + L - p9
    Q = np.exp(-p10 * lnq)
    dQ = Q * (-dp10 * lnq - p10 * (dp8 / p8 - dp9))
    base = p6 + p7 * Q
    dbase = dp6 + dp7 * Q + p7 * dQ
    T2 = p5 * base ** (-1.0 / p11)
    dT2 = dp5 * base ** (-1.0 / p11) + T2 * (dp11 / p11 ** 2 * np.log(base) - dbase / (p11 * base))
    out = dp1 * B1 + p1 * dB1 + dT2
    out = out.reshape(shape)
    return float(out) if out.ndim == 0 else out


def dim_dv(v_m, x, prm: jart.JartParams = jart.NOMINAL):
    """Part II slope di_m/dv_m [S] of i_m(v, x) = -I_J(-v, N(x)): equals I_J'(-v, N(x))."""
    return dIJ_dV(-np.asarray(v_m, dtype=float), jart.N_of_x(x), prm)


def im_and_slope(v_m, x, *, use_expm1: bool):
    """(i_m, di_m/dv) at (v_m, x): i_m from the gate-passed jart.current (A01.1 flag explicit), slope analytic."""
    v = np.asarray(v_m, dtype=float)
    N = jart.N_of_x(x)
    i = -np.asarray(jart.current(-v, N, use_expm1=use_expm1))
    s = np.asarray(dIJ_dV(-v, N))
    return i, s


_C = jart._effective_constants(jart.NOMINAL)


def dIJ_dV_scalar(V: float, N: float) -> float:
    """Pure-Python scalar twin of :func:`dIJ_dV` (same formulas, ``math`` module; nominal device), for inner loops."""
    c = _C
    ex = math.exp
    if V < 0.0:
        num = c["n_p1_1"] * V + c["n_p1_2"] * V * V
        den = 1.0 + c["n_p1_3"] * V + c["n_p1_4"] * V * V
        dnum = c["n_p1_1"] + 2.0 * c["n_p1_2"] * V
        dden = c["n_p1_3"] + 2.0 * c["n_p1_4"] * V
        p1 = c["n_p1_0"] * num / den
        dp1 = c["n_p1_0"] * (dnum * den - num * dden) / (den * den)
        p2 = c["n_p2_0"]
        p3, dp3 = c["n_p3_0"] + c["n_p3_1"] * V, c["n_p3_1"]
        e4 = ex(-c["n_p4_2"] * V)
        p4, dp4 = c["n_p4_0"] - c["n_p4_1"] * e4, c["n_p4_1"] * c["n_p4_2"] * e4
        p5, dp5 = c["n_p5_1"] * V + c["n_p5_2"] * V * V, c["n_p5_1"] + 2.0 * c["n_p5_2"] * V
        p6, dp6, p7, dp7, p8, dp8 = 1.0, 0.0, c["n_p7_0"], 0.0, 1.0, 0.0

        def sg(a, b, cc, d):
            e = ex((V - cc) / d)
            return a + (b - a) / (1.0 + e), -(b - a) * e / (d * (1.0 + e) ** 2)
        p9, dp9 = sg(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"])
        p10, dp10 = sg(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"])
        s11, ds11 = sg(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"])
        p11, dp11 = 1.0 / s11, -ds11 / (s11 * s11)
    else:
        p1 = dp1 = p2 = p3 = dp3 = p9 = dp9 = 0.0
        p4, dp4 = 1.0, 0.0
        e5 = ex(-c["p_p5_2"] * V)
        p5, dp5 = c["p_p5_1"] - c["p_p5_1"] * e5, c["p_p5_1"] * c["p_p5_2"] * e5
        p6, dp6 = c["p_p6_0"] + c["p_p6_1"] * V, c["p_p6_1"]
        e7 = ex(-c["p_p7_3"] * V)
        p7 = c["p_p7_0"] + c["p_p7_1"] * V + c["p_p7_2"] * e7
        dp7 = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * e7
        p8, dp8 = c["p_p8_0"] + c["p_p8_1"] * V, c["p_p8_1"]
        p10, dp10 = c["p_p10_0"] + c["p_p10_1"] * V + c["p_p10_2"] * V * V, c["p_p10_1"] + 2.0 * c["p_p10_2"] * V
        p11, dp11 = c["p_p11_0"] + c["p_p11_1"] * V + c["p_p11_2"] * V * V, c["p_p11_1"] + 2.0 * c["p_p11_2"] * V
    L = math.log(N / jart.NDMIN_FIT)
    u = (L - p3) / p4
    du = (-dp3 * p4 - (L - p3) * dp4) / (p4 * p4)
    B1 = p2 * math.expm1(u) + (L - p3)
    dB1 = p2 * ex(u) * du - dp3
    lnq = math.log(p8) + L - p9
    Q = ex(-p10 * lnq)
    dQ = Q * (-dp10 * lnq - p10 * (dp8 / p8 - dp9))
    base = p6 + p7 * Q
    dbase = dp6 + dp7 * Q + p7 * dQ
    bp = base ** (-1.0 / p11)
    T2 = p5 * bp
    dT2 = dp5 * bp + T2 * (dp11 / (p11 * p11) * math.log(base) - dbase / (p11 * base))
    return dp1 * B1 + p1 * dB1 + dT2


def im_and_slope_scalar(v_m: float, x: float, *, use_expm1: bool) -> tuple[float, float]:
    """Scalar (i_m, di_m/dv): i_m from the gate-passed jart.current, slope from :func:`dIJ_dV_scalar`."""
    N = float(jart.N_of_x(x))                       # same N as jart.f uses (numpy exp, bit-consistent)
    i = -float(jart.current(-v_m, N, use_expm1=use_expm1))
    return i, dIJ_dV_scalar(-v_m, N)


def mp_check(V_list, N_list, dps: int = 50) -> dict:
    """A02.1 reference: compare dIJ_dV with mpmath.diff of the 50-digit transcription jart_mpmath.evaluate_mp.

    Points with V == 0 use the one-sided (right) derivative, as the analytic formula does.
    Returns the maximum relative and absolute discrepancies and the worst point.
    """
    import mpmath as mp
    from partii_models import jart_mpmath
    old = mp.mp.dps
    mp.mp.dps = dps
    worst = dict(rel=0.0, abs=0.0, V=None, N=None)
    rows = []
    try:
        for V, N in zip(V_list, N_list):
            fV = lambda t: jart_mpmath.evaluate_mp(t, N)["I"]  # noqa: E731
            if V == 0.0:
                ref = mp.diff(fV, mp.mpf(0), direction=1)
            else:
                ref = mp.diff(fV, mp.mpf(V))
            ana = dIJ_dV(V, N)
            ab = abs(float(ana - ref))
            rl = ab / abs(float(ref)) if ref != 0 else ab
            rows.append((V, N, ana, float(ref), rl))
            if rl > worst["rel"]:
                worst = dict(rel=rl, abs=ab, V=V, N=N)
    finally:
        mp.mp.dps = old
    return dict(n_points=len(rows), dps=dps, max_rel=worst["rel"], worst=worst,
                max_abs=max(r[4] * abs(r[3]) for r in rows) if rows else 0.0)
