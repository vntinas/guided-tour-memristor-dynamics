"""Analytic derivatives of the explicit JART conduction fit (C1)-(C3) of model_jart.md (= claims_section02.md 3.2).

New code of unit s2a (the gate-passed ``jart.py`` has no derivative).  The coefficient VALUES are read from the
gate-passed ``jart._effective_constants(jart.NOMINAL)``, so the derivative is the derivative of exactly the float64
function that ``jart.current`` evaluates; only the differentiation is new.  Checked against a 50-digit ``mp.diff`` of
``jart_mpmath.evaluate_mp`` (Amendment A02.1) in ``tests/test_s2a.py`` and in the run self-checks.

Native convention: ``I_J(V, N)`` with ``V = V(AE) - V(OE)``, ``N`` in 1e26 m^-3, ``L = ln(N / 0.004)``.

    I_J  = p1 * B + q,       B = p2*expm1(u) + (L - p3),   u = (L - p3)/p4
    q    = p5 * base**(-r),  base = p6 + p7 * P,           P = M**(-p10),  M = p8*exp(L - p9),   r = 1/p11

    dB/dV = p2*exp(u)*du/dV - p3',      du/dV = -(p3' + u*p4')/p4,      dB/dL = p2*exp(u)/p4 + 1
    dP/dV = P*(-p10'*ln M - p10*(p8'/p8 - p9')),                        dP/dL = -p10*P
    dbase = p6' + p7'*P + p7*dP
    dq/dV = base**(-r) * (p5' - p5*(r'*ln(base) + r*dbase_V/base)),     dq/dL = -p5*base**(-r)*r*dbase_L/base
    dI/dV = p1'*B + p1*dB/dV + dq/dV,                                   dI/dL = p1*dB/dL + dq/dL

Branch (C2): ``V < 0`` uses the negative-branch coefficients (r = Sg11), ``V >= 0`` the positive branch
(p1 = p2 = p3 = p9 = 0, p4 = 1, r = 1/p11).  At ``V = 0`` the derivative returned is the right derivative of the
``V >= 0`` branch (the law has a kink there).

Part II port (P2): ``i_m(v_m, x) = -I_J(-v_m, N(x))`` so ``di_m/dv_m = I_J'(-v_m)`` and
``di_m/dx = -dI_J/dL * ln(2500)``.
"""
from __future__ import annotations

import math

import numpy as np

from . import common  # noqa: F401  (sys.path)
from partii_models import jart

_C = jart._effective_constants(jart.NOMINAL)          # float64 coefficients of the gate-passed law (d_r = d_l = 0)
LN_RANGE = jart.LN_RANGE
NREF = jart.NDMIN_FIT


def _sg_and_slope(a, b, c, d, V):
    """Sg(a,b,c,d;V) = a + (b-a)/(1+exp((V-c)/d)) and its V-derivative."""
    e = np.exp((V - c) / d)
    s = a + (b - a) / (1.0 + e)
    ds = -(b - a) * e / (d * (1.0 + e) ** 2)
    return s, ds


def _coeffs_and_slopes(V):
    """Arrays p1..p11 (p11 replaced by r = 1/p11) and their V-derivatives, branch by sign of V (C2)."""
    V = np.asarray(V, dtype=float)
    c = _C
    neg = V < 0.0
    out = {k: np.zeros_like(V) for k in ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "r",
                                         "dp1", "dp3", "dp4", "dp5", "dp6", "dp7", "dp8", "dp9", "dp10", "dr")}
    if neg.any():
        v = V[neg]
        num = c["n_p1_1"] * v + c["n_p1_2"] * v ** 2
        den = 1.0 + c["n_p1_3"] * v + c["n_p1_4"] * v ** 2
        out["p1"][neg] = c["n_p1_0"] * num / den
        out["dp1"][neg] = c["n_p1_0"] * ((c["n_p1_1"] + 2.0 * c["n_p1_2"] * v) * den
                                         - num * (c["n_p1_3"] + 2.0 * c["n_p1_4"] * v)) / den ** 2
        out["p2"][neg] = c["n_p2_0"]
        out["p3"][neg] = c["n_p3_0"] + c["n_p3_1"] * v
        out["dp3"][neg] = c["n_p3_1"]
        e4 = np.exp(-c["n_p4_2"] * v)
        out["p4"][neg] = c["n_p4_0"] - c["n_p4_1"] * e4
        out["dp4"][neg] = c["n_p4_1"] * c["n_p4_2"] * e4
        out["p5"][neg] = c["n_p5_1"] * v + c["n_p5_2"] * v ** 2
        out["dp5"][neg] = c["n_p5_1"] + 2.0 * c["n_p5_2"] * v
        out["p6"][neg] = 1.0
        out["p7"][neg] = c["n_p7_0"]
        out["p8"][neg] = 1.0
        s9, ds9 = _sg_and_slope(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], v)
        out["p9"][neg], out["dp9"][neg] = s9, ds9
        s10, ds10 = _sg_and_slope(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], v)
        out["p10"][neg], out["dp10"][neg] = s10, ds10
        s11, ds11 = _sg_and_slope(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], v)
        out["r"][neg], out["dr"][neg] = s11, ds11                        # 1/p11 = Sg11
    pos = ~neg
    if pos.any():
        v = V[pos]
        out["p4"][pos] = 1.0
        e5 = np.exp(-c["p_p5_2"] * v)
        out["p5"][pos] = c["p_p5_1"] - c["p_p5_1"] * e5
        out["dp5"][pos] = c["p_p5_1"] * c["p_p5_2"] * e5
        out["p6"][pos] = c["p_p6_0"] + c["p_p6_1"] * v
        out["dp6"][pos] = c["p_p6_1"]
        e7 = np.exp(-c["p_p7_3"] * v)
        out["p7"][pos] = c["p_p7_0"] + c["p_p7_1"] * v + c["p_p7_2"] * e7
        out["dp7"][pos] = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * e7
        out["p8"][pos] = c["p_p8_0"] + c["p_p8_1"] * v
        out["dp8"][pos] = c["p_p8_1"]
        out["p10"][pos] = c["p_p10_0"] + c["p_p10_1"] * v + c["p_p10_2"] * v ** 2
        out["dp10"][pos] = c["p_p10_1"] + 2.0 * c["p_p10_2"] * v
        p11 = c["p_p11_0"] + c["p_p11_1"] * v + c["p_p11_2"] * v ** 2
        dp11 = c["p_p11_1"] + 2.0 * c["p_p11_2"] * v
        out["r"][pos] = 1.0 / p11
        out["dr"][pos] = -dp11 / p11 ** 2
    return out


def dIJ(V, N):
    """Native (dI_J/dV [S], dI_J/dL [A]) of the explicit fit at (V, N); broadcasts.  ``dI_J/dN = dI_J/dL / N``."""
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = Va.reshape(-1).copy()
    Nf = Na.reshape(-1).copy()
    if np.any(Nf <= 0.0) or not (np.all(np.isfinite(Vf)) and np.all(np.isfinite(Nf))):
        raise ValueError("need finite V and N > 0")
    k = _coeffs_and_slopes(Vf)
    L = np.log(Nf / NREF)
    p4 = k["p4"]
    u = (L - k["p3"]) / p4
    eu = np.exp(u)
    B = k["p2"] * np.expm1(u) + (L - k["p3"])
    du_V = -(k["dp3"] + u * k["dp4"]) / p4
    dB_V = k["p2"] * eu * du_V - k["dp3"]
    dB_L = k["p2"] * eu / p4 + 1.0
    lnM = np.log(k["p8"]) + L - k["p9"]
    P = np.exp(-k["p10"] * lnM)
    dP_V = P * (-k["dp10"] * lnM - k["p10"] * (k["dp8"] / k["p8"] - k["dp9"]))
    dP_L = -k["p10"] * P
    base = k["p6"] + k["p7"] * P
    dbase_V = k["dp6"] + k["dp7"] * P + k["p7"] * dP_V
    dbase_L = k["p7"] * dP_L
    r = k["r"]
    lnbase = np.log(base)
    bmr = np.exp(-r * lnbase)
    dq_V = bmr * (k["dp5"] - k["p5"] * (k["dr"] * lnbase + r * dbase_V / base))
    dq_L = -k["p5"] * bmr * r * dbase_L / base
    dI_V = k["dp1"] * B + k["p1"] * dB_V + dq_V
    dI_L = k["p1"] * dB_L + dq_L
    if shape == ():
        return float(dI_V[0]), float(dI_L[0])
    return dI_V.reshape(shape), dI_L.reshape(shape)


def port_slopes(v_m, x):
    """Part II port derivatives (di_m/dv_m [S], di_m/dx [A]) of (P2) i_m(v_m, x) = -I_J(-v_m, N(x))."""
    N = jart.N_of_x(x)
    dV, dL = dIJ(-np.asarray(v_m, dtype=float), N)
    return dV, -dL * LN_RANGE


# ---------------------------------------------------------------------------------------------
# Scalar pure-Python version (same algebra, used in the Newton inner loop; tested equal to dIJ to a few ulp)
# ---------------------------------------------------------------------------------------------
def _sg_s(a, b, c, d, v):
    e = math.exp((v - c) / d)
    return a + (b - a) / (1.0 + e), -(b - a) * e / (d * (1.0 + e) ** 2)


def dIJ_scalar(V: float, N: float) -> tuple[float, float]:
    """Scalar (dI_J/dV, dI_J/dL); same formulas as :func:`dIJ`."""
    c = _C
    if V < 0.0:
        num = c["n_p1_1"] * V + c["n_p1_2"] * V * V
        den = 1.0 + c["n_p1_3"] * V + c["n_p1_4"] * V * V
        p1 = c["n_p1_0"] * num / den
        dp1 = c["n_p1_0"] * ((c["n_p1_1"] + 2.0 * c["n_p1_2"] * V) * den - num * (c["n_p1_3"] + 2.0 * c["n_p1_4"] * V)) / (den * den)
        p2 = c["n_p2_0"]
        p3 = c["n_p3_0"] + c["n_p3_1"] * V
        dp3 = c["n_p3_1"]
        e4 = math.exp(-c["n_p4_2"] * V)
        p4 = c["n_p4_0"] - c["n_p4_1"] * e4
        dp4 = c["n_p4_1"] * c["n_p4_2"] * e4
        p5 = c["n_p5_1"] * V + c["n_p5_2"] * V * V
        dp5 = c["n_p5_1"] + 2.0 * c["n_p5_2"] * V
        p6, dp6, p7, dp7, p8, dp8 = 1.0, 0.0, c["n_p7_0"], 0.0, 1.0, 0.0
        p9, dp9 = _sg_s(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], V)
        p10, dp10 = _sg_s(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], V)
        r, dr = _sg_s(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V)
    else:
        p1 = dp1 = p2 = p3 = dp3 = p9 = dp9 = dp4 = 0.0
        p4 = 1.0
        e5 = math.exp(-c["p_p5_2"] * V)
        p5 = c["p_p5_1"] - c["p_p5_1"] * e5
        dp5 = c["p_p5_1"] * c["p_p5_2"] * e5
        p6 = c["p_p6_0"] + c["p_p6_1"] * V
        dp6 = c["p_p6_1"]
        e7 = math.exp(-c["p_p7_3"] * V)
        p7 = c["p_p7_0"] + c["p_p7_1"] * V + c["p_p7_2"] * e7
        dp7 = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * e7
        p8 = c["p_p8_0"] + c["p_p8_1"] * V
        dp8 = c["p_p8_1"]
        p10 = c["p_p10_0"] + c["p_p10_1"] * V + c["p_p10_2"] * V * V
        dp10 = c["p_p10_1"] + 2.0 * c["p_p10_2"] * V
        p11 = c["p_p11_0"] + c["p_p11_1"] * V + c["p_p11_2"] * V * V
        dp11 = c["p_p11_1"] + 2.0 * c["p_p11_2"] * V
        r = 1.0 / p11
        dr = -dp11 / (p11 * p11)
    L = math.log(N / NREF)
    u = (L - p3) / p4
    eu = math.exp(u)
    B = p2 * math.expm1(u) + (L - p3)
    du_V = -(dp3 + u * dp4) / p4
    dB_V = p2 * eu * du_V - dp3
    dB_L = p2 * eu / p4 + 1.0
    lnM = math.log(p8) + L - p9
    P = math.exp(-p10 * lnM)
    dP_V = P * (-dp10 * lnM - p10 * (dp8 / p8 - dp9))
    dP_L = -p10 * P
    base = p6 + p7 * P
    dbase_V = dp6 + dp7 * P + p7 * dP_V
    dbase_L = p7 * dP_L
    lnbase = math.log(base)
    bmr = math.exp(-r * lnbase)
    dq_V = bmr * (dp5 - p5 * (dr * lnbase + r * dbase_V / base))
    dq_L = -p5 * bmr * r * dbase_L / base
    return dp1 * B + p1 * dB_V + dq_V, p1 * dB_L + dq_L


def port_slopes_scalar(v_m: float, N: float) -> tuple[float, float]:
    """Scalar (di_m/dv_m, di_m/dx) at the state concentration ``N`` (= N(x))."""
    dV, dL = dIJ_scalar(-v_m, N)
    return dV, -dL * LN_RANGE
