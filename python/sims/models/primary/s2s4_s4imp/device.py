"""Device-level helpers of unit s4imp: Part II port functions (gate-passed) and a NEW analytic dI/dv.

Port functions (model_jart.md (P1)-(P3), claims_section04.md 2):
    I(v, x) = -I_J(-v, N(x))         -> jart.current (gate-passed (C1)-(C3)), A01.1 expm1 form
    f(v, x) = F_J(-v, N(x))/(N ln 2500) -> jart.f (gate-passed), A01.1 expm1 + A01.5 legacy_zero

New code (this file): the analytic derivative dI_J/dV of (C1)-(C3) by the chain rule, evaluated with the gate-passed
coefficient values ``jart._effective_constants`` (no constant is retyped).  The port derivative is
dI/dv(v, x) = I_J'(-v, N(x)).  Amendment A02.1: :func:`dIJ_dV_mp_reference` gives a >= 40-digit reference derivative
(mpmath ``diff`` of the gate-passed 50-digit transcription ``jart_mpmath.evaluate_mp``).
"""
from __future__ import annotations

import numpy as np
import mpmath as mp

from .common import jart, jm, USE_EXPM1, OOR, MP_DIGITS_MIN


def N_of_x(x):
    return jart.N_of_x(x)


def I_native(V, N):
    """(C1)-(C3) native current I_J(V, N) [A] (gate-passed jart.current, A01.1 expm1 form)."""
    return np.asarray(jart.current(V, N, use_expm1=USE_EXPM1), dtype=float)


def I_port(v, x):
    """Part II current I(v, x) = -I_J(-v, N(x)) [A] entering the OE."""
    return -I_native(-np.asarray(v, dtype=float), N_of_x(x))


def f_port(v, x, log=None):
    """Part II rate f(v, x) [1/s] (gate-passed jart.f, A01.1 + A01.5, guards asserted)."""
    return np.asarray(jart.f(v, x, oor=OOR, check=True, log=log, use_expm1=USE_EXPM1), dtype=float)


def evaluate_port(v, x):
    """Full (S1)-(S15) evaluation at the port (native V = -v) for diagnostics: gamma, raw T, rate."""
    v = np.asarray(v, dtype=float)
    ev = jart.evaluate(-v, N_of_x(x), oor=OOR, check=True, use_expm1=USE_EXPM1)
    return ev


# ------------------------------------------------------------------------------------------------------------------
# Analytic dI_J/dV (new code)
# ------------------------------------------------------------------------------------------------------------------
def _sg_and_d(a, b, c, d, V):
    """Sg(a,b,c,d;V) = a + (b-a)/(1+exp((V-c)/d)) and its V-derivative."""
    E = np.exp((V - c) / d)
    s = a + (b - a) / (1.0 + E)
    ds = -(b - a) * E / (d * (1.0 + E) ** 2)
    return s, ds


def _coeffs_and_derivs(V, c):
    """Coefficient functions p1..p11 of (C3) and their V-derivatives, branch (C2) by sign of V (V < 0 negative)."""
    V = np.asarray(V, dtype=float)
    n = V.size
    P = np.empty((11, n))
    D = np.zeros((11, n))
    neg = V < 0
    pos = ~neg
    if neg.any():
        v = V[neg]
        q = 1.0 + c["n_p1_3"] * v + c["n_p1_4"] * v ** 2
        num = c["n_p1_1"] * v + c["n_p1_2"] * v ** 2
        P[0, neg] = c["n_p1_0"] * num / q
        D[0, neg] = c["n_p1_0"] * ((c["n_p1_1"] + 2.0 * c["n_p1_2"] * v) * q
                                   - num * (c["n_p1_3"] + 2.0 * c["n_p1_4"] * v)) / q ** 2
        P[1, neg] = c["n_p2_0"]
        P[2, neg] = c["n_p3_0"] + c["n_p3_1"] * v
        D[2, neg] = c["n_p3_1"]
        e4 = np.exp(-c["n_p4_2"] * v)
        P[3, neg] = c["n_p4_0"] - c["n_p4_1"] * e4
        D[3, neg] = c["n_p4_1"] * c["n_p4_2"] * e4
        P[4, neg] = c["n_p5_1"] * v + c["n_p5_2"] * v ** 2
        D[4, neg] = c["n_p5_1"] + 2.0 * c["n_p5_2"] * v
        P[5, neg] = 1.0
        P[6, neg] = c["n_p7_0"]
        P[7, neg] = 1.0
        P[8, neg], D[8, neg] = _sg_and_d(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], v)
        P[9, neg], D[9, neg] = _sg_and_d(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], v)
        s11, ds11 = _sg_and_d(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], v)
        P[10, neg] = 1.0 / s11
        D[10, neg] = -ds11 / s11 ** 2
    if pos.any():
        v = V[pos]
        P[0, pos] = 0.0
        P[1, pos] = 0.0
        P[2, pos] = 0.0
        P[3, pos] = 1.0
        e5 = np.exp(-c["p_p5_2"] * v)
        P[4, pos] = c["p_p5_1"] - c["p_p5_1"] * e5
        D[4, pos] = c["p_p5_1"] * c["p_p5_2"] * e5
        P[5, pos] = c["p_p6_0"] + c["p_p6_1"] * v
        D[5, pos] = c["p_p6_1"]
        e7 = np.exp(-c["p_p7_3"] * v)
        P[6, pos] = c["p_p7_0"] + c["p_p7_1"] * v + c["p_p7_2"] * e7
        D[6, pos] = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * e7
        P[7, pos] = c["p_p8_0"] + c["p_p8_1"] * v
        D[7, pos] = c["p_p8_1"]
        P[8, pos] = 0.0
        P[9, pos] = c["p_p10_0"] + c["p_p10_1"] * v + c["p_p10_2"] * v ** 2
        D[9, pos] = c["p_p10_1"] + 2.0 * c["p_p10_2"] * v
        P[10, pos] = c["p_p11_0"] + c["p_p11_1"] * v + c["p_p11_2"] * v ** 2
        D[10, pos] = c["p_p11_1"] + 2.0 * c["p_p11_2"] * v
    return P, D


def dIJ_dV(V, N, prm=None):
    """Analytic dI_J/dV [S] of (C1)-(C3) at native (V, N); broadcasts V against N.  Branch by sign of V (V >= 0 is
    the positive branch, so at V = 0 this is the right derivative)."""
    prm = jart.NOMINAL if prm is None else prm
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = Va.reshape(-1)
    Nf = Na.reshape(-1)
    c = jart._effective_constants(prm)
    P, D = _coeffs_and_derivs(Vf, c)
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = P
    d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11 = D
    L = np.log(Nf / jart.NDMIN_FIT)
    u = (L - p3) / p4
    du = (-d3 * p4 - (L - p3) * d4) / p4 ** 2
    br = p2 * np.expm1(u) + (L - p3)
    dbr = p2 * np.exp(u) * du + d2 * np.expm1(u) - d3
    d_explin = d1 * br + p1 * dbr
    lnz = np.log(p8) + L - p9
    dlnz = d8 / p8 - d9
    zp = np.exp(-p10 * lnz)                      # (p8 exp(L - p9))**(-p10)
    dzp = zp * (-(d10 * lnz + p10 * dlnz))
    base = p6 + p7 * zp
    dbase = d6 + d7 * zp + p7 * dzp
    lnb = np.log(base)
    B = np.exp(-lnb / p11)                       # base**(-1/p11)
    dB = B * (d11 * lnb / p11 ** 2 - dbase / (p11 * base))
    d_log = d5 * B + p5 * dB
    out = (d_explin + d_log).reshape(shape)
    return float(out) if out.ndim == 0 else out


def dI_port_dv(v, x):
    """Port incremental conductance dI/dv(v, x) = I_J'(-v, N(x)) [S]."""
    return dIJ_dV(-np.asarray(v, dtype=float), N_of_x(x))


def dIJ_dV_mp_reference(V: float, N: float, direction: int = 0):
    """A02.1 reference: >= 40-digit mpmath derivative of the gate-passed 50-digit (C1)-(C3) transcription at the float64
    inputs (V, N).  At V = 0 the branch switches, use ``direction=+1`` (right derivative, positive branch)."""
    if mp.mp.dps < 50:
        mp.mp.dps = 50
    assert mp.mp.dps >= MP_DIGITS_MIN

    def fI(VV):
        return jm.evaluate_mp(VV, float(N))["I"]

    return mp.diff(fI, mp.mpf(float(V)), direction=direction)


def central_difference_A013(V, N, h=1e-4):
    """Amendment A01.3 central quotient (diagnostic only; A02.1 replaced it as the check)."""
    return (I_native(np.asarray(V) + h, N) - I_native(np.asarray(V) - h, N)) / (2.0 * h)
