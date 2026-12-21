"""50-digit arithmetic transcription of the JART equations (reference check of float64 rounding only).

This module re-evaluates (C1)-(C3) and (S1)-(S15) of ``model_jart.md`` with ``mpmath`` at 50 significant digits, using
the *float64 values* of the constants and coefficients of ``jart.py`` as exact inputs.  Its result is therefore the exact
value of the specified formulas for those float64 constants, so the difference to ``jart.evaluate`` measures only the
rounding error of the float64 evaluation order (including the cancellation in (S14) at small gamma).  It is **not** an
independent check of the model logic, because it is written by the same author from the same document.
"""
from __future__ import annotations

import mpmath as mp

from . import jart

mp.mp.dps = 50


def _sg(a, b, c, d, V):
    return a + (b - a) / (1 + mp.exp((V - c) / d))


def evaluate_mp(V: float, N: float, prm: jart.JartParams = jart.NOMINAL) -> dict:
    """Return dict of mp floats: ``I``, ``gamma``, ``T``, ``I_ion``, ``dNdt_raw`` (S15 formula, no early exit)."""
    c = {k: mp.mpf(v) for k, v in jart._effective_constants(prm).items()}
    V = mp.mpf(V)
    N = mp.mpf(N)
    e, kb, pi = mp.mpf(jart.E_CHARGE), mp.mpf(jart.KB), mp.mpf(jart.PI)   # float64 pi on purpose
    L = mp.log(N / mp.mpf(jart.NDMIN_FIT))
    if V < 0:
        p1 = c["n_p1_0"] * (c["n_p1_1"] * V + c["n_p1_2"] * V ** 2) / (1 + c["n_p1_3"] * V + c["n_p1_4"] * V ** 2)
        p2 = c["n_p2_0"]
        p3 = c["n_p3_0"] + c["n_p3_1"] * V
        p4 = c["n_p4_0"] - c["n_p4_1"] * mp.exp(-c["n_p4_2"] * V)
        p5 = c["n_p5_1"] * V + c["n_p5_2"] * V ** 2
        p6, p7, p8 = mp.mpf(1), c["n_p7_0"], mp.mpf(1)
        p9 = _sg(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], V)
        p10 = _sg(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], V)
        p11 = 1 / _sg(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V)
    else:
        p1 = p2 = p3 = p9 = mp.mpf(0)
        p4 = mp.mpf(1)
        p5 = c["p_p5_1"] - c["p_p5_1"] * mp.exp(-c["p_p5_2"] * V)
        p6 = c["p_p6_0"] + c["p_p6_1"] * V
        p7 = c["p_p7_0"] + c["p_p7_1"] * V + c["p_p7_2"] * mp.exp(-c["p_p7_3"] * V)
        p8 = c["p_p8_0"] + c["p_p8_1"] * V
        p10 = c["p_p10_0"] + c["p_p10_1"] * V + c["p_p10_2"] * V ** 2
        p11 = c["p_p11_0"] + c["p_p11_1"] * V + c["p_p11_2"] * V ** 2
    I = p1 * (p2 * (mp.exp((L - p3) / p4) - 1) + (L - p3)) + p5 / (p6 + p7 * (p8 * mp.exp(L - p9)) ** (-p10)) ** (1 / p11)

    rvar, lvar = mp.mpf(prm.rvar), mp.mpf(prm.lvar)
    A = pi * rvar ** 2
    Rseries = mp.mpf(jart.R_TIOX) + mp.mpf(jart.R0) * (1 + mp.mpf(jart.R0) * mp.mpf(jart.ALPHA_LINE) * I ** 2 * mp.mpf(jart.RTH_LINE))
    Vseries = I * Rseries
    Rdisc = (lvar * mp.mpf(1e-9)) / (N * mp.mpf(1e26) * jart.ZVO * e * mp.mpf(jart.UN) * A)
    Vdisc = I * Rdisc
    cvo = (mp.mpf(jart.NPLUG) + N) / 2 * mp.mpf(1e26)
    if V < 0:
        E_ion = Vdisc / (lvar * mp.mpf(1e-9))
        Rth = mp.mpf(jart.RTH0) * (mp.mpf(jart.RDET) / rvar) ** 2
        Flim = 1 - (N / mp.mpf(prm.Ndiscmax)) ** 10
    else:
        E_ion = (V - Vseries) / (mp.mpf(jart.LCELL) * mp.mpf(1e-9))
        Rth = mp.mpf(jart.RTH0) * mp.mpf(jart.RTH_EFF_SCALING) * (mp.mpf(jart.RDET) / rvar) ** 2
        Flim = 1 - (mp.mpf(prm.Ndiscmin) / N) ** 10
    gamma = jart.ZVO * E_ion * mp.mpf(jart.A_HOP) / (pi * mp.mpf(jart.DWA))
    dWmin = mp.mpf(jart.DWA) * e * (mp.sqrt(1 - gamma ** 2) - gamma * pi / 2 + gamma * mp.asin(gamma))
    dWmax = mp.mpf(jart.DWA) * e * (mp.sqrt(1 - gamma ** 2) + gamma * pi / 2 + gamma * mp.asin(gamma))
    T = I * (V - Vseries) * Rth + mp.mpf(jart.T0)
    I_ion = (jart.ZVO * e * cvo * mp.mpf(jart.A_HOP) * mp.mpf(jart.NY0) * A
             * (mp.exp(-dWmin / (kb * T)) - mp.exp(-dWmax / (kb * T))) * Flim)
    dNdt = -I_ion / (A * lvar * mp.mpf(1e-9) * e * jart.ZVO) / mp.mpf(1e26)
    return dict(I=I, gamma=gamma, T=T, I_ion=I_ion, dNdt_raw=dNdt)
