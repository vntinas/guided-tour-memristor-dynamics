"""Static decision levels of unit s4imp: read preimages (R4, backward integration) and zero-P-voltage nullclines.

x_Q*(R_G) solves I(V_Q - V_P, x) = V_P / R_G (EQ-IMP-5) by Ridders' method on [0, 1] (scalar x-root; derivative-free,
not Brent), cross-checked by a 40-digit mpmath root of the same gate-passed 50-digit current law.
"""
from __future__ import annotations

import mpmath as mp
import numpy as np
from scipy.optimize import ridder

from .common import (DATA, LOADS, V_P, V_Q, ENC, OFFSETS, Q_LO, Q_HI, DELTA_P, jart, jm, write_json, read_json)
from . import device as dev
from . import reads as rd

LEVELS_FILE = DATA / "arrays" / "levels.json"


def nullcline(R):
    target = V_P / R
    return ridder(lambda x: float(dev.I_port(V_Q - V_P, x)) - target, 0.0, 1.0, xtol=1e-17, rtol=8.9e-16,
                  maxiter=200)


def nullcline_mp(R, x_guess):
    mp.mp.dps = max(mp.mp.dps, 50)
    target = mp.mpf(V_P) / mp.mpf(R)
    dv = mp.mpf(V_Q) - mp.mpf(V_P)

    def h(xq):
        N = mp.mpf(jart.N_MIN) * mp.exp(xq * mp.mpf(jart.LN_RANGE))
        return -jm.evaluate_mp(-dv, N)["I"] - target

    x0 = mp.mpf(x_guess)
    return mp.findroot(h, (x0 - mp.mpf(1e-9), x0 + mp.mpf(1e-9)), solver="secant", tol=mp.mpf(10) ** -80, maxsteps=200)


def p_targets():
    """R^-1 targets of the condition predicate: 0.2, 0.4 and x_P0 -+ 0.02 for every prepared x_P0."""
    t = {"q_lo": Q_LO, "q_hi": Q_HI}
    for p in (0, 1):
        for dp in OFFSETS:
            xp0 = ENC[p] + dp
            t[f"d_lo@{xp0!r}"] = xp0 - DELTA_P
            t[f"d_hi@{xp0!r}"] = xp0 + DELTA_P
    return t


def compute(force=False):
    if LEVELS_FILE.exists() and not force:
        return read_json(LEVELS_FILE)
    tg = p_targets()
    names = list(tg)
    y = np.array([tg[k] for k in names])
    pre, shift, rt = rd.preimage(y)
    pre10, _, _ = rd.preimage(y, rtol=1e-14)
    out = dict(preimages={k: dict(target=float(tg[k]), preimage=float(pre[i]), shift=float(shift[i]),
                                  roundtrip=float(rt[i]), tol10_change=float(pre10[i] - pre[i]))
                          for i, k in enumerate(names)},
               nullcline={})
    for R in LOADS:
        xs = nullcline(R)
        xm = nullcline_mp(R, xs)
        out["nullcline"][str(int(R))] = dict(x_Q_star=float(xs), x_Q_star_mp=mp.nstr(xm, 45),
                                             abs_diff_vs_mp=float(abs(mp.mpf(xs) - xm)),
                                             residual_A=float(dev.I_port(V_Q - V_P, xs) - V_P / R))
    write_json(LEVELS_FILE, out)
    return out


def preimage_dict(levels, xP0):
    pr = levels["preimages"]
    return dict(q_lo=pr["q_lo"]["preimage"], q_hi=pr["q_hi"]["preimage"],
                d_lo=pr[f"d_lo@{xP0!r}"]["preimage"], d_hi=pr[f"d_hi@{xP0!r}"]["preimage"])
