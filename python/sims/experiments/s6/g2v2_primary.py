#!/usr/bin/env python3
"""G2-V2: the G2 algebra (A06.19 = spec §6.0; run list row G2) on V2, under fallback B.  PRIMARY (Python).

Fallback B is in force (A06.16; readings A06.37 (b)).  The Section 6 analysis runs on V2, the
pre-amendment cell with C across M* = R_e + M ("COMBO, labelled", A06.5).  This file is the G2 check
run on V2's counterpart parameter set: V_in -- R_L -- node V -- [M* || C] -- ground, R_e = 300 Ohm
inside M*, C = 100 pF across M*, R_L = 1 kOhm for the Focus.  V2 single-cell equations: the
pre-amendment §3.1 text (spec §3.1-V2) and §3.2 (nullclines, residual, Jacobian), which agree with
model_nbo2.md §5.2 (checked line by line before coding; no difference found).

Algebraic only.  No trajectory is integrated anywhere in this file.  No AC value from any earlier run
is read or reused: every AC quantity that appears here (the AC side of identity items (i)-(iii), and
the core-only item (iv)) is re-solved in this run.

What is computed:
  1. The V2 Focus: the Hopf locus of V2 at C = 100 pF across M* and R_L = 1 kOhm over
     V_in in [0.800, 2.200] V, Forms A and B: every V_in where tr J = 0 with det J > 0, on each
     equilibrium branch.  Two routes: (T) the equilibrium curve parametrised by T (explicit
     V_in(T)), trace zeros by brentq on a dense T grid then 50-digit mpmath bisection; (Vin) the
     spec E6.03 method, brentq on the trace in V_in (xtol 1e-10 V), per fold-delimited segment.
  2. C_H = (1/R_L + Y)/J22 (spec §3.2) at every E6.03 pilot equilibrium of V2 (V_in = 0.90..2.00 V
     step 0.05; R_L in {500, 1000, 2000, 5000} Ohm; Forms A and B).
  3. Whether 100 pF exceeds C_H at some bias in [0.800, 2.200] V at R_L = 1 kOhm (V2).
  4. The identity items (i)-(v) of §3.2a as G2 defines them (relative 1e-12, mpmath 50 digits,
     A01.2; float64 reported, not binding):
       (i)   T* identical between AC and V2           -- both re-solved here, at the V2 pilot points
       (ii)  v*_AC = V*_V2/(1 + R_e G(T*))           -- both re-solved here
       (iii) Vin* identical between AC and V2         -- Form A closed forms; Form B fold analogue
       (iv)  F11 Qgamma: C_H = a12/b11 = Ccr          -- core only, cell independent, re-solved here
       (v)   the closed form [gamma (T*-Tamb)/T*^2 - 1]/(Rth Cth) equals the Jacobian entry
             J22 = b11 of the core at the Form A pilot equilibria with T* != TC, as declared.
             The spec gives no V2 form of (v).  V2's own J22 at a Form A equilibrium is
             [gamma (T*-Tamb)/T*^2 (1 - Re G)/(1 + Re G) - 1]/(Rth Cth) (derived from spec §3.2);
             it is evaluated as a labelled EXTRA of this code ("v-V2"), not as a G2 item.
  5. The V2 Hopf set H_V2 (union over Forms A and B, as §5.10 reads "in Form A or Form B") and the
     E6.06 grid ends L, U, the pilot additions and the full grid by the §5.10 construction (A06.32).

Run:  OMP_NUM_THREADS=1 nice -n 10 python3 experiments/s6/g2v2_primary.py
Outputs: data/s6/G2_V2/primary/ (JSON, CSV, SHA256SUMS).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]          # PartII_sims
sys.path.insert(0, str(ROOT / "models" / "primary"))
from partii_models import nbo2                      # noqa: E402

OUT = ROOT / "data" / "s6" / "G2_V2" / "primary"
REL_OUT = "data/s6/G2_V2/primary"
INPUTS = [
    "models/primary/partii_models/nbo2.py",
    "specs/newspec_section06.md",
    "specs/model_nbo2.md",
    "specs/testvec_nbo2.csv",
    "verify/amendments/A06_section06_decisions_25_26_nov.md",
    "verify/amendments/A06_runlist.md",
    "verify/amendments/A06_37_fallback_B_readings.md",
    "verify/amendments/A01_arithmetic_and_declarations.md",
    "verify/s06_tolerances.json",
]

mp.mp.dps = 50
getcontext().prec = 60
TOL_REL = mp.mpf("1e-12")                 # A06.9 DR2: one tolerance, relative 1e-12, every item
EPS64 = np.finfo(float).eps

P64 = nbo2.DEFAULT                        # float64 parameters [M §4]; R_e = 300 Ohm inside M* (V2)
RE = 300.0
T_HI = 2500.0                             # spec §3.2 upper end of the metallic search interval

RL_FOCUS = 1000.0
C_FOCUS = 1e-10
VIN_LO, VIN_HI = Decimal("0.800"), Decimal("2.200")
PILOT_VIN = [Decimal("0.90") + Decimal("0.05") * k for k in range(23)]
PILOT_RL = [Decimal("500"), Decimal("1000"), Decimal("2000"), Decimal("5000")]
PILOT_C = 1e-10                           # C does not move equilibria or C_H; used for J entries only
FORMS = ("A", "B")
I0_F11 = "0.34e-3"
E606_LISTED = ["1.00", "1.05", "1.07", "1.075", "1.085", "1.09", "1.10", "1.15", "1.20", "1.25",
               "1.30", "1.32", "1.33", "1.35", "1.40", "1.45", "1.48", "1.485", "1.49", "1.50"]

NFEV = Counter()   # scalar evaluations per named function (algebraic work; no ODE solver is used)
NJEV = Counter()   # 2x2 Jacobian evaluations per route


def f(x) -> float:
    return float(x)


def s(x, n: int = 25) -> str:
    """mp number -> string with n significant digits."""
    return mp.nstr(x, n, strip_zeros=False) if isinstance(x, mp.mpf) else repr(x)


# ============================================================================================
# mpmath transcription (50 digits), parameters from decimal strings [M §4; S6 §2.2-§2.3]
# ============================================================================================
class MPP:
    A = mp.mpf("5.02e-15")
    d = mp.mpf("8e-9")
    Ea = mp.mpf("0.301")
    kB = mp.mpf("8.62e-5")
    Cth = mp.mpf("1e-16")
    sigma0 = mp.mpf("1.55e4")
    TC = mp.mpf("1070")
    Tamb = mp.mpf("300")
    Rins = mp.mpf("1.27e6")
    Rmet = mp.mpf("1.91e6")
    Re = mp.mpf("300")
    g = mp.mpf("0.986")
    c = mp.mpf("1.008")
    a0 = mp.mpf("0.12")
    k = mp.mpf("10")
    w = mp.mpf("25")
    G0 = sigma0 * (2 * a0 + 1) * c * A / (2 * d)       # Eq. (23)
    gamma = g * Ea / (2 * kB)                          # exponent of Eq. (22)


M = MPP


def mG(T):
    NFEV["mp_G"] += 1
    return M.G0 * mp.exp(-M.gamma / T)


def mGp(T):
    return mG(T) * M.gamma / T ** 2


def msig(x):
    return 1 / (1 + mp.exp(-x))


def m_met(T, form, met):
    if form != "A":
        return None
    return (T > M.TC) if met is None else bool(met)


def mRth(T, form, met=None):
    if form == "A":
        return M.Rmet if m_met(T, form, met) else M.Rins
    x = M.k * (T - M.TC) if form == "B" else (T - M.TC) / M.w
    return M.Rins + (M.Rmet - M.Rins) * msig(x)


def mRthp(T, form, met=None):
    if form == "A":
        return mp.mpf(0)
    if form == "B":
        x = M.k * (T - M.TC)
        return M.k * (M.Rmet - M.Rins) * msig(x) * msig(-x)
    x = (T - M.TC) / M.w
    return (M.Rmet - M.Rins) / M.w * msig(x) * msig(-x)


# ---- V2 (C across M*), terminal variables [S6 §3.1-V2, §3.2; M §5.2] -------------------------
def m_YH(T):
    """Y = G/(1+Re G), Y' = G'/(1+Re G)^2, H = G/(1+Re G)^2, H' = G'(1 - Re G)/(1+Re G)^3 [S6 §3.2]."""
    g_, gp = mG(T), mGp(T)
    den = 1 + M.Re * g_
    return g_, gp, g_ / den, gp / den ** 2, g_ / den ** 2, gp * (1 - M.Re * g_) / den ** 3


def m_rhs_v2(V, T, Vin, RL, C, form, met=None):
    """S6 §3.1-V2: C dV/dt = (Vin - V)/RL - G V/(1+Re G); Cth dT/dt = G V^2/(1+Re G)^2 - (T-Tamb)/Rth."""
    NFEV["mp_rhs_v2"] += 1
    g_ = mG(T)
    den = 1 + M.Re * g_
    dV = ((Vin - V) / RL - g_ * V / den) / C
    dT = (g_ * V * V / den ** 2 - (T - M.Tamb) / mRth(T, form, met)) / M.Cth
    return dV, dT


def m_J_v2(V, T, RL, C, form, met=None):
    """S6 §3.2 analytic V2 Jacobian (literal transcription)."""
    NJEV["mp_analytic_v2"] += 1
    _, _, Y, Yp, H, Hp = m_YH(T)
    R, Rp = mRth(T, form, met), mRthp(T, form, met)
    J11 = -(1 / RL + Y) / C
    J12 = -Yp * V / C
    J21 = 2 * H * V / M.Cth
    J22 = (Hp * V * V - (R - (T - M.Tamb) * Rp) / R ** 2) / M.Cth
    return {"J11": J11, "J12": J12, "J21": J21, "J22": J22,
            "tr": J11 + J22, "det": J11 * J22 - J12 * J21, "Y": Y}


def m_J_v2_num(V, T, Vin, RL, C, form, met=None):
    """V2 Jacobian by mpmath numerical differentiation of the RHS (no hand-coded derivative)."""
    NJEV["mp_numdiff_v2"] += 1
    f1 = lambda V_, T_: m_rhs_v2(V_, T_, Vin, RL, C, form, met)[0]
    f2 = lambda V_, T_: m_rhs_v2(V_, T_, Vin, RL, C, form, met)[1]
    return {"J11": mp.diff(lambda x: f1(x, T), V), "J12": mp.diff(lambda x: f1(V, x), T),
            "J21": mp.diff(lambda x: f2(x, T), V), "J22": mp.diff(lambda x: f2(V, x), T)}


def m_vdc(T, form, met=None):
    """Core DC curve, Eq. (25): v = sqrt((T - Tamb)/(Rth G))."""
    return mp.sqrt((T - M.Tamb) / (mRth(T, form, met) * mG(T)))


def m_NT_v2(T, form, met=None):
    """V2 T-nullcline [S6 §3.2]: N_T(T) = (1 + Re G) sqrt((T - Tamb)/(Rth G))."""
    return (1 + M.Re * mG(T)) * m_vdc(T, form, met)


def m_NV_v2(T, Vin, RL):
    """V2 V-nullcline [S6 §3.2]: Vin (1 + Re G)/(1 + (RL + Re) G)."""
    g_ = mG(T)
    return Vin * (1 + M.Re * g_) / (1 + (RL + M.Re) * g_)


def m_vin_eq_v2(T, RL, form, met=None):
    """V2 equilibrium bias at T: the Vin with N_V(T; Vin) = N_T(T), i.e.
    Vin = N_T(T) (1 + (RL + Re) G)/(1 + Re G)."""
    g_ = mG(T)
    return m_NT_v2(T, form, met) * (1 + (RL + M.Re) * g_) / (1 + M.Re * g_)


def m_curve_v2(T, RL, C, form, met=None):
    """V2 Jacobian along the equilibrium curve (V = N_T(T), Vin = Vin_eq(T))."""
    return m_J_v2(m_NT_v2(T, form, met), T, RL, C, form, met)


def m_tr_curve_v2(T, RL, C, form, met=None):
    return m_curve_v2(T, RL, C, form, met)["tr"]


def m_det_curve_v2(T, RL, C, form, met=None):
    return m_curve_v2(T, RL, C, form, met)["det"]


def m_R_v2(T, Vin, RL, form, met=None):
    """V2 equilibrium residual in terminal variables [S6 §3.2]: G V^2/(1+Re G)^2 - (T-Tamb)/Rth, V = N_V(T)."""
    NFEV["mp_R_v2"] += 1
    g_ = mG(T)
    V = m_NV_v2(T, Vin, RL)
    return g_ * V * V / (1 + M.Re * g_) ** 2 - (T - M.Tamb) / mRth(T, form, met)


# ---- AC side, used ONLY as the other member of identity items (i)-(iii), re-solved here -------
def m_core(v, T, form, met=None):
    """Messaris core quantities at the state (v, T) [S6 §3.3; M §3.6], no equilibrium relation used."""
    g_, gp = mG(T), mGp(T)
    R, Rp = mRth(T, form, met), mRthp(T, form, met)
    a11 = gp * v
    a12 = g_
    b11 = (v * v * gp - (R - (T - M.Tamb) * Rp) / R ** 2) / M.Cth
    b12 = 2 * v * g_ / M.Cth
    c0 = a11 * b12 - a12 * b11
    return dict(a11=a11, a12=a12, b11=b11, b12=b12, c0=c0)


def m_R_ac(T, Vin, Rs, form, met=None):
    """AC equilibrium residual with the core voltage [§3.2a]: G v^2 - (T-Tamb)/Rth, v = Vin/(1+Rs G)."""
    NFEV["mp_R_ac"] += 1
    g_ = mG(T)
    v = Vin / (1 + Rs * g_)
    return g_ * v * v - (T - M.Tamb) / mRth(T, form, met)


def m_det_curve_ac(T, Rs, form, met=None):
    """AC det J * C along its own curve (v = v_dc(T)) [§3.2a]: c0 - b11/Rs."""
    q = m_core(m_vdc(T, form, met), T, form, met)
    return q["c0"] - q["b11"] / Rs


# ---- mp root helpers ---------------------------------------------------------------------------
def mp_bisect(fun, a, b, rel=mp.mpf("1e-47"), maxit=600):
    a, b = mp.mpf(a), mp.mpf(b)
    fa, fb = fun(a), fun(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if mp.sign(fa) == mp.sign(fb):
        raise ValueError("mp_bisect: no sign change")
    for _ in range(maxit):
        m = (a + b) / 2
        fm = fun(m)
        if fm == 0:
            return m
        if mp.sign(fm) == mp.sign(fa):
            a, fa = m, fm
        else:
            b, fb = m, fm
        if abs(b - a) <= rel * abs(m):
            break
    return (a + b) / 2


def mp_illinois(fun, a, b, rel=mp.mpf("1e-47"), maxit=400):
    """Illinois regula falsi (a different root method from mp_bisect)."""
    a, b = mp.mpf(a), mp.mpf(b)
    fa, fb = fun(a), fun(b)
    if mp.sign(fa) == mp.sign(fb):
        raise ValueError("mp_illinois: no sign change")
    side = 0
    z = a
    for _ in range(maxit):
        z = (a * fb - b * fa) / (fb - fa)
        fz = fun(z)
        if fz == 0 or abs(b - a) <= rel * abs(z):
            return z
        if mp.sign(fz) == mp.sign(fb):
            b, fb = z, fz
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = z, fz
            if side == 1:
                fb /= 2
            side = 1
    return z


def mp_bracket(fun, t0, lo=None, hi=None, deltas=("1e-10", "1e-9", "1e-8", "1e-7", "1e-6", "1e-5", "1e-4", "1e-3")):
    """Bracket [t0 - d, t0 + d] (clipped to [lo, hi]) with a sign change of ``fun`` in mpmath."""
    t0 = mp.mpf(t0)
    for dd in deltas:
        d = mp.mpf(dd) * max(1, abs(t0))
        a, b = t0 - d, t0 + d
        if lo is not None:
            a = max(a, mp.mpf(lo))
        if hi is not None:
            b = min(b, mp.mpf(hi))
        fa, fb = fun(a), fun(b)
        if fa == 0 or fb == 0 or mp.sign(fa) != mp.sign(fb):
            return a, b
    raise ValueError(f"mp_bracket: no sign change around {t0}")


def rel_err(x, ref):
    x, ref = mp.mpf(x), mp.mpf(ref)
    return abs(x - ref) / abs(ref) if ref != 0 else abs(x - ref)


def mp_lohi(form, met):
    if form == "A":
        return (M.Tamb, M.TC) if met is False else (M.TC, mp.mpf(T_HI))
    return M.Tamb, mp.mpf(T_HI)


# ============================================================================================
# float64 V2, route 2 (explicit §3.2 entries, this file), vectorised along the equilibrium curve
# ============================================================================================
def v2_J64(V, T, RL, C, form, met):
    """float64 transcription of the spec §3.2 V2 Jacobian (route 2; route 1 is nbo2.cell_jacobian)."""
    T = np.asarray(T, dtype=float)
    V = np.asarray(V, dtype=float)
    p = P64
    g_ = nbo2.G(T, p)
    gp = nbo2.dG_dT(T, p)
    R = nbo2.Rth(T, form, p, met)
    Rp = nbo2.dRth_dT(T, form, p, met)
    den = 1.0 + RE * g_
    Y, Yp, H, Hp = g_ / den, gp / den ** 2, g_ / den ** 2, gp * (1.0 - RE * g_) / den ** 3
    J11 = -(1.0 / RL + Y) / C
    J12 = -Yp * V / C
    J21 = 2.0 * H * V / p.Cth
    J22 = (Hp * V * V - (R - (T - p.Tamb) * Rp) / R ** 2) / p.Cth
    return J11, J12, J21, J22


def v2_curve64(T, RL, C, form, met):
    T = np.asarray(T, dtype=float)
    NFEV["f64_v2_curve_points"] += int(T.size)
    NJEV["f64_route2_v2_curve_points"] += int(T.size)
    p = P64
    g_ = nbo2.G(T, p)
    R = nbo2.Rth(T, form, p, met)
    v = np.sqrt((T - p.Tamb) / (R * g_))
    V = (1.0 + RE * g_) * v                          # N_T(T), V2 terminal voltage
    Vin = V * (1.0 + (RL + RE) * g_) / (1.0 + RE * g_)
    J11, J12, J21, J22 = v2_J64(V, T, RL, C, form, met)
    det = J11 * J22 - J12 * J21
    return dict(V=V, Vin=Vin, J11=J11, J22=J22, tr=J11 + J22, det=det,
                trscale=np.abs(J11) + np.abs(J22), detscale=np.abs(J11 * J22) + np.abs(J12 * J21))


def branches(form):
    """Equilibrium-curve pieces scanned in T.  Form A: the two Rth branches of Eq. (8) [S6 §3.2].
    Form B: one smooth curve; its fold-delimited segments are labelled afterwards."""
    if form == "A":
        return [("A-ins", False, P64.Tamb, P64.TC), ("A-met", True, P64.TC, T_HI)]
    return [("B", None, P64.Tamb, T_HI)]


def union_grid(*grids, min_gap=1e-9):
    g = np.union1d(grids[0], np.concatenate(grids[1:])) if len(grids) > 1 else np.asarray(grids[0])
    keep = np.concatenate(([True], np.diff(g) > min_gap))
    return g[keep]


def branch_grid(form, lo, hi):
    if form == "A":
        g = np.linspace(lo, hi, 400001)
    else:
        g = union_grid(np.linspace(lo, hi, 800001), np.linspace(P64.TC - 5.0, P64.TC + 5.0, 100001))
    return g[g > P64.Tamb]                                   # T = Tamb is v = 0, not in range


def grid_roots64(fun, grid, vals):
    roots = []
    for k in np.nonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]:
        roots.append(brentq(fun, grid[k], grid[k + 1], xtol=1e-12, rtol=4 * EPS64, maxiter=500))
    for k in np.nonzero(vals == 0.0)[0]:
        roots.append(float(grid[k]))
    return sorted(roots)


def tangency_scan(vals, scale, grid):
    """Smallest |vals|/scale at interior local minima of |vals| that are not sign changes."""
    a = np.abs(vals) / scale
    sc = np.sign(vals[:-1]) * np.sign(vals[1:]) < 0
    near = np.zeros_like(a, dtype=bool)
    near[:-1] |= sc
    near[1:] |= sc
    lm = np.nonzero((a[1:-1] <= a[:-2]) & (a[1:-1] <= a[2:]))[0] + 1
    lm = [k for k in lm if not near[k]]
    if not lm:
        return None
    k = min(lm, key=lambda j: a[j])
    return {"min_ratio": float(a[k]), "T_K": float(grid[k])}


# ============================================================================================
# Part 1. V2 Focus: Hopf locus at C = 100 pF across M*, R_L = 1 kOhm, Vin in [0.800, 2.200] V
# ============================================================================================
def focus(form, RL=RL_FOCUS, C=C_FOCUS):
    mRL, mC = mp.mpf(str(Decimal(str(RL)))), mp.mpf("1e-10")
    out = {"form": form, "RL_ohm": RL, "C_F": C, "pieces": [], "folds": [], "trace_zeros": [],
           "curve_samples": []}
    for name, met, lo, hi in branches(form):
        grid = branch_grid(form, lo, hi)
        cv = v2_curve64(grid, RL, C, form, met)
        trf = lambda t: float(v2_curve64(t, RL, C, form, met)["tr"])
        detf = lambda t: float(v2_curve64(t, RL, C, form, met)["det"])
        tr_roots = grid_roots64(trf, grid, cv["tr"])
        det_roots = grid_roots64(detf, grid, cv["det"])
        tr_roots = [t for t in tr_roots if t > lo and not (form == "A" and t == P64.TC)]
        det_roots = [t for t in det_roots if t > lo and not (form == "A" and t == P64.TC)]
        piece = {"piece": name, "metallic": met, "T_lo_K": float(grid[0]), "T_hi_K": float(grid[-1]),
                 "grid_points": int(grid.size),
                 "Vin_at_T_lo_V": float(cv["Vin"][0]), "Vin_at_T_hi_V": float(cv["Vin"][-1]),
                 "tr_tangency": tangency_scan(cv["tr"], cv["trscale"], grid),
                 "det_tangency": tangency_scan(cv["det"], cv["detscale"], grid)}
        # consistency: fold <=> det = 0, so sign(dVin/dT) must equal sign(det) along the curve
        dv = np.diff(cv["Vin"])
        dmid = 0.5 * (cv["det"][:-1] + cv["det"][1:])
        ok = (np.abs(dmid) > 1e-6 * np.max(np.abs(cv["det"])))
        piece["dVin_dT_sign_vs_det_sign_mismatches"] = int(np.sum((np.sign(dv) != np.sign(dmid)) & ok & (dv != 0)))
        out["pieces"].append(piece)
        mlo, mhi = mp_lohi(form, met)
        for t in det_roots:
            fun = lambda T: m_det_curve_v2(T, mRL, mC, form, met)
            a, b = mp_bracket(fun, t, mlo, mhi)
            Tm = mp_bisect(fun, a, b)
            out["folds"].append({"piece": name, "metallic": met, "T_fold_K_f64": t, "T_fold_K_mp": Tm,
                                 "Vin_fold_V_mp": m_vin_eq_v2(Tm, mRL, form, met)})
        for t in tr_roots:
            c1 = v2_curve64(t, RL, C, form, met)
            out["trace_zeros"].append({"piece": name, "metallic": met, "T_K_f64": t,
                                       "Vin_V_f64": float(c1["Vin"]), "det_f64": float(c1["det"])})
        idx = np.arange(0, grid.size, 200)
        for k in idx:
            out["curve_samples"].append((name, float(grid[k]), float(cv["Vin"][k]), float(cv["tr"][k]),
                                         float(cv["det"][k]), float(cv["J22"][k])))
    # mp refinement of every trace zero; is_hopf decided by det at the mp-refined root
    for z in out["trace_zeros"]:
        met = z["metallic"]
        lo, hi = mp_lohi(form, met)
        fun = lambda T: m_tr_curve_v2(T, mRL, mC, form, met)
        a, b = mp_bracket(fun, z["T_K_f64"], lo, hi)
        Th = mp_bisect(fun, a, b)
        Vh_node = m_NT_v2(Th, form, met)
        Vh = m_vin_eq_v2(Th, mRL, form, met)
        q = m_J_v2(Vh_node, Th, mRL, mC, form, met)
        det = q["det"]
        dtr_dT = mp.diff(lambda T: m_tr_curve_v2(T, mRL, mC, form, met), Th)
        dVin_dT = mp.diff(lambda T: m_vin_eq_v2(T, mRL, form, met), Th)
        z.update({"T_K_mp": Th, "V_node_V_mp": Vh_node, "Vin_V_mp": Vh, "det_mp": det, "J22_mp": q["J22"],
                  "C_H_check_F": (1 / mRL + q["Y"]) / q["J22"],
                  "in_range": bool(mp.mpf(str(VIN_LO)) <= Vh <= mp.mpf(str(VIN_HI))),
                  "det_positive": bool(det > 0),
                  "dtr_dVin_per_sV": dtr_dT / dVin_dT, "dRe_lambda_dVin_per_sV": dtr_dT / dVin_dT / 2,
                  "dtr_dT": dtr_dT, "dVin_dT": dVin_dT,
                  "abs_TC_distance_K": abs(Th - M.TC),
                  "flag_within_1e-5K_of_TC": bool(abs(Th - M.TC) < mp.mpf("1e-5"))})
        if det > 0:
            w = mp.sqrt(det)
            z.update({"omega_H_rad_s": w, "f_H_Hz": w / (2 * mp.pi)})
            # independent re-check: re-solve the V2 equilibrium at Vin_H (terminal-voltage residual,
            # Illinois) and evaluate tr, det from the state (analytic and numerical-derivative J)
            fun2 = lambda T: m_R_v2(T, Vh, mRL, form, met)
            a2, b2 = mp_bracket(fun2, Th, lo, hi)
            T2 = mp_illinois(fun2, a2, b2)
            V2n = m_NV_v2(T2, Vh, mRL)
            q2 = m_J_v2(V2n, T2, mRL, mC, form, met)
            qn = m_J_v2_num(V2n, T2, Vh, mRL, mC, form, met)
            trn = qn["J11"] + qn["J22"]
            detn = qn["J11"] * qn["J22"] - qn["J12"] * qn["J21"]
            z.update({"recheck_T_K": T2, "recheck_rel_T": rel_err(T2, Th),
                      "recheck_abs_tr_over_sqrt_det": abs(q2["tr"]) / mp.sqrt(q2["det"]),
                      "recheck_numdiff_abs_tr_over_sqrt_det": abs(trn) / mp.sqrt(detn),
                      "recheck_numdiff_vs_analytic_max_rel":
                          max(rel_err(qn[k], q2[k]) for k in ("J11", "J12", "J21", "J22")),
                      "recheck_E605_condition_1e-9": bool(abs(q2["tr"]) / mp.sqrt(q2["det"]) < mp.mpf("1e-9"))})
        z["is_hopf"] = bool(z["in_range"] and z["det_positive"])
    cuts = sorted([fd["T_fold_K_mp"] for fd in out["folds"]])
    for z in out["trace_zeros"]:
        z["segment"] = segment_label(form, z["T_K_mp"], z["metallic"], cuts)
        z["side_of_TC"] = "T<TC" if z["T_K_mp"] < M.TC else "T>TC"
        z["det_margin_to_nearest_fold_K"] = min((abs(z["T_K_mp"] - c) for c in cuts), default=None)
    out["segments"] = segment_table(form, cuts, mRL)
    return out


def segment_label(form, T, met, cuts):
    k = sum(1 for c in cuts if c < T)
    if form == "A":
        return f"A-{'met' if met else 'ins'}-seg{k}"
    return f"B-seg{k}"


def segment_table(form, cuts, mRL):
    rows = []
    if form == "A":
        pieces = [("A-ins", False, M.Tamb, M.TC), ("A-met", True, M.TC, mp.mpf(T_HI))]
    else:
        pieces = [("B", None, M.Tamb, mp.mpf(T_HI))]
    for name, met, lo, hi in pieces:
        edges = [lo] + [c for c in cuts if lo < c < hi] + [hi]
        for i in range(len(edges) - 1):
            a, b = edges[i], edges[i + 1]
            mid = (a + b) / 2
            k = sum(1 for c in cuts if c < mid)
            lab = f"{name}-seg{k}" if form == "A" else f"B-seg{k}"
            rows.append({"segment": lab, "metallic": met, "T_lo_K": a, "T_hi_K": b,
                         "Vin_lo_V": m_vin_eq_v2(a, mRL, form, met) if a > M.Tamb else mp.mpf(0),
                         "Vin_hi_V": m_vin_eq_v2(b, mRL, form, met),
                         "det_sign": int(mp.sign(m_det_curve_v2(mid, mRL, mp.mpf("1e-10"), form, met)))})
    return rows


def v2_eq_on_segment(Vin, RL, form, met, Tlo, Thi):
    """Route 1 equilibrium on one segment: brentq on the model's V2 residual (nbo2, R_e = 300 Ohm)."""
    cell = nbo2.Cell(Vin=Vin, RL=RL, C=C_FOCUS)

    def rfun(T):
        NFEV["f64_route1_residual"] += 1
        return float(nbo2.cell_equilibrium_residual(T, cell, form, P64, met))
    lo_ = Tlo + (0.0 if Tlo > P64.Tamb else 1e-9)
    ra, rb = rfun(lo_), rfun(Thi)
    if ra == 0.0:
        return lo_
    if rb == 0.0:
        return Thi
    if ra * rb > 0:
        return None
    return brentq(rfun, lo_, Thi, xtol=1e-12, rtol=4 * EPS64, maxiter=500)


def v2_trace_at(Vin, RL, form, met, Tlo, Thi):
    T = v2_eq_on_segment(Vin, RL, form, met, Tlo, Thi)
    if T is None:
        return None, None
    cell = nbo2.Cell(Vin=Vin, RL=RL, C=C_FOCUS)
    V = float(nbo2.cell_V_of_T(T, cell, P64))
    NJEV["f64_route1_cell_jacobian"] += 1
    J = nbo2.cell_jacobian(V, T, cell, form, P64, met)
    return float(np.trace(J)), (T, V, J)


def vin_route(form, fz, RL=RL_FOCUS):
    """Spec E6.03 Focus method: brentq on the trace in Vin (xtol 1e-10 V), per fold-delimited
    segment, equilibria from route 1 (the primary V2 model code nbo2, R_e = 300 Ohm).  Grid: every
    multiple of 1 mV inside the segment's Vin range within [0.800, 2.200] V, plus a refinement
    near each segment end (uniform 1e-5 V over the last 1 mV, and geometric offsets 1e-9..1e-3 V),
    because a 1 mV grid cannot hold a trace zero that lies within 1 mV of a fold on both sides."""
    vlo, vhi = float(VIN_LO), float(VIN_HI)
    segs = []
    for sg in fz["segments"]:
        a, b = f(sg["Vin_lo_V"]), f(sg["Vin_hi_V"])
        segs.append(dict(sg, vmin=min(a, b), vmax=max(a, b), Tlo=f(sg["T_lo_K"]), Thi=f(sg["T_hi_K"])))
    hopf, seg_info = [], []
    for sg in segs:
        lo_v, hi_v = max(sg["vmin"], vlo), min(sg["vmax"], vhi)
        if lo_v >= hi_v:
            seg_info.append({"segment": sg["segment"], "in_range": False})
            continue
        pts = set()
        k0 = int(math.ceil(round(lo_v * 1000, 9)))
        k1 = int(math.floor(round(hi_v * 1000, 9)))
        for k in range(k0, k1 + 1):
            pts.add(k / 1000.0)
        offs = [10.0 ** e for e in np.arange(-9.0, -2.99, 0.5)] + [1e-5 * j for j in range(1, 101)]
        for end in (sg["vmin"], sg["vmax"]):
            for d in offs:
                for x in (end + d, end - d):
                    if sg["vmin"] < x < sg["vmax"] and vlo <= x <= vhi:
                        pts.add(x)
        for edge in (vlo, vhi):
            if sg["vmin"] < edge < sg["vmax"]:
                pts.add(edge)
        vs = sorted(pts)
        trs = []
        for v in vs:
            t, _ = v2_trace_at(v, RL, form, sg["metallic"], sg["Tlo"], sg["Thi"])
            trs.append(t)
        n_none = sum(1 for t in trs if t is None)
        seg_info.append({"segment": sg["segment"], "in_range": True, "n_Vin_points": len(vs),
                         "n_points_without_equilibrium_on_segment": n_none,
                         "Vin_span_V": [lo_v, hi_v], "det_sign": sg["det_sign"]})
        for (a, ta), (b, tb) in zip(zip(vs[:-1], trs[:-1]), zip(vs[1:], trs[1:])):
            if ta is None or tb is None or ta * tb >= 0:
                continue
            g_ = lambda Vin: v2_trace_at(Vin, RL, form, sg["metallic"], sg["Tlo"], sg["Thi"])[0]
            vh = brentq(g_, a, b, xtol=1e-10, rtol=4 * EPS64, maxiter=500)
            _, (T, V, J) = v2_trace_at(vh, RL, form, sg["metallic"], sg["Tlo"], sg["Thi"])
            hopf.append({"segment": sg["segment"], "Vin_H_V": vh, "T_K": T, "V_node_V": V,
                         "det": float(np.linalg.det(J)), "is_hopf": bool(np.linalg.det(J) > 0),
                         "bracket_V": [a, b]})
    # equilibrium-count histogram on the 1 mV grid with the full model enumerator (cross-check of
    # the segment bookkeeping: count must equal the number of segments whose Vin range holds Vin)
    vins = [float(Decimal("0.800") + Decimal("0.001") * i) for i in range(1401)]
    n_eq, mism = [], []
    for Vin in vins:
        eqs = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=RL, C=C_FOCUS), form, P64, T_hi=T_HI)
        NJEV["f64_route1_cell_jacobian"] += len(eqs)
        n_eq.append(len(eqs))
        n_seg = sum(1 for sg in segs if sg["vmin"] < Vin < sg["vmax"])
        if n_seg != len(eqs):
            mism.append({"Vin_V": Vin, "n_cell_equilibria": len(eqs), "n_segments_holding_Vin": n_seg})
    return {"form": form, "grid": "1 mV per segment plus end refinement", "segments": seg_info,
            "equilibrium_count_histogram_1mV": {str(k): n_eq.count(k) for k in sorted(set(n_eq))},
            "count_vs_segment_mismatches": mism,
            "trace_zeros_vin_route": hopf}


# ============================================================================================
# Part 2. Pilot equilibria of V2: C_H, identities (i), (ii), (v) [+ v-V2 extra]
# ============================================================================================
def grid_for(form, lo, hi):
    if form == "A":
        return np.linspace(lo, hi, 20001)
    return union_grid(np.linspace(lo, hi, 20001), np.linspace(P64.TC - 2.0, P64.TC + 2.0, 2001))


def v2_equilibria_route2(Vin, RL, form):
    """This file's own V2 enumeration: terminal-voltage residual on >= 20001 points per branch
    (+2001 on [TC-2, TC+2] for Form B) [S6 §5.2], brentq xtol 1e-12 K."""
    out = []
    for name, met, lo, hi in branches(form):
        grid = grid_for(form, lo, hi)

        def R(T, met=met):
            T = np.asarray(T, dtype=float)
            NFEV["f64_route2_residual"] += int(T.size)
            g_ = nbo2.G(T, P64)
            V = Vin * (1.0 + RE * g_) / (1.0 + (RL + RE) * g_)
            return g_ * V * V / (1.0 + RE * g_) ** 2 - (T - P64.Tamb) / nbo2.Rth(T, form, P64, met)
        for r in grid_roots64(lambda t: float(R(t)), grid, R(grid)):
            if r <= P64.Tamb:
                continue
            if form == "A" and ((met and r <= P64.TC) or ((not met) and r > P64.TC)):
                continue
            out.append((r, met))
    return sorted(out)


def ac_equilibria_count(Vin, Rs, form):
    """AC enumeration (core-voltage residual) on the same grids, for the count side of item (i)."""
    n = []
    for name, met, lo, hi in branches(form):
        grid = grid_for(form, lo, hi)

        def R(T, met=met):
            T = np.asarray(T, dtype=float)
            NFEV["f64_ac_residual"] += int(T.size)
            g_ = nbo2.G(T, P64)
            v = Vin / (1.0 + Rs * g_)
            return g_ * v * v - (T - P64.Tamb) / nbo2.Rth(T, form, P64, met)
        for r in grid_roots64(lambda t: float(R(t)), grid, R(grid)):
            if r <= P64.Tamb:
                continue
            if form == "A" and ((met and r <= P64.TC) or ((not met) and r > P64.TC)):
                continue
            n.append((r, met))
    return sorted(n)


def classify_CH_v2(J11, J22, det, C):
    """V2 rule (spec §3.2): det < 0 saddle for every C; J22 <= 0 with det > 0 stable for every C;
    J22 > 0 with det > 0: C_H = (1/RL + Y)/J22 = -J11*C/J22, unstable for C > C_H."""
    if det < 0:
        return "saddle for every C (det J < 0)", None
    if det == 0:
        return "degenerate (det J = 0)", None
    if J22 <= 0:
        return "stable for every C (J22 <= 0, det J > 0)", None
    return "C_H", -J11 * C / J22


def type_at_C(tr, det):
    if det < 0:
        return "saddle"
    disc = tr * tr - 4 * det
    st = "stable" if tr < 0 else ("unstable" if tr > 0 else "centre (tr = 0)")
    return f"{st} {'focus' if disc < 0 else 'node'}"


def identity_v_rows(Tac, vac, TV2, VV2, met, loc, scope, J22_f64_route1_v2):
    """(v) as declared: closed form [gamma (T*-Tamb)/T*^2 - 1]/(Rth Cth) vs the core Jacobian entry
    J22 = b11 at (v*, T*) [(a) mp.diff of the core dT/dt at fixed v*, (b) analytic b11 entry].
    (v-V2) EXTRA of this code (the spec gives no V2 form of (v)): V2's own J22 closed form
    [gamma (T*-Tamb)/T*^2 (1 - Re G)/(1 + Re G) - 1]/(Rth Cth) vs the V2 Jacobian entry at (V*, T*)
    [(a) mp.diff of the V2 dT/dt at fixed V*, (b) analytic spec §3.2 J22]."""
    R = mRth(Tac, "A", met)
    closed = (M.gamma * (Tac - M.Tamb) / Tac ** 2 - 1) / (R * M.Cth)
    num = mp.diff(lambda T: (mG(T) * vac * vac - (T - M.Tamb) / mRth(T, "A", met)) / M.Cth, Tac)
    an = (vac * vac * mGp(Tac) - 1 / R) / M.Cth
    T64 = float(Tac)
    R64 = float(nbo2.Rth(T64, "A", P64, met))
    closed64 = (P64.gamma * (T64 - P64.Tamb) / T64 ** 2 - 1.0) / (R64 * P64.Cth)
    v64 = float(vac)
    b11_64 = float(nbo2.small_signal_core(v64, T64, "A", P64, met)["b11"])
    rows = [{"item": "v", "form": "A", "where": loc, "scope": scope, "variant": "closed vs mp.diff core d(dT/dt)/dT at fixed v*",
             "rel_mp": rel_err(closed, num), "rel_f64": abs(closed64 - b11_64) / abs(b11_64)},
            {"item": "v", "form": "A", "where": loc, "scope": scope, "variant": "closed vs analytic core b11 entry",
             "rel_mp": rel_err(closed, an), "rel_f64": abs(closed64 - b11_64) / abs(b11_64)}]
    # ---- extra (v-V2)
    g_ = mG(TV2)
    R2 = mRth(TV2, "A", met)
    closed_v2 = (M.gamma * (TV2 - M.Tamb) / TV2 ** 2 * (1 - M.Re * g_) / (1 + M.Re * g_) - 1) / (R2 * M.Cth)
    num_v2 = mp.diff(lambda T: (mG(T) * VV2 * VV2 / (1 + M.Re * mG(T)) ** 2 - (T - M.Tamb) / mRth(T, "A", met)) / M.Cth, TV2)
    an_v2 = m_J_v2(VV2, TV2, mp.mpf(1), mp.mpf(1), "A", met)["J22"]
    T264 = float(TV2)
    g64 = float(nbo2.G(T264, P64))
    R264 = float(nbo2.Rth(T264, "A", P64, met))
    closed_v2_64 = (P64.gamma * (T264 - P64.Tamb) / T264 ** 2 * (1 - RE * g64) / (1 + RE * g64) - 1.0) / (R264 * P64.Cth)
    rows += [{"item": "v-V2 (extra)", "form": "A", "where": loc, "scope": scope,
              "variant": "V2 closed vs mp.diff V2 d(dT/dt)/dT at fixed V*",
              "rel_mp": rel_err(closed_v2, num_v2), "rel_f64": abs(closed_v2_64 - J22_f64_route1_v2) / abs(J22_f64_route1_v2)},
             {"item": "v-V2 (extra)", "form": "A", "where": loc, "scope": scope,
              "variant": "V2 closed vs analytic V2 J22 entry (spec §3.2)",
              "rel_mp": rel_err(closed_v2, an_v2), "rel_f64": abs(closed_v2_64 - J22_f64_route1_v2) / abs(J22_f64_route1_v2)},
             {"item": "info: AC closed (v) vs V2 J22", "form": "A", "where": loc, "scope": scope,
              "variant": "declared (v) closed form against V2's own J22 (expected to differ; not an identity)",
              "rel_mp": rel_err(closed, an_v2), "rel_f64": ""}]
    return rows


def pilot():
    rows, idrows = [], []
    mC = mp.mpf("1e-10")
    for form in FORMS:
        for RLd in PILOT_RL:
            RL = float(RLd)
            Rs = RL + RE
            mRL = mp.mpf(str(RLd))
            mRs = mRL + M.Re
            for Vd in PILOT_VIN:
                Vin = float(Vd)
                mVin = mp.mpf(str(Vd))
                r1 = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=RL, C=PILOT_C), form, P64, T_hi=T_HI)
                NJEV["f64_route1_cell_jacobian"] += len(r1)
                r2 = v2_equilibria_route2(Vin, RL, form)
                rac = ac_equilibria_count(Vin, Rs, form)
                counts = (len(r1), len(r2), len(rac))
                if len(set(counts)) != 1:
                    raise RuntimeError(f"equilibrium count mismatch {form} RL={RL} Vin={Vin}: {counts}")
                for i, (e1, (t2, met2), (tac64, metac)) in enumerate(zip(r1, r2, rac)):
                    met = e1["metallic"]
                    assert met == met2 == metac
                    T1, V1 = e1["T_K"], e1["V_V"]
                    J1 = e1["J"]
                    J2 = np.array(v2_J64(V1, T1, RL, PILOT_C, form, met), dtype=float).reshape(2, 2)
                    jdev = float(np.max(np.abs(J1 - J2) / np.maximum(np.abs(J2), 1e-300)))
                    # float64 identities (not binding): route-2 V2 root t2 vs AC root tac64
                    i64 = abs(tac64 - t2) / t2
                    g2_ = float(nbo2.G(t2, P64))
                    VV2_64 = Vin * (1 + RE * g2_) / (1 + Rs * g2_)
                    vac64 = Vin / (1.0 + Rs * float(nbo2.G(tac64, P64)))
                    ii64 = abs(VV2_64 / (1 + RE * g2_) - vac64) / abs(vac64)
                    # mp: V2 root by Illinois on the terminal-voltage residual; AC root by bisection on
                    # the core-voltage residual
                    lo, hi = mp_lohi(form, met)
                    fv = lambda T: m_R_v2(T, mVin, mRL, form, met)
                    a, b = mp_bracket(fv, T1, lo, hi)
                    Tv2 = mp_illinois(fv, a, b)
                    fa = lambda T: m_R_ac(T, mVin, mRs, form, met)
                    a, b = mp_bracket(fa, tac64, lo, hi)
                    Tac = mp_bisect(fa, a, b)
                    vac = mVin / (1 + mRs * mG(Tac))
                    VV2 = m_NV_v2(Tv2, mVin, mRL)
                    e_i = rel_err(Tac, Tv2)
                    e_ii = rel_err(VV2 / (1 + M.Re * mG(Tv2)), vac)
                    q = m_J_v2(VV2, Tv2, mRL, mC, form, met)
                    qn = m_J_v2_num(VV2, Tv2, mVin, mRL, mC, form, met)
                    jdev_mp = max(rel_err(qn[k], q[k]) for k in ("J11", "J12", "J21", "J22"))
                    cls, CH = classify_CH_v2(q["J11"], q["J22"], q["det"], mC)
                    cls64, CH64 = classify_CH_v2(J1[0, 0], J1[1, 1], float(np.linalg.det(J1)), PILOT_C)
                    row = {"form": form, "RL_ohm": RL, "Vin_V": str(Vd), "eq_index": i,
                           "branch": e1["branch"], "metallic": met,
                           "T_K_mp": s(Tv2), "V_node_V_mp": s(VV2), "v_core_V_mp": s(VV2 / (1 + M.Re * mG(Tv2))),
                           "T_K_f64": T1, "V_node_V_f64": V1,
                           "abs_T_minus_TC_K": s(abs(Tv2 - M.TC), 6),
                           "flag_formA_within_1e-5K_of_TC": bool(form == "A" and abs(Tv2 - M.TC) < mp.mpf("1e-5")),
                           "J11_per_s_mp_100pF": s(q["J11"], 20), "J22_per_s_mp": s(q["J22"], 20),
                           "det_sign_mp": int(mp.sign(q["det"])),
                           "tr_J_at_100pF_mp": s(q["tr"], 20), "det_J_at_100pF_mp": s(q["det"], 20),
                           "type_at_100pF": type_at_C(q["tr"], q["det"]),
                           "class": cls, "C_H_F_mp": s(CH, 20) if CH is not None else "",
                           "C_H_F_f64": CH64 if CH64 is not None else "",
                           "class_f64": cls64, "class_agree_mp_f64": cls == cls64,
                           "C_H_rel_mp_vs_f64": (f(rel_err(CH64, CH)) if CH is not None and CH64 is not None else ""),
                           "100pF_exceeds_C_H": bool(CH is not None and mC > CH),
                           "route1_vs_route2_J_max_rel_dev_f64": jdev,
                           "mp_analytic_vs_numdiff_J_max_rel": f(jdev_mp),
                           "T_AC_K_mp": s(Tac)}
                    rows.append(row)
                    loc = f"{form} RL={RL:g} Vin={Vd} eq{i}"
                    idrows.append({"item": "i", "form": form, "where": loc, "scope": "pilot",
                                   "rel_mp": e_i, "rel_f64": i64})
                    idrows.append({"item": "ii", "form": form, "where": loc, "scope": "pilot",
                                   "rel_mp": e_ii, "rel_f64": ii64})
                    if form == "A" and Tv2 != M.TC:
                        idrows += identity_v_rows(Tac, vac, Tv2, VV2, met, loc, "pilot", J1[1, 1])
    return rows, idrows


# ============================================================================================
# Part 3. Identity (iii): Vin* between AC and V2; (iv): F11 C_H = a12/b11 vs Ccr (core only)
# ============================================================================================
def identity_iii():
    rows = []
    gTC = mG(M.TC)
    for RLd in PILOT_RL:
        mRL = mp.mpf(str(RLd))
        mRs = mRL + M.Re
        for side, Rth_ in (("TC+ (metallic, N_V(TC)=N_T(TC+), Vin*)", M.Rmet),
                           ("TC- (insulating, N_V(TC)=N_T(TC-), upper threshold)", M.Rins)):
            NT = (1 + M.Re * gTC) * mp.sqrt((M.TC - M.Tamb) / (Rth_ * gTC))       # §3.7 V2 terminal form
            v2 = mp_bisect(lambda Vin: m_NV_v2(M.TC, Vin, mRL) - NT, mp.mpf("0.1"), mp.mpf("20"))
            ac = (1 + mRs * gTC) * mp.sqrt((M.TC - M.Tamb) / (Rth_ * gTC))        # §3.7a closed form
            g64 = float(nbo2.G(P64.TC, P64))
            R64 = P64.Rmet if Rth_ == M.Rmet else P64.Rins
            Rs64 = float(RLd) + RE
            ac64 = (1 + Rs64 * g64) * math.sqrt((P64.TC - P64.Tamb) / (R64 * g64))
            NT64 = (1 + RE * g64) * math.sqrt((P64.TC - P64.Tamb) / (R64 * g64))
            v264 = brentq(lambda Vin: Vin * (1 + RE * g64) / (1 + (float(RLd) + RE) * g64) - NT64, 0.1, 20.0,
                          xtol=1e-15, rtol=4 * EPS64)
            rows.append({"item": "iii", "form": "A", "where": f"RL={RLd} {side}", "scope": "pilot RL",
                         "rel_mp": rel_err(v2, ac), "rel_f64": abs(v264 - ac64) / ac64,
                         "Vin_V_mp": s(v2), "Vin_V_f64": v264})
    return rows


def identity_iii_formB():
    """Form B analogue of Vin* (spec E6.06: 'the analogous saddle-node voltage from E6.03'): the fold
    voltages.  V2 side (primary here): det J_V2 = 0 along the V2 curve (analytic spec §3.2 entries,
    bisection).  AC side: c0 - b11/Rs = 0 along the AC curve (Illinois).  Third, also reported: the
    stationary point of Vin_eq,V2(T) by a numerical derivative.  Scope: this code's stricter reading
    of 'Forms A and B' (the declared Form A item is identity_iii)."""
    rows = []
    for RLd in PILOT_RL:
        RL = float(RLd)
        mRL = mp.mpf(str(RLd))
        mRs = mRL + M.Re
        grid = np.linspace(P64.TC - 5.0, P64.TC + 5.0, 200001)
        cv = v2_curve64(grid, RL, PILOT_C, "B", None)
        roots = grid_roots64(lambda t: float(v2_curve64(t, RL, PILOT_C, "B", None)["det"]), grid, cv["det"])
        for k, t in enumerate(roots):
            fv = lambda T: m_det_curve_v2(T, mRL, mp.mpf("1e-10"), "B")
            a, b = mp_bracket(fv, t)
            Tv2 = mp_bisect(fv, a, b)
            vin_v2 = m_vin_eq_v2(Tv2, mRL, "B")
            fa = lambda T: m_det_curve_ac(T, mRs, "B")
            a, b = mp_bracket(fa, t)
            Tac = mp_illinois(fa, a, b)
            g_ = mG(Tac)
            vin_ac = (1 + mRs * g_) * m_vdc(Tac, "B")
            dfun = lambda T: mp.diff(lambda x: m_vin_eq_v2(x, mRL, "B"), T)
            a, b = mp_bracket(dfun, t)
            Td = mp_illinois(dfun, a, b, rel=mp.mpf("1e-40"))
            rows.append({"item": "iii", "form": "B", "where": f"RL={RLd} fold {k} (T={float(Tv2):.6f} K)",
                         "scope": "pilot RL, Form B saddle-node analogue", "rel_mp": rel_err(vin_v2, vin_ac),
                         "rel_f64": "", "Vin_V_mp": s(vin_v2), "Vin_V_f64": float(cv["Vin"][np.argmin(np.abs(grid - t))]),
                         "T_fold_V2_K": s(Tv2), "T_fold_AC_K": s(Tac),
                         "T_fold_dVin_dT_zero_K": s(Td), "rel_T_V2_vs_dVin_dT_zero": s(rel_err(Tv2, Td), 6)})
    return rows


def identity_iv():
    rows, f11 = [], {}
    I0 = mp.mpf(I0_F11)
    for form in FORMS:
        met = None
        fq = lambda T: I0 * I0 / mG(T) - (T - M.Tamb) / mRth(T, form)
        grid = np.linspace(300.0 + 1e-9, 2000.0, 200001)
        if form == "B":
            grid = union_grid(grid, np.linspace(P64.TC - 2, P64.TC + 2, 2001))
        fq64 = lambda T: 0.34e-3 ** 2 / nbo2.G(T, P64) - (np.asarray(T) - P64.Tamb) / nbo2.Rth(T, form, P64)
        roots = grid_roots64(lambda t: float(fq64(t)), grid, fq64(grid))
        if len(roots) != 1:
            raise RuntimeError(f"F11 Qgamma: expected one root, got {roots}")
        a, b = mp_bracket(fq, roots[0])
        T = mp_bisect(fq, a, b)
        v = I0 / mG(T)
        q = m_core(v, T, form, met)
        a12, b11, c0 = q["a12"], q["b11"], q["c0"]
        R1 = -b11 / c0                                  # Eq. (47)
        R2 = (c0 + a12 * b11) / (a12 * c0)              # Eq. (48), literal numerator, C(Q) read as c0(Q)
        L = (c0 + a12 * b11) / c0 ** 2                  # Eq. (49), literal numerator
        Ccr = -L / (R1 * R2)                            # Eqs. (60)-(61)
        CH = a12 / b11                                  # §3.0 / §3.2a with 1/Rs = 0
        q64 = nbo2.small_signal_core(0.34e-3 / float(nbo2.G(roots[0], P64)), roots[0], form, P64)
        Ccr64 = -q64["L_literal_H"] / (q64["R1_ohm"] * q64["R2_literal_ohm"])
        CH64 = q64["a12"] / q64["b11"]
        rows.append({"item": "iv", "form": form, "where": "F11 Qgamma (I0 = 0.34 mA), core only", "scope": "Qgamma",
                     "rel_mp": rel_err(CH, Ccr), "rel_f64": abs(CH64 - Ccr64) / abs(Ccr64)})
        f11[form] = {"T_K": s(T), "v_core_V": s(v), "C_H_F": s(CH, 20), "Ccr_F": s(Ccr, 20),
                     "R1_ohm": s(R1, 20), "R2_ohm": s(R2, 20), "L_H": s(L, 20), "b11_per_s": s(b11, 20),
                     "T_K_f64": roots[0], "C_H_F_f64": CH64, "Ccr_F_f64": Ccr64}
    return rows, f11


# ============================================================================================
# Part 4. 100 pF statement over [0.800, 2.200] V at R_L = 1 kOhm (V2), H_V2, grid ends
# ============================================================================================
def unstable_intervals(form, RL=RL_FOCUS, C=C_FOCUS):
    """Vin intervals (per piece) where a V2 equilibrium has det J > 0 and tr J > 0 at 100 pF
    (equivalently J22 > 0 and C_H < 100 pF)."""
    res = []
    for name, met, lo, hi in branches(form):
        grid = branch_grid(form, lo, hi)
        cv = v2_curve64(grid, RL, C, form, met)
        inr = (cv["Vin"] >= float(VIN_LO)) & (cv["Vin"] <= float(VIN_HI))
        mask = (cv["det"] > 0) & (cv["tr"] > 0) & inr
        tc_end = None
        if form == "A" and met is False and grid[-1] == P64.TC:
            mask[-1] = False
            tc_end = mask.size - 1
        if form == "A" and met is True and grid[0] == P64.TC:
            mask[0] = False
            tc_end = 0
        k, n = 0, mask.size
        while k < n:
            if not mask[k]:
                k += 1
                continue
            j = k
            while j + 1 < n and mask[j + 1]:
                j += 1
            ends = []
            for idx, nb in ((k, k - 1), (j, j + 1)):
                if nb < 0 or nb >= n:
                    ends.append({"T_K": float(grid[idx]), "Vin_V": float(cv["Vin"][idx]), "type": "piece end"})
                    continue
                if tc_end is not None and nb == tc_end:
                    c = v2_curve64(np.array([grid[nb]]), RL, C, form, met)
                    ends.append({"T_K": float(grid[nb]), "Vin_V": float(c["Vin"][0]),
                                 "type": "boundary equilibrium at T = TC; not an ordinary equilibrium"})
                    continue
                t0, t1 = sorted((float(grid[idx]), float(grid[nb])))
                c = v2_curve64(np.array([grid[nb]]), RL, C, form, met)
                if not (c["det"][0] > 0):
                    tt = brentq(lambda t: float(v2_curve64(t, RL, C, form, met)["det"]), t0, t1, xtol=1e-12)
                    typ = "fold (det J = 0)"
                elif not (c["tr"][0] > 0):
                    tt = brentq(lambda t: float(v2_curve64(t, RL, C, form, met)["tr"]), t0, t1, xtol=1e-12)
                    typ = "Hopf (tr J = 0)"
                else:
                    edge = float(VIN_LO) if c["Vin"][0] < float(VIN_LO) else float(VIN_HI)
                    tt = brentq(lambda t: float(v2_curve64(t, RL, C, form, met)["Vin"]) - edge, t0, t1, xtol=1e-12)
                    typ = f"range end {edge:.3f} V"
                ends.append({"T_K": tt, "Vin_V": float(v2_curve64(tt, RL, C, form, met)["Vin"]), "type": typ})
            # C_H range inside the interval (float64 diagnostic)
            sl = slice(k, j + 1)
            CH = -cv["J11"][sl] * C / cv["J22"][sl]
            res.append({"piece": name, "start": ends[0], "end": ends[1],
                        "C_H_min_F_in_interval": float(np.min(CH)), "T_at_C_H_min_K": float(grid[sl][np.argmin(CH)]),
                        "Vin_at_C_H_min_V": float(cv["Vin"][sl][np.argmin(CH)])})
            k = j + 1
    return res


def dr7(H):
    """A06.32 §5.10 (DR7), in exact decimal arithmetic (unchanged construction, applied to H_V2)."""
    out = {"H_V": [str(h) for h in H], "H_empty": len(H) == 0}
    if not H:
        out["stop"] = "H empty: no grid; DEC-NBO2-CIRCUIT row returns to Vasilis (A06.32, A06.19, A06.37 (b))"
        return out
    step5, step05 = Decimal("0.05"), Decimal("0.005")
    Hmin, Hmax = min(H), max(H)
    Lc, Uc = Hmin - step5, Hmax + step5
    L = min(Decimal("1.00"), Lc)
    U = max(Decimal("1.50"), Uc)
    adds_up, adds_dn = [], []
    if U > Decimal("1.50"):
        top = (U / step5).to_integral_value(ROUND_CEILING) * step5
        x = Decimal("1.55")
        while x <= top:
            adds_up.append(x)
            x += step5
    if L < Decimal("1.00"):
        bot = (L / step5).to_integral_value(ROUND_FLOOR) * step5
        x = Decimal("0.95")
        while x >= bot:
            adds_dn.append(x)
            x -= step5
    L0 = (L / step05).to_integral_value(ROUND_FLOOR) * step05
    U0 = (U / step05).to_integral_value(ROUND_CEILING) * step05
    glo, ghi = min(Decimal("1.00"), L0), max(Decimal("1.55"), U0)
    npts = int((ghi - glo) / step05) + 1

    def margins(x):
        r = {}
        for st in (step05, step5):
            q = x / st
            r[f"dist_to_nearest_multiple_of_{st}_V"] = str(abs(q - q.to_integral_value()) * st)
        return r
    out.update({
        "H_min_V": str(Hmin), "H_max_V": str(Hmax),
        "H_min_minus_0.05_V": str(Lc), "H_max_plus_0.05_V": str(Uc),
        "L_V": str(L), "U_V": str(U),
        "L_branch": "1.00 V (H_min - 0.05 >= 1.00)" if L == Decimal("1.00") else "H_min - 0.05",
        "U_branch": "1.50 V (H_max + 0.05 <= 1.50)" if U == Decimal("1.50") else "H_max + 0.05",
        "margin_H_min_minus_0.05_to_1.00_V": str(Lc - Decimal("1.00")),
        "margin_H_max_plus_0.05_to_1.50_V": str(Uc - Decimal("1.50")),
        "U_margins": margins(U), "L_margins": margins(L),
        "pilot_added_up_V": [str(x) for x in adds_up], "pilot_added_down_V": [str(x) for x in adds_dn],
        "n_add": len(adds_up) + len(adds_dn),
        "pilot_list_V": sorted(E606_LISTED + [str(x) for x in adds_up + adds_dn], key=Decimal),
        "L0_V": str(L0), "U0_V": str(U0), "full_grid_V": [str(glo), str(ghi)], "full_grid_step_V": "0.005",
        "full_grid_points": npts,
        "R06_minimal_runs_4x(20+n_add)": 4 * (20 + len(adds_up) + len(adds_dn)),
    })
    return out


# ============================================================================================
# Part 5. Test-vector cross-check of the V2 implementation (testvec_nbo2.csv groups G7, G11)
# ============================================================================================
def testvec_check():
    """G7_cell_rhs and G11_cell_equilibria are the V2 groups (A06.24: 'G7, G8 and G11 stay the V2
    groups').  Route 1: the model code nbo2 (R_e = 300 Ohm).  Route 2: this file's mpmath V2
    transcription (RHS at the given state; equilibria re-solved in mpmath, analytic J)."""
    rows = []
    path = ROOT / "specs" / "testvec_nbo2.csv"
    with open(path, newline="") as fh:
        rd = list(csv.DictReader(fh))
    eq_cache = {}
    for r in rd:
        grp = r["group"]
        if grp not in ("G7_cell_rhs", "G11_cell_equilibria"):
            continue
        ref = float(r["value"])
        rt, at = float(r["rel_tol"] or 0), float(r["abs_tol"] or 0)
        form = r["rth_form"] or "A"
        if r["Re_ohm"] != "300":
            raise RuntimeError(f"unexpected Re in V2 group row {r['id']}")
        Vin, RL, C = float(r["Vin_V"]), float(r["RL_ohm"]), float(r["C_F"])
        if grp == "G7_cell_rhs":
            V, T = float(r["V1_V"]), float(r["T1_K"])
            dv1, dT1 = nbo2.cell_rhs(V, T, nbo2.Cell(Vin=Vin, RL=RL, C=C), form, P64)
            dv2, dT2 = m_rhs_v2(mp.mpf(r["V1_V"]), mp.mpf(r["T1_K"]), mp.mpf(r["Vin_V"]), mp.mpf(r["RL_ohm"]),
                                mp.mpf(r["C_F"]), form, None)
            mine = (float(dv1), float(dv2)) if r["quantity"].startswith("dVc/dt") else (float(dT1), float(dT2))
        else:
            key = (form, r["Vin_V"], r["RL_ohm"], r["C_F"])
            if key not in eq_cache:
                e1 = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=RL, C=C), form, P64, T_hi=T_HI)
                mVin, mRL, mC = mp.mpf(r["Vin_V"]), mp.mpf(r["RL_ohm"]), mp.mpf(r["C_F"])
                e2 = []
                for e in e1:
                    met = e["metallic"]
                    lo, hi = mp_lohi(form, met) if form != "C" else (M.Tamb, mp.mpf(T_HI))
                    fv = lambda T: m_R_v2(T, mVin, mRL, form, met)
                    a, b = mp_bracket(fv, e["T_K"], lo, hi)
                    Tm = mp_illinois(fv, a, b)
                    Vm = m_NV_v2(Tm, mVin, mRL)
                    q = m_J_v2(Vm, Tm, mRL, mC, form, met)
                    e2.append({"T_K": Tm, "V_V": Vm, "trace": q["tr"], "det": q["det"]})
                eq_cache[key] = (e1, e2)
            e1, e2 = eq_cache[key]
            qn = r["quantity"]
            k = int(qn.split("[")[1].split("]")[0])
            a_, b_ = e1[k], e2[k]
            if qn.startswith("T_eq"):
                mine = (a_["T_K"], float(b_["T_K"]))
            elif qn.startswith("Vc_eq"):
                mine = (a_["V_V"], float(b_["V_V"]))
            elif qn.startswith("trace"):
                mine = (a_["trace"], float(b_["trace"]))
            else:
                mine = (a_["det"], float(b_["det"]))
        tol = max(rt * abs(ref), at)
        ok = all(abs(m - ref) <= tol for m in mine)
        rows.append({"id": r["id"], "group": grp, "quantity": r["quantity"], "form": r["rth_form"],
                     "ref": ref, "route1_model_f64": mine[0], "route2_mp": mine[1],
                     "abs_dev_max": max(abs(m - ref) for m in mine), "tol": tol, "pass": ok})
    return rows


# ============================================================================================
# main
# ============================================================================================
def jsonable(o):
    if isinstance(o, mp.mpf):
        return s(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Decimal):
        return str(o)
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: jsonable(r.get(k, "")) for k in fields})


def main():
    t0 = time.time()
    timings = {}
    OUT.mkdir(parents=True, exist_ok=True)
    pchk = {k: (float(getattr(M, k)), getattr(P64, k)) for k in
            ("A", "d", "Ea", "kB", "Cth", "sigma0", "TC", "Tamb", "Rins", "Rmet", "Re", "g", "c", "a0")}
    pchk["k_formB"] = (float(M.k), P64.kB_slope)
    bad = {k: v for k, v in pchk.items() if v[0] != v[1]}
    if bad:
        raise RuntimeError(f"mp/float64 parameter mismatch {bad}")
    G0dev = abs(float(M.G0) - P64.G0) / P64.G0
    gamdev = abs(float(M.gamma) - P64.gamma) / P64.gamma

    def stamp(name, ta):
        timings[name] = {"wall_s": round(time.time() - ta, 3), "nfev_cum": dict(NFEV), "njev_cum": dict(NJEV)}

    # ---- Part 5 first: V2 test vectors (the G2 prerequisite analogue: G7 and G11 are the V2 groups)
    ta = time.time()
    tv = testvec_check()
    stamp("testvec_G7_G11", ta)
    if not all(r["pass"] for r in tv):
        print("WARNING: V2 test-vector rows failed:", [r["id"] for r in tv if not r["pass"]])
    # ---- Part 1: Focus
    ta = time.time()
    fz = {form: focus(form) for form in FORMS}
    stamp("focus_T_route", ta)
    ta = time.time()
    vr = {form: vin_route(form, fz[form]) for form in FORMS}
    stamp("focus_Vin_route", ta)
    # ---- Part 2: pilot equilibria
    ta = time.time()
    pil, idr = pilot()
    stamp("pilot_equilibria", ta)
    # Hopf points as extra identity locations ((i), (ii) both forms, (v) Form A)
    ta = time.time()
    for form in FORMS:
        for z in fz[form]["trace_zeros"]:
            if not z["is_hopf"]:
                continue
            Vh, met = z["Vin_V_mp"], z["metallic"]
            mRL = mp.mpf("1000")
            mRs = mRL + M.Re
            lo, hi = mp_lohi(form, met)
            fv = lambda T: m_R_v2(T, Vh, mRL, form, met)
            a, b = mp_bracket(fv, z["T_K_mp"], lo, hi)
            Tv2 = mp_illinois(fv, a, b)
            fa = lambda T: m_R_ac(T, Vh, mRs, form, met)
            a, b = mp_bracket(fa, z["T_K_mp"], lo, hi)
            Tac = mp_bisect(fa, a, b)
            vac = Vh / (1 + mRs * mG(Tac))
            VV2 = m_NV_v2(Tv2, Vh, mRL)
            loc = f"{form} Hopf {z['segment']} Vin_H={mp.nstr(Vh, 12)}"
            idr.append({"item": "i", "form": form, "where": loc, "scope": "Hopf point (extra)",
                        "rel_mp": rel_err(Tac, Tv2), "rel_f64": ""})
            idr.append({"item": "ii", "form": form, "where": loc, "scope": "Hopf point (extra)",
                        "rel_mp": rel_err(VV2 / (1 + M.Re * mG(Tv2)), vac), "rel_f64": ""})
            if form == "A":
                cell = nbo2.Cell(Vin=float(Vh), RL=1000.0, C=1e-10)
                J = nbo2.cell_jacobian(float(VV2), float(Tv2), cell, "A", P64, met)
                idr += identity_v_rows(Tac, vac, Tv2, VV2, met, loc, "Hopf point (extra)", J[1, 1])
    # ---- Part 3: (iii), (iv)
    idr += identity_iii()
    idr += identity_iii_formB()
    rows_iv, f11 = identity_iv()
    idr += rows_iv
    stamp("identities_iii_iv_and_hopf_extras", ta)
    # ---- Part 4
    ta = time.time()
    unst = {form: unstable_intervals(form) for form in FORMS}
    stamp("unstable_intervals_100pF", ta)
    hopf_pts = []
    for form in FORMS:
        for z in fz[form]["trace_zeros"]:
            hopf_pts.append(dict(z, form=form))
    H_by_form = {form: sorted({Decimal(mp.nstr(z["Vin_V_mp"], 30, strip_zeros=False))
                               for z in fz[form]["trace_zeros"] if z["is_hopf"]}) for form in FORMS}
    Hset = sorted(set(H_by_form["A"]) | set(H_by_form["B"]))
    grid_rule = dr7(Hset)
    grid_rule_by_form_info = {form: dr7(H_by_form[form]) for form in FORMS}
    exceeds_any = {form: len(unst[form]) > 0 for form in FORMS}

    # ---- comparison T-route vs Vin-route (spec method)
    cmp_routes = {}
    for form in FORMS:
        tz = [z for z in fz[form]["trace_zeros"] if z["in_range"]]
        vz = vr[form]["trace_zeros_vin_route"]
        pairs = []
        for z in tz:
            best = min(vz, key=lambda w: abs(w["Vin_H_V"] - float(z["Vin_V_mp"]))) if vz else None
            pairs.append({"segment_T_route": z["segment"], "segment_Vin_route": best["segment"] if best else None,
                          "is_hopf_T_route": z["is_hopf"], "is_hopf_Vin_route": best["is_hopf"] if best else None,
                          "Vin_T_route_mp": s(z["Vin_V_mp"], 20), "Vin_Vin_route_f64": best["Vin_H_V"] if best else None,
                          "abs_diff_V": abs(best["Vin_H_V"] - float(z["Vin_V_mp"])) if best else None})
        cmp_routes[form] = {"count_T_route_in_range_tr0": len(tz), "count_Vin_route_tr0": len(vz),
                            "count_T_route_hopf": sum(1 for z in tz if z["is_hopf"]),
                            "count_Vin_route_hopf": sum(1 for w in vz if w["is_hopf"]), "pairs": pairs,
                            "max_abs_diff_V": max((p["abs_diff_V"] for p in pairs if p["abs_diff_V"] is not None), default=None)}

    # ---- identity summary (declared items; extras listed separately)
    id_summary = {}
    declared = {"i": ("pilot",), "ii": ("pilot",), "iii": ("pilot RL",), "iv": ("Qgamma",), "v": ("pilot",)}
    for it in ("i", "ii", "iii", "iv", "v", "v-V2 (extra)", "info: AC closed (v) vs V2 J22"):
        ent = {"tol_rel": "1e-12"}
        dec = declared.get(it, ())
        for part, sel in (("declared_scope", lambda r: r["scope"] in dec),
                          ("extras_of_this_code", lambda r: r["scope"] not in dec),
                          ("all", lambda r: True)):
            rr = [r for r in idr if r["item"] == it and sel(r)]
            mx = max((mp.mpf(r["rel_mp"]) for r in rr), default=mp.mpf(0))
            mn = min((mp.mpf(r["rel_mp"]) for r in rr), default=mp.mpf(0))
            f64 = [r["rel_f64"] for r in rr if r["rel_f64"] != ""]
            ent[part] = {"n_evaluations": len(rr), "max_rel_mp": s(mx, 6), "min_rel_mp": s(mn, 6),
                         "pass": (bool(mx <= TOL_REL) if rr else None) if not it.startswith("info") else None,
                         "max_rel_f64_not_binding": max(f64) if f64 else None,
                         "forms": sorted({r["form"] for r in rr}), "scopes": sorted({r["scope"] for r in rr})}
        ent["pass"] = bool(ent["all"]["pass"]) if not it.startswith("info") else None
        id_summary[it] = ent
    # the info entry is NOT an identity item: move it out of the identities block
    info_not_items = {"info: AC closed (v) vs V2 J22": dict(
        id_summary.pop("info: AC closed (v) vs V2 J22"),
        note="Not an identity item.  Shows that the declared (v) closed form differs from V2's own J22 "
             "(by the Re factor); expected to differ.  No pass/fail is attached.")}
    for r in idr:
        r["pass"] = bool(mp.mpf(r["rel_mp"]) <= TOL_REL) if not r["item"].startswith("info") else ""

    # ---- counts per piece / segment / side of TC
    counts = {}
    for form in FORMS:
        c = {"by_piece": {}, "by_segment": {}, "by_side_of_TC": {}}
        for z in fz[form]["trace_zeros"]:
            if not z["is_hopf"]:
                continue
            for key, lab in (("by_piece", z["piece"]), ("by_segment", z["segment"]), ("by_side_of_TC", z["side_of_TC"])):
                c[key][lab] = c[key].get(lab, 0) + 1
        for seg in fz[form]["segments"]:
            c["by_segment"].setdefault(seg["segment"], 0)
        for pc in fz[form]["pieces"]:
            c["by_piece"].setdefault(pc["piece"], 0)
        for sd in ("T<TC", "T>TC"):
            c["by_side_of_TC"].setdefault(sd, 0)
        c["total"] = sum(c["by_piece"].values())
        c["non_hopf_trace_zeros"] = [{"segment": z["segment"], "Vin_V": s(z["Vin_V_mp"], 15), "in_range": z["in_range"],
                                      "det_positive": z["det_positive"]} for z in fz[form]["trace_zeros"] if not z["is_hopf"]]
        counts[form] = c

    # ---- outputs
    hopf_fields = ["form", "piece", "segment", "side_of_TC", "is_hopf", "in_range", "det_positive", "T_K_mp",
                   "Vin_V_mp", "V_node_V_mp", "det_mp", "J22_mp", "C_H_check_F", "omega_H_rad_s", "f_H_Hz",
                   "dtr_dVin_per_sV", "dRe_lambda_dVin_per_sV", "recheck_rel_T", "recheck_abs_tr_over_sqrt_det",
                   "recheck_numdiff_abs_tr_over_sqrt_det", "recheck_numdiff_vs_analytic_max_rel",
                   "recheck_E605_condition_1e-9", "abs_TC_distance_K", "det_margin_to_nearest_fold_K",
                   "flag_within_1e-5K_of_TC", "T_K_f64", "Vin_V_f64", "det_f64"]
    write_csv(OUT / "g2v2_hopf_points.csv", hopf_pts, hopf_fields)
    write_csv(OUT / "g2v2_pilot_equilibria_CH.csv", pil)
    id_fields = ["item", "form", "scope", "where", "variant", "rel_mp", "rel_f64", "pass", "Vin_V_mp", "Vin_V_f64",
                 "T_fold_V2_K", "T_fold_AC_K", "T_fold_dVin_dT_zero_K", "rel_T_V2_vs_dVin_dT_zero"]
    for r in idr:
        r["rel_mp"] = s(mp.mpf(r["rel_mp"]), 6)
    write_csv(OUT / "g2v2_identities.csv", idr, id_fields)
    write_csv(OUT / "g2v2_testvec_check.csv", tv)
    samples = []
    for form in FORMS:
        for (name, T, Vin, tr, det, J22) in fz[form]["curve_samples"]:
            samples.append({"form": form, "piece": name, "T_K": T, "Vin_eq_V": Vin, "trJ_100pF_per_s": tr,
                            "detJ_100pF_per_s2": det, "J22_per_s": J22})
    write_csv(OUT / "g2v2_focus_curve_samples.csv", samples)

    results = {
        "check": "G2-V2: the G2 algebra (A06.19 = spec §6.0; run list row G2) on V2 under fallback B (A06.16; A06.37 (b)), PRIMARY (Python)",
        "cell": "V2: Vin -- R_L -- node V -- [M* || C] -- ground, M* = R_e + M, R_e = 300 Ohm; C across M* (pre-amendment §3.1 text; COMBO, labelled)",
        "algebraic_only_no_trajectory": True,
        "no_AC_value_reused": "every AC quantity (identity sides (i)-(iii), item (iv)) is re-solved in this run; no file of data/s6/g2_primary is read",
        "precision": {"mp_dps": mp.mp.dps, "identity_tol_rel": "1e-12", "route": "mpmath 50 digits (A01.2)",
                      "float64": "reported, not binding"},
        "parameters_mp_vs_float64": {"all_equal": True, "G0_rel_dev": G0dev, "gamma_rel_dev": gamdev,
                                     "G0_S_mp": s(M.G0), "gamma_K_mp": s(M.gamma)},
        "focus": {
            "definition": "V2, C = 100 pF across M*, R_L = 1 kOhm, R_e = 300 Ohm in M*, Vin in [0.800, 2.200] V; tr J = 0 with det J > 0 (spec §3.2)",
            "forms": {form: {"pieces": fz[form]["pieces"], "folds": fz[form]["folds"], "segments": fz[form]["segments"],
                             "trace_zeros": fz[form]["trace_zeros"], "hopf_counts": counts[form]} for form in FORMS},
            "vin_route_spec_method": vr,
            "T_route_vs_Vin_route": cmp_routes,
        },
        "hopf_set_H_V2": grid_rule,
        "H_V2_by_form": {form: [str(h) for h in H_by_form[form]] for form in FORMS},
        "grid_rule_if_one_form_alone_info_only": grid_rule_by_form_info,
        "exceeds_100pF_statement": {
            "range": "Vin in [0.800, 2.200] V, R_L = 1 kOhm, C = 100 pF across M* (V2)",
            "per_form_exists_bias_with_detJ_pos_and_C_H_below_100pF": exceeds_any,
            "unstable_equilibrium_intervals": unst,
            "witness_pilot_RL1k_Vin1.20": [{"form": r["form"], "Vin_V": r["Vin_V"], "T_K": r["T_K_mp"], "C_H_F": r["C_H_F_mp"],
                                             "det_sign": r["det_sign_mp"], "type_at_100pF": r["type_at_100pF"]}
                                            for r in pil if r["RL_ohm"] == 1000.0 and r["Vin_V"] == "1.20"],
        },
        "stops": {"H_V2_empty": grid_rule["H_empty"],
                  "100pF_exceeds_C_H_at_no_bias_formA": not exceeds_any["A"],
                  "100pF_exceeds_C_H_at_no_bias_formB": not exceeds_any["B"],
                  "any_stop": bool(grid_rule["H_empty"] or not (exceeds_any["A"] or exceeds_any["B"]))},
        "identities": id_summary,
        "info_not_identity_items": info_not_items,
        "identity_v_reading": ("(v) is evaluated as declared in §3.2a: the closed form against the core entry J22 = b11 at "
                               "(v*, T*) of each Form A pilot equilibrium with T* != TC.  The spec gives no V2 form of (v).  "
                               "V2's own J22 = [gamma (T*-Tamb)/T*^2 (1-Re G)/(1+Re G) - 1]/(Rth Cth) is checked as the "
                               "labelled extra 'v-V2 (extra)'.  The 'info' rows show that the declared closed form is NOT "
                               "V2's J22 (it differs by the Re factor), so a test of the declared form against V2's J22 "
                               "would be a reading error, not an identity failure."),
        "F11_Qgamma": f11,
        "pilot_summary": {
            "n_equilibria": len(pil),
            "n_by_class": {cl: sum(1 for r in pil if r["class"] == cl) for cl in sorted({r["class"] for r in pil})},
            "route1_vs_route2_J_max_rel_dev_f64": max(r["route1_vs_route2_J_max_rel_dev_f64"] for r in pil),
            "mp_analytic_vs_numdiff_J_max_rel": max(r["mp_analytic_vs_numdiff_J_max_rel"] for r in pil),
            "class_mp_vs_f64_all_agree": all(r["class_agree_mp_f64"] for r in pil),
            "C_H_mp_vs_f64_max_rel": max((r["C_H_rel_mp_vs_f64"] for r in pil if r["C_H_rel_mp_vs_f64"] != ""), default=None),
            "formA_flagged_within_1e-5K_of_TC": sum(1 for r in pil if r["flag_formA_within_1e-5K_of_TC"]),
        },
        "testvec_check_V2_groups_G7_G11": {"n_rows": len(tv), "all_pass": all(r["pass"] for r in tv),
                                           "failed": [r["id"] for r in tv if not r["pass"]]},
    }
    # ---- Form A vs Form B at the pilot equilibria (facts only; no T1 adjudication here)
    ab = []
    for RLd in PILOT_RL:
        for Vd in PILOT_VIN:
            A_ = [r for r in pil if r["form"] == "A" and r["RL_ohm"] == float(RLd) and r["Vin_V"] == str(Vd)]
            B_ = [r for r in pil if r["form"] == "B" and r["RL_ohm"] == float(RLd) and r["Vin_V"] == str(Vd)]
            Bn = [r for r in B_ if r["det_sign_mp"] > 0]
            for rb in Bn:
                ra = min(A_, key=lambda r: abs(float(r["T_K_mp"]) - float(rb["T_K_mp"]))) if A_ else None
                dT = abs(float(ra["T_K_mp"]) - float(rb["T_K_mp"])) if ra else None
                ab.append({"RL_ohm": float(RLd), "Vin_V": str(Vd), "T_B_K": rb["T_K_mp"],
                           "matched_A": bool(ra is not None and dT < 1.0), "dT_K": dT,
                           "class_A": ra["class"] if ra else None, "class_B": rb["class"],
                           "type100_A": ra["type_at_100pF"] if ra else None, "type100_B": rb["type_at_100pF"],
                           "C_H_rel_A_vs_B": (f(rel_err(mp.mpf(ra["C_H_F_mp"]), mp.mpf(rb["C_H_F_mp"])))
                                              if ra and ra["C_H_F_mp"] and rb["C_H_F_mp"] else None)})
            n_sad = len(B_) - len(Bn)
            if len(A_) != len(Bn):
                ab.append({"RL_ohm": float(RLd), "Vin_V": str(Vd), "count_mismatch": [len(A_), len(Bn)]})
            if n_sad:
                ab.append({"RL_ohm": float(RLd), "Vin_V": str(Vd), "formB_saddles": n_sad,
                           "formB_saddle_T_K": [r["T_K_mp"] for r in B_ if r["det_sign_mp"] < 0]})
    matched = [r for r in ab if "class_B" in r]
    results["formA_vs_formB_pilot"] = {
        "n_formB_nonsaddle_equilibria": len(matched),
        "n_matched_to_formA_within_1K": sum(1 for r in matched if r["matched_A"]),
        "n_class_disagreements_at_matched": sum(1 for r in matched if r["matched_A"] and r["class_A"] != r["class_B"]),
        "class_disagreements_at_matched": [r for r in matched if r["matched_A"] and r["class_A"] != r["class_B"]],
        "n_type100_disagreements_at_matched": sum(1 for r in matched if r["matched_A"] and r["type100_A"] != r["type100_B"]),
        "type100_disagreements_at_matched": [r for r in matched if r["matched_A"] and r["type100_A"] != r["type100_B"]],
        "max_C_H_rel_A_vs_B": max((r["C_H_rel_A_vs_B"] for r in matched if r["C_H_rel_A_vs_B"] is not None), default=None),
        "max_dT_K_at_matched": max((r["dT_K"] for r in matched if r["matched_A"]), default=None),
        "count_mismatches_A_vs_B_nonsaddle": [r for r in ab if "count_mismatch" in r],
        "formB_saddles": [r for r in ab if "formB_saddles" in r],
        "note": "Facts only, no T1 adjudication.  Form A has no ordinary saddle; its counterpart of the Form B saddle near TC is the pseudo-equilibrium at T = TC (spec §3.7)."}
    chs = []
    for form in FORMS:
        for RLd in PILOT_RL:
            rr = [r for r in pil if r["form"] == form and r["RL_ohm"] == float(RLd)]
            withCH = [r for r in rr if r["C_H_F_mp"]]
            chs.append({"form": form, "RL_ohm": float(RLd), "n_equilibria": len(rr), "n_C_H": len(withCH),
                        "n_stable_all_C": sum(1 for r in rr if r["class"].startswith("stable")),
                        "n_saddle": sum(1 for r in rr if r["class"].startswith("saddle")),
                        "C_H_min_F": min((float(r["C_H_F_mp"]) for r in withCH), default=None),
                        "C_H_max_F": max((float(r["C_H_F_mp"]) for r in withCH), default=None),
                        "n_100pF_exceeds_C_H": sum(1 for r in rr if r["100pF_exceeds_C_H"]),
                        "Vin_with_100pF_exceeds_C_H": sorted({r["Vin_V"] for r in rr if r["100pF_exceeds_C_H"]}, key=Decimal)})
    results["pilot_C_H_summary"] = chs
    results["timings_nfev_njev"] = {"parts": timings, "total_wall_s": round(time.time() - t0, 3),
                                    "nfev_total": dict(NFEV), "njev_total": dict(NJEV),
                                    "note": "algebraic check: nfev counts scalar evaluations of the named functions "
                                            "(vectorised curve points count one each); njev counts 2x2 Jacobian "
                                            "evaluations per route.  No ODE solver is called."}
    with open(OUT / "g2v2_primary_results.json", "w") as fh:
        json.dump(jsonable(results), fh, indent=1, sort_keys=True)
    meta = {"script": str(Path(__file__).resolve().relative_to(ROOT)), "wall_time_s": round(time.time() - t0, 2),
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "mpmath": mp.__version__, "platform": platform.platform(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "niceness": os.nice(0), "processes": 1,
            "utc_finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inputs_sha256": {p: sha256(ROOT / p) for p in INPUTS},
            "script_sha256": sha256(Path(__file__).resolve()),
            "nfev_total": dict(NFEV), "njev_total": dict(NJEV), "timings": timings}
    with open(OUT / "g2v2_run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)
    lines = []
    for p in sorted(OUT.iterdir()):
        if p.name != "SHA256SUMS" and p.is_file():
            lines.append(f"{sha256(p)}  {REL_OUT}/{p.name}")
    lines.append(f"{sha256(Path(__file__).resolve())}  {Path(__file__).resolve().relative_to(ROOT)}")
    for pth in INPUTS:
        lines.append(f"{sha256(ROOT / pth)}  {pth}")
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps(jsonable({"H_V2": grid_rule, "H_by_form": results["H_V2_by_form"], "counts": counts,
                               "identities": {k: {"pass": v["pass"], "max": v["all"]["max_rel_mp"], "n": v["all"]["n_evaluations"]}
                                              for k, v in id_summary.items()},
                               "stops": results["stops"], "exceeds": exceeds_any, "unstable": unst, "routes": cmp_routes,
                               "testvec": results["testvec_check_V2_groups_G7_G11"], "pilot": results["pilot_summary"],
                               "AB": {k: v for k, v in results["formA_vs_formB_pilot"].items() if k.startswith("n_") or k.startswith("max")},
                               "wall_s": meta["wall_time_s"], "nfev": dict(NFEV), "njev": dict(NJEV)}), indent=1))


if __name__ == "__main__":
    main()
