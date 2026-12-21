#!/usr/bin/env python3
"""G2, the DEC-NBO2-CIRCUIT declared check of the analysis cell AC: PRIMARY code (Python).

Algebraic only.  No trajectory is integrated anywhere in this file.

What is computed (newspec_section06.md as amended by A06; A06.19 = new spec §6.0):
  1. The Focus: the Hopf locus of the AC at C = 100 pF and R_L = 1 kOhm (R_s = R_L + R_e = 1300 Ohm)
     over V_in in [0.800, 2.200] V, Forms A and B: every V_in where tr J = 0 with det J > 0, on each
     equilibrium branch.
  2. C_H at every E6.03 pilot equilibrium (V_in = 0.90..2.00 V step 0.05, R_L in {500, 1000, 2000,
     5000} Ohm with R_s = R_L + 300 Ohm, Forms A and B).
  3. Whether 100 pF exceeds C_H (so that an equilibrium with det J > 0 is unstable) at some bias in
     [0.800, 2.200] V at R_L = 1 kOhm.
  4. The identity items (i)-(v) of §3.2a (A06.9), relative 1e-12, in the lineage's extended-precision
     route (A01.2: mpmath, here 50 decimal digits).  float64 values are reported, not binding.
  5. The Hopf set H and the E6.06 grid ends L, U by the §5.10 rule (A06.32, DR7).

Routes.
  * float64 route 1 ("substitution S", A06.8): the primary V2 model code ``nbo2.cell_equilibria`` /
    ``nbo2.cell_jacobian`` called with R_e = 0 and R_L -> R_s.
  * float64 route 2 (explicit §3.2a entries): ``nbo2.small_signal_core`` quantities a11, a12, b11, b12,
    c0 at the core state, J = [[-(1/R_s + a12)/C, -a11/C], [b12, b11]], and the vectorised
    equilibrium-curve parametrisation in T used for the Focus scan.
  * mpmath route (binding for the identities): a separate 50-digit transcription from decimal
    parameter strings (this file), roots re-solved in mpmath.
  * V2 (C across M*): ``nbo2.cell_equilibria`` with the default R_e = 300 Ohm (float64) and a separate
    terminal-voltage mpmath transcription (this file).

Run:  OMP_NUM_THREADS=1 python3 experiments/s6/g2_primary.py
Outputs: data/s6/g2_primary/ (JSON, CSV, SHA256SUMS).
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import platform
import sys
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]          # PartII_sims
sys.path.insert(0, str(ROOT / "models" / "primary"))
from partii_models import nbo2                      # noqa: E402

OUT = ROOT / "data" / "s6" / "g2_primary"
INPUTS = [
    "models/primary/partii_models/nbo2.py",
    "specs/newspec_section06.md",
    "specs/model_nbo2.md",
    "specs/testvec_nbo2.csv",
    "verify/amendments/A06_section06_decisions_25_26_nov.md",
    "verify/amendments/A06_runlist.md",
    "verify/amendments/A01_arithmetic_and_declarations.md",
]

mp.mp.dps = 50
getcontext().prec = 60
TOL_REL = mp.mpf("1e-12")                 # A06.9 DR2: one tolerance, relative 1e-12, every item
EPS64 = np.finfo(float).eps

P64 = nbo2.DEFAULT                        # float64 parameters [M §4]
P64_AC = dataclasses.replace(P64, Re=0.0)  # substitution S: R_e -> 0 (and R_L -> R_s in the Cell)
RE = 300.0
T_HI = 2500.0                             # spec §3.2 upper end of the metallic search interval

# Focus and pilot definitions (spec E6.03; A06.19; A06.20)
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
    G0 = sigma0 * (2 * a0 + 1) * c * A / (2 * d)       # Eq. (23)
    gamma = g * Ea / (2 * kB)                          # exponent of Eq. (22)


M = MPP


def mG(T):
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
    x = M.k * (T - M.TC)
    return M.Rins + (M.Rmet - M.Rins) * msig(x)


def mRthp(T, form, met=None):
    if form == "A":
        return mp.mpf(0)
    x = M.k * (T - M.TC)
    return M.k * (M.Rmet - M.Rins) * msig(x) * msig(-x)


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


def m_vdc(T, form, met=None):
    """Core DC curve, Eq. (25): v = sqrt((T - Tamb)/(Rth G))."""
    return mp.sqrt((T - M.Tamb) / (mRth(T, form, met) * mG(T)))


def m_vin_eq_ac(T, Rs, form, met=None):
    """AC equilibrium bias at temperature T: Vin = (1 + Rs G) v_dc(T)  (§3.2a N_v = N_T)."""
    return (1 + Rs * mG(T)) * m_vdc(T, form, met)


def m_trace_curve(T, Rs, C, form, met=None):
    """tr J of the AC along its equilibrium curve (v = v_dc(T))."""
    q = m_core(m_vdc(T, form, met), T, form, met)
    return q["b11"] - (1 / Rs + q["a12"]) / C


def m_det_curve(T, Rs, C, form, met=None):
    q = m_core(m_vdc(T, form, met), T, form, met)
    return (q["c0"] - q["b11"] / Rs) / C


def m_R_ac(T, Vin, Rs, form, met=None):
    """AC equilibrium residual written with the core voltage [§3.2a]: G v^2 - (T-Tamb)/Rth, v = Vin/(1+Rs G)."""
    g_ = mG(T)
    v = Vin / (1 + Rs * g_)
    return g_ * v * v - (T - M.Tamb) / mRth(T, form, met)


def m_NV_v2(T, Vin, RL):
    """V2 V-nullcline [S6 §3.2]: Vin (1 + Re G)/(1 + (RL + Re) G)."""
    g_ = mG(T)
    return Vin * (1 + M.Re * g_) / (1 + (RL + M.Re) * g_)


def m_R_v2(T, Vin, RL, form, met=None):
    """V2 equilibrium residual in terminal variables [S6 §3.2]: G V^2/(1+Re G)^2 - (T-Tamb)/Rth, V = N_V(T)."""
    g_ = mG(T)
    V = m_NV_v2(T, Vin, RL)
    return g_ * V * V / (1 + M.Re * g_) ** 2 - (T - M.Tamb) / mRth(T, form, met)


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


def mp_bracket(fun, t0, lo=None, hi=None, deltas=("1e-8", "1e-7", "1e-6", "1e-5", "1e-4", "1e-3")):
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


# ============================================================================================
# float64 AC, route 2 (explicit §3.2a entries), vectorised along the equilibrium curve in T
# ============================================================================================
def ac_curve64(T, Rs, C, form, met):
    T = np.asarray(T, dtype=float)
    p = P64
    g_ = nbo2.G(T, p)
    gp = nbo2.dG_dT(T, p)
    R = nbo2.Rth(T, form, p, met)
    Rp = nbo2.dRth_dT(T, form, p, met)
    v = np.sqrt((T - p.Tamb) / (R * g_))
    b11 = (v * v * gp - (R - (T - p.Tamb) * Rp) / R ** 2) / p.Cth
    a11, a12, b12 = gp * v, g_, 2.0 * v * g_ / p.Cth
    c0 = a11 * b12 - a12 * b11
    return dict(v=v, Vin=(1.0 + Rs * g_) * v, b11=b11, a12=a12, c0=c0,
                tr=b11 - (1.0 / Rs + a12) / C, det=(c0 - b11 / Rs) / C,
                trscale=np.abs(b11) + (1.0 / Rs + a12) / C)


def ac_J_route2(v, T, Rs, C, form, met):
    q = nbo2.small_signal_core(float(v), float(T), form, P64, met)
    return np.array([[-(1.0 / Rs + q["a12"]) / C, -q["a11"] / C], [q["b12"], q["b11"]]]), q


def branches(form):
    """Equilibrium-curve pieces scanned in T.  Form A: the two Rth branches of Eq. (8) [S6 §3.2].
    Form B: one smooth curve; its fold-delimited segments are labelled afterwards."""
    if form == "A":
        return [("A-ins", False, P64.Tamb, P64.TC), ("A-met", True, P64.TC, T_HI)]
    return [("B", None, P64.Tamb, T_HI)]


def union_grid(*grids, min_gap=1e-9):
    """Sorted union of grids with near-duplicate points (closer than ``min_gap`` K) removed, so that
    float64 rounding between two almost coincident nodes cannot fake a sign change."""
    g = np.union1d(grids[0], np.concatenate(grids[1:])) if len(grids) > 1 else np.asarray(grids[0])
    keep = np.concatenate(([True], np.diff(g) > min_gap))
    return g[keep]


def branch_grid(form, lo, hi):
    if form == "A":
        return np.linspace(lo, hi, 400001)
    return union_grid(np.linspace(lo, hi, 800001), np.linspace(P64.TC - 5.0, P64.TC + 5.0, 100001))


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
# Part 1. Focus: Hopf locus at C = 100 pF, R_L = 1 kOhm, Vin in [0.800, 2.200] V
# ============================================================================================
def focus(form, RL=RL_FOCUS, C=C_FOCUS):
    Rs = RL + RE
    mRs, mC = mp.mpf(str(Decimal(str(RL)) + Decimal("300"))), mp.mpf("1e-10")
    out = {"form": form, "RL_ohm": RL, "Rs_ohm": Rs, "C_F": C, "pieces": [], "folds": [],
           "trace_zeros": [], "curve_samples": []}
    for name, met, lo, hi in branches(form):
        grid = branch_grid(form, lo, hi)
        cv = ac_curve64(grid, Rs, C, form, met)
        trf = lambda t: float(ac_curve64(t, Rs, C, form, met)["tr"])
        detf = lambda t: float(ac_curve64(t, Rs, C, form, met)["det"])
        tr_roots = grid_roots64(trf, grid, cv["tr"])
        det_roots = grid_roots64(detf, grid, cv["det"])
        # exclude piece end points that are not ordinary equilibria (T = Tamb: v = 0; Form A T = TC)
        tr_roots = [t for t in tr_roots if t > lo and not (form == "A" and t == P64.TC)]
        det_roots = [t for t in det_roots if t > lo and not (form == "A" and t == P64.TC)]
        piece = {"piece": name, "metallic": met, "T_lo_K": lo, "T_hi_K": hi, "grid_points": int(grid.size),
                 "Vin_at_T_lo_V": float(cv["Vin"][0]), "Vin_at_T_hi_V": float(cv["Vin"][-1]),
                 "tr_tangency": tangency_scan(cv["tr"], cv["trscale"], grid),
                 "det_tangency": tangency_scan(cv["det"], np.abs(cv["c0"] / C) + np.abs(cv["b11"] / (Rs * C)), grid),
                 "dVin_dT_sign_vs_det_sign_mismatches": None}
        # consistency: fold <=> det = 0, so sign(dVin/dT) must equal sign(det) along the curve
        dv = np.diff(cv["Vin"])
        dmid = 0.5 * (cv["det"][:-1] + cv["det"][1:])
        ok = (np.abs(dmid) > 1e-6 * np.max(np.abs(cv["det"])))
        piece["dVin_dT_sign_vs_det_sign_mismatches"] = int(np.sum((np.sign(dv) != np.sign(dmid)) & ok & (dv != 0)))
        out["pieces"].append(piece)
        for t in det_roots:
            fun = lambda T: m_det_curve(T, mRs, mC, form, met)
            a, b = mp_bracket(fun, t, lo if form != "A" else (lo if met is False else M.TC),
                              hi if form != "A" else (M.TC if met is False else hi))
            Tm = mp_bisect(fun, a, b)
            out["folds"].append({"piece": name, "metallic": met, "T_fold_K_f64": t, "T_fold_K_mp": Tm,
                                 "Vin_fold_V_mp": m_vin_eq_ac(Tm, mRs, form, met)})
        for t in tr_roots:
            out["trace_zeros"].append({"piece": name, "metallic": met, "T_K_f64": t,
                                       "Vin_V_f64": float(ac_curve64(t, Rs, C, form, met)["Vin"]),
                                       "det_f64": float(ac_curve64(t, Rs, C, form, met)["det"])})
        # curve samples (every 200th point) for reporting / plotting
        idx = np.arange(0, grid.size, 200)
        for k in idx:
            out["curve_samples"].append((name, float(grid[k]), float(cv["Vin"][k]), float(cv["tr"][k]),
                                         float(cv["det"][k]), float(cv["b11"][k])))
    # mp refinement of every trace zero
    for z in out["trace_zeros"]:
        met = z["metallic"]
        if form == "A":
            lo, hi = (M.Tamb, M.TC) if met is False else (M.TC, mp.mpf(T_HI))
        else:
            lo, hi = M.Tamb, mp.mpf(T_HI)
        fun = lambda T: m_trace_curve(T, mRs, mC, form, met)
        a, b = mp_bracket(fun, z["T_K_f64"], lo, hi)
        Th = mp_bisect(fun, a, b)
        vh = m_vdc(Th, form, met)
        Vh = m_vin_eq_ac(Th, mRs, form, met)
        q = m_core(vh, Th, form, met)
        det = (q["c0"] - q["b11"] / mRs) / mC
        dtr_dT = mp.diff(lambda T: m_trace_curve(T, mRs, mC, form, met), Th)
        dVin_dT = mp.diff(lambda T: m_vin_eq_ac(T, mRs, form, met), Th)
        z.update({"T_K_mp": Th, "v_core_V_mp": vh, "Vin_V_mp": Vh, "det_mp": det, "b11_mp": q["b11"],
                  "in_range": bool(mp.mpf(str(VIN_LO)) <= Vh <= mp.mpf(str(VIN_HI))),
                  "det_positive": bool(det > 0),
                  "dtr_dVin_per_sV": dtr_dT / dVin_dT, "dRe_lambda_dVin_per_sV": dtr_dT / dVin_dT / 2,
                  "dtr_dT": dtr_dT, "dVin_dT": dVin_dT,
                  "abs_TC_distance_K": abs(Th - M.TC), "flag_within_1e-5K_of_TC": bool(abs(Th - M.TC) < mp.mpf("1e-5"))})
        if det > 0:
            w = mp.sqrt(det)
            z.update({"omega_H_rad_s": w, "f_H_Hz": w / (2 * mp.pi)})
            # independent re-check: re-solve the AC equilibrium at Vin_H (core-voltage residual) and
            # evaluate tr, det from the state (no curve parametrisation)
            fun2 = lambda T: m_R_ac(T, Vh, mRs, form, met)
            a2, b2 = mp_bracket(fun2, Th, lo, hi)
            T2 = mp_bisect(fun2, a2, b2)
            v2 = Vh / (1 + mRs * mG(T2))
            q2 = m_core(v2, T2, form, met)
            tr2 = q2["b11"] - (1 / mRs + q2["a12"]) / mC
            det2 = (q2["c0"] - q2["b11"] / mRs) / mC
            z.update({"recheck_T_K": T2, "recheck_abs_tr_over_sqrt_det": abs(tr2) / mp.sqrt(det2),
                      "recheck_E605_condition_1e-9": bool(abs(tr2) / mp.sqrt(det2) < mp.mpf("1e-9"))})
        z["is_hopf"] = bool(z["in_range"] and z["det_positive"])
    # segment labels (fold-delimited, increasing T across the whole curve, Form A TC counts as a cut)
    cuts = sorted([fd["T_fold_K_mp"] for fd in out["folds"]])
    for z in out["trace_zeros"]:
        z["segment"] = segment_label(form, z["T_K_mp"], z["metallic"], cuts)
        z["side_of_TC"] = "T<TC" if z["T_K_mp"] < M.TC else "T>TC"
    out["segments"] = segment_table(form, cuts, mRs)
    return out


def segment_label(form, T, met, cuts):
    k = sum(1 for c in cuts if c < T)
    if form == "A":
        return f"A-{'met' if met else 'ins'}-seg{k}"
    return f"B-seg{k}"


def segment_table(form, cuts, mRs):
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
            rows.append({"segment": lab, "T_lo_K": a, "T_hi_K": b,
                         "Vin_lo_V": m_vin_eq_ac(a, mRs, form, met) if a > M.Tamb else mp.mpf(0),
                         "Vin_hi_V": m_vin_eq_ac(b, mRs, form, met),
                         "det_sign": int(mp.sign(m_det_curve(mid, mRs, mp.mpf("1e-10"), form, met)))})
    return rows


def vin_route(form, fz, RL=RL_FOCUS, C=C_FOCUS):
    """Spec E6.03 Focus method: brentq on the trace in Vin (xtol 1e-10 V) per segment.  Equilibria
    from route 1 (substitution S on the V2 model code), Vin grid step 1 mV on [0.800, 2.200] V."""
    Rs = RL + RE
    cuts = sorted(f(fd["T_fold_K_mp"]) for fd in fz["folds"])

    def seg_of(T, met):
        k = sum(1 for c in cuts if c < T)
        return f"A-{'met' if met else 'ins'}-seg{k}" if form == "A" else f"B-seg{k}"

    def seg_bounds(lab):
        if form == "A":
            met = "met" in lab
            lo, hi = (P64.TC, T_HI) if met else (P64.Tamb, P64.TC)
        else:
            met, lo, hi = None, P64.Tamb, T_HI
        edges = [lo] + [c for c in cuts if lo < c < hi] + [hi]
        k = int(lab.split("seg")[1])
        k0 = sum(1 for c in cuts if c <= lo)
        return met, edges[k - k0], edges[k - k0 + 1]

    vins = [float(Decimal("0.800") + Decimal("0.001") * i) for i in range(1401)]
    series = {}
    n_eq = []
    for Vin in vins:
        eqs = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=Rs, C=C), form, P64_AC, T_hi=T_HI)
        n_eq.append(len(eqs))
        for e in eqs:
            lab = seg_of(e["T_K"], e["metallic"])
            series.setdefault(lab, {})[Vin] = e["trace"]
    hopf = []
    for lab, d in series.items():
        met, Tlo, Thi = seg_bounds(lab)
        vs = sorted(d)
        for a, b in zip(vs[:-1], vs[1:]):
            if abs(b - a - 1e-3) > 1e-9:
                continue
            if d[a] * d[b] < 0:
                def tr_of_vin(Vin, met=met, Tlo=Tlo, Thi=Thi):
                    cell = nbo2.Cell(Vin=Vin, RL=Rs, C=C)
                    rfun = lambda T: float(nbo2.cell_equilibrium_residual(T, cell, form, P64_AC, met))
                    lo_ = Tlo + (0.0 if Tlo > P64.Tamb else 1e-9)
                    T = brentq(rfun, lo_, Thi, xtol=1e-12, rtol=4 * EPS64, maxiter=500)
                    V = float(nbo2.cell_V_of_T(T, cell, P64_AC))
                    return float(np.trace(nbo2.cell_jacobian(V, T, cell, form, P64_AC, met)))
                vh = brentq(tr_of_vin, a, b, xtol=1e-10, rtol=4 * EPS64, maxiter=500)
                cell = nbo2.Cell(Vin=vh, RL=Rs, C=C)
                rfun = lambda T: float(nbo2.cell_equilibrium_residual(T, cell, form, P64_AC, met))
                T = brentq(rfun, Tlo + (0.0 if Tlo > P64.Tamb else 1e-9), Thi, xtol=1e-12, rtol=4 * EPS64)
                V = float(nbo2.cell_V_of_T(T, cell, P64_AC))
                J = nbo2.cell_jacobian(V, T, cell, form, P64_AC, met)
                hopf.append({"segment": lab, "Vin_H_V": vh, "T_K": T, "det": float(np.linalg.det(J)),
                             "bracket_V": [a, b]})
    return {"form": form, "Vin_step_V": 1e-3, "n_Vin": len(vins),
            "equilibrium_count_histogram": {str(k): n_eq.count(k) for k in sorted(set(n_eq))},
            "trace_zeros_vin_route": hopf}


# ============================================================================================
# Part 2. Pilot equilibria: C_H, identities (i), (ii), (v)
# ============================================================================================
def ac_equilibria_route2(Vin, Rs, form):
    """My own AC enumeration (core-voltage residual, route 2), per Form A branch [S6 §3.2, §5.2]."""
    out = []
    for name, met, lo, hi in branches(form):
        grid = np.linspace(lo, hi, 20001) if form == "A" else union_grid(
            np.linspace(lo, hi, 20001), np.linspace(P64.TC - 2.0, P64.TC + 2.0, 2001))

        def R(T, met=met):
            g_ = nbo2.G(T, P64)
            v = Vin / (1.0 + Rs * g_)
            return g_ * v * v - (np.asarray(T, dtype=float) - P64.Tamb) / nbo2.Rth(T, form, P64, met)
        vals = R(grid)
        for r in grid_roots64(lambda t: float(R(t)), grid, vals):
            if r <= P64.Tamb:
                continue
            if form == "A" and ((met and r <= P64.TC) or ((not met) and r > P64.TC)):
                continue
            out.append((r, met))
    return sorted(out)


def classify_CH(b11, det, Rs, a12):
    if det < 0:
        return "saddle for every C (det J < 0)", None
    if det == 0:
        return "degenerate (det J = 0)", None
    if b11 <= 0:
        return "stable for every C (J22 = b11 <= 0, det J > 0)", None
    return "C_H", (1 / Rs + a12) / b11


def pilot(fz_folds):
    rows, idrows = [], []
    for form in FORMS:
        for RLd in PILOT_RL:
            RL = float(RLd)
            Rs = RL + RE
            mRs = mp.mpf(str(RLd + Decimal("300")))
            mRL = mp.mpf(str(RLd))
            for Vd in PILOT_VIN:
                Vin = float(Vd)
                mVin = mp.mpf(str(Vd))
                r1 = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=Rs, C=PILOT_C), form, P64_AC, T_hi=T_HI)
                r2 = ac_equilibria_route2(Vin, Rs, form)
                v2 = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=RL, C=PILOT_C), form, P64, T_hi=T_HI)
                counts = (len(r1), len(r2), len(v2))
                if len(set(counts)) != 1:
                    raise RuntimeError(f"equilibrium count mismatch {form} RL={RL} Vin={Vin}: {counts}")
                for i, (e1, (t2, met2), ev) in enumerate(zip(r1, r2, v2)):
                    met = e1["metallic"]
                    assert met == met2 == ev["metallic"]
                    T1, v1 = e1["T_K"], e1["V_V"]
                    J2, q = ac_J_route2(v1, T1, Rs, PILOT_C, form, met)
                    J1 = e1["J"]
                    jdev = float(np.max(np.abs(J1 - J2) / np.maximum(np.abs(J2), 1e-300)))
                    # float64 identities (not binding).  The AC side is the route-2 root t2 (core-voltage
                    # residual, this file); the route-1 root T1 would be bit-identical to the V2 root
                    # because substitution S calls the same V2 residual code with the same R_L + R_e.
                    i64 = abs(t2 - ev["T_K"]) / ev["T_K"]
                    vV2 = ev["V_V"] / (1.0 + RE * float(nbo2.G(ev["T_K"], P64)))
                    v_r2 = Vin / (1.0 + Rs * float(nbo2.G(t2, P64)))
                    ii64 = abs(v_r2 - vV2) / abs(v_r2)
                    # mp: AC root by bisection on the core-voltage residual; V2 root by Illinois on the
                    # terminal-voltage residual
                    if form == "A":
                        lo, hi = (M.Tamb, M.TC) if met is False else (M.TC, mp.mpf(T_HI))
                    else:
                        lo, hi = M.Tamb, mp.mpf(T_HI)
                    fa = lambda T: m_R_ac(T, mVin, mRs, form, met)
                    a, b = mp_bracket(fa, T1, lo, hi)
                    Tac = mp_bisect(fa, a, b)
                    fv = lambda T: m_R_v2(T, mVin, mRL, form, met)
                    a, b = mp_bracket(fv, ev["T_K"], lo, hi)
                    Tv2 = mp_illinois(fv, a, b)
                    vac = mVin / (1 + mRs * mG(Tac))
                    VV2 = m_NV_v2(Tv2, mVin, mRL)
                    e_i = rel_err(Tac, Tv2)
                    e_ii = rel_err(VV2 / (1 + M.Re * mG(Tv2)), vac)
                    qm = m_core(vac, Tac, form, met)
                    det_m = (qm["c0"] - qm["b11"] / mRs) / mp.mpf("1e-10")
                    cls, CH = classify_CH(qm["b11"], det_m, mRs, qm["a12"])
                    cls64, CH64 = classify_CH(q["b11"], float(np.linalg.det(J2)), Rs, q["a12"])
                    row = {"form": form, "RL_ohm": RL, "Rs_ohm": Rs, "Vin_V": str(Vd), "eq_index": i,
                           "branch": e1["branch"], "metallic": met,
                           "T_K_mp": s(Tac), "v_core_V_mp": s(vac), "T_K_f64": T1, "v_core_V_f64": v1,
                           "abs_T_minus_TC_K": s(abs(Tac - M.TC), 6),
                           "flag_formA_within_1e-5K_of_TC": bool(form == "A" and abs(Tac - M.TC) < mp.mpf("1e-5")),
                           "b11_J22_per_s_mp": s(qm["b11"], 20), "det_sign_mp": int(mp.sign(det_m)),
                           "det_J_at_100pF_mp": s(det_m, 20), "class": cls,
                           "C_H_F_mp": s(CH, 20) if CH is not None else "",
                           "C_H_F_f64": CH64 if CH64 is not None else "",
                           "class_f64": cls64, "class_agree_mp_f64": cls == cls64,
                           "C_H_rel_mp_vs_f64": (f(rel_err(CH64, CH)) if CH is not None and CH64 is not None else ""),
                           "100pF_exceeds_C_H": bool(CH is not None and mp.mpf("1e-10") > CH),
                           "route1_vs_route2_J_max_rel_dev_f64": jdev,
                           "T_V2_K_mp": s(Tv2)}
                    rows.append(row)
                    loc = f"{form} RL={RL:g} Vin={Vd} eq{i}"
                    idrows.append({"item": "i", "form": form, "where": loc, "scope": "pilot",
                                   "rel_mp": e_i, "rel_f64": i64})
                    idrows.append({"item": "ii", "form": form, "where": loc, "scope": "pilot",
                                   "rel_mp": e_ii, "rel_f64": ii64})
                    if form == "A":
                        idrows += identity_v(Tac, vac, met, loc, "pilot", e1["J"][1, 1])
    return rows, idrows


def identity_v(Tac, vac, met, loc, scope, J22_f64_route1):
    """(v) closed form [gamma (T*-Tamb)/T*^2 - 1]/(Rth Cth) vs the Jacobian entry at the state
    (v*, T*): (a) mpmath numerical derivative d(dT/dt)/dT at fixed v*, (b) analytic J22 entry
    [v*^2 G' - 1/Rth]/Cth.  Neither side uses the equilibrium relation."""
    R = mRth(Tac, "A", met)
    closed = (M.gamma * (Tac - M.Tamb) / Tac ** 2 - 1) / (R * M.Cth)
    num = mp.diff(lambda T: (mG(T) * vac * vac - (T - M.Tamb) / mRth(T, "A", met)) / M.Cth, Tac)
    an = (vac * vac * mGp(Tac) - 1 / R) / M.Cth
    T64 = float(Tac)
    R64 = float(nbo2.Rth(T64, "A", P64, met))
    closed64 = (P64.gamma * (T64 - P64.Tamb) / T64 ** 2 - 1.0) / (R64 * P64.Cth)
    rows = [{"item": "v", "form": "A", "where": loc, "scope": scope, "variant": "closed vs mp.diff d(dT/dt)/dT",
             "rel_mp": rel_err(closed, num), "rel_f64": abs(closed64 - J22_f64_route1) / abs(J22_f64_route1)},
            {"item": "v", "form": "A", "where": loc, "scope": scope, "variant": "closed vs analytic J22 entry",
             "rel_mp": rel_err(closed, an), "rel_f64": abs(closed64 - J22_f64_route1) / abs(J22_f64_route1)}]
    return rows


# ============================================================================================
# Part 3. Identity (iii): Vin* between AC and V2; (iv): F11 C_H = a12/b11 vs Ccr
# ============================================================================================
def identity_iii():
    rows = []
    gTC = mG(M.TC)
    for RLd in PILOT_RL:
        mRL = mp.mpf(str(RLd))
        mRs = mRL + M.Re
        for side, Rth_ in (("TC+ (metallic, N_v(TC)=N_T(TC+), Vin*)", M.Rmet),
                           ("TC- (insulating, N_v(TC)=N_T(TC-), upper threshold)", M.Rins)):
            ac = (1 + mRs * gTC) * mp.sqrt((M.TC - M.Tamb) / (Rth_ * gTC))        # §3.7a closed form
            NT = (1 + M.Re * gTC) * mp.sqrt((M.TC - M.Tamb) / (Rth_ * gTC))       # §3.7 V2 terminal form
            v2 = mp_bisect(lambda Vin: m_NV_v2(M.TC, Vin, mRL) - NT, mp.mpf("0.1"), mp.mpf("20"))
            # float64 (not binding)
            g64 = float(nbo2.G(P64.TC, P64))
            R64 = P64.Rmet if Rth_ == M.Rmet else P64.Rins
            Rs64 = float(RLd) + RE
            ac64 = (1 + Rs64 * g64) * math.sqrt((P64.TC - P64.Tamb) / (R64 * g64))
            NT64 = (1 + RE * g64) * math.sqrt((P64.TC - P64.Tamb) / (R64 * g64))
            v264 = brentq(lambda Vin: Vin * (1 + RE * g64) / (1 + (float(RLd) + RE) * g64) - NT64, 0.1, 20.0,
                          xtol=1e-15, rtol=4 * EPS64)
            rows.append({"item": "iii", "form": "A", "where": f"RL={RLd} {side}", "scope": "pilot RL",
                         "rel_mp": rel_err(ac, v2), "rel_f64": abs(ac64 - v264) / v264,
                         "Vin_V_mp": s(ac), "Vin_V_f64": ac64})
    return rows


def identity_iii_formB():
    """Form B analogue of Vin* (spec E6.06: 'the analogous saddle-node voltage from E6.03'): the fold
    voltages.  AC side: det J_AC = 0 along the AC curve (analytic c0 - b11/Rs = 0).  V2 side: the
    stationary points of the V2 equilibrium bias Vin_V2(T) = N_T,V2(T)(1+(RL+Re)G)/(1+Re G), located
    by a numerical derivative.  Scope choice of this code (stricter reading of 'Forms A and B')."""
    rows = []
    for RLd in PILOT_RL:
        RL = float(RLd)
        Rs = RL + RE
        mRL = mp.mpf(str(RLd))
        mRs = mRL + M.Re
        grid = np.linspace(P64.TC - 5.0, P64.TC + 5.0, 200001)
        cv = ac_curve64(grid, Rs, PILOT_C, "B", None)
        roots = grid_roots64(lambda t: float(ac_curve64(t, Rs, PILOT_C, "B", None)["det"]), grid, cv["det"])
        for k, t in enumerate(roots):
            fa = lambda T: m_det_curve(T, mRs, mp.mpf("1e-10"), "B")
            a, b = mp_bracket(fa, t)
            Tac = mp_bisect(fa, a, b)
            vin_ac = m_vin_eq_ac(Tac, mRs, "B")

            def vin_v2(T):
                g_ = mG(T)
                NT = (1 + M.Re * g_) * mp.sqrt((T - M.Tamb) / (mRth(T, "B") * g_))
                return NT * (1 + (mRL + M.Re) * g_) / (1 + M.Re * g_)
            dfun = lambda T: mp.diff(vin_v2, T)
            a, b = mp_bracket(dfun, t)
            Tv2 = mp_illinois(dfun, a, b, rel=mp.mpf("1e-40"))
            vin_v2_val = vin_v2(Tv2)
            vin64 = float(ac_curve64(t, Rs, PILOT_C, "B", None)["Vin"])
            rows.append({"item": "iii", "form": "B", "where": f"RL={RLd} fold {k} (T={float(Tac):.6f} K)",
                         "scope": "pilot RL, Form B saddle-node analogue", "rel_mp": rel_err(vin_ac, vin_v2_val),
                         "rel_f64": "", "Vin_V_mp": s(vin_ac), "Vin_V_f64": vin64,
                         "T_fold_AC_K": s(Tac), "T_fold_V2_K": s(Tv2)})
    return rows


def identity_iv():
    rows, f11 = [], {}
    I0 = mp.mpf(I0_F11)
    for form in FORMS:
        met = None
        fq = lambda T: I0 * I0 / mG(T) - (T - M.Tamb) / mRth(T, form)
        # float64 enumeration on [300, 2000] K (Eqs. (25)-(26) at I = I0)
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
        # float64 (not binding): model code small_signal_core at the float64 root
        q64 = nbo2.small_signal_core(0.34e-3 / float(nbo2.G(roots[0], P64)), roots[0], form, P64)
        Ccr64 = -q64["L_literal_H"] / (q64["R1_ohm"] * q64["R2_literal_ohm"])
        CH64 = q64["a12"] / q64["b11"]
        rows.append({"item": "iv", "form": form, "where": "F11 Qgamma (I0 = 0.34 mA), core only", "scope": "Qgamma",
                     "rel_mp": rel_err(CH, Ccr), "rel_f64": abs(CH64 - Ccr64) / abs(Ccr64)})
        f11[form] = {"T_K": s(T), "v_core_V": s(v), "C_H_F": s(CH, 20), "Ccr_F": s(Ccr, 20),
                     "R1_ohm": s(R1, 20), "R2_ohm": s(R2, 20), "L_H": s(L, 20), "b11_per_s": s(b11, 20),
                     "c0": s(c0, 20), "T_K_f64": roots[0], "C_H_F_f64": CH64, "Ccr_F_f64": Ccr64}
    return rows, f11


# ============================================================================================
# Part 4. 100 pF statement over [0.800, 2.200] V at R_L = 1 kOhm, and the Hopf set H, L, U, grid
# ============================================================================================
def unstable_intervals(form, fz, RL=RL_FOCUS, C=C_FOCUS):
    """Vin intervals (per piece) where an equilibrium has det J > 0 and C_H < C (tr J > 0)."""
    Rs = RL + RE
    res = []
    for name, met, lo, hi in branches(form):
        grid = branch_grid(form, lo, hi)
        cv = ac_curve64(grid, Rs, C, form, met)
        inr = (cv["Vin"] >= float(VIN_LO)) & (cv["Vin"] <= float(VIN_HI))
        mask = (cv["det"] > 0) & (cv["tr"] > 0) & inr
        tc_end = None
        if form == "A" and met is False and grid[-1] == P64.TC:
            mask[-1] = False      # T = TC is not an ordinary equilibrium (spec §3.2, §3.7)
            tc_end = mask.size - 1
        if form == "A" and met is True and grid[0] == P64.TC:
            mask[0] = False
            tc_end = 0
        k = 0
        n = mask.size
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
                    c = ac_curve64(np.array([grid[nb]]), Rs, C, form, met)
                    lab = "TC- (insulating branch end, Vin*_upper)" if met is False else "TC+ (metallic branch end, Vin*)"
                    ends.append({"T_K": float(grid[nb]), "Vin_V": float(c["Vin"][0]),
                                 "type": f"boundary equilibrium at T = {lab}; not an ordinary equilibrium",
                                 "tr_at_end": float(c["tr"][0]), "det_at_end": float(c["det"][0])})
                    continue
                t0, t1 = sorted((float(grid[idx]), float(grid[nb])))
                c = ac_curve64(np.array([grid[nb]]), Rs, C, form, met)
                if not (c["det"][0] > 0):
                    tt = brentq(lambda t: float(ac_curve64(t, Rs, C, form, met)["det"]), t0, t1, xtol=1e-12)
                    typ = "fold (det J = 0)"
                elif not (c["tr"][0] > 0):
                    tt = brentq(lambda t: float(ac_curve64(t, Rs, C, form, met)["tr"]), t0, t1, xtol=1e-12)
                    typ = "Hopf (tr J = 0)"
                else:
                    edge = float(VIN_LO) if c["Vin"][0] < float(VIN_LO) else float(VIN_HI)
                    tt = brentq(lambda t: float(ac_curve64(t, Rs, C, form, met)["Vin"]) - edge, t0, t1, xtol=1e-12)
                    typ = f"range end {edge:.3f} V"
                ends.append({"T_K": tt, "Vin_V": float(ac_curve64(tt, Rs, C, form, met)["Vin"]), "type": typ})
            res.append({"piece": name, "start": ends[0], "end": ends[1]})
            k = j + 1
    return res


def dr7(H):
    """A06.32 §5.10 (DR7), in exact decimal arithmetic."""
    out = {"H_V": [str(h) for h in H], "H_empty": len(H) == 0}
    if not H:
        out["stop"] = "H empty: no grid; DEC-NBO2-CIRCUIT row returns to Vasilis (A06.32, A06.19)"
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
# Part 5. Test-vector cross-check of the AC implementation (testvec_nbo2.csv A06.24 groups)
# ============================================================================================
def testvec_check(f11):
    rows = []
    path = ROOT / "specs" / "testvec_nbo2.csv"
    with open(path, newline="") as fh:
        rd = list(csv.DictReader(fh))
    eq_cache = {}
    for r in rd:
        grp = r["group"]
        if grp not in ("G7AC_cell_rhs", "G11AC_cell_equilibria") and not (
                grp == "G11AC_identities" and r["quantity"].startswith(("T_eq F11", "v_eq F11", "Ccr="))):
            continue
        ref = float(r["value"])
        rt, at = float(r["rel_tol"] or 0), float(r["abs_tol"] or 0)
        form = r["rth_form"] or "A"
        if grp == "G7AC_cell_rhs":
            v, T, Vin = float(r["v_core_V"]), float(r["T_K"]), float(r["Vin_V"])
            Rs = float(r["RL_ohm"]) + RE
            cell = nbo2.Cell(Vin=Vin, RL=Rs, C=float(r["C_F"]))
            dv1, dT1 = nbo2.cell_rhs(v, T, cell, form, P64_AC)         # route 1
            g_ = float(nbo2.G(T, P64))
            dv2 = ((Vin - v) / Rs - g_ * v) / cell.C                      # route 2 (A06.8 equations)
            dT2 = float(nbo2.dTdt_core(v, T, form, P64))
            mine = (float(dv1), dv2) if r["quantity"].startswith("dv/dt") else (float(dT1), dT2)
        elif grp == "G11AC_cell_equilibria":
            Vin, Rs, C = float(r["Vin_V"]), float(r["RL_ohm"]) + RE, float(r["C_F"])
            key = (form, Vin, Rs)
            if key not in eq_cache:
                eq_cache[key] = nbo2.cell_equilibria(nbo2.Cell(Vin=Vin, RL=Rs, C=C), form, P64_AC, T_hi=T_HI)
            q = r["quantity"]
            k = int(q.split("[")[1].split("]")[0])
            e = eq_cache[key][k]
            J2, _ = ac_J_route2(e["V_V"], e["T_K"], Rs, C, form, e["metallic"])
            if q.startswith("T_eq"):
                mine = (e["T_K"], e["T_K"])
            elif q.startswith("v_eq"):
                mine = (e["V_V"], Vin / (1 + Rs * float(nbo2.G(e["T_K"], P64))))
            elif q.startswith("trace"):
                mine = (e["trace"], float(np.trace(J2)))
            else:
                mine = (e["det"], float(np.linalg.det(J2)))
        else:
            d = f11[form]
            if r["quantity"].startswith("T_eq"):
                mine = (d["T_K_f64"], float(mp.mpf(d["T_K"])))
            elif r["quantity"].startswith("v_eq"):
                mine = (0.34e-3 / float(nbo2.G(d["T_K_f64"], P64)), float(mp.mpf(d["v_core_V"])))
            else:
                mine = (d["Ccr_F_f64"], float(mp.mpf(d["Ccr_F"])))
        tol = max(rt * abs(ref), at)
        ok = all(abs(m - ref) <= tol for m in mine)
        rows.append({"id": r["id"], "group": grp, "quantity": r["quantity"], "form": r["rth_form"],
                     "ref": ref, "route1_or_f64": mine[0], "route2_or_mp": mine[1],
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
    OUT.mkdir(parents=True, exist_ok=True)
    # parameter consistency mp <-> float64 model
    pchk = {k: (float(getattr(M, k)), getattr(P64, k)) for k in
            ("A", "d", "Ea", "kB", "Cth", "sigma0", "TC", "Tamb", "Rins", "Rmet", "Re", "g", "c", "a0")}
    pchk["k_formB"] = (float(M.k), P64.kB_slope)
    bad = {k: v for k, v in pchk.items() if v[0] != v[1]}
    if bad:
        raise RuntimeError(f"mp/float64 parameter mismatch {bad}")
    G0dev = abs(float(M.G0) - P64.G0) / P64.G0
    gamdev = abs(float(M.gamma) - P64.gamma) / P64.gamma

    # ---- Part 1: Focus
    fz = {form: focus(form) for form in FORMS}
    vr = {form: vin_route(form, fz[form]) for form in FORMS}
    # ---- Part 2: pilot equilibria
    pil, idr = pilot(None)
    # Hopf points as extra identity locations ((i), (ii) both forms, (v) Form A)
    for form in FORMS:
        for z in fz[form]["trace_zeros"]:
            if not z["is_hopf"]:
                continue
            Vh = z["Vin_V_mp"]
            met = z["metallic"]
            mRs = mp.mpf("1300")
            mRL = mp.mpf("1000")
            lo, hi = ((M.Tamb, M.TC) if met is False else (M.TC, mp.mpf(T_HI))) if form == "A" else (M.Tamb, mp.mpf(T_HI))
            fa = lambda T: m_R_ac(T, Vh, mRs, form, met)
            a, b = mp_bracket(fa, z["T_K_mp"], lo, hi)
            Tac = mp_bisect(fa, a, b)
            fv = lambda T: m_R_v2(T, Vh, mRL, form, met)
            a, b = mp_bracket(fv, z["T_K_mp"], lo, hi)
            Tv2 = mp_illinois(fv, a, b)
            vac = Vh / (1 + mRs * mG(Tac))
            VV2 = m_NV_v2(Tv2, Vh, mRL)
            loc = f"{form} Hopf {z['segment']} Vin_H={mp.nstr(Vh, 12)}"
            idr.append({"item": "i", "form": form, "where": loc, "scope": "Hopf point (extra)",
                        "rel_mp": rel_err(Tac, Tv2), "rel_f64": ""})
            idr.append({"item": "ii", "form": form, "where": loc, "scope": "Hopf point (extra)",
                        "rel_mp": rel_err(VV2 / (1 + M.Re * mG(Tv2)), vac), "rel_f64": ""})
            if form == "A":
                T64 = float(Tac)
                cell = nbo2.Cell(Vin=float(Vh), RL=1300.0, C=1e-10)
                J = nbo2.cell_jacobian(float(vac), T64, cell, "A", P64_AC, met)
                idr += identity_v(Tac, vac, met, loc, "Hopf point (extra)", J[1, 1])
    # ---- Part 3: (iii), (iv)
    idr += identity_iii()
    idr += identity_iii_formB()
    rows_iv, f11 = identity_iv()
    idr += rows_iv
    # ---- Part 4
    unst = {form: unstable_intervals(form, fz[form]) for form in FORMS}
    hopf_pts = []
    for form in FORMS:
        for z in fz[form]["trace_zeros"]:
            hopf_pts.append(dict(z, form=form))
    Hset = sorted({Decimal(mp.nstr(z["Vin_V_mp"], 30, strip_zeros=False)) for z in hopf_pts if z["is_hopf"]})
    grid_rule = dr7(Hset)
    exceeds_any = {form: len(unst[form]) > 0 for form in FORMS}
    # ---- Part 5: test vectors
    tv = testvec_check(f11)

    # ---- comparison T-route vs Vin-route (spec method)
    cmp_routes = {}
    for form in FORMS:
        tz = [z for z in fz[form]["trace_zeros"] if z["in_range"]]
        vz = vr[form]["trace_zeros_vin_route"]
        pairs = []
        for z in tz:
            best = min(vz, key=lambda w: abs(w["Vin_H_V"] - float(z["Vin_V_mp"]))) if vz else None
            pairs.append({"segment_T_route": z["segment"], "segment_Vin_route": best["segment"] if best else None,
                          "Vin_T_route_mp": s(z["Vin_V_mp"], 20), "Vin_Vin_route_f64": best["Vin_H_V"] if best else None,
                          "abs_diff_V": abs(best["Vin_H_V"] - float(z["Vin_V_mp"])) if best else None})
        cmp_routes[form] = {"count_T_route_in_range_tr0": len(tz), "count_Vin_route_tr0": len(vz), "pairs": pairs,
                            "max_abs_diff_V": max((p["abs_diff_V"] for p in pairs if p["abs_diff_V"] is not None), default=None)}

    # ---- identity summary
    id_summary = {}
    declared = {"i": ("pilot",), "ii": ("pilot",), "iii": ("pilot RL",), "iv": ("Qgamma",), "v": ("pilot",)}
    for it in ("i", "ii", "iii", "iv", "v"):
        ent = {"tol_rel": "1e-12"}
        for part, sel in (("declared_scope", lambda r: r["scope"] in declared[it]),
                          ("extras_of_this_code", lambda r: r["scope"] not in declared[it]),
                          ("all", lambda r: True)):
            rr = [r for r in idr if r["item"] == it and sel(r)]
            mx = max((mp.mpf(r["rel_mp"]) for r in rr), default=mp.mpf(0))
            f64 = [r["rel_f64"] for r in rr if r["rel_f64"] != ""]
            ent[part] = {"n_evaluations": len(rr), "max_rel_mp": s(mx, 6),
                         "pass": bool(mx <= TOL_REL) if rr else None,
                         "max_rel_f64_not_binding": max(f64) if f64 else None,
                         "forms": sorted({r["form"] for r in rr}), "scopes": sorted({r["scope"] for r in rr})}
        ent["pass"] = bool(ent["all"]["pass"])
        id_summary[it] = ent
    for r in idr:
        r["pass"] = bool(mp.mpf(r["rel_mp"]) <= TOL_REL)

    # ---- counts per piece / segment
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
        counts[form] = c

    # ---- outputs
    hopf_fields = ["form", "piece", "segment", "side_of_TC", "is_hopf", "in_range", "det_positive", "T_K_mp",
                   "Vin_V_mp", "v_core_V_mp", "det_mp", "omega_H_rad_s", "f_H_Hz", "b11_mp", "dtr_dVin_per_sV",
                   "dRe_lambda_dVin_per_sV", "recheck_abs_tr_over_sqrt_det", "recheck_E605_condition_1e-9",
                   "abs_TC_distance_K", "flag_within_1e-5K_of_TC", "T_K_f64", "Vin_V_f64", "det_f64"]
    write_csv(OUT / "g2_hopf_points.csv", hopf_pts, hopf_fields)
    write_csv(OUT / "g2_pilot_equilibria_CH.csv", pil)
    id_fields = ["item", "form", "scope", "where", "variant", "rel_mp", "rel_f64", "pass", "Vin_V_mp", "Vin_V_f64",
                 "T_fold_AC_K", "T_fold_V2_K"]
    for r in idr:
        r["rel_mp"] = s(mp.mpf(r["rel_mp"]), 6)
    write_csv(OUT / "g2_identities.csv", idr, id_fields)
    write_csv(OUT / "g2_testvec_check.csv", tv)
    samples = []
    for form in FORMS:
        for (name, T, Vin, tr, det, b11) in fz[form]["curve_samples"]:
            samples.append({"form": form, "piece": name, "T_K": T, "Vin_eq_V": Vin, "trJ_100pF_per_s": tr,
                            "detJ_100pF_per_s2": det, "b11_J22_per_s": b11})
    write_csv(OUT / "g2_focus_curve_samples.csv", samples)

    results = {
        "check": "G2, DEC-NBO2-CIRCUIT declared check of the AC (A06.19 = spec §6.0), PRIMARY (Python)",
        "algebraic_only_no_trajectory": True,
        "precision": {"mp_dps": mp.mp.dps, "identity_tol_rel": "1e-12", "route": "mpmath 50 digits (A01.2)",
                      "float64": "reported, not binding"},
        "parameters_mp_vs_float64": {"all_equal": True, "G0_rel_dev": G0dev, "gamma_rel_dev": gamdev,
                                     "G0_S_mp": s(M.G0), "gamma_K_mp": s(M.gamma)},
        "focus": {
            "definition": "AC, C = 100 pF, R_L = 1 kOhm (R_s = 1300 Ohm), Vin in [0.800, 2.200] V; tr J = 0 with det J > 0",
            "forms": {form: {"pieces": fz[form]["pieces"], "folds": fz[form]["folds"], "segments": fz[form]["segments"],
                             "trace_zeros": fz[form]["trace_zeros"], "hopf_counts": counts[form]} for form in FORMS},
            "vin_route_spec_method": vr,
            "T_route_vs_Vin_route": cmp_routes,
        },
        "hopf_set_H": grid_rule,
        "exceeds_100pF_statement": {
            "range": "Vin in [0.800, 2.200] V, R_L = 1 kOhm, C = 100 pF",
            "per_form_exists_bias_with_detJ_pos_and_C_H_below_100pF": exceeds_any,
            "unstable_equilibrium_intervals": unst,
            "witness": [{"form": r["form"], "Vin_V": r["Vin_V"], "T_K": r["T_K_mp"], "C_H_F": r["C_H_F_mp"],
                         "det_sign": r["det_sign_mp"]}
                        for r in pil if r["RL_ohm"] == 1000.0 and r["Vin_V"] == "1.20"],
        },
        "stops": {"H_empty": grid_rule["H_empty"],
                  "100pF_exceeds_C_H_at_no_bias_formA": not exceeds_any["A"],
                  "100pF_exceeds_C_H_at_no_bias_formB": not exceeds_any["B"],
                  "any_stop": bool(grid_rule["H_empty"] or not (exceeds_any["A"] or exceeds_any["B"]))},
        "identities": id_summary,
        "F11_Qgamma": f11,
        "pilot_summary": {
            "n_equilibria": len(pil),
            "n_by_class": {cl: sum(1 for r in pil if r["class"] == cl) for cl in sorted({r["class"] for r in pil})},
            "route1_vs_route2_J_max_rel_dev_f64": max(r["route1_vs_route2_J_max_rel_dev_f64"] for r in pil),
            "class_mp_vs_f64_all_agree": all(r["class_agree_mp_f64"] for r in pil),
            "C_H_mp_vs_f64_max_rel": max((r["C_H_rel_mp_vs_f64"] for r in pil if r["C_H_rel_mp_vs_f64"] != ""), default=None),
            "formA_flagged_within_1e-5K_of_TC": sum(1 for r in pil if r["flag_formA_within_1e-5K_of_TC"]),
        },
        "testvec_check": {"n_rows": len(tv), "all_pass": all(r["pass"] for r in tv),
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
        "max_C_H_rel_A_vs_B": max((r["C_H_rel_A_vs_B"] for r in matched if r["C_H_rel_A_vs_B"] is not None), default=None),
        "max_dT_K_at_matched": max((r["dT_K"] for r in matched if r["matched_A"]), default=None),
        "count_mismatches_A_vs_B_nonsaddle": [r for r in ab if "count_mismatch" in r],
        "formB_saddles": [r for r in ab if "formB_saddles" in r],
        "note": "Form A has no ordinary saddle; its counterpart of the Form B saddle near TC is the pseudo-equilibrium at T = TC (spec §3.7)."}
    # ---- C_H summary per (form, R_L)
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
    # ---- analytic sanity bound: Form A, along the equilibrium curve b11 > 0 iff T^2 - gamma T + gamma Tamb < 0
    disc = mp.sqrt(M.gamma ** 2 - 4 * M.gamma * M.Tamb)
    results["formA_b11_positive_interval_K"] = [s((M.gamma - disc) / 2), s((M.gamma + disc) / 2)]
    # the bulky curve samples are in the CSV, not in the JSON
    with open(OUT / "g2_primary_results.json", "w") as fh:
        json.dump(jsonable(results), fh, indent=1, sort_keys=True)
    meta = {"script": str(Path(__file__).resolve().relative_to(ROOT)), "wall_time_s": round(time.time() - t0, 2),
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "mpmath": mp.__version__, "platform": platform.platform(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "utc_finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inputs_sha256": {p: sha256(ROOT / p) for p in INPUTS},
            "script_sha256": sha256(Path(__file__).resolve())}
    with open(OUT / "g2_run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)
    # SHA256SUMS: outputs, script, inputs
    lines = []
    for p in sorted(OUT.iterdir()):
        if p.name != "SHA256SUMS" and p.is_file():
            lines.append(f"{sha256(p)}  data/s6/g2_primary/{p.name}")
    lines.append(f"{sha256(Path(__file__).resolve())}  {Path(__file__).resolve().relative_to(ROOT)}")
    for pth in INPUTS:
        lines.append(f"{sha256(ROOT / pth)}  {pth}")
    (OUT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps(jsonable({"H": grid_rule, "counts": counts, "identities": id_summary, "stops": results["stops"],
                               "exceeds": exceeds_any, "unstable": unst, "routes": cmp_routes,
                               "testvec": results["testvec_check"], "pilot": results["pilot_summary"],
                               "wall_s": meta["wall_time_s"]}), indent=1))


if __name__ == "__main__":
    main()
