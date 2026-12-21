#!/usr/bin/env python3
"""R01-R04 = E6.01-E6.04 (algebraic; no time integration).  PRIMARY code (Python).

newspec_section06.md E6.01-E6.04 with the A06.20 dated notes (AC; V2 beside it where the run list
says so), run list rows R01-R04.  G2 values (identities (i)-(v), the Focus, H) are REPORTED from
data/s6/g2_primary (the primary's own G2 output, hash-checked here) and reports/s6/g2_judge.md, not
recomputed (A06.19).

R01 (E6.01): core only, Form B, kB = 8.62e-5 and the kB = 8.617e-5 variant.  Qalpha V = 0.5 V,
     Qbeta V = 0.65 V (root nearest 1069.9 K), Qgamma V = 0.8 V (root nearest 648.6 K) and Qgamma
     by I = 0.34 mA (root nearest 648.6 K).  T, I, R1, R2, L, p, z, Ccr = -L/(R1 R2),
     fc from w_c^2 = -R1 R2^2/(L^2 (R1 + R2)).  Acceptance vs Table II (3 %, T 3 K, Ccr 3 %, fc 1 %,
     printed-V definition); kB variant moves Qgamma's T by < 1 K; G10 test-vector rows.
R02 (E6.02): AC (core DC curve, Eqs. 25-26 with Re = 0) with load lines v = Vin - Rs i, Vin in
     {1.0, ..., 1.5} V, R_L = 1 kOhm; V2 M* curve as overlay; T grid 300-2000 K, 20001 points per
     branch (Form B: one grid plus 2001 points on [TC - 2, TC + 2] K); N_v, N_T, attracting/
     repelling pieces (sign of dN_T/dT), knees, Form A escaping segment (analytic vs sign changes of
     dT/dt|ins and dT/dt|met on T = TC, 1e-12 V), Vin* and the upper threshold; N_T = N_v
     intersections vs the E6.03 equilibria (|dT| < 1e-9 K).
R03 (E6.03): pilot grid Vin 0.90..2.00 (23) x R_L {500, 1000, 2000, 5000} (Rs = R_L + 300) x
     C {1e-13..1e-9} (5) x Forms A, B = 920 points, AC and V2 (overlay).  Equilibria, J entries,
     det sign, J22, C_H or 'stable for all C' or saddle, class at each C, Form A pseudo-equilibria
     with their saddle-type flag; (c) analytic J vs central-difference J (1e-6 rel step) within
     1e-6 rel (with a step-refinement diagnostic where it fails); (f) L6/L7 probe roots and counts.
R04 (E6.04): AC P1 = core port (Z_P1 = Z_M), V2 P1 = M* port (Re + Z_M); Forms A, B.  (a) along
     the DC curve, T in [300, 2000] K (Form A excludes |T - TC| < 1e-3 K), 20001 points per branch;
     (b) at every E6.03 pilot equilibrium at R_L = 1 kOhm.  R1, R2, L, p, min Re Z_P1 closed form and
     on a 4001-point log w grid on [1e3, 1e16] rad/s, Chua flags (i), (iv), class; P2 polynomial
     roots vs eig(J) at the five pilot C.  The 'three properties' table takes the oscillation
     label from R06 (filled by the R06 summary step).
Run:  python3 experiments/s6/r01_r04_algebraic.py
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import csv
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402
from s6_lib import nb   # noqa: E402

SCRIPT = "experiments/s6/r01_r04_algebraic.py"
P = L.P64
PAC = L.P_AC
RE = L.RE
G2DIR = L.ROOT / "data" / "s6" / "g2_primary"


def outdir(run):
    d = L.ROOT / "data" / "s6" / run / "primary"
    d.mkdir(parents=True, exist_ok=True)
    return d


def g2_inputs() -> dict:
    """Hash-check the primary G2 output folder and return its results JSON."""
    ok = []
    for line in open(G2DIR / "SHA256SUMS"):
        h, f = line.strip().split(None, 1)
        f = f.strip().lstrip("*")
        path = (G2DIR / f) if (G2DIR / f).exists() else (L.ROOT / f)
        ok.append((f, path.exists() and L.sha256_file(path) == h))
    res = json.load(open(G2DIR / "g2_primary_results.json"))
    return {"sha256sums_check": ok, "all_ok": all(o for _, o in ok), "results": res}


# =============================================================================================
# R01
# =============================================================================================
TABLE_II = {"Qalpha": {"I_A": 0.011e-3, "V_V": 0.5, "T_K": 307.0, "R1_ohm": 34234.2, "R2_ohm": 10376.7, "L_H": 1.16e-6},
            "Qbeta": {"I_A": 0.79e-3, "V_V": 0.65, "T_K": 1069.9, "R1_ohm": 821.5, "R2_ohm": -2.5, "L_H": 4.94e-13},
            "Qgamma": {"I_A": 0.34e-3, "V_V": 0.8, "T_K": 648.6, "R1_ohm": -410.5, "R2_ohm": 2741.6, "L_H": 1.43e-7}}
CCR_SRC, FC_SRC = 1.27e-13, 1.27e9


def core_point(V, T, p):
    ss = nb.small_signal_core(V, T, "B", p)
    R1, R2, Lh = ss["R1_ohm"], ss["R2_ohm"], ss["L_H"]
    ccr = -Lh / (R1 * R2)
    wc2 = -R1 * R2 ** 2 / (Lh ** 2 * (R1 + R2))
    return {"V_V": V, "T_K": T, "I_A": ss["I_A"], "R1_ohm": R1, "R2_ohm": R2, "L_H": Lh, "p_per_s": ss["pole_per_s"],
            "z_per_s": ss["zero_per_s"], "Ccr_F": ccr, "fc_Hz": (math.sqrt(wc2) / (2 * math.pi)) if wc2 > 0 else None,
            "wc2": wc2, "a11": ss["a11"], "a12": ss["a12"], "b11": ss["b11"], "b12": ss["b12"], "c0": ss["c0"]}


def r01(g2) -> dict:
    out = {"experiment": "E6.01", "cases": {}}
    for kbname, p in (("kB=8.62e-5", P), ("kB=8.617e-5", replace(P, kB=8.617e-5))):
        cases = {}
        for name, V, Tn in (("Qalpha", 0.5, None), ("Qbeta", 0.65, 1069.9), ("Qgamma", 0.8, 648.6)):
            roots = [r["T_K"] for r in nb.stationary_T_core(V, "B", p)]
            T = roots[0] if Tn is None else min(roots, key=lambda t: abs(t - Tn))
            cases[name] = core_point(V, T, p)
            cases[name]["all_roots_K"] = roots
        I0 = 0.34e-3
        f = lambda T: I0 ** 2 / nb.G(T, p) - (np.asarray(T) - p.Tamb) / nb.Rth(T, "B", p)   # noqa: E731
        roots = nb._grid_roots(f, nb._T_grid("B", p, p.Tamb, 2500.0))
        T = min(roots, key=lambda t: abs(t - 648.6))
        V = I0 / float(nb.G(T, p))
        cases["Qgamma_I0.34mA"] = core_point(V, T, p)
        cases["Qgamma_I0.34mA"]["all_roots_K"] = roots
        out["cases"][kbname] = cases
    # acceptance (printed-V definition, kB = 8.62e-5)
    acc = {}
    c = out["cases"]["kB=8.62e-5"]
    for name, ref in TABLE_II.items():
        row = {}
        for q in ("I_A", "R1_ohm", "R2_ohm", "L_H"):
            rel = abs(c[name][q] / ref[q] - 1)
            row[q] = {"value": c[name][q], "table_II": ref[q], "rel_dev": rel, "pass_3pct": bool(rel <= 0.03)}
        dT = abs(c[name]["T_K"] - ref["T_K"])
        row["T_K"] = {"value": c[name]["T_K"], "table_II": ref["T_K"], "abs_dev_K": dT, "pass_3K": bool(dT <= 3.0)}
        acc[name] = row
    ccr_rel = abs(c["Qgamma"]["Ccr_F"] / CCR_SRC - 1)
    fc_rel = abs(c["Qgamma"]["fc_Hz"] / FC_SRC - 1)
    acc["Ccr_Qgamma"] = {"value": c["Qgamma"]["Ccr_F"], "source": CCR_SRC, "rel_dev": ccr_rel, "pass_3pct": bool(ccr_rel <= 0.03)}
    acc["fc_Qgamma"] = {"value": c["Qgamma"]["fc_Hz"], "source": FC_SRC, "rel_dev": fc_rel, "pass_1pct": bool(fc_rel <= 0.01)}
    acc["Ccr_Qgamma_I0.34mA_alongside"] = {"value": c["Qgamma_I0.34mA"]["Ccr_F"], "rel_dev_vs_source": abs(c["Qgamma_I0.34mA"]["Ccr_F"] / CCR_SRC - 1)}
    acc["fc_Qgamma_I0.34mA_alongside"] = {"value": c["Qgamma_I0.34mA"]["fc_Hz"],
                                          "rel_dev_vs_source": abs(c["Qgamma_I0.34mA"]["fc_Hz"] / FC_SRC - 1) if c["Qgamma_I0.34mA"]["fc_Hz"] else None}
    dTk = abs(out["cases"]["kB=8.617e-5"]["Qgamma"]["T_K"] - c["Qgamma"]["T_K"])
    acc["kB_variant_Qgamma_dT_K"] = {"value": dTk, "pass_lt_1K": bool(dTk < 1.0)}
    # G10 test vectors
    tvr = []
    for r in L._tv_rows({"G10_tableII"}):
        q = r["quantity"]
        name = "Qalpha" if "alpha" in q else ("Qbeta" if "beta" in q else "Qgamma")
        key = ("T_K" if q.startswith("T stationary") else "I_A" if q.startswith("I ") else "R1_ohm" if q.startswith("R1")
               else "R2_ohm" if q.startswith("R2") else "L_H" if q.startswith("L ") else "p_per_s")
        x = c[name][key]
        ok, err, tol = L._tv_pass(x, r)
        tvr.append({"id": r["id"], "quantity": q, "value": x, "ref": float(r["value"]), "abs_err": err, "tol": tol, "pass": bool(ok)})
    acc["testvec_G10"] = {"rows": tvr, "all_pass": all(t["pass"] for t in tvr), "n": len(tvr)}
    acc["all_pass"] = bool(all(v["pass_3pct"] for n in TABLE_II for k, v in acc[n].items() if "pass_3pct" in v)
                           and all(acc[n]["T_K"]["pass_3K"] for n in TABLE_II) and acc["Ccr_Qgamma"]["pass_3pct"]
                           and acc["fc_Qgamma"]["pass_1pct"] and acc["kB_variant_Qgamma_dT_K"]["pass_lt_1K"] and acc["testvec_G10"]["all_pass"])
    out["acceptance"] = acc
    iv = g2["results"]["identities"]["iv"]
    out["identity_iv_from_G2"] = {"source": "data/s6/g2_primary/g2_primary_results.json identities.iv (primary G2); judge G2-e PASS",
                                  "pass": iv["pass"], "tol_rel": iv["tol_rel"], "all": iv["all"], "F11_Qgamma": g2["results"]["F11_Qgamma"]}
    return out


# =============================================================================================
# R02
# =============================================================================================
VIN_LL = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
RS1 = 1000.0 + RE


def curve_grid(form):
    if form == "A":
        return {"ins": (np.linspace(P.Tamb, P.TC, 20001), False), "met": (np.linspace(P.TC, 2000.0, 20001), True)}
    return {"all": (nb._T_grid("B", P, P.Tamb, 2000.0), None)}


def knees(form, met, lo, hi, p):
    g = np.linspace(lo + 1e-6, hi - 1e-6, 20001)
    if form == "B":
        g = np.union1d(g, np.linspace(P.TC - 2, P.TC + 2, 2001))
        g = g[(g > lo) & (g < hi)]
    d = nb.dc_curve_terminal_dvm_dT(g, form, p, met)
    out = []
    for k in np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]:
        Tk = brentq(lambda t: float(nb.dc_curve_terminal_dvm_dT(t, form, p, met)), g[k], g[k + 1], xtol=1e-13, rtol=4 * np.finfo(float).eps)
        vm, i, v = nb.dc_curve_terminal(Tk, form, p, met)
        out.append({"T_K": Tk, "v_node_V": float(vm), "v_core_V": float(v), "i_A": float(i),
                    "kind": "local_max" if d[k] > 0 else "local_min"})
    return out


def pieces(T, d):
    s = np.sign(d)
    out, start = [], 0
    for k in range(1, len(T)):
        if s[k] != s[start]:
            out.append({"T_from_K": float(T[start]), "T_to_K": float(T[k - 1]), "label": "attracting" if s[start] > 0 else "repelling"})
            start = k
    out.append({"T_from_K": float(T[start]), "T_to_K": float(T[-1]), "label": "attracting" if s[start] > 0 else "repelling"})
    return out


def r02(g2) -> dict:
    d = outdir("R02")
    out = {"experiment": "E6.02", "cell": "AC (core DC curve, Re = 0), V2 M* curve as overlay", "Rs_ohm": RS1, "forms": {}}
    curves = {}
    GTC = float(nb.G(P.TC, P))
    for form in ("A", "B"):
        fo = {"pieces": {}, "knees_AC_core": [], "knees_V2_Mstar": []}
        for br, (Tg, met) in curve_grid(form).items():
            v, i = nb.dc_curve_core(Tg, form, P, met)
            dv = nb.dc_curve_terminal_dvm_dT(Tg, form, PAC, met)
            vm, _, _ = nb.dc_curve_terminal(Tg, form, P, met)
            dvm = nb.dc_curve_terminal_dvm_dT(Tg, form, P, met)
            curves[f"{form}_{br}_T_K"] = Tg
            curves[f"{form}_{br}_AC_core_v_V"] = v
            curves[f"{form}_{br}_AC_core_i_A"] = i
            curves[f"{form}_{br}_AC_dNT_dT_V_per_K"] = dv
            curves[f"{form}_{br}_V2_Mstar_vm_V"] = vm
            curves[f"{form}_{br}_V2_dNT_dT_V_per_K"] = dvm
            sel = np.isfinite(dv) & (Tg > P.Tamb)
            fo["pieces"][br] = {"AC": pieces(Tg[sel], dv[sel]), "V2": pieces(Tg[sel], dvm[sel])}
            lo, hi = float(Tg[0]), float(Tg[-1])
            fo["knees_AC_core"] += knees(form, met, lo, hi, PAC)
            fo["knees_V2_Mstar"] += knees(form, met, lo, hi, P)
        for Vin in VIN_LL:
            curves[f"{form}_Nv_Vin{Vin}_V"] = Vin / (1.0 + RS1 * nb.G(curves[f"{form}_{list(curve_grid(form))[0]}_T_K"], P))
        out["forms"][form] = fo
    # Form A escaping segment (AC): analytic vs sign changes of dT/dt on T = TC
    vplus = math.sqrt((P.TC - P.Tamb) / (P.Rmet * GTC))
    vminus = math.sqrt((P.TC - P.Tamb) / (P.Rins * GTC))
    f_ins = lambda v: float(nb.dTdt_core(v, P.TC, "A", P, False))   # noqa: E731
    f_met = lambda v: float(nb.dTdt_core(v, P.TC, "A", P, True))    # noqa: E731
    r_ins = brentq(f_ins, 0.5, 1.2, xtol=1e-16, rtol=4 * np.finfo(float).eps)
    r_met = brentq(f_met, 0.5, 1.2, xtol=1e-16, rtol=4 * np.finfo(float).eps)
    esc = {"N_T_TCplus_V": vplus, "N_T_TCminus_V": vminus, "sign_change_dTdt_met_V": r_met, "sign_change_dTdt_ins_V": r_ins,
           "abs_dev_plus_V": abs(r_met - vplus), "abs_dev_minus_V": abs(r_ins - vminus),
           "pass_1e-12_V": bool(abs(r_met - vplus) <= 1e-12 and abs(r_ins - vminus) <= 1e-12),
           "ratio_sqrt_Rins_over_Rmet": vplus / vminus,
           "Vin_star_V": vplus * (1 + RS1 * GTC), "Vin_upper_V": vminus * (1 + RS1 * GTC),
           "V2_overlay_terminal": {"N_T_TCplus_V": vplus * (1 + RE * GTC), "N_T_TCminus_V": vminus * (1 + RE * GTC)}}
    out["formA_escaping_segment_AC"] = esc
    out["formA_pseudo_equilibrium_segment_AC"] = {"T_K": P.TC, "v_from_V": vplus, "v_to_V": vminus,
                                                  "i_from_A": GTC * vplus, "i_to_A": GTC * vminus,
                                                  "power_bounds_W": [(P.TC - P.Tamb) / P.Rmet, (P.TC - P.Tamb) / P.Rins]}
    # intersections N_T = N_v vs E6.03 equilibria
    inter = []
    for form in ("A", "B"):
        for Vin in VIN_LL:
            cell = nb.Cell(Vin, RS1, 1e-10)
            eqs = nb.cell_equilibria(cell, form, PAC)
            roots = []
            for br, (Tg, met) in curve_grid(form).items():
                Tg2 = np.linspace(Tg[0], 2500.0 if br != "ins" else Tg[-1], 40001) if br != "all" else nb._T_grid("B", P, P.Tamb, 2500.0)
                h = lambda T, met=met: nb.dc_curve_core(T, form, P, met)[0] - Vin / (1 + RS1 * nb.G(T, P))   # noqa: E731
                Tg2 = Tg2[Tg2 > P.Tamb]
                for r in nb._grid_roots(h, Tg2):
                    if form == "A" and ((met and r <= P.TC) or ((not met) and r > P.TC)):
                        continue
                    roots.append(r)
            roots = sorted(roots)
            eT = [e["T_K"] for e in eqs]
            pairs = [{"T_intersection_K": a, "T_equilibrium_K": b, "abs_dT_K": abs(a - b)} for a, b in zip(roots, eT)]
            inter.append({"form": form, "Vin_V": Vin, "n_intersections": len(roots), "n_equilibria": len(eT), "pairs": pairs,
                          "pass_1e-9K": bool(len(roots) == len(eT) and all(p_["abs_dT_K"] < 1e-9 for p_ in pairs))})
    out["NT_Nv_intersections_vs_E603"] = {"rows": inter, "all_pass": all(r["pass_1e-9K"] for r in inter)}
    out["load_lines"] = {"definition": "v = Vin - Rs*i, Rs = 1300 Ohm", "Vin_V": VIN_LL,
                         "i_intercept_A": [V / RS1 for V in VIN_LL], "v_intercept_V": VIN_LL}
    ident = g2["results"]["identities"]
    out["identities_from_G2"] = {"i": {"pass": ident["i"]["pass"], "all": ident["i"]["all"]},
                                 "iii": {"pass": ident["iii"]["pass"], "all": ident["iii"]["all"]},
                                 "source": "data/s6/g2_primary/g2_primary_results.json; judge G2-b, G2-d PASS"}
    np.savez_compressed(d / "e602_curves.npz", **curves)
    out["curves_file"] = "e602_curves.npz"
    return out


# =============================================================================================
# R03
# =============================================================================================
PILOT_VIN = [round(0.90 + 0.05 * k, 2) for k in range(23)]
PILOT_RL = [500.0, 1000.0, 2000.0, 5000.0]
PILOT_C = [1e-13, 1e-12, 1e-11, 1e-10, 1e-9]


def classify(eig):
    re, im = np.real(eig), np.imag(eig)
    if np.any(re > 0) and np.any(re < 0) and np.all(im == 0):
        return "saddle"
    st = "stable" if np.all(re < 0) else ("unstable" if np.all(re > 0) else "nonhyperbolic")
    kind = "focus" if np.any(im != 0) else "node"
    return f"{st} {kind}"


def ac_quantities(T, v, form, Rs, met):
    g_, gp = float(nb.G(T, P)), float(nb.dG_dT(T, P))
    R, Rp = float(nb.Rth(T, form, P, met)), float(nb.dRth_dT(T, form, P, met))
    a11, a12 = gp * v, g_
    b11 = (v * v * gp - (R - (T - P.Tamb) * Rp) / R ** 2) / P.Cth
    b12 = 2 * v * g_ / P.Cth
    c0 = a11 * b12 - a12 * b11
    return {"a11": a11, "a12": a12, "b11": b11, "b12": b12, "c0": c0}


def r03() -> dict:
    d = outdir("R03")
    rows, rows_v2, jac_rows = [], [], []
    for cellname in ("AC", "V2"):
        for form in ("A", "B"):
            for RL in PILOT_RL:
                for Vin in PILOT_VIN:
                    if cellname == "AC":
                        cell, pp = nb.Cell(Vin, RL + RE, 1e-10), PAC
                    else:
                        cell, pp = nb.Cell(Vin, RL, 1e-10), P
                    eqs = nb.cell_equilibria(cell, form, pp)
                    for k, e in enumerate(eqs):
                        J = e["J"]          # at C = 1e-10 (det sign and J22 independent of C)
                        det_sign = int(np.sign(e["det"]))
                        J22 = float(J[1, 1])
                        if det_sign < 0:
                            ch, ch_status = None, "saddle (det J < 0)"
                        elif J22 <= 0:
                            ch, ch_status = None, "stable for all C"
                        else:
                            Rsx = RL + RE if cellname == "AC" else RL
                            Y = float(nb._YH(e["T_K"], pp)[0])
                            ch, ch_status = (1.0 / Rsx + Y) / J22, "C_H"
                        row = {"cell": cellname, "form": form, "RL_ohm": RL, "Vin_V": Vin, "root_index": k, "T_K": e["T_K"],
                               "v_or_V_V": e["V_V"], "branch": e["branch"], "residual_W": e["residual_W"],
                               "J11_at_100pF": float(J[0, 0]), "J12_at_100pF": float(J[0, 1]), "J21": float(J[1, 0]), "J22": J22,
                               "det_sign": det_sign, "C_H_F": ch, "C_H_status": ch_status,
                               "TC_flag_within_1e-5K": bool(abs(e["T_K"] - P.TC) < 1e-5)}
                        for C in PILOT_C:
                            cellC = nb.Cell(Vin, cell.RL, C)
                            JC = nb.cell_jacobian(e["V_V"], e["T_K"], cellC, form, pp, e["metallic"])
                            eig = np.linalg.eigvals(JC)
                            row[f"class_C{C:g}"] = classify(eig)
                            row[f"trJ_C{C:g}"] = float(np.trace(JC))
                            row[f"detJ_C{C:g}"] = float(np.linalg.det(JC))
                            row[f"eig_C{C:g}"] = [[float(np.real(x)), float(np.imag(x))] for x in eig]
                            if cellname == "AC":
                                net = nb.Network(cellC, form, n=1, p=pp)
                                jc = L.jac_fd_check(net, [e["V_V"], e["T_K"]], (e["metallic"],))
                                rec = {"form": form, "RL_ohm": RL, "Vin_V": Vin, "root_index": k, "C_F": C, "T_K": e["T_K"],
                                       "max_rel": jc["max_rel"], "pass_1e-6": jc["pass_1e-6"]}
                                if not jc["pass_1e-6"]:
                                    rec["refined_step_max_rel"] = {f"{s:g}": L.jac_fd_check(net, [e["V_V"], e["T_K"]], (e["metallic"],), rel_step=s)["max_rel"]
                                                                   for s in (1e-7, 1e-8)}
                                jac_rows.append(rec)
                        (rows if cellname == "AC" else rows_v2).append(row)
    # pseudo-equilibria (Form A), AC and V2
    GTC = float(nb.G(P.TC, P))
    vplus = math.sqrt((P.TC - P.Tamb) / (P.Rmet * GTC))
    vminus = math.sqrt((P.TC - P.Tamb) / (P.Rins * GTC))
    pse = []
    for RL in PILOT_RL:
        for Vin in PILOT_VIN:
            vps = Vin / (1 + (RL + RE) * GTC)
            pse.append({"RL_ohm": RL, "Vin_V": Vin, "v_ps_V_AC": vps, "V_ps_V_V2": vps * (1 + RE * GTC),
                        "on_escaping_segment_pseudo_saddle": bool(vplus < vps < vminus)})
    n_points = len(PILOT_VIN) * len(PILOT_RL) * len(PILOT_C) * 2
    # (f) L6 / L7 (V2 probe values; T* placement independent by identity (i))
    L6 = {1.1: [432.32743], 1.2: [601.51257], 1.3: [696.24311], 1.4: [775.95906], 1.5: [849.29772, 1081.46781]}
    L7 = {1.1: (0, 1), 1.2: (0, 1), 1.3: (0, 1), 1.4: (1, 1), 1.5: (2, 2)}
    f_rows = []
    for Vin, Ts in L6.items():
        eqA = nb.cell_equilibria(nb.Cell(Vin, 1300.0, 1e-10), "A", PAC)
        eqV2_100 = nb.cell_equilibria(nb.Cell(Vin, 1000.0, 1e-10), "A", P)
        eqV2_1 = nb.cell_equilibria(nb.Cell(Vin, 1000.0, 1e-12), "A", P)
        eqAC_1 = nb.cell_equilibria(nb.Cell(Vin, 1300.0, 1e-12), "A", PAC)
        dT = [min(abs(e["T_K"] - t) for e in eqA) for t in Ts]
        f_rows.append({"Vin_V": Vin, "L6_T_K": Ts, "AC_T_K": [e["T_K"] for e in eqA], "max_abs_dT_K": max(dT),
                       "pass_L6_1e-5K": bool(max(dT) <= 1e-5 and len(eqA) == len(Ts)),
                       "L7_stable_100pF_1pF": L7[Vin],
                       "V2_stable_100pF_1pF": (sum(e["type"] == "stable" for e in eqV2_100), sum(e["type"] == "stable" for e in eqV2_1)),
                       "AC_stable_100pF_1pF": (sum(e["type"] == "stable" for e in eqA), sum(e["type"] == "stable" for e in eqAC_1))})
    for r in f_rows:
        r["pass_L7_V2_counts"] = bool(tuple(r["V2_stable_100pF_1pF"]) == tuple(r["L7_stable_100pF_1pF"]))
    out = {"experiment": "E6.03 pilot", "n_grid_points": n_points, "n_equilibria_AC": len(rows), "n_equilibria_V2": len(rows_v2),
           "acceptance_c_analytic_vs_fd_J": {"n": len(jac_rows), "n_pass": sum(r["pass_1e-6"] for r in jac_rows),
                                             "failures": [r for r in jac_rows if not r["pass_1e-6"]],
                                             "max_rel": max(r["max_rel"] for r in jac_rows)},
           "acceptance_f_L6_L7": f_rows,
           "pseudo_equilibria_formA": pse,
           "focus_and_H_from_G2": {"H_V": ["1.072422801574116771700527536265879714719", "1.796121029158688223809625669257861183623"],
                                   "source": "reports/s6/g2_judge.md §1 and §4; not recomputed (A06.19)"},
           "formA_vs_formB_AC": None}
    # A vs B comparison on AC rows (matched by T within 1 K)
    comp = []
    for RL in PILOT_RL:
        for Vin in PILOT_VIN:
            ra = [r for r in rows if r["form"] == "A" and r["RL_ohm"] == RL and r["Vin_V"] == Vin]
            rb = [r for r in rows if r["form"] == "B" and r["RL_ohm"] == RL and r["Vin_V"] == Vin]
            for a in ra:
                m = [b for b in rb if abs(b["T_K"] - a["T_K"]) < 1.0]
                if not m:
                    comp.append({"RL_ohm": RL, "Vin_V": Vin, "T_A_K": a["T_K"], "match": None})
                    continue
                b = m[0]
                diffs = [c for c in PILOT_C if a[f"class_C{c:g}"] != b[f"class_C{c:g}"]]
                comp.append({"RL_ohm": RL, "Vin_V": Vin, "T_A_K": a["T_K"], "T_B_K": b["T_K"], "class_diff_at_C": diffs})
            extra = [b for b in rb if not any(abs(b["T_K"] - a["T_K"]) < 1.0 for a in ra)]
            for b in extra:
                comp.append({"RL_ohm": RL, "Vin_V": Vin, "T_B_only_K": b["T_K"], "class_B": b["class_C1e-10"]})
    out["formA_vs_formB_AC"] = {"rows": comp, "n_class_disagreements_matched": sum(len(c.get("class_diff_at_C", [])) for c in comp),
                                "formB_only": [c for c in comp if "T_B_only_K" in c]}
    for name, rr in (("e603_pilot_AC.json", rows), ("e603_pilot_V2_overlay.json", rows_v2), ("e603_jac_fd_check.json", jac_rows)):
        L.write_json(d / name, rr)
    keys = ["cell", "form", "RL_ohm", "Vin_V", "root_index", "T_K", "v_or_V_V", "branch", "det_sign", "J22", "C_H_F", "C_H_status"] + \
           [f"class_C{c:g}" for c in PILOT_C] + [f"trJ_C{c:g}" for c in PILOT_C]
    with open(d / "e603_pilot_AC_and_V2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows + rows_v2:
            w.writerow(r)
    return out


# =============================================================================================
# R04
# =============================================================================================
W_GRID = np.logspace(3, 16, 4001)


def p1_class(c0, minre):
    if c0 < 0:
        return "strictly locally active"
    if minre < 0:
        return "edge of chaos"
    return "locally passive"


def la_point(T, v, form, met, Re_port):
    q = ac_quantities(T, v, form, None, met)
    a12, b11, c0 = q["a12"], q["b11"], q["c0"]
    num = q["a11"] * q["b12"]
    R1 = -b11 / c0
    R2 = num / (a12 * c0)
    Lh = num / c0 ** 2
    minre_cf = Re_port + R1 + min(0.0, R2)
    s = 1j * W_GRID
    Z = Re_port + (s - b11) / (s * a12 + c0)
    minre_grid = float(np.min(np.real(Z)))
    return {**q, "R1_ohm": R1, "R2_ohm": R2, "L_H": Lh, "p_per_s": -c0 / a12, "Re_plus_R1_ohm": Re_port + R1,
            "minReZ_closed_ohm": minre_cf, "minReZ_grid_ohm": minre_grid,
            "rel_dev_minReZ": abs(minre_grid - minre_cf) / abs(minre_cf) if minre_cf != 0 else float("inf"),
            "flag_i": bool(c0 < 0), "flag_iv": bool(minre_cf < 0), "class_closed": p1_class(c0, minre_cf),
            "class_grid": p1_class(c0, minre_grid)}


def r04() -> dict:
    d = outdir("R04")
    out = {"experiment": "E6.04", "dc_curve": {}, "equilibria": []}
    arrays = {}
    for form in ("A", "B"):
        grids = ({"ins": (np.linspace(P.Tamb + 1e-9, P.TC - 1e-3, 20001), False), "met": (np.linspace(P.TC + 1e-3, 2000.0, 20001), True)}
                 if form == "A" else {"all": (nb._T_grid("B", P, P.Tamb + 1e-9, 2000.0), None)})
        for br, (Tg, met) in grids.items():
            v = nb.dc_curve_core(Tg, form, P, met)[0]
            for cellname, Rep in (("AC_core_port", 0.0), ("V2_Mstar_port", RE)):
                recs = [la_point(float(T), float(vv), form, met, Rep) for T, vv in zip(Tg, v)]
                cls = np.array([r["class_closed"] for r in recs])
                agree = all(r["class_closed"] == r["class_grid"] for r in recs)
                rel = np.array([r["rel_dev_minReZ"] for r in recs])
                segs, start = [], 0
                for k in range(1, len(Tg)):
                    if cls[k] != cls[start]:
                        segs.append({"T_from_K": float(Tg[start]), "T_to_K": float(Tg[k - 1]), "class": str(cls[start])})
                        start = k
                segs.append({"T_from_K": float(Tg[start]), "T_to_K": float(Tg[-1]), "class": str(cls[start])})
                key = f"{form}_{br}_{cellname}"
                finite = rel[np.isfinite(rel)]
                out["dc_curve"][key] = {"n_points": len(Tg), "class_segments": segs, "classification_closed_vs_grid_agree": bool(agree),
                                        "max_rel_dev_minReZ": float(np.max(finite)) if len(finite) else None,
                                        "n_rel_dev_gt_1e-9": int(np.sum(finite > 1e-9)),
                                        "worst_points": [{"T_K": float(Tg[k]), "rel": float(rel[k]), "minReZ_closed": recs[k]["minReZ_closed_ohm"]}
                                                         for k in np.argsort(-np.nan_to_num(rel, posinf=0))[:5]]}
                arrays[f"{key}_T_K"] = Tg
                for fld in ("R1_ohm", "R2_ohm", "L_H", "minReZ_closed_ohm", "minReZ_grid_ohm", "c0"):
                    arrays[f"{key}_{fld}"] = np.array([r[fld] for r in recs])
    # (b) equilibria at R_L = 1 kOhm (AC and V2)
    eqrows = []
    for cellname in ("AC", "V2"):
        for form in ("A", "B"):
            for Vin in PILOT_VIN:
                if cellname == "AC":
                    cell, pp, Rep, Rs = nb.Cell(Vin, 1300.0, 1e-10), PAC, 0.0, 1300.0
                else:
                    cell, pp, Rep, Rs = nb.Cell(Vin, 1000.0, 1e-10), P, RE, 1000.0
                for k, e in enumerate(nb.cell_equilibria(cell, form, pp)):
                    T = e["T_K"]
                    vcore = e["V_V"] if cellname == "AC" else float(nb.electrode_split(e["V_V"], T, P)[0])
                    lp = la_point(T, vcore, form, e["metallic"], Rep)
                    row = {"cell": cellname, "form": form, "Vin_V": Vin, "root_index": k, "T_K": T, "v_core_V": vcore, **lp}
                    a12, b11, c0 = lp["a12"], lp["b11"], lp["c0"]
                    p2 = {}
                    for C in PILOT_C:
                        if cellname == "AC":
                            # (s C + 1/Rs)(s - b11) + (s a12 + c0) = 0
                            coeffs = [C, 1.0 / Rs - C * b11 + a12, c0 - b11 / Rs]
                        else:
                            # (s C + 1/RL) N(s) + D(s), N = s (1 + Re a12) + Re c0 - b11, D = s a12 + c0
                            n1, n0 = 1 + RE * a12, RE * c0 - b11
                            coeffs = [C * n1, C * n0 + n1 / Rs + a12, n0 / Rs + c0]
                        roots = np.sort_complex(np.roots(coeffs))
                        JC = nb.cell_jacobian(e["V_V"], T, nb.Cell(Vin, cell.RL, C), form, pp, e["metallic"])
                        eig = np.sort_complex(np.linalg.eigvals(JC))
                        rel = float(np.max(np.abs(roots - eig) / np.abs(eig)))
                        p2[f"C{C:g}"] = {"roots": [[float(np.real(x)), float(np.imag(x))] for x in roots],
                                         "eig": [[float(np.real(x)), float(np.imag(x))] for x in eig], "max_rel": rel,
                                         "pass_1e-9": bool(rel < 1e-9), "stable": bool(np.all(np.real(eig) < 0))}
                    row["P2_vs_eigJ"] = p2
                    eqrows.append(row)
    out["equilibria"] = eqrows
    out["acceptance"] = {
        "a_P2_roots_eq_eigJ_1e-9": {"n": sum(len(r["P2_vs_eigJ"]) for r in eqrows),
                                    "n_pass": sum(v["pass_1e-9"] for r in eqrows for v in r["P2_vs_eigJ"].values()),
                                    "max_rel": max(v["max_rel"] for r in eqrows for v in r["P2_vs_eigJ"].values())},
        "b_minReZ_closed_vs_grid_1e-9_equilibria": {"n": len(eqrows), "n_pass": sum(r["rel_dev_minReZ"] <= 1e-9 for r in eqrows),
                                                    "max_rel": max(r["rel_dev_minReZ"] for r in eqrows),
                                                    "failures": [{k: r[k] for k in ("cell", "form", "Vin_V", "T_K", "minReZ_closed_ohm", "minReZ_grid_ohm", "rel_dev_minReZ")}
                                                                 for r in eqrows if r["rel_dev_minReZ"] > 1e-9]},
        "c_class_closed_vs_grid_equilibria": all(r["class_closed"] == r["class_grid"] for r in eqrows),
        "c_class_closed_vs_grid_dc_curve": all(v["classification_closed_vs_grid_agree"] for v in out["dc_curve"].values())}
    np.savez_compressed(d / "e604_dc_curve_local_activity.npz", **arrays)
    keys = ["cell", "form", "Vin_V", "root_index", "T_K", "v_core_V", "R1_ohm", "R2_ohm", "L_H", "p_per_s", "Re_plus_R1_ohm",
            "minReZ_closed_ohm", "minReZ_grid_ohm", "rel_dev_minReZ", "flag_i", "flag_iv", "class_closed", "class_grid"]
    with open(d / "e604_equilibria_RL1k.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in eqrows:
            w.writerow(r)
    # three-properties table (P1 class, stability at 1 pF and 100 pF); oscillation label filled from R06
    tp = []
    for Vin in (1.2, 1.4, 1.5):
        for r in eqrows:
            if r["cell"] == "AC" and abs(r["Vin_V"] - Vin) < 1e-12:
                tp.append({"Vin_V": Vin, "form": r["form"], "T_K": r["T_K"], "P1_class": r["class_closed"],
                           "stable_1pF": r["P2_vs_eigJ"]["C1e-12"]["stable"], "stable_100pF": r["P2_vs_eigJ"]["C1e-10"]["stable"],
                           "oscillation_label_E606": "filled from R06 (IC1, IC3) by r06_summary.py"})
    out["three_properties_table_partial"] = tp
    return out


def main():
    t0 = time.perf_counter()
    g2 = g2_inputs()
    hashes = L.code_hashes([SCRIPT])
    meta = {"script": SCRIPT, "code_sha256": hashes, "platform": L.platform_info(), "g2_inputs_hash_check": g2["sha256sums_check"],
            "g2_inputs_all_ok": g2["all_ok"]}
    for run, fn in (("R01", lambda: r01(g2)), ("R02", lambda: r02(g2)), ("R03", r03), ("R04", r04)):
        t1, c1 = time.perf_counter(), time.process_time()
        res = fn()
        res["meta"] = meta
        res["wall_s"] = time.perf_counter() - t1
        res["cpu_s"] = time.process_time() - c1
        L.write_json(outdir(run) / f"{run.lower()}_results.json", res)
        print(run, f"wall {res['wall_s']:.2f} s", flush=True)
    for run in ("R01", "R02", "R03", "R04"):
        L.write_sha256sums(outdir(run))
    print(f"total {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
