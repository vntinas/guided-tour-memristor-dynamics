#!/usr/bin/env python3
"""R02-V2, R03-V2, R04-V2 = E6.02-E6.04 on V2 under fallback B (A06.16; A06.37 (b)).  Algebraic,
no time integration.  PRIMARY code (Python).

V2 (spec §3.1-V2, C across M* = R_e + M; "COMBO, labelled"); PS-1-V2: R_L = 1 kOhm, R_e = 300 Ohm,
C = 100 pF across M*.  Every experiment exactly as specified (and as run for the AC in wave 1,
experiments/s6/r01_r04_algebraic.py), on V2's counterpart parameter set: the V2 equations are
§3.1-V2 / §3.2 / §3.3 / §3.7 (terminal voltage V), with R_L itself (not R_L + R_e) as the load.
G2-V2 values (identities (i)-(v), the V2 Focus, H_V2) are REPORTED from data/s6/G2_V2/primary
(hash-checked) and reports/s6/g2v2_judge.md §1, not recomputed (A06.19, carried by A06.37 (b)).
No AC value is used: the wave-1 helper functions (knees, pieces, classify, la_point, ...) are
imported as code only; no AC data file is read.

R02-V2 (E6.02): DC curve of M* (Eqs. 25-26 mapped to the terminal, V_dc = v (1 + R_e G)), per
     branch, with V2 load lines V = Vin - R_L I, Vin in {1.0, ..., 1.5} V, R_L = 1 kOhm; the core
     curve beside it (information); T grid 300-2000 K, 20001 points per branch (Form B: one grid plus
     2001 points on [TC - 2, TC + 2] K); N_V(T) = Vin (1 + Re G)/(1 + (RL + Re) G),
     N_T(T) = (1 + Re G) sqrt((T - Tamb)/(Rth G)); attracting/repelling pieces (sign of dN_T/dT);
     knees (temperatures and terminal voltages); Form A escaping segment (analytic N_T(TC+-) vs sign
     changes of dT/dt|ins and dT/dt|met on T = TC as functions of V, 1e-12 V); pseudo-equilibrium
     segment; Vin* and the upper threshold; N_T = N_V intersections vs the E6.03 V2 equilibria
     (|dT| < 1e-9 K).
R03-V2 (E6.03): pilot grid Vin 0.90..2.00 (23) x R_L {500, 1000, 2000, 5000} x C {1e-13..1e-9} (5)
     x Forms A, B = 920 points, V2.  Equilibria, J entries, det sign, J22, C_H = (1/R_L + Y)/J22 or
     'stable for all C' or saddle, class at each C, Form A pseudo-equilibria (V_ps = N_V(TC)) with
     their pseudo-saddle flag; (c) analytic J vs central-difference J (1e-6 rel step) within 1e-6
     rel on V2 (step-refinement diagnostic where it fails); (f) L6/L7 probe roots (V2 values) to
     1e-5 K and the stability counts at 100 pF / 1 pF; Form A vs Form B class comparison; C_H
     consistency with the G2-V2 pilot table (same lineage, information).
R04-V2 (E6.04): P1 = M* port, Z_P1 = R_e + Z_M (§3.3; A06.20 "the M* port for V2"); Forms A, B.
     (a) along the M* DC curve, T in [300, 2000] K (Form A excludes |T - TC| < 1e-3 K), 20001 points
     per branch (the core port beside it, information); (b) at every E6.03 pilot equilibrium at
     R_L = 1 kOhm.  R1, R2, L, p, Re + R1, min Re Z_P1 closed form and on a 4001-point log w grid on
     [1e3, 1e16] rad/s, Chua flags (i), (iv), class; P2 polynomial (s C + 1/R_L) N(s) + D(s) roots vs
     eig(J) at the five pilot C.  The 'three properties' table takes the oscillation label from
     R06-V2 (filled by r06_v2_summary.py).
Run:  nice -n 10 python3 experiments/s6/r02_r04_v2_algebraic.py
Output: data/s6/R02_V2/primary, R03_V2/primary, R04_V2/primary (each with SHA256SUMS).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import csv
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L          # noqa: E402
import s6v2_lib as V2       # noqa: E402
import r01_r04_algebraic as W1   # noqa: E402  (code only: knees, pieces, classify, la_point, constants of the spec grid)
from s6_lib import nb       # noqa: E402

SCRIPT = "experiments/s6/r02_r04_v2_algebraic.py"
EXTRA_CODE = [SCRIPT, "experiments/s6/r01_r04_algebraic.py"] + V2.CODE_FILES_V2
P = L.P64
RE = P.Re
RL1 = 1000.0
VIN_LL = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
PILOT_VIN, PILOT_RL, PILOT_C = W1.PILOT_VIN, W1.PILOT_RL, W1.PILOT_C   # spec E6.03 pilot grid (not results)


def outdir(run):
    d = L.ROOT / "data" / "s6" / f"{run}_V2" / "primary"
    d.mkdir(parents=True, exist_ok=True)
    return d


def curve_grid(form):
    if form == "A":
        return {"ins": (np.linspace(P.Tamb, P.TC, 20001), False), "met": (np.linspace(P.TC, 2000.0, 20001), True)}
    return {"all": (nb._T_grid("B", P, P.Tamb, 2000.0), None)}


def NV(T, Vin, RL=RL1):
    g = nb.G(T, P)
    return Vin * (1.0 + RE * g) / (1.0 + (RL + RE) * g)


# =============================================================================================
# R02-V2
# =============================================================================================
def r02(g2) -> dict:
    d = outdir("R02")
    out = {"experiment": "E6.02 on V2", "cell": "V2: DC curve of M* (terminal), load lines V = Vin - RL I; core curve beside it (information)",
           "RL_ohm": RL1, "Re_ohm": RE, "forms": {}}
    curves = {}
    GTC = float(nb.G(P.TC, P))
    for form in ("A", "B"):
        fo = {"pieces_NT_terminal": {}, "knees_V2_Mstar": [], "knees_core_information": []}
        for br, (Tg, met) in curve_grid(form).items():
            vm, i, v = nb.dc_curve_terminal(Tg, form, P, met)
            dvm = nb.dc_curve_terminal_dvm_dT(Tg, form, P, met)
            dv = nb.dc_curve_terminal_dvm_dT(Tg, form, L.P_AC, met)     # core curve slope (information)
            curves[f"{form}_{br}_T_K"] = Tg
            curves[f"{form}_{br}_V2_Mstar_V_dc_V"] = vm
            curves[f"{form}_{br}_V2_I_dc_A"] = i
            curves[f"{form}_{br}_core_v_dc_V"] = v
            curves[f"{form}_{br}_V2_dNT_dT_V_per_K"] = dvm
            sel = np.isfinite(dvm) & (Tg > P.Tamb)
            fo["pieces_NT_terminal"][br] = W1.pieces(Tg[sel], dvm[sel])
            lo, hi = float(Tg[0]), float(Tg[-1])
            fo["knees_V2_Mstar"] += W1.knees(form, met, lo, hi, P)
            fo["knees_core_information"] += W1.knees(form, met, lo, hi, L.P_AC)
        Tref = curves[f"{form}_{list(curve_grid(form))[0]}_T_K"]
        for Vin in VIN_LL:
            curves[f"{form}_NV_Vin{Vin}_V"] = NV(Tref, Vin)
        out["forms"][form] = fo
    # Form A escaping segment on T = TC, terminal voltage V (spec §3.7)
    vplus = math.sqrt((P.TC - P.Tamb) / (P.Rmet * GTC))
    vminus = math.sqrt((P.TC - P.Tamb) / (P.Rins * GTC))
    Vp, Vm = vplus * (1 + RE * GTC), vminus * (1 + RE * GTC)
    f_ins = lambda V: float(nb.dTdt_terminal(V, P.TC, "A", P, False))   # noqa: E731
    f_met = lambda V: float(nb.dTdt_terminal(V, P.TC, "A", P, True))    # noqa: E731
    r_ins = brentq(f_ins, 0.5, 1.3, xtol=1e-16, rtol=4 * np.finfo(float).eps)
    r_met = brentq(f_met, 0.5, 1.3, xtol=1e-16, rtol=4 * np.finfo(float).eps)
    Rs = RL1 + RE
    esc = {"N_T_TCplus_V": Vp, "N_T_TCminus_V": Vm, "sign_change_dTdt_met_V": r_met, "sign_change_dTdt_ins_V": r_ins,
           "abs_dev_plus_V": abs(r_met - Vp), "abs_dev_minus_V": abs(r_ins - Vm),
           "pass_1e-12_V": bool(abs(r_met - Vp) <= 1e-12 and abs(r_ins - Vm) <= 1e-12),
           "ratio_sqrt_Rins_over_Rmet": Vp / Vm,
           "Vin_star_V_(N_V(TC)=N_T(TC+))": vplus * (1 + Rs * GTC), "Vin_upper_V_(N_V(TC)=N_T(TC-))": vminus * (1 + Rs * GTC),
           "core_values_information": {"v_TCplus_V": vplus, "v_TCminus_V": vminus}}
    segA = {s["segment"]: s for s in V2.segments(g2, "A")}
    esc["Vin_star_vs_G2V2_A-met-seg0_Vin_lo_abs_V"] = abs(esc["Vin_star_V_(N_V(TC)=N_T(TC+))"] - float(Decimal(segA["A-met-seg0"]["Vin_lo_V"])))
    esc["Vin_upper_vs_G2V2_A-ins-seg0_Vin_hi_abs_V"] = abs(esc["Vin_upper_V_(N_V(TC)=N_T(TC-))"] - float(Decimal(segA["A-ins-seg0"]["Vin_hi_V"])))
    out["formA_escaping_segment_V2"] = esc
    out["formA_pseudo_equilibrium_segment_V2_Mstar"] = {"T_K": P.TC, "V_from_V": Vp, "V_to_V": Vm, "I_from_A": GTC * vplus,
                                                        "I_to_A": GTC * vminus,
                                                        "core_power_bounds_W": [(P.TC - P.Tamb) / P.Rmet, (P.TC - P.Tamb) / P.Rins],
                                                        "plot": "dashed, labelled pseudo-equilibria (spec §3.7)"}
    # N_T = N_V intersections vs E6.03 V2 equilibria
    inter = []
    for form in ("A", "B"):
        for Vin in VIN_LL:
            eqs = nb.cell_equilibria(nb.Cell(Vin, RL1, 1e-10), form, P)
            roots = []
            for br, (Tg, met) in curve_grid(form).items():
                Tg2 = (np.linspace(Tg[0], 2500.0 if br != "ins" else Tg[-1], 40001) if br != "all"
                       else nb._T_grid("B", P, P.Tamb, 2500.0))
                h = lambda T, met=met: nb.dc_curve_terminal(T, form, P, met)[0] - NV(T, Vin)   # noqa: E731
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
    out["NT_NV_intersections_vs_E603_V2"] = {"rows": inter, "all_pass": all(r["pass_1e-9K"] for r in inter)}
    out["load_lines"] = {"definition": "V = Vin - RL*I, RL = 1000 Ohm (V2)", "Vin_V": VIN_LL,
                         "I_intercept_A": [V / RL1 for V in VIN_LL], "V_intercept_V": VIN_LL}
    ident = g2["results"]["identities"]
    out["identities_from_G2V2"] = {"i": {"pass": ident["i"]["pass"], "all": ident["i"]["all"]},
                                   "iii": {"pass": ident["iii"]["pass"], "all": ident["iii"]["all"]},
                                   "source": "data/s6/G2_V2/primary/g2v2_primary_results.json (primary G2-V2); judged PASS in reports/s6/g2v2_judge.md §1"}
    np.savez_compressed(d / "e602v2_curves.npz", **curves)
    out["curves_file"] = "e602v2_curves.npz"
    return out


# =============================================================================================
# R03-V2
# =============================================================================================
def r03(g2) -> dict:
    d = outdir("R03")
    rows, jac_rows = [], []
    for form in ("A", "B"):
        for RL in PILOT_RL:
            for Vin in PILOT_VIN:
                cell = nb.Cell(Vin, RL, 1e-10)
                eqs = nb.cell_equilibria(cell, form, P)
                for k, e in enumerate(eqs):
                    J = e["J"]          # at C = 1e-10 (det sign and J22 independent of C)
                    det_sign = int(np.sign(e["det"]))
                    J22 = float(J[1, 1])
                    if det_sign < 0:
                        ch, ch_status = None, "saddle (det J < 0)"
                    elif J22 <= 0:
                        ch, ch_status = None, "stable for all C"
                    else:
                        Y = float(nb._YH(e["T_K"], P)[0])
                        ch, ch_status = (1.0 / RL + Y) / J22, "C_H"
                    row = {"cell": "V2", "form": form, "RL_ohm": RL, "Vin_V": Vin, "root_index": k, "T_K": e["T_K"],
                           "V_V": e["V_V"], "v_core_V": float(nb.electrode_split(e["V_V"], e["T_K"], P)[0]),
                           "branch": e["branch"], "metallic": e["metallic"], "residual_W": e["residual_W"],
                           "J11_at_100pF": float(J[0, 0]), "J12_at_100pF": float(J[0, 1]), "J21": float(J[1, 0]), "J22": J22,
                           "det_sign": det_sign, "C_H_F": ch, "C_H_status": ch_status,
                           "TC_flag_within_1e-5K": bool(abs(e["T_K"] - P.TC) < 1e-5)}
                    for C in PILOT_C:
                        cellC = nb.Cell(Vin, RL, C)
                        JC = nb.cell_jacobian(e["V_V"], e["T_K"], cellC, form, P, e["metallic"])
                        eig = np.linalg.eigvals(JC)
                        row[f"class_C{C:g}"] = W1.classify(eig)
                        row[f"trJ_C{C:g}"] = float(np.trace(JC))
                        row[f"detJ_C{C:g}"] = float(np.linalg.det(JC))
                        row[f"eig_C{C:g}"] = [[float(np.real(x)), float(np.imag(x))] for x in eig]
                        net = nb.Network(cellC, form, n=1, p=P)
                        jc = L.jac_fd_check(net, [e["V_V"], e["T_K"]], (e["metallic"],))
                        rec = {"form": form, "RL_ohm": RL, "Vin_V": Vin, "root_index": k, "C_F": C, "T_K": e["T_K"],
                               "max_rel": jc["max_rel"], "pass_1e-6": jc["pass_1e-6"]}
                        if not jc["pass_1e-6"]:
                            rec["refined_step_max_rel"] = {f"{s:g}": L.jac_fd_check(net, [e["V_V"], e["T_K"]], (e["metallic"],), rel_step=s)["max_rel"]
                                                           for s in (1e-7, 1e-8, 1e-9)}
                            rec["abs_T_minus_TC_K"] = abs(e["T_K"] - P.TC)
                        jac_rows.append(rec)
                    rows.append(row)
    # pseudo-equilibria (Form A), V2 terminal values (spec §3.7)
    GTC = float(nb.G(P.TC, P))
    vplus = math.sqrt((P.TC - P.Tamb) / (P.Rmet * GTC))
    vminus = math.sqrt((P.TC - P.Tamb) / (P.Rins * GTC))
    Vp, Vm = vplus * (1 + RE * GTC), vminus * (1 + RE * GTC)
    pse = []
    for RL in PILOT_RL:
        for Vin in PILOT_VIN:
            Vps = float(NV(P.TC, Vin, RL))
            pse.append({"RL_ohm": RL, "Vin_V": Vin, "V_ps_V": Vps, "N_T_TCplus_V": Vp, "N_T_TCminus_V": Vm,
                        "on_escaping_segment_pseudo_saddle": bool(Vp < Vps < Vm)})
    n_points = len(PILOT_VIN) * len(PILOT_RL) * len(PILOT_C) * 2
    # (f) L6 / L7 (probe values; V2 is the probe cell)
    L6 = {1.1: [432.32743], 1.2: [601.51257], 1.3: [696.24311], 1.4: [775.95906], 1.5: [849.29772, 1081.46781]}
    L7 = {1.1: (0, 1), 1.2: (0, 1), 1.3: (0, 1), 1.4: (1, 1), 1.5: (2, 2)}
    f_rows = []
    for Vin, Ts in L6.items():
        eq100 = nb.cell_equilibria(nb.Cell(Vin, RL1, 1e-10), "A", P)
        eq1 = nb.cell_equilibria(nb.Cell(Vin, RL1, 1e-12), "A", P)
        dT = [min(abs(e["T_K"] - t) for e in eq100) for t in Ts]
        cnt = (sum(e["type"] == "stable" for e in eq100), sum(e["type"] == "stable" for e in eq1))
        f_rows.append({"Vin_V": Vin, "L6_T_K": Ts, "V2_T_K_formA": [e["T_K"] for e in eq100], "max_abs_dT_K": max(dT),
                       "pass_L6_1e-5K": bool(max(dT) <= 1e-5 and len(eq100) == len(Ts)),
                       "L7_stable_100pF_1pF": L7[Vin], "V2_stable_100pF_1pF_formA": cnt,
                       "types_100pF": [e["type"] for e in eq100], "types_1pF": [e["type"] for e in eq1],
                       "pass_L7_counts": bool(tuple(cnt) == tuple(L7[Vin]))})
    # A vs B comparison (matched by T within 1 K)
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
                comp.append({"RL_ohm": RL, "Vin_V": Vin, "T_A_K": a["T_K"], "T_B_K": b["T_K"], "abs_dT_K": abs(a["T_K"] - b["T_K"]),
                             "class_diff_at_C": diffs})
            for b in [b for b in rb if not any(abs(b["T_K"] - a["T_K"]) < 1.0 for a in ra)]:
                comp.append({"RL_ohm": RL, "Vin_V": Vin, "T_B_only_K": b["T_K"], "class_B": b["class_C1e-10"], "det_sign_B": b["det_sign"]})
    # C_H consistency with the G2-V2 pilot table (same lineage; information)
    chk = []
    with open(V2.G2V2_DIR / "g2v2_pilot_equilibria_CH.csv") as fh:
        g2rows = list(csv.DictReader(fh))
    for r in rows:
        if r["C_H_F"] is None:
            continue
        m = [g for g in g2rows if g.get("form") == r["form"] and abs(float(g.get("RL_ohm", "nan")) - r["RL_ohm"]) < 1e-9
             and abs(float(g.get("Vin_V", "nan")) - r["Vin_V"]) < 1e-9 and abs(float(g.get("T_K_f64", g.get("T_K", "nan"))) - r["T_K"]) < 1e-6]
        cands = [k for k in ("C_H_F_mp", "C_H_F_f64") if m and k in m[0]]
        if m:
            vals = [float(m[0][k]) for k in cands if m[0][k] not in ("", "None", "nan")]
            chk.append({"form": r["form"], "RL_ohm": r["RL_ohm"], "Vin_V": r["Vin_V"], "T_K": r["T_K"], "C_H_F": r["C_H_F"],
                        "G2V2_C_H_columns": cands, "max_rel_vs_G2V2": max(abs(v / r["C_H_F"] - 1) for v in vals) if vals else None})
        else:
            chk.append({"form": r["form"], "RL_ohm": r["RL_ohm"], "Vin_V": r["Vin_V"], "T_K": r["T_K"], "C_H_F": r["C_H_F"], "match": None})
    focus = g2["results"]["focus"]
    out = {"experiment": "E6.03 pilot on V2", "n_grid_points": n_points, "n_equilibria_V2": len(rows),
           "acceptance_c_analytic_vs_fd_J": {"n": len(jac_rows), "n_pass": sum(r["pass_1e-6"] for r in jac_rows),
                                             "failures": [r for r in jac_rows if not r["pass_1e-6"]],
                                             "max_rel": max(r["max_rel"] for r in jac_rows)},
           "acceptance_f_L6_L7": f_rows,
           "pseudo_equilibria_formA_V2": pse,
           "formA_vs_formB_V2": {"rows": comp, "n_class_disagreements_matched": sum(len(c.get("class_diff_at_C", [])) for c in comp),
                                 "formB_only": [c for c in comp if "T_B_only_K" in c],
                                 "max_abs_dT_K_matched": max((c["abs_dT_K"] for c in comp if "abs_dT_K" in c), default=None)},
           "C_H_consistency_with_G2V2_pilot_table": {"n": len(chk), "n_matched": sum(1 for c in chk if c.get("max_rel_vs_G2V2") is not None),
                                                     "max_rel": max((c["max_rel_vs_G2V2"] for c in chk if c.get("max_rel_vs_G2V2") is not None), default=None),
                                                     "unmatched": [c for c in chk if c.get("match", 1) is None]},
           "focus_and_H_V2_from_G2V2": {"H_V2_judged_41_digits": V2.H_V2, "hopf_counts": {f: focus["forms"][f]["hopf_counts"] for f in ("A", "B")},
                                        "formB_folds": focus["forms"]["B"]["folds"], "segments": {f: focus["forms"][f]["segments"] for f in ("A", "B")},
                                        "source": "reports/s6/g2v2_judge.md §1 (H_V2) and data/s6/G2_V2/primary (counts, folds, segments); not recomputed (A06.19)"},
           "identities_from_G2V2": {"ii": {"pass": g2["results"]["identities"]["ii"]["pass"], "all": g2["results"]["identities"]["ii"]["all"]},
                                    "v": {"pass": g2["results"]["identities"]["v"]["pass"], "all": g2["results"]["identities"]["v"]["all"]},
                                    "source": "data/s6/G2_V2/primary/g2v2_primary_results.json; judged PASS (g2v2_judge.md §1)"}}
    for name, rr in (("e603v2_pilot.json", rows), ("e603v2_jac_fd_check.json", jac_rows)):
        L.write_json(d / name, rr)
    keys = ["cell", "form", "RL_ohm", "Vin_V", "root_index", "T_K", "V_V", "v_core_V", "branch", "det_sign", "J22", "C_H_F", "C_H_status"] + \
           [f"class_C{c:g}" for c in PILOT_C] + [f"trJ_C{c:g}" for c in PILOT_C]
    with open(d / "e603v2_pilot.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out


# =============================================================================================
# R04-V2
# =============================================================================================
def r04() -> dict:
    d = outdir("R04")
    out = {"experiment": "E6.04 on V2 (P1 = M* port, Z_P1 = Re + Z_M)", "dc_curve": {}, "equilibria": []}
    arrays = {}
    for form in ("A", "B"):
        grids = ({"ins": (np.linspace(P.Tamb + 1e-9, P.TC - 1e-3, 20001), False), "met": (np.linspace(P.TC + 1e-3, 2000.0, 20001), True)}
                 if form == "A" else {"all": (nb._T_grid("B", P, P.Tamb + 1e-9, 2000.0), None)})
        for br, (Tg, met) in grids.items():
            v = nb.dc_curve_core(Tg, form, P, met)[0]
            for portname, Rep in (("V2_Mstar_port", RE), ("core_port_information", 0.0)):
                recs = [W1.la_point(float(T), float(vv), form, met, Rep) for T, vv in zip(Tg, v)]
                cls = np.array([r["class_closed"] for r in recs])
                agree = all(r["class_closed"] == r["class_grid"] for r in recs)
                rel = np.array([r["rel_dev_minReZ"] for r in recs])
                segs, start = [], 0
                for k in range(1, len(Tg)):
                    if cls[k] != cls[start]:
                        segs.append({"T_from_K": float(Tg[start]), "T_to_K": float(Tg[k - 1]), "class": str(cls[start])})
                        start = k
                segs.append({"T_from_K": float(Tg[start]), "T_to_K": float(Tg[-1]), "class": str(cls[start])})
                key = f"{form}_{br}_{portname}"
                finite = rel[np.isfinite(rel)]
                out["dc_curve"][key] = {"n_points": len(Tg), "class_segments": segs, "classification_closed_vs_grid_agree": bool(agree),
                                        "max_rel_dev_minReZ": float(np.max(finite)) if len(finite) else None,
                                        "n_rel_dev_gt_1e-9": int(np.sum(finite > 1e-9)),
                                        "worst_points": [{"T_K": float(Tg[k]), "rel": float(rel[k]), "minReZ_closed": recs[k]["minReZ_closed_ohm"]}
                                                         for k in np.argsort(-np.nan_to_num(rel, posinf=0))[:5]]}
                arrays[f"{key}_T_K"] = Tg
                for fld in ("R1_ohm", "R2_ohm", "L_H", "minReZ_closed_ohm", "minReZ_grid_ohm", "c0"):
                    arrays[f"{key}_{fld}"] = np.array([r[fld] for r in recs])
    eqrows = []
    for form in ("A", "B"):
        for Vin in PILOT_VIN:
            cell = nb.Cell(Vin, RL1, 1e-10)
            for k, e in enumerate(nb.cell_equilibria(cell, form, P)):
                T = e["T_K"]
                vcore = float(nb.electrode_split(e["V_V"], T, P)[0])
                lp = W1.la_point(T, vcore, form, e["metallic"], RE)
                row = {"cell": "V2", "form": form, "Vin_V": Vin, "root_index": k, "T_K": T, "V_V": e["V_V"], "v_core_V": vcore, **lp}
                a12, b11, c0 = lp["a12"], lp["b11"], lp["c0"]
                n1, n0 = 1 + RE * a12, RE * c0 - b11
                p2 = {}
                for C in PILOT_C:
                    coeffs = [C * n1, C * n0 + n1 / RL1 + a12, n0 / RL1 + c0]    # (s C + 1/RL) N(s) + D(s)
                    roots = np.sort_complex(np.roots(coeffs))
                    JC = nb.cell_jacobian(e["V_V"], T, nb.Cell(Vin, RL1, C), form, P, e["metallic"])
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
                                    "max_rel": max(v["max_rel"] for r in eqrows for v in r["P2_vs_eigJ"].values()),
                                    "failures": [{"form": r["form"], "Vin_V": r["Vin_V"], "T_K": r["T_K"], "C": c, "max_rel": v["max_rel"]}
                                                 for r in eqrows for c, v in r["P2_vs_eigJ"].items() if not v["pass_1e-9"]]},
        "b_minReZ_closed_vs_grid_1e-9_equilibria": {"n": len(eqrows), "n_pass": sum(r["rel_dev_minReZ"] <= 1e-9 for r in eqrows),
                                                    "max_rel": max(r["rel_dev_minReZ"] for r in eqrows),
                                                    "failures": [{k: r[k] for k in ("form", "Vin_V", "T_K", "minReZ_closed_ohm", "minReZ_grid_ohm", "rel_dev_minReZ")}
                                                                 for r in eqrows if r["rel_dev_minReZ"] > 1e-9]},
        "c_class_closed_vs_grid_equilibria": all(r["class_closed"] == r["class_grid"] for r in eqrows),
        "c_class_closed_vs_grid_dc_curve_Mstar": all(v["classification_closed_vs_grid_agree"] for k, v in out["dc_curve"].items() if "Mstar" in k)}
    np.savez_compressed(d / "e604v2_dc_curve_local_activity.npz", **arrays)
    keys = ["cell", "form", "Vin_V", "root_index", "T_K", "V_V", "v_core_V", "R1_ohm", "R2_ohm", "L_H", "p_per_s", "Re_plus_R1_ohm",
            "minReZ_closed_ohm", "minReZ_grid_ohm", "rel_dev_minReZ", "flag_i", "flag_iv", "class_closed", "class_grid"]
    with open(d / "e604v2_equilibria_RL1k.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in eqrows:
            w.writerow(r)
    tp = []
    for Vin in (1.2, 1.4, 1.5):
        for r in eqrows:
            if abs(r["Vin_V"] - Vin) < 1e-12:
                tp.append({"Vin_V": Vin, "form": r["form"], "T_K": r["T_K"], "P1_class": r["class_closed"],
                           "stable_1pF": r["P2_vs_eigJ"]["C1e-12"]["stable"], "stable_100pF": r["P2_vs_eigJ"]["C1e-10"]["stable"],
                           "oscillation_label_E606": "filled from R06-V2 (IC1, IC3) by r06_v2_summary.py"})
    out["three_properties_table_partial"] = tp
    return out


def main():
    t0 = time.perf_counter()
    g2 = V2.g2v2_inputs()
    if not g2["all_ok"]:
        raise SystemExit(f"G2-V2 hash check failed: {[x for x in g2['sha256sums_check'] if not x[1]]}")
    hashes = L.code_hashes(EXTRA_CODE)
    meta = {"script": SCRIPT, "code_sha256": hashes, "platform": L.platform_info(), "g2v2_inputs_hash_check": g2["sha256sums_check"],
            "g2v2_inputs_all_ok": g2["all_ok"], "g2v2_SHA256SUMS_sha256": g2["sha256sums_file_sha256"],
            "judge_strings_check": V2.check_judge_strings(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    for run, fn in (("R02", lambda: r02(g2)), ("R03", lambda: r03(g2)), ("R04", r04)):
        t1, c1 = time.perf_counter(), time.process_time()
        res = fn()
        res["meta"] = meta
        res["wall_s"] = time.perf_counter() - t1
        res["cpu_s"] = time.process_time() - c1
        L.write_json(outdir(run) / f"{run.lower()}v2_results.json", res)
        print(run, f"wall {res['wall_s']:.2f} s", flush=True)
    for run in ("R02", "R03", "R04"):
        L.write_sha256sums(outdir(run))
    print(f"total {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
