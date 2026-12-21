#!/usr/bin/env python3
"""Summary of R06-V2 (E6.06 pilot on V2) from data/s6/R06_V2/primary/runs/*.json; no integration.

Writes data/s6/R06_V2/primary/r06v2_summary.json and r06v2_summary.csv:
  * per run: label, horizon, period over W, extremes, mu2 (QR = declared mu_ref, closed form, FD,
    gated plain), C1-C6, §5.3 V2 current-balance residual, exit report headline numbers, wall/CPU
    time, nfev/njev/nlu, host;
  * within-primary Form A vs Form B per (Vin, IC) (a T1 comparison, A06.16 as overridden by A06.36;
    §8.2a): labels (E6.06 5 mV boundary exclusion; boundaries = the V2 algebraic ones from G2-V2,
    s6v2_lib.algebraic_boundaries, plus any adjacent-grid label change), periods rel 1e-3, ln test
    |ln|mu2_A| - ln|mu2_B|| <= 1e-3 (no exemption; one-sided multiplier fails).  Under fallback B a
    trigger in a V2 run is DR6b: reported as found with the trigger stated;
  * IC1 vs IC3 per (Vin, form) (coexistence candidates, not a T1 comparison);
  * E6.06 Acceptance "Reproduce L3-L5 periods to 1e-5 relative for the same IC and form, or report
    the difference" (V2 runs exist under fallback B, A06.20), plus L1, L10 bounds and L13;
  * E6.02 addendum: effective upper / lower switching voltages (R02-V2 knee and N_T(TC+)) against
    the PS-1-V2 cycle extremes (spec §3.6);
  * cost: measured totals, by label class, and a projection of the R06-V2 full grid to HomePower;
  * the R04-V2 'three properties' oscillation column (IC1, IC3 labels at 1.2, 1.4, 1.5 V).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L        # noqa: E402
import s6v2_lib as V2     # noqa: E402
from r06_v2_e606 import VIN_LIST, ICS, FORMS, OUT, run_id   # noqa: E402

HP_SLOWDOWN_PER_CORE = 2.6      # experiments/hp/README.md (Python, validated 28 Nov)
HP_WORKERS = 16
PROBE = {  # spec §4 ledger (V2 probe values; Form A, start (0.9 V, 300 K) = IC1)
    "L3": {"Vin": "1.10", "period_s": 2.1262286857513636e-07, "note": "not qualified by the 12-cycle gate in the probe"},
    "L4": {"Vin": "1.20", "period_s": 1.2920353756222152e-07},
    "L10_refined_PS1": {"Vin": "1.20", "period_s": 1.2920353662898007e-07, "note": "refined probe, in-phase mean period; max T < 1843.12 K; max core |v| < 0.985 V"},
    "L5_1.3": {"Vin": "1.30", "period_s": 1.0927728803070217e-07},
    "L5_1.4": {"Vin": "1.40", "period_s": 1.0935910951443484e-07},
}


def label_class(lbl):
    if lbl is None:
        return "failed"
    if lbl.startswith("equilibrium"):
        return "equilibrium"
    if lbl.startswith("transient"):
        return "transient_oscillation"
    return lbl


def main():
    g2 = V2.g2v2_inputs()
    ALG = V2.algebraic_boundaries(g2)
    rows, runs = [], {}
    for v in VIN_LIST:
        for ic in ICS:
            for f in FORMS:
                rid = run_id(v, ic, f)
                p = OUT / "runs" / f"{rid}.json"
                if not p.exists():
                    rows.append({"run_id": rid, "Vin_V": v, "IC": ic, "form": f, "status": "missing", "label_class": "missing"})
                    continue
                d = json.load(open(p))
                runs[(v, ic, f)] = d
                r = {"run_id": rid, "Vin_V": v, "IC": ic, "form": f, "status": d.get("status"), "label": d.get("label"),
                     "label_class": label_class(d.get("label")), "horizon_s": d.get("horizon_used_s"),
                     "task_wall_s": d.get("task_wall_s"), "task_cpu_s": d.get("task_cpu_s"), "host": d.get("host"),
                     "homepower_job": d.get("homepower_job"), "n_subruns": len(d.get("subruns", []))}
                if d.get("status") != "ok":
                    r["exception"] = d.get("exception")
                    rows.append(r)
                    continue
                st = {"nfev": 0, "njev": 0, "nlu": 0}
                for s in d["subruns"]:
                    for k in st:
                        st[k] += s["stats"][k]
                ct = d.get("cycle_tests") or {}
                if "four_x" in d and d["four_x"].get("cycle_tests"):
                    ct = d["four_x"]["cycle_tests"]
                    r["tests_from"] = "four_x"
                if "C4" in ct:
                    for s in (ct["C4"]["run_2H"], ct["C4"]["run_tight"]):
                        for k in st:
                            st[k] += s["stats"][k]
                if "C5" in ct:
                    qs = (ct["C5"].get("qr_detail") or {}).get("stats") or {}
                    r["C5_qr_nfev"], r["C5_qr_njev"] = qs.get("nfev"), qs.get("njev")
                r.update(st)
                rc = d.get("run_checks") or {}
                r["kcl_residual_max_A"] = rc.get("kcl_residual_max_A")
                r["kcl_pass"] = rc.get("kcl_pass_lt_1e-12_A")
                cs = (d["four_x"]["cycle_stats"] if "four_x" in d else d.get("cycle_stats")) or {}
                if d["label"] == "cycle" or "C5" in ct:
                    c5 = ct.get("C5", {})
                    lc = cs.get("last_cycle") or {}
                    r.update({"period_W_s": cs.get("period_mean_s"), "period_rel_spread_W": cs.get("period_rel_spread"),
                              "V_max_V": lc.get("V_max_V"), "V_min_V": lc.get("V_min_V"),
                              "T_max_K_last_cycle": lc.get("T_max_K"), "T_min_K_last_cycle": lc.get("T_min_K"),
                              "ln_abs_mu2_qr": c5.get("ln_abs_mu2_variational_qr"), "mu2_qr_float": c5.get("mu2_variational_qr"),
                              "ln_mu2_closed": c5.get("ln_mu2_closed_form"), "abs_ln_qr_minus_closed": c5.get("abs_ln_diff_qr_vs_closed"),
                              "qr_ladder_abs_diff": (c5.get("qr_tolerance_ladder") or {}).get("abs_diff"),
                              "mu2_fd": (c5.get("finite_difference") or {}).get("mu2_fd"),
                              "mu2_gated_plain": (c5.get("gated_plain_monodromy") or {}).get("mu2_variational"),
                              "abs_mu2_fd_minus_ref": c5.get("abs_mu2_fd_minus_mu2_ref"),
                              "C4_2H_rel": (ct.get("C4") or {}).get("rel_change_horizon_doubling"),
                              "C4_tight_rel": (ct.get("C4") or {}).get("rel_change_rtol_1e-9_to_1e-11"),
                              "C6_elec": (ct.get("C6") or {}).get("electrical_rel_residual"), "C6_therm": (ct.get("C6") or {}).get("thermal_rel_residual")})
                    for k in ("C1", "C2", "C3", "C4", "C5", "C6"):
                        r[f"{k}_pass"] = (ct.get(k) or {}).get("pass")
                    base = d["subruns"][-1]
                    if cs.get("periods_in_horizon"):
                        r["base_run_cpu_per_cycle_s"] = base["cpu_s"] / cs["periods_in_horizon"]
                        r["base_run_wall_per_cycle_s"] = base["wall_s"] / cs["periods_in_horizon"]
                        r["base_run_nfev_per_cycle"] = base["stats"]["nfev"] / cs["periods_in_horizon"]
                        r["periods_in_horizon"] = cs["periods_in_horizon"]
                    r["cpu_split_s"] = {"base_runs": float(sum(s["cpu_s"] for s in d["subruns"])),
                                        "C4_2H": (ct.get("C4") or {}).get("run_2H", {}).get("cpu_s"),
                                        "C4_tight": (ct.get("C4") or {}).get("run_tight", {}).get("cpu_s"),
                                        "C5": c5.get("cpu_s")}
                else:
                    eq = d.get("equilibrium_tests") or {}
                    if "four_x" in d:
                        eq = d["four_x"]["equilibrium_tests"]
                    ne = eq.get("nearest_equilibrium") or {}
                    r.update({"T_star_K": ne.get("T_K"), "V_star_V": ne.get("V_V"), "eq_type": ne.get("type"),
                              "n_ET_up": (d.get("cycle_stats") or {}).get("n_ET_up"), "final_state": (eq.get("final_state") or {}),
                              "eq_abs_dV_V": eq.get("abs_dV_V"), "eq_abs_dT_K": eq.get("abs_dT_K"), "eq_pass": eq.get("pass")})
                e = d.get("exit_report") or {}
                r.update({"exit_scope": e.get("scope"), "T_max_K": e.get("T_max_K"), "T_min_K": e.get("T_min_K"),
                          "max_abs_v_core_V": e.get("max_abs_v_core_V"), "max_abs_i_A": e.get("max_abs_i_A"),
                          "frac_T_gt_2000K_mean": ((e.get("exits") or {}).get("T>2000K") or {}).get("fraction_mean"),
                          "frac_T_gt_TC_mean": ((e.get("exits") or {}).get("T>TC") or {}).get("fraction_mean"),
                          "fit_sampled_exit_any": e.get("fit_sampled_exit_any")})
                if d.get("undecided_diagnostics"):
                    r["undecided_diagnostics"] = d["undecided_diagnostics"]
                rows.append(r)
    byk = {(r["Vin_V"], r["IC"], r["form"]): r for r in rows}
    obs_bounds = []
    vf = [float(v) for v in VIN_LIST]
    order = np.argsort(vf)
    for ic in ICS:
        for f in FORMS:
            labs = [byk[(VIN_LIST[k], ic, f)].get("label_class") for k in order]
            for a in range(len(order) - 1):
                if labs[a] != labs[a + 1]:
                    obs_bounds.append({"IC": ic, "form": f, "between_V": [vf[order[a]], vf[order[a + 1]]], "labels": [labs[a], labs[a + 1]]})

    def near_boundary(v):
        alg = [k for k, b in ALG.items() if abs(v - b) <= 5e-3]
        obs = [ob for ob in obs_bounds if ob["between_V"][0] - 5e-3 <= v <= ob["between_V"][1] + 5e-3
               and (ob["between_V"][1] - ob["between_V"][0]) <= 1e-2 + 1e-12]
        return alg, obs

    ab = []
    for v in VIN_LIST:
        for ic in ICS:
            a, b = byk[(v, ic, "A")], byk[(v, ic, "B")]
            alg, obs = near_boundary(float(v))
            rec = {"Vin_V": v, "IC": ic, "label_A": a.get("label"), "label_B": b.get("label"),
                   "label_class_A": a.get("label_class"), "label_class_B": b.get("label_class"),
                   "within_5mV_of_algebraic_boundary": alg, "adjacent_to_observed_label_change": [o["between_V"] for o in obs]}
            rec["labels_agree"] = a.get("label_class") == b.get("label_class")
            if a.get("label_class") == b.get("label_class") == "equilibrium":
                rec["labels_agree"] = bool(abs((a.get("T_star_K") or 0) - (b.get("T_star_K") or 0)) < 1.0)
            rec["label_disagreement_outside_5mV_exclusion"] = bool((not rec["labels_agree"]) and not alg and not obs)
            pa, pb = a.get("period_W_s"), b.get("period_W_s")
            if pa and pb:
                rec["period_rel_diff"] = abs(pb / pa - 1)
                rec["period_pass_1e-3"] = bool(rec["period_rel_diff"] <= 1e-3)
            la, lb = a.get("ln_abs_mu2_qr"), b.get("ln_abs_mu2_qr")
            if la is None and lb is None:
                rec["ln_test"] = "no multiplier in either form (not applicable)"
                rec["ln_test_pass"] = None
            elif la is None or lb is None:
                rec["ln_test"] = "multiplier in one form only: the test cannot compare -> FAIL (§8.2a)"
                rec["ln_test_pass"] = False
            else:
                okfin = all(isinstance(x, float) and math.isfinite(x) for x in (la, lb))
                rec["ln_abs_mu2_A"], rec["ln_abs_mu2_B"] = la, lb
                rec["signed_dln_A_minus_B"] = la - lb
                rec["abs_dln_mu2"] = abs(la - lb)
                rec["ln_test_pass"] = bool(okfin and abs(la - lb) <= 1e-3)
                rec["ln_test"] = f"|dln| = {abs(la - lb):.3e} vs eps 1e-3"
                rec["mu2_float_exactly_zero"] = {"A": a.get("mu2_qr_float") == 0.0, "B": b.get("mu2_qr_float") == 0.0}
            ab.append(rec)
    ic_cmp = []
    for v in VIN_LIST:
        for f in FORMS:
            a, b = byk[(v, "IC1", f)], byk[(v, "IC3", f)]
            same = a.get("label_class") == b.get("label_class")
            if same and a.get("label_class") == "equilibrium":
                same = abs((a.get("T_star_K") or 0) - (b.get("T_star_K") or 0)) < 1.0
            rec = {"Vin_V": v, "form": f, "label_IC1": a.get("label"), "label_IC3": b.get("label"), "same_attractor_class": same}
            if a.get("period_W_s") and b.get("period_W_s"):
                rec["period_rel_diff_IC1_IC3"] = abs(b["period_W_s"] / a["period_W_s"] - 1)
            ic_cmp.append(rec)
    # probe reproduction (spec E6.06 Acceptance; spec §4 L1, L3-L5, L10, L13)
    probe = {}
    for k, pr in PROBE.items():
        r = byk.get((pr["Vin"], "IC1", "A"), {})
        P_ = r.get("period_W_s")
        probe[k] = {"Vin_V": pr["Vin"], "IC": "IC1", "form": "A", "label_R06V2": r.get("label"), "probe_period_s": pr["period_s"],
                    "R06V2_period_s": P_, "rel_diff": (abs(P_ / pr["period_s"] - 1) if P_ else None),
                    "pass_1e-5": (bool(abs(P_ / pr["period_s"] - 1) <= 1e-5) if P_ else False), "note": pr.get("note")}
    r15 = byk.get(("1.50", "IC1", "A"), {})
    fs = r15.get("final_state") or {}
    probe["L1"] = {"Vin_V": "1.50", "IC": "IC1", "form": "A", "probe": "hot DC state (0.788492496642 V, 1081.46780855 K), one thermal switch",
                   "label_R06V2": r15.get("label"), "T_star_K": r15.get("T_star_K"), "V_star_V": r15.get("V_star_V"),
                   "n_ET_up": r15.get("n_ET_up"), "final_state": fs,
                   "abs_dV_V": (abs(r15["V_star_V"] - 0.788492496642) if r15.get("V_star_V") else None),
                   "abs_dT_K": (abs(r15["T_star_K"] - 1081.46780855) if r15.get("T_star_K") else None)}
    r12 = {f: byk.get(("1.20", "IC1", f), {}) for f in FORMS}
    probe["L10_bounds_PS1"] = {f: {"T_max_K": r12[f].get("T_max_K"), "lt_1843.12K": (r12[f].get("T_max_K") or 1e9) < 1843.12,
                                   "max_abs_v_core_V": r12[f].get("max_abs_v_core_V"), "lt_0.985V": (r12[f].get("max_abs_v_core_V") or 9) < 0.985}
                               for f in FORMS}
    r14 = byk.get(("1.40", "IC1", "A"), {})
    r3p = L.ROOT / "data" / "s6" / "R03_V2" / "primary" / "r03v2_results.json"
    l13 = {"probe": "1.4 V: stable DC root plus cycling cold start (coexistence candidate)", "label_R06V2_IC1_A": r14.get("label"),
           "label_R06V2_IC3_A": byk.get(("1.40", "IC3", "A"), {}).get("label")}
    if r3p.exists():
        r3 = json.load(open(r3p))
        l13["R03V2_L7_row_1.4V"] = [x for x in r3["acceptance_f_L6_L7"] if abs(x["Vin_V"] - 1.4) < 1e-12]
    probe["L13"] = l13
    # E6.02 addendum: switching voltages vs PS-1-V2 cycle extremes
    sw = {}
    r2p = L.ROOT / "data" / "s6" / "R02_V2" / "primary" / "r02v2_results.json"
    if r2p.exists():
        r2 = json.load(open(r2p))
        kn = [k for k in r2["forms"]["A"]["knees_V2_Mstar"] if k["kind"] == "local_max"]
        up = kn[0]["v_node_V"] if kn else None
        lo = r2["formA_escaping_segment_V2"]["N_T_TCplus_V"]
        for f in FORMS:
            r = r12[f]
            sw[f] = {"upper_switching_V_(cold-branch knee of N_T, Form A)": up, "lower_switching_V_(N_T(TC+), Mott jump)": lo,
                     "cycle_V_max_V": r.get("V_max_V"), "cycle_V_min_V": r.get("V_min_V"),
                     "overshoot_above_knee_V": (r["V_max_V"] - up) if (r.get("V_max_V") and up) else None,
                     "undershoot_below_jump_V": (lo - r["V_min_V"]) if r.get("V_min_V") else None}
    # cost
    ok = [r for r in rows if r.get("status") == "ok"]
    cost = {"n_runs": len(rows), "n_ok": len(ok), "sum_task_wall_s": float(sum(r["task_wall_s"] for r in ok)),
            "sum_task_cpu_s": float(sum(r["task_cpu_s"] for r in ok)), "hosts": sorted({str(r.get("host")) for r in ok}),
            "sum_nfev": int(sum(r.get("nfev", 0) for r in ok)), "sum_njev": int(sum(r.get("njev", 0) for r in ok))}
    by = {}
    for r in ok:
        by.setdefault(r["label_class"], []).append(r["task_cpu_s"])
    cost["by_label_class"] = {k: {"n": len(v), "mean_cpu_s": float(np.mean(v)), "max_cpu_s": float(np.max(v)), "sum_cpu_s": float(np.sum(v))}
                              for k, v in by.items()}
    pc = [r["base_run_cpu_per_cycle_s"] for r in ok if r.get("base_run_cpu_per_cycle_s")]
    if pc:
        cost["base_run_cpu_per_cycle_s"] = {"n": len(pc), "mean": float(np.mean(pc)), "min": float(np.min(pc)), "max": float(np.max(pc)),
                                            "spec_5.5_V2_basis_formA_s": 0.08, "spec_5.5_V2_basis_formB_s": 0.10}
        for f in FORMS:
            pf = [r["base_run_cpu_per_cycle_s"] for r in ok if r.get("base_run_cpu_per_cycle_s") and r["form"] == f]
            if pf:
                cost["base_run_cpu_per_cycle_s"][f"form_{f}_mean"] = float(np.mean(pf))
    inv = []
    for pth in sorted(OUT.glob("pool_invocations_*.json")):
        inv += json.load(open(pth))
    cost["pool_invocations"] = inv
    mean_by = {k: v["mean_cpu_s"] for k, v in cost["by_label_class"].items()}
    lo_v, hi_v, step = (float(x) for x in V2.FULL_GRID_V2)
    full_v = [round(lo_v + step * k, 3) for k in range(int(round((hi_v - lo_v) / step)) + 1)]
    proj_cpu = 0.0
    for f in FORMS:
        for vv in full_v:
            k = int(np.argmin([abs(vv - x) for x in vf]))
            for ic in ("IC1", "IC3"):
                proj_cpu += mean_by.get(byk[(VIN_LIST[k], ic, f)].get("label_class"), max(mean_by.values()))
    n_rl1 = len(full_v) * 2 * 2
    hp_wall = lambda cpu: cpu * HP_SLOWDOWN_PER_CORE / HP_WORKERS   # noqa: E731
    cost["projection_full_grid_V2"] = {
        "grid": f"Vin step 0.005 V on [1.000, 1.875] V ({len(full_v)} points, g2v2_judge.md §1)",
        "method": "per-run laptop CPU by label class measured in this pilot; each full-grid Vin takes the label of the nearest pilot Vin "
                  "(per form and IC); HomePower wall = laptop CPU x 2.6 (per-core slowdown, experiments/hp/README.md) / 16 workers, "
                  "ideal packing, no queue or OneDrive sync time.",
        "a_RL1k_IC1_IC3_both_forms": {"n_runs": n_rl1, "laptop_cpu_h": proj_cpu / 3600.0, "homepower_wall_h_16_workers": hp_wall(proj_cpu) / 3600.0,
                                      "laptop_wall_h_6_workers": proj_cpu / 6 / 3600.0},
        "b_spec_full_RL_500_1000_2000_x_IC1_IC4": {"n_runs": n_rl1 * 3 * 2, "laptop_cpu_h": proj_cpu * 6 / 3600.0,
                                                   "homepower_wall_h_16_workers": hp_wall(proj_cpu * 6) / 3600.0,
                                                   "extrapolated": "IC2/IC4 cost as IC1/IC3; R_L 500 and 2000 Ohm cost as 1 kOhm; divergence runs not included"},
        "c_as_b_with_IC2_both_signs_5_starts": {"n_runs": n_rl1 * 3 * 5 // 2, "laptop_cpu_h": proj_cpu * 7.5 / 3600.0,
                                                "homepower_wall_h_16_workers": hp_wall(proj_cpu * 7.5) / 3600.0}}
    out = {"rows": rows, "algebraic_boundaries_V2": ALG, "formA_vs_formB": ab, "observed_label_boundaries": obs_bounds, "IC1_vs_IC3": ic_cmp,
           "probe_reproduction": probe, "E602_switching_voltages_vs_cycle_extremes_PS1V2": sw, "cost": cost,
           "g2v2_inputs_all_ok": g2["all_ok"],
           "T1_relevant_summary": {
               "rule": "A06.16 as overridden by A06.36 (labels: E6.06 5 mV exclusion); §8.2a ln test eps 1e-3 Form A vs Form B, every point, "
                       "no exemption. Under fallback B a trigger in a V2 run is DR6b: results reported as found with the trigger stated; "
                       "no claim where it fired.",
               "n_comparisons": len(ab),
               "label_disagreements_A_vs_B_total": sum(1 for x in ab if not x["labels_agree"]),
               "label_disagreements_outside_5mV_exclusion": [x for x in ab if x["label_disagreement_outside_5mV_exclusion"]],
               "ln_test_n_compared": sum(1 for x in ab if x["ln_test_pass"] is not None),
               "ln_test_failures": [{k: x.get(k) for k in ("Vin_V", "IC", "ln_abs_mu2_A", "ln_abs_mu2_B", "signed_dln_A_minus_B", "ln_test")}
                                    for x in ab if x["ln_test_pass"] is False],
               "period_failures_1e-3": [x for x in ab if x.get("period_pass_1e-3") is False],
               "exceptions": [r["run_id"] for r in rows if r.get("status") not in ("ok",)],
               "undecided": [r["run_id"] for r in rows if r.get("label") == "undecided"],
               "kcl_failures": [r["run_id"] for r in ok if r.get("kcl_pass") is False]}}
    L.write_json(OUT / "r06v2_summary.json", out)
    keys = ["run_id", "Vin_V", "IC", "form", "status", "label", "horizon_s", "period_W_s", "period_rel_spread_W", "V_max_V", "V_min_V",
            "T_max_K", "T_min_K", "ln_abs_mu2_qr", "ln_mu2_closed", "abs_ln_qr_minus_closed", "qr_ladder_abs_diff", "mu2_fd",
            "C1_pass", "C2_pass", "C3_pass", "C4_pass", "C5_pass", "C6_pass", "C4_2H_rel", "C4_tight_rel", "T_star_K", "V_star_V", "n_ET_up",
            "max_abs_v_core_V", "max_abs_i_A", "frac_T_gt_2000K_mean", "frac_T_gt_TC_mean", "fit_sampled_exit_any", "kcl_residual_max_A",
            "task_wall_s", "task_cpu_s", "nfev", "njev", "nlu", "host"]
    with open(OUT / "r06v2_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    p4 = L.ROOT / "data" / "s6" / "R04_V2" / "primary" / "r04v2_results.json"
    if p4.exists():
        r4 = json.load(open(p4))
        tp = []
        for row in r4.get("three_properties_table_partial", []):
            v = f"{row['Vin_V']:.2f}"
            row = dict(row)
            row["oscillation_label_E606"] = {ic: byk.get((v, ic, row["form"]), {}).get("label") for ic in ICS}
            tp.append(row)
        L.write_json(L.ROOT / "data" / "s6" / "R04_V2" / "primary" / "r04v2_three_properties.json",
                     {"table": tp, "source": "R04-V2 equilibria (P1 = M* port class, stability) + R06-V2 labels (IC1, IC3)"})
        L.write_sha256sums(L.ROOT / "data" / "s6" / "R04_V2" / "primary")
    L.write_sha256sums(OUT)
    print(json.dumps(out["T1_relevant_summary"], default=str)[:4000])
    print(json.dumps({k: v for k, v in cost.items() if k != "pool_invocations"}, default=str)[:3000])


if __name__ == "__main__":
    main()
