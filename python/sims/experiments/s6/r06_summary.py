#!/usr/bin/env python3
"""Summary of R06 (E6.06 pilot) from data/s6/R06/primary/runs/*.json; no integration.

Writes data/s6/R06/primary/r06_summary.json and r06_summary.csv:
  * per run: label, horizon, period over W, extremes, mu2 (QR = declared mu_ref, closed form, FD,
    gated plain), C1-C6, exit report headline numbers, wall/CPU time, nfev/njev/nlu;
  * within-primary Form A vs Form B per (Vin, IC) (a T1 comparison, A06.16 as overridden by
    A06.36; §8.2a): labels (E6.06 5 mV boundary exclusion, boundaries = the algebraic ones
    declared in r06_e606.py plus any adjacent-grid label change), periods rel 1e-3, ln test
    |ln|mu2_A| - ln|mu2_B|| <= 1e-3 (no exemption; one-sided multiplier fails);
  * IC1 vs IC3 per (Vin, form) (coexistence candidates, not a T1 comparison);
  * cost: measured totals, by label class, and a projection to the full grid;
  * the R04 'three properties' oscillation column (IC1, IC3 labels at 1.2, 1.4, 1.5 V).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402
from r06_e606 import VIN_LIST, ICS, FORMS, ALG_BOUNDARIES, OUT, run_id   # noqa: E402


def label_class(lbl):
    if lbl is None:
        return "failed"
    if lbl.startswith("equilibrium"):
        return "equilibrium"
    if lbl.startswith("transient"):
        return "transient_oscillation"
    return lbl


def main():
    rows, runs = [], {}
    for v in VIN_LIST:
        for ic in ICS:
            for f in FORMS:
                rid = run_id(v, ic, f)
                p = OUT / "runs" / f"{rid}.json"
                if not p.exists():
                    rows.append({"run_id": rid, "Vin_V": v, "IC": ic, "form": f, "status": "missing"})
                    continue
                d = json.load(open(p))
                runs[(v, ic, f)] = d
                r = {"run_id": rid, "Vin_V": v, "IC": ic, "form": f, "status": d.get("status"), "label": d.get("label"),
                     "label_class": label_class(d.get("label")), "horizon_s": d.get("horizon_used_s"),
                     "task_wall_s": d.get("task_wall_s"), "task_cpu_s": d.get("task_cpu_s"),
                     "n_subruns": len(d.get("subruns", []))}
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
                    ct = d["four_x"]["cycle_tests"]      # the labelled (4H) run's tests
                    r["tests_from"] = "four_x"
                if "C4" in ct:
                    for s in (ct["C4"]["run_2H"], ct["C4"]["run_tight"]):
                        for k in st:
                            st[k] += s["stats"][k]
                r.update(st)
                cs = (d["four_x"]["cycle_stats"] if "four_x" in d else d.get("cycle_stats")) or {}
                if d["label"] == "cycle" or "C5" in ct:
                    c5 = ct.get("C5", {})
                    r.update({"period_W_s": cs.get("period_mean_s"), "period_rel_spread_W": cs.get("period_rel_spread"),
                              "V_max_V": (cs.get("last_cycle") or {}).get("V_max_V"), "V_min_V": (cs.get("last_cycle") or {}).get("V_min_V"),
                              "T_max_K_last_cycle": (cs.get("last_cycle") or {}).get("T_max_K"), "T_min_K_last_cycle": (cs.get("last_cycle") or {}).get("T_min_K"),
                              "ln_abs_mu2_qr": c5.get("ln_abs_mu2_variational_qr"), "ln_mu2_closed": c5.get("ln_mu2_closed_form"),
                              "abs_ln_qr_minus_closed": c5.get("abs_ln_diff_qr_vs_closed"),
                              "qr_ladder_abs_diff": (c5.get("qr_tolerance_ladder") or {}).get("abs_diff"),
                              "mu2_fd": (c5.get("finite_difference") or {}).get("mu2_fd"),
                              "mu2_gated_plain": (c5.get("gated_plain_monodromy") or {}).get("mu2_variational"),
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
                else:
                    eq = d.get("equilibrium_tests") or {}
                    if "four_x" in d:
                        eq = d["four_x"]["equilibrium_tests"]
                    ne = eq.get("nearest_equilibrium") or {}
                    r.update({"T_star_K": ne.get("T_K"), "v_star_V": ne.get("V_V"), "n_ET_up": (d.get("cycle_stats") or {}).get("n_ET_up"),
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
    # boundaries: algebraic + observed label changes between adjacent pilot points (per form and IC)
    obs_bounds = []
    vf = [float(v) for v in VIN_LIST]
    order = np.argsort(vf)
    for ic in ICS:
        for f in FORMS:
            labs = [label_class(byk[(VIN_LIST[k], ic, f)].get("label")) for k in order]
            for a, b in zip(range(len(order) - 1), range(1, len(order))):
                if labs[a] != labs[b]:
                    obs_bounds.append({"IC": ic, "form": f, "between_V": [vf[order[a]], vf[order[b]]], "labels": [labs[a], labs[b]]})

    def near_boundary(v):
        alg = [k for k, b in ALG_BOUNDARIES.items() if abs(v - b) <= 5e-3]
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
                rec["abs_dln_mu2"] = abs(la - lb)
                rec["ln_test_pass"] = bool(okfin and abs(la - lb) <= 1e-3)
                rec["ln_test"] = f"|dln| = {abs(la - lb):.3e} vs eps 1e-3"
            ab.append(rec)
    ic_cmp = []
    for v in VIN_LIST:
        for f in FORMS:
            a, b = byk[(v, "IC1", f)], byk[(v, "IC3", f)]
            same = a.get("label_class") == b.get("label_class")
            if same and a.get("label_class") == "equilibrium":
                same = abs((a.get("T_star_K") or 0) - (b.get("T_star_K") or 0)) < 1.0
            ic_cmp.append({"Vin_V": v, "form": f, "label_IC1": a.get("label"), "label_IC3": b.get("label"), "same_attractor_class": same})
    # cost
    ok = [r for r in rows if r.get("status") == "ok"]
    cost = {"n_runs": len(rows), "n_ok": len(ok), "sum_task_wall_s": float(sum(r["task_wall_s"] for r in ok)),
            "sum_task_cpu_s": float(sum(r["task_cpu_s"] for r in ok))}
    by = {}
    for r in ok:
        c = r["label_class"]
        by.setdefault(c, []).append(r["task_cpu_s"])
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
    inv = json.load(open(OUT / "pool_invocations.json")) if (OUT / "pool_invocations.json").exists() else []
    cost["pool_invocations"] = inv
    cost["wall_with_2_processes_estimate_s"] = cost["sum_task_cpu_s"] / 2.0
    cost["laptop_rule_15min_2proc"] = bool(cost["wall_with_2_processes_estimate_s"] <= 900.0)
    # projection: full grid 171 Vin (step 5 mV on [1.00, 1.85]) x R_L {500, 1000, 2000} x 4 ICs x 2 forms
    full_v = [round(1.00 + 0.005 * k, 3) for k in range(171)]
    mean_by = {k: v["mean_cpu_s"] for k, v in cost["by_label_class"].items()}
    proj_cpu = 0.0
    for f in FORMS:
        for vv in full_v:
            k = int(np.argmin([abs(vv - x) for x in vf]))
            for ic in ("IC1", "IC3"):
                proj_cpu += mean_by.get(byk[(VIN_LIST[k], ic, f)].get("label_class"), max(mean_by.values()))
    per_rl_2ic = proj_cpu            # R_L = 1 kOhm, IC1 + IC3, both forms
    full_cpu = per_rl_2ic * 2 * 3   # x2 for IC2/IC4 (extrapolated as IC1/IC3 mix), x3 R_L values (extrapolated)
    cost["projection_full_grid"] = {
        "definition": "Full grid of spec E6.06 with the §5.10 ends: Vin step 0.005 V on [1.00, 1.85] V (171 points, g2_judge.md §1) "
                      "x R_L in {500, 1000, 2000} Ohm x 4 ICs (IC1-IC4) x Forms A, B = 4104 runs, plus divergence runs (not projected).",
        "method": "per-run CPU by label class measured in this pilot; each full-grid Vin takes the label of the nearest pilot Vin "
                  "(per form and IC) at R_L = 1 kOhm; IC2/IC4 assumed to cost as IC1/IC3 (extrapolated); R_L = 500 and 2000 Ohm assumed "
                  "to cost as 1 kOhm (extrapolated).",
        "cpu_s_RL1k_IC1_IC3": per_rl_2ic, "cpu_h_full_grid_estimate": full_cpu / 3600.0,
        "wall_h_on_128_vCPU_ideal": full_cpu / 3600.0 / 128.0, "n_runs_full_grid": 171 * 3 * 4 * 2,
        "machine_rule": "server (spec §5.5: laptop only if <= 15 min with <= 2 processes)"}
    out = {"rows": rows, "formA_vs_formB": ab, "observed_label_boundaries": obs_bounds, "IC1_vs_IC3": ic_cmp, "cost": cost,
           "T1_relevant_summary": {
               "label_disagreements_A_vs_B_total": sum(1 for x in ab if not x["labels_agree"]),
               "label_disagreements_outside_5mV_exclusion": [x for x in ab if x["label_disagreement_outside_5mV_exclusion"]],
               "ln_test_failures": [x for x in ab if x["ln_test_pass"] is False],
               "period_failures_1e-3": [x for x in ab if x.get("period_pass_1e-3") is False],
               "exceptions": [r for r in rows if r.get("status") not in ("ok",)],
               "undecided": [r["run_id"] for r in rows if r.get("label") == "undecided"]}}
    L.write_json(OUT / "r06_summary.json", out)
    keys = ["run_id", "Vin_V", "IC", "form", "status", "label", "horizon_s", "period_W_s", "period_rel_spread_W", "V_max_V", "V_min_V",
            "T_max_K", "T_min_K", "ln_abs_mu2_qr", "ln_mu2_closed", "abs_ln_qr_minus_closed", "qr_ladder_abs_diff", "mu2_fd",
            "C1_pass", "C2_pass", "C3_pass", "C4_pass", "C5_pass", "C6_pass", "C4_2H_rel", "C4_tight_rel", "T_star_K", "n_ET_up",
            "max_abs_v_core_V", "max_abs_i_A", "frac_T_gt_2000K_mean", "frac_T_gt_TC_mean", "fit_sampled_exit_any",
            "task_wall_s", "task_cpu_s", "nfev", "njev", "nlu"]
    with open(OUT / "r06_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # three-properties table for R04
    p4 = L.ROOT / "data" / "s6" / "R04" / "primary" / "r04_results.json"
    if p4.exists():
        r4 = json.load(open(p4))
        tp = []
        for row in r4.get("three_properties_table_partial", []):
            v = f"{row['Vin_V']:.2f}"
            row = dict(row)
            row["oscillation_label_E606"] = {ic: byk.get((v, ic, row["form"]), {}).get("label") for ic in ICS}
            tp.append(row)
        L.write_json(L.ROOT / "data" / "s6" / "R04" / "primary" / "r04_three_properties.json",
                     {"table": tp, "source": "R04 equilibria (P1 class, stability) + R06 labels (IC1, IC3)"})
        L.write_sha256sums(L.ROOT / "data" / "s6" / "R04" / "primary")
    L.write_sha256sums(OUT)
    print(json.dumps(out["T1_relevant_summary"], default=str)[:3000])
    print(json.dumps(cost, default=str)[:2000])


if __name__ == "__main__":
    main()
