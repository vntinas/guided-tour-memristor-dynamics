#!/usr/bin/env python3
"""Wave-1 summaries for R00a/R00b (E6.00) and R05 (E6.05) and SHA256SUMS for every wave-1 data
folder.  No integration.  Run after r00_e600.py, r05_e605.py, r06_e606.py and r06_summary.py."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402

D = L.ROOT / "data" / "s6"


def r00():
    out = {}
    for run, cell in (("R00a", "F11"), ("R00b", "F11-V1")):
        for form in ("B", "A"):
            p = D / run / "primary" / "runs" / f"{run}_{cell}_form{form}.json"
            d = json.load(open(p))
            ct, c5, e, o = d["cycle_tests"], d["cycle_tests"]["C5"], d["exit_report"], d["outputs"]
            ph = e["exits"]["T>2000K"]["phase_intervals_per_period"]
            ph_tc = e["exits"]["T>TC"]["phase_intervals_per_period"]
            rec = {"label": d["label"], "horizon_s": d["horizon_used_s"], "periods_in_horizon": ct["C1"]["periods_in_horizon"],
                   "period_W_s": o["period_mean_W_s"], "period_rel_spread_W": o["period_rel_spread_W"],
                   "node_V_max_V": o["last_cycle_extremes"]["V_max_V"], "node_V_min_V": o["last_cycle_extremes"]["V_min_V"],
                   "T_max_K_last_cycle": o["last_cycle_extremes"]["T_max_K"], "T_min_K_last_cycle": o["last_cycle_extremes"]["T_min_K"],
                   "C_tests": {k: ct[k]["pass"] for k in ct},
                   "C4": {"rel_2H": ct["C4"]["rel_change_horizon_doubling"], "rel_rtol1e-11": ct["C4"]["rel_change_rtol_1e-9_to_1e-11"],
                          "rel_rtol1e-7": d["ladder_rtol1e-7"].get("rel_change_vs_rtol1e-9")},
                   "mu2": {"ln_abs_mu2_qr_mu_ref": c5["ln_abs_mu2_variational_qr"], "mu2_qr": c5["mu2_variational_qr"],
                           "ln_mu2_closed_form": c5["ln_mu2_closed_form"], "abs_ln_diff": c5["abs_ln_diff_qr_vs_closed"],
                           "qr_ladder_abs_diff_rtol1e-10_vs_1e-11": c5["qr_tolerance_ladder"].get("abs_diff"),
                           "gated_plain_eigenvalue": c5["gated_plain_monodromy"].get("mu2_variational", c5["gated_plain_monodromy"].get("error")),
                           "fd_return_map": c5["finite_difference"].get("mu2_fd"),
                           "abs_fd_minus_ref": c5.get("abs_mu2_fd_minus_mu2_ref")},
                   "C6": {"electrical": ct["C6"]["electrical_rel_residual"], "thermal": ct["C6"]["thermal_rel_residual"]},
                   "exit_report": {"scope": e["scope"], "T_min_K": e["T_min_K"], "T_max_K": e["T_max_K"],
                                   "frac_T_gt_2000K_mean": e["exits"]["T>2000K"]["fraction_mean"],
                                   "frac_T_gt_2000K_min_max": [e["exits"]["T>2000K"]["fraction_min"], e["exits"]["T>2000K"]["fraction_max"]],
                                   "frac_T_gt_TC_mean": e["exits"]["T>TC"]["fraction_mean"],
                                   "phase_T_gt_2000K_first_period": ph[0] if ph else None,
                                   "phase_T_gt_2000K_range": ([min(x[0] for pp in ph for x in pp), max(x[1] for pp in ph for x in pp)] if any(ph) else None),
                                   "phase_T_gt_TC_first_period": ph_tc[0] if ph_tc else None,
                                   "n_v_gt_1.5V_intervals": e["exits"]["v>1.5V"]["n_intervals_total"], "n_v_lt_0_intervals": e["exits"]["v<0"]["n_intervals_total"],
                                   "max_abs_v_core_V": e["max_abs_v_core_V"], "max_abs_i_A": e["max_abs_i_A"],
                                   "fit_sampled_exit_any": e["fit_sampled_exit_any"]},
                   "wall_s_total": d["task_wall_total_s"], "cpu_s_total": d["task_cpu_total_s"],
                   "base_run": {k: d["subruns"][-1][k] for k in ("wall_s", "cpu_s", "stats", "t_end_s")},
                   "trace_file": f"{run}/primary/{d['trace_file']}"}
            out[f"{cell}_form{form}"] = rec
    cmp = {}
    for cell in ("F11", "F11-V1"):
        a, b = out[f"{cell}_formA"], out[f"{cell}_formB"]
        cmp[f"{cell}: A vs B"] = {"period_rel": abs(a["period_W_s"] / b["period_W_s"] - 1),
                                  "dT_max_K": a["exit_report"]["T_max_K"] - b["exit_report"]["T_max_K"],
                                  "dln_mu2": a["mu2"]["ln_abs_mu2_qr_mu_ref"] - b["mu2"]["ln_abs_mu2_qr_mu_ref"],
                                  "dfrac_T_gt_2000K": a["exit_report"]["frac_T_gt_2000K_mean"] - b["exit_report"]["frac_T_gt_2000K_mean"],
                                  "dfrac_T_gt_TC": a["exit_report"]["frac_T_gt_TC_mean"] - b["exit_report"]["frac_T_gt_TC_mean"],
                                  "rel_max_i": abs(a["exit_report"]["max_abs_i_A"] / b["exit_report"]["max_abs_i_A"] - 1)}
    for form in ("B", "A"):
        a, b = out[f"F11_form{form}"], out[f"F11-V1_form{form}"]
        cmp[f"form {form}: F11 vs F11-V1"] = {"period_F11_s": a["period_W_s"], "period_F11V1_s": b["period_W_s"],
                                              "T_max_F11_K": a["exit_report"]["T_max_K"], "T_max_F11V1_K": b["exit_report"]["T_max_K"],
                                              "frac_gt_2000K_F11": a["exit_report"]["frac_T_gt_2000K_mean"], "frac_gt_2000K_F11V1": b["exit_report"]["frac_T_gt_2000K_mean"],
                                              "max_i_F11_A": a["exit_report"]["max_abs_i_A"], "max_i_F11V1_A": b["exit_report"]["max_abs_i_A"]}
    res = {"runs": out, "comparisons": cmp, "owed": ["Fig. 11(e) printed-waveform comparison (A06.18 Acceptance 3): needs the source PDF, outside the implementer reading rule",
                                                    "Julia Rodas5P second code and ngspice third code (verifier side)"]}
    for run in ("R00a", "R00b"):
        L.write_json(D / run / "primary" / "e600_summary.json", res)
        L.write_sha256sums(D / run / "primary")
    return res


def r05():
    p = D / "R05" / "primary"
    rows = []
    for f in sorted((p / "runs").glob("*.json")):
        d = json.load(open(f))
        rows.append({"run_id": d["run_id"], "Vin_V": d["Vin_repr"], "dVin_V": d["dVin_V"], "hopf": d["hopf_point"],
                     "Re_lambda_per_s": d["fit"]["Re_lambda_predicted_per_s"], "rate_fit_per_s": d["fit"]["rate_fitted_per_s"],
                     "rel_dev": d["fit"]["rel_dev"], "fit_mode": d["fit"]["mode"], "n_fit": d["fit"]["n_samples"],
                     "acceptance_applies": d["fit"]["acceptance_applies"], "pass_5pct": d["fit"]["pass_5pct"],
                     "horizon_s": d["horizon_s"], "outcome": d["outcome"], "T_max_K_exit": d["exit_report"]["T_max_K"],
                     "wall_s": d["task_wall_s"], "cpu_s": d["task_cpu_s"], "nfev": d["run_stats"]["nfev"]})
    alg = json.load(open(p / "hopf_l1.json"))
    res = {"runs": rows, "l1": {h: {"comparison": alg[h]["comparison"], "hopf_conditions": alg[h]["hopf_conditions"],
                                    "l1_sign": alg[h]["l1_sign"],
                                    "kappa_v_V_per_sqrtV": [alg[h]["method1_symbolic_mp50"][c]["kappa_v_V_per_sqrtV"] for c in ("scaled", "SI")],
                                    "kappa_T_K_per_sqrtV": [alg[h]["method1_symbolic_mp50"][c]["kappa_T_K_per_sqrtV"] for c in ("scaled", "SI")],
                                    "l1_SI": alg[h]["method1_symbolic_mp50"]["SI"]["l1"]} for h in ("H1", "H2")},
           "acceptance_rates_at_1e-3": all(r["pass_5pct"] for r in rows if r["acceptance_applies"]),
           "acceptance_l1_two_methods": all(alg[h]["comparison"]["pass_10pct"] for h in ("H1", "H2"))}
    L.write_json(p / "e605_summary.json", res)
    L.write_sha256sums(p)
    return res


def main():
    a = r00()
    b = r05()
    for k in ("validation", "R01", "R02", "R03"):
        if (D / k / "primary").exists():
            L.write_sha256sums(D / k / "primary")
    print(json.dumps(a["comparisons"], indent=1, default=str))
    print(json.dumps({k: v for k, v in b.items() if k != "runs"}, indent=1, default=str)[:4000])
    for r in b["runs"]:
        print(r["run_id"], r["Vin_V"], f"{r['Re_lambda_per_s']:.4e} {r['rate_fit_per_s']:.4e} {r['rel_dev']:.2e}", r["pass_5pct"],
              r["outcome"]["n_ET_up"], round(r["outcome"]["T_max_K"], 2), r["wall_s"])


if __name__ == "__main__":
    main()
