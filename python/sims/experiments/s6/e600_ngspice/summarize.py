"""E6.00 ngspice lineage: collect the per-run analyses into the third-code result table.

Usage: python3 -I summarize.py <data_dir> <out_json>

For each cell (R00a = F11, R00b = F11-V1):
- the declared run (spec §8.3 settings: gear, reltol 1e-6, abstol 1e-15, vntol 1e-9, max step 10 ps,
  uic, explicit .ic; horizon >= 60 periods) supplies the reported values;
- cycle test C4 uses the horizon-doubled run (_h2) and the reltol ladder 1e-6 -> 1e-7 (_rt7) and
  1e-7 -> 1e-8 (_rt8); the max-step (_m2, 2 ps) and trtol (_tr1, trtol = 1) variants and the tight
  ngspice reference (_ref: reltol 1e-8, trtol 1, max step 2 ps) are within-code convergence checks.
  None of these is a T1 comparison (§5.8: comparisons within one code and one form).
- Each cycle test is evaluated at the ODE threshold of E6.06 and at the SPICE tolerance of the E6.00
  ngspice row (relative 1e-3 for period-type quantities). The A04.4 SPICE-tier label rule itself is not
  in this lineage's reading list; the label below is 'cycle' when C1, C5 and the SPICE-threshold versions
  of C2, C3, C4 and C6 all hold.
"""
import json
import sys
from pathlib import Path

import numpy as np

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
A = lambda r: json.loads((DATA / f"{r}_analysis.json").read_text())
M = lambda r: json.loads((DATA / f"{r}_run.json").read_text())
SPICE = {"period_rel": 1e-3, "v_abs_V": 1e-3, "Tmax_abs_K": 5.0, "exit_frac_abs": 1e-4, "max_i_rel": 1e-3}

res = {"what": "E6.00 ngspice third code (Form B): R00a (F11) and R00b (F11-V1)", "spice_tolerances_E600": SPICE,
       "cells": {}}
for row, cell in (("R00a", "F11"), ("R00b", "F11V1")):
    base = f"{row}_ngB"
    d, md = A(base), M(base)
    s = d["summary"]
    var = {}
    for suf in ("h2", "rt7", "rt8", "m2", "tr1", "ref"):
        try:
            var[suf] = (A(f"{base}_{suf}"), M(f"{base}_{suf}"))
        except FileNotFoundError:
            pass
    P = s["period_s"]
    rel = lambda x, y: abs(x - y) / abs(y)
    c4 = {"horizon_doubling_rel": rel(var["h2"][0]["summary"]["period_s"], P),
          "rtol_1e-6_to_1e-7_rel": rel(var["rt7"][0]["summary"]["period_s"], P),
          "rtol_1e-7_to_1e-8_rel": rel(var["rt8"][0]["summary"]["period_s"], var["rt7"][0]["summary"]["period_s"])}
    c4["pass_ODE (doubling < 1e-7, rtol < 1e-6)"] = c4["horizon_doubling_rel"] < 1e-7 and c4["rtol_1e-6_to_1e-7_rel"] < 1e-6
    c4["pass_SPICE_1e-3"] = max(c4["horizon_doubling_rel"], c4["rtol_1e-6_to_1e-7_rel"], c4["rtol_1e-7_to_1e-8_rel"]) < 1e-3
    t = d["cycle_tests_single_run"]
    tests = {"C1": t["C1"], "C2": t["C2"], "C3": t["C3"], "C4": c4, "C5": t["C5"], "C6": t["C6"]}
    label_spice = ("cycle" if (t["C1"]["pass"] and t["C2"]["pass_SPICE_1e-3"] and t["C3"]["pass_SPICE_1e-3"]
                               and c4["pass_SPICE_1e-3"] and t["C5"]["abs_mu2_lt_0.99"] and t["C6"]["pass_SPICE_1e-3"])
                   else "undecided (a SPICE-threshold cycle test failed)")
    all_ode = (t["C1"]["pass"] and t["C2"]["pass_ODE_1e-6"] and t["C3"]["pass_ODE_1e-6"]
               and c4["pass_ODE (doubling < 1e-7, rtol < 1e-6)"] and t["C5"]["abs_mu2_lt_0.99"] and t["C6"]["pass_ODE_1e-6"])
    reported = {
        "label": label_spice,
        "label_note": ("SPICE tier: C1 and C5 as in E6.06; C2, C3, C4 (relative) and C6 at 1e-3 in place of the ODE "
                       "thresholds. Every C test at its ODE threshold: " + ("all pass" if all_ode else "not all pass")),
        "period_s": P, "frequency_Hz": 1 / P,
        "V_state_max_V": s["V_state_max"], "V_state_min_V": s["V_state_min"],
        "v_core_max_V": s["v_core_max"], "v_core_min_V": s["v_core_min"],
        "T_max_K": s["T_max"], "T_min_K": s["T_min"],
        "exit_frac_T_gt_2000K": s["exit_frac_T_gt_2000_W"], "exit_frac_T_gt_TC": s["exit_frac_T_gt_TC_W"],
        "exit_phase_T_gt_2000K": s["exit_2000_phase_intervals_mean"],
        "exit_phase_T_gt_TC": s["exit_TC_phase_intervals_mean"],
        "max_abs_v_core_V": s["max_abs_v_core_V"], "max_abs_i_A": s["max_abs_i_A"],
        "ln_mu2_planar_closed_form": s["ln_mu2_hybrid_mean"], "ln_mu2_spread_over_W": s["ln_mu2_hybrid_spread"],
        "mu2_planar_closed_form": s["mu2_hybrid"],
        "ln_mu2_trapezoid_only": s["ln_mu2_trap_mean"],
        "horizon_s": d["tstop_s"], "horizon_in_periods": d["horizon_in_periods"],
        "window_W_s": [d["window"]["t_start_s"], d["window"]["t_end_s"]],
        "wall_time_s": md["wall_time_s"], "nfev": md["nfev"], "njev": md["njev"], "nlu": md["nlu"],
        "accepted_timepoints": md["ngspice_counters"]["accepted_timepoints"],
        "rejected_timepoints": md["ngspice_counters"]["rejected_timepoints"],
    }
    conv = {}
    for suf, (a, m) in var.items():
        sa = a["summary"]
        conv[suf] = {
            "settings": m["solver"],
            "period_rel_diff_vs_declared": (sa["period_s"] - P) / P,
            "V_state_max_diff_V": sa["V_state_max"] - s["V_state_max"],
            "V_state_min_diff_V": sa["V_state_min"] - s["V_state_min"],
            "v_core_max_diff_V": sa["v_core_max"] - s["v_core_max"],
            "v_core_min_diff_V": sa["v_core_min"] - s["v_core_min"],
            "T_max_diff_K": sa["T_max"] - s["T_max"], "T_min_diff_K": sa["T_min"] - s["T_min"],
            "exit_frac_2000_diff": sa["exit_frac_T_gt_2000_W"] - s["exit_frac_T_gt_2000_W"],
            "exit_frac_TC_diff": sa["exit_frac_T_gt_TC_W"] - s["exit_frac_T_gt_TC_W"],
            "max_i_rel_diff": (sa["max_abs_i_A"] - s["max_abs_i_A"]) / s["max_abs_i_A"],
            "ln_mu2": sa["ln_mu2_hybrid_mean"], "ln_mu2_spread_over_W": sa["ln_mu2_hybrid_spread"],
            "ln_mu2_diff": sa["ln_mu2_hybrid_mean"] - s["ln_mu2_hybrid_mean"],
            "C2_period_spread": a["cycle_tests_single_run"]["C2"]["period_rel_spread_W"],
            "C3_max": a["cycle_tests_single_run"]["C3"]["max"],
            "C6_max": max(a["cycle_tests_single_run"]["C6"]["electrical_rel_maxabs"],
                          a["cycle_tests_single_run"]["C6"]["thermal_rel_maxabs"]),
            "band_dt_ratio_range": sa["band_dt_ratio_range"],
            "wall_time_s": m["wall_time_s"], "nfev": m["nfev"],
            "accepted_timepoints": m["ngspice_counters"]["accepted_timepoints"],
        }
        c = conv[suf]
        c["within_SPICE_tolerances_of_declared"] = bool(
            abs(c["period_rel_diff_vs_declared"]) < SPICE["period_rel"]
            and max(abs(c[k]) for k in ("V_state_max_diff_V", "V_state_min_diff_V", "v_core_max_diff_V", "v_core_min_diff_V")) < SPICE["v_abs_V"]
            and abs(c["T_max_diff_K"]) < SPICE["Tmax_abs_K"]
            and max(abs(c["exit_frac_2000_diff"]), abs(c["exit_frac_TC_diff"])) < SPICE["exit_frac_abs"]
            and abs(c["max_i_rel_diff"]) < SPICE["max_i_rel"])
    res["cells"][cell] = {"run_list_row": row, "declared_run": base, "reported": reported, "cycle_tests": tests,
                          "convergence_vs_declared": conv,
                          "pilot": M(f"{row}_ngB_pilot") if (DATA / f"{row}_ngB_pilot_run.json").exists() else None}
OUT.write_text(json.dumps(res, indent=1))
for cell, c in res["cells"].items():
    print(cell, json.dumps(c["reported"], indent=1))
    print(json.dumps(c["cycle_tests"]["C4"], indent=1))
    for suf, v in c["convergence_vs_declared"].items():
        print(" ", suf, "%.2e" % v["period_rel_diff_vs_declared"], "%.2e" % v["T_max_diff_K"], "%.2e" % v["exit_frac_TC_diff"],
              "%.4f" % v["ln_mu2"], v["within_SPICE_tolerances_of_declared"])
