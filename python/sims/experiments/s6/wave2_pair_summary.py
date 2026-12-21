#!/usr/bin/env python3
"""Summaries and acceptance tables for R08-V2, R10-V2 (PRIMARY lineage, V2 pair, fallback B).

Reads only the primary outputs under data/s6/R08_V2, R09_V2, R10_V2 (primary/).  Acceptance clauses are
the E6.08 and E6.10 texts of newspec_section06.md (unchanged, A06.37 (b) "with no other change").
Declared reading choices (2026-11-28, before the R10-V2 HomePower outputs were read):
  * E6.08 task 4 "labels unchanged": the H150 label equals the H300 label for every start.
  * E6.08 task 5 "from starts on both sides of each mode": in-phase needs >= 1 converging start with
    Phi0 in (0, 0.5) and >= 1 with Phi0 in (0.5, 1); anti-phase needs >= 1 with Phi0 < 0.5 and >= 1 with
    Phi0 > 0.5; >= 2 starts in total per mode; the count is made per form (A, then B).
  * E6.10 (a): fractions over the 1087 non-invariant B1 starts; "not adjacent to an invariant start":
    not a 4-neighbour (dphi +-1/64 periodic, dV2 +-5 mV) of (0, 0).
  * Boundary-adjacent B1 start: a 4-neighbour carries a different label.  For the validation subset,
    a B1-pilot start is boundary-adjacent if its dphi lies within one 1/64 step of a B1 boundary at
    the same dV2; a B2 start is boundary-adjacent if it is within one 0.05 V grid step of the
    diagonal (no B2 full grid exists).
  * E6.10 (b): label changes <= 1 % of the validation subset under each of C1, C2, C3 (C4 is the
    other lineage), all at boundary-adjacent starts; locked theta change < 1e-5 cycles under C1-C2.
  * E6.10 (d): B1 boundary at dV2 = 0 = the dphi values between consecutive B1 starts (dV2 = 0) with
    different labels, the invariant start counted with the in-phase label; compared with the
    unstable fixed points Phi_u of the R08-V2 task-3 E_T fit; pass if every Phi_u lies within one
    dphi step (1/64) of a boundary (and every boundary within one step of a Phi_u).
Run:  python3 experiments/s6/wave2_pair_summary.py r08 | r10 | sums
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2pair_lib as L   # noqa: E402

D = L.ROOT / "data" / "s6"
R08 = D / "R08_V2" / "primary"
R09 = D / "R09_V2" / "primary"
R10 = D / "R10_V2" / "primary"


def cd(a, b):
    return L.tr.circ_dist(a, b)


def r08_summary():
    out = {}
    t1 = json.load(open(R08 / "task1_mirror.json"))
    out["task1"] = {"status": t1["status"], "pass_1e-12_V_tight": t1["acceptance_1e-12_V_tight"],
                    "max_dV_tight_V": t1["tight"]["max_abs_dV_V_grid"], "max_dT_tight_K": t1["tight"]["max_abs_dT_K_grid"],
                    "max_dV_production_V": t1["production"]["max_abs_dV_V_grid"],
                    "events_tight": t1["tight"]["events"], "rhs_mirror_identity_max_rel": t1["rhs_mirror_identity_max_rel"],
                    "wall_s": t1["task_wall_s"]}
    t2 = json.load(open(R08 / "task2_symmetry.json"))
    out["task2"] = {k: {kk: t2[k][kk] for kk in ("max_abs_V1_minus_V2_V", "pass_1e-12_V", "period_rel_diff", "pass_period_1e-9",
                                                  "n_cycles", "P_pair_mean_s", "P_iso_mean_s", "LD_ET_label_invariant_run")}
                    for k in ("gated_Network", "FastPair")}
    f3 = json.load(open(R08 / "task3_return_map.json"))
    out["task3"] = {"ET": {k: f3["ET"][k] for k in ("n_points", "residual_max_abs", "residual_rms", "valid_as_1D_max_lt_1e-3",
                                                    "exchange_symmetry_max_dev", "fixed_points")},
                    "EV": {k: f3["EV"][k] for k in ("n_points", "residual_max_abs", "residual_rms", "valid_as_1D_max_lt_1e-3",
                                                    "exchange_symmetry_max_dev", "fixed_points")},
                    "acceptance": f3["acceptance"],
                    "n_runs": len(f3["runs"]), "sum_wall_s": float(sum(r.get("wall_s") or 0 for r in f3["runs"])),
                    "sum_nfev": int(sum(r.get("nfev") or 0 for r in f3["runs"]))}
    # task 4
    t4 = {}
    costs = {"wall_s": 0.0, "nfev": 0, "njev": 0}
    for p in sorted((R08 / "runs" / "t4").glob("*.json")):
        d = json.load(open(p))
        t = d["task"]
        key = (t["ratio"], t["Phi0"])
        t4.setdefault(key, {})[int(t["horizon_periods"])] = d
        costs["wall_s"] += d.get("task_wall_s", 0)
        costs["nfev"] += d["stats"]["nfev"]
        costs["njev"] += d["stats"]["njev"]
    rows = []
    for (ratio, phi), dd in sorted(t4.items()):
        a, b = dd.get(150), dd.get(300)
        row = {"ratio": ratio, "Phi0": phi, "label_H150": a["label"], "label_H300": b["label"],
               "theta_ET_H150": a["theta_mean_ET"], "theta_ET_H300": b["theta_mean_ET"],
               "theta_EV_H300": b["theta_mean_EV"], "label_EV_H300": b["label_EV"],
               "P1_H300_s": b["LD_ET"].get("P1_mean_s"), "P2_H300_s": b["LD_ET"].get("P2_mean_s"),
               "extended_4x": [a["extended_4x"], b["extended_4x"]], "unchanged": a["label"] == b["label"],
               "ET_vs_EV_theta_H300": b.get("ET_vs_EV_theta_circ_dist"),
               "exit_T_max_K": [n["T_max_K"] for n in b["exit_report"]["nodes"]],
               "exit_frac_T_gt_2000K": [n["frac_T_gt_2000K"] for n in b["exit_report"]["nodes"]],
               "balance_pass": (b.get("balance_last_period") or {}).get("pass_rel_1e-6")}
        rows.append(row)
    out["task4"] = {"rows": rows, "labels_unchanged_all": all(r["unchanged"] for r in rows),
                    "label_counts": {f"{ratio}": dict(Counter(r["label_H300"] for r in rows if r["ratio"] == ratio)) for ratio in (0.1, 0.5)},
                    "ET_EV_locked_lag_max": max(r["ET_vs_EV_theta_H300"] or 0 for r in rows),
                    "ET_EV_pass_1e-6": all((r["ET_vs_EV_theta_H300"] or 0) < 1e-6 for r in rows if r["label_H300"] in ("in_phase", "anti_phase")),
                    "costs": costs}
    # task 5
    t5 = {}
    for form in ("A", "B"):
        runs = []
        if form == "A":
            for r in rows:
                if r["ratio"] == 0.1:
                    runs.append((r["Phi0"], r["label_H300"]))
        else:
            for p in sorted((R08 / "runs" / "t5").glob("*.json")):
                d = json.load(open(p))
                runs.append((d["task"]["Phi0"], d["label"]))
        ip = [phi for phi, lab in runs if lab == "in_phase"]
        ap = [phi for phi, lab in runs if lab == "anti_phase"]
        ip_ok = len(ip) >= 2 and any(0 < x < 0.5 for x in ip) and any(0.5 < x < 1 for x in ip)
        ap_ok = len(ap) >= 2 and any(x < 0.5 for x in ap) and any(x > 0.5 for x in ap)
        t5[form] = {"labels": runs, "n_in_phase": len(ip), "n_anti_phase": len(ap), "in_phase_ok": ip_ok, "anti_phase_ok": ap_ok,
                    "acceptance": bool(ip_ok and ap_ok)}
    labA = dict(t5["A"]["labels"])
    labB = dict(t5["B"]["labels"])
    t5["A_vs_B_label_agreement"] = {f"{k}": (labA[k], labB.get(k)) for k in labA}
    t5["A_vs_B_n_disagree"] = int(sum(labA[k] != labB.get(k) for k in labA))
    t5["acceptance_task5"] = bool(t5["A"]["acceptance"])
    out["task5"] = t5
    L.write_json(R08 / "R08_V2_summary.json", out)
    return out


def _b1_grid():
    lab = {}
    th = {}
    runs = {}
    for p in sorted((R10 / "runs" / "b1full").glob("*.json")):
        d = json.load(open(p))
        m = d["task"]["meta"]
        lab[(m["k64"], m["dV2_mV"])] = d["label"]
        th[(m["k64"], m["dV2_mV"])] = d.get("theta_mean_ET")
        runs[(m["k64"], m["dV2_mV"])] = d
    return lab, th, runs


def r10_summary():
    lab, th, runs = _b1_grid()
    dvs = list(range(-40, 41, 5))
    out = {"n_b1_files": len(lab)}
    grid = np.empty((64, 17), dtype=object)
    for k in range(64):
        for i, mv in enumerate(dvs):
            grid[k, i] = lab.get((k, mv))
    out["b1_label_grid_rows_k64_cols_dV2"] = grid.tolist()
    nonin = [(k, mv) for (k, mv), v in lab.items() if v != "invariant"]
    cnt = Counter(lab[s] for s in nonin)
    out["b1_counts"] = dict(cnt)
    out["b1_fractions"] = {k: v / len(nonin) for k, v in cnt.items()}

    def nbrs(k, mv):
        res = [((k + 1) % 64, mv), ((k - 1) % 64, mv)]
        if mv + 5 <= 40:
            res.append((k, mv + 5))
        if mv - 5 >= -40:
            res.append((k, mv - 5))
        return res

    inv_adj = set(nbrs(0, 0))
    adj = {}
    for s in nonin:
        adj[s] = any(lab.get(n) not in (lab[s], "invariant") for n in nbrs(*s))
    acc_a = {}
    for mode in ("in_phase", "anti_phase"):
        frac = cnt.get(mode, 0) / len(nonin)
        n_far = sum(1 for s in nonin if lab[s] == mode and s not in inv_adj)
        acc_a[mode] = {"fraction": frac, "n_starts": cnt.get(mode, 0), "n_not_adjacent_to_invariant": n_far,
                       "pass": bool(frac >= 0.05 and n_far >= 2)}
    out["acceptance_a"] = acc_a
    out["n_boundary_adjacent_b1"] = int(sum(adj.values()))
    # costs
    walls = [r.get("task_wall_s", 0) for r in runs.values() if r.get("label") != "invariant"]
    out["b1_costs"] = {"sum_wall_s": float(np.sum(walls)), "mean_wall_s": float(np.mean(walls)) if walls else None,
                       "sum_nfev": int(sum((r.get("stats") or {}).get("nfev", 0) for r in runs.values())),
                       "sum_njev": int(sum((r.get("stats") or {}).get("njev", 0) for r in runs.values())),
                       "n_extended_4x": int(sum(1 for r in runs.values() if r.get("extended_4x"))),
                       "n_exceptions": int(sum(1 for r in runs.values() if r.get("status") not in ("ok", None))),
                       "hosts": dict(Counter((r.get("platform") or {}).get("host") for r in runs.values()))}
    out["b1_exit_max_T_K"] = float(max(max(n["T_max_K"] for n in r["exit_report"]["nodes"]) for r in runs.values()
                                       if r.get("label") != "invariant" and "nodes" in (r.get("exit_report") or {})))
    out["b1_exit_max_frac_gt_2000K"] = float(max(max(n["frac_T_gt_2000K"] for n in r["exit_report"]["nodes"]) for r in runs.values()
                                                 if r.get("label") != "invariant" and "nodes" in (r.get("exit_report") or {})))
    out["b1_balance_all_pass"] = all((r.get("balance_last_period") or {}).get("pass_rel_1e-6", True) for r in runs.values())
    out["b1_ET_vs_EV_label_disagree"] = int(sum(1 for r in runs.values() if r.get("label") not in ("invariant",) and r.get("label") != r.get("label_EV")))
    # validation subset
    base = {}
    for d_ in ("b1pilot", "valid"):
        for p in sorted((R10 / "runs" / d_).glob("*.json")):
            d = json.load(open(p))
            base[d["id"]] = d
    starts = sorted({i.rsplit("_", 1)[0] for i in base if i.endswith("_base") and base[i]["label"] != "invariant"})
    vt = []
    for s in starts:
        b0 = base.get(s + "_base")
        row = {"start": s, "base": b0["label"], "base_EV(C3)": b0.get("label_EV"), "theta_base": b0.get("theta_mean_ET"),
               "host_base": (b0.get("platform") or {}).get("host")}
        for c in ("C1", "C2", "C5B"):
            r = base.get(f"{s}_{c}")
            row[c] = r["label"] if r else None
            row[f"theta_{c}"] = r.get("theta_mean_ET") if r else None
            row[f"host_{c}"] = (r.get("platform") or {}).get("host") if r else None
        meta = b0["task"]["meta"]
        if meta["slice"] == "B1pilot":
            dphi, mv = meta["dphi"], meta["dV2_mV"]
            kk = dphi * 64
            near = [int(math.floor(kk)) % 64, int(math.ceil(kk)) % 64]
            row["boundary_adjacent"] = any(adj.get((k, mv), False) for k in near) or any(lab.get((k, mv)) != b0["label"] for k in near if lab.get((k, mv)) not in (None, "invariant"))
        else:
            row["boundary_adjacent"] = abs(meta["i"] - meta["j"]) <= 1
        vt.append(row)
    n = len(vt)
    acc_b = {}
    for c, key in (("C1", "C1"), ("C2", "C2"), ("C3", "base_EV(C3)")):
        ch = [r for r in vt if r[key] is not None and r[key] != r["base"]]
        dth = [cd(r[f"theta_{c}"], r["theta_base"]) for r in vt if c in ("C1", "C2") and r.get(f"theta_{c}") is not None
               and r["theta_base"] is not None and r[c] == r["base"] and r["base"] in ("in_phase", "anti_phase")]
        acc_b[c] = {"n_label_changes": len(ch), "frac": len(ch) / n if n else None, "changes": [r["start"] for r in ch],
                    "all_boundary_adjacent": all(r["boundary_adjacent"] for r in ch),
                    "max_locked_theta_change": max(dth) if dth else None,
                    "pass": bool((len(ch) / n if n else 1) <= 0.01 and all(r["boundary_adjacent"] for r in ch)
                                 and (not dth or max(dth) < 1e-5 or c == "C3"))}
    ch5 = [r for r in vt if r["C5B"] is not None and r["C5B"] != r["base"]]
    out["validation"] = {"n_starts": n, "rows": vt, "acceptance_b": acc_b,
                         "acceptance_f_C5": {"n_agree": n - len(ch5), "frac_agree": (n - len(ch5)) / n if n else None,
                                             "disagree": [r["start"] for r in ch5], "pass_95pct": bool(n and (n - len(ch5)) / n >= 0.95)},
                         "missing": [r["start"] for r in vt if None in (r["C1"], r["C2"], r["C5B"])]}
    b2 = [r for r in vt if r["start"].startswith("B2")]
    out["b2_subset_fractions"] = dict(Counter(r["base"] for r in b2))
    # (d) B1 boundary at dV2 = 0 vs Phi_u
    row0 = [("in_phase" if lab.get((k, 0)) == "invariant" else lab.get((k, 0))) for k in range(64)]
    bnd = [((k + 0.5) / 64.0) % 1.0 for k in range(64) if row0[k] != row0[(k + 1) % 64]]
    f3 = json.load(open(R08 / "task3_return_map.json"))
    phiu = [f["Phi"] for f in f3["ET"]["fixed_points"] if not f["stable"]]
    def _match(us, bs):
        return bool(us and bs and all(min(cd(u, b) for b in bs) <= 1 / 64 for u in us)
                    and all(min(cd(u, b) for u in us) <= 1 / 64 for b in bs))

    phiu_sym = sorted(set([round(u, 12) for u in phiu] + [round((1 - u) % 1, 12) for u in phiu]))
    row0x = [lab.get((k, 0)) for k in range(64)]
    bnd_x = [((k + 0.5) / 64.0) % 1.0 for k in range(64)
             if "invariant" not in (row0x[k], row0x[(k + 1) % 64]) and row0x[k] != row0x[(k + 1) % 64]]
    out["acceptance_d"] = {"b1_boundaries_dV2_0_invariant_as_in_phase": bnd, "b1_boundaries_dV2_0_invariant_excluded": bnd_x,
                           "Phi_u_fit_ET_lag": phiu, "Phi_u_with_exchange_image": phiu_sym,
                           "note": "Phi of the return map is the E_T lag; a B1 start with node 2 ahead by dphi has lag ~ 1 - dphi; "
                                   "the exchange image 1 - Phi_u is a fixed point of the model map by symmetry but was not resolved by the fit",
                           "pass_literal": _match(phiu, bnd), "pass_with_exchange_image": _match(phiu_sym, bnd),
                           "pass": _match(phiu, bnd),
                           "row_dV2_0": row0x}
    # (e) persistence
    pers = []
    for p in sorted((R10 / "runs" / "pers").glob("*.json")):
        d = json.load(open(p))
        m = d["task"]["meta"]
        mode_phi = 0.0 if m["mode_expected"] == "in_phase" else 0.5
        eta0 = lab.get((m["k64"], m["dV2_mV"]))
        th_ = d.get("theta_mean_ET")
        locked = d["LD_ET"].get("locked", False)
        pers.append({"id": d["id"], "eta": m["eta"], "mode": m["mode_expected"], "eta0_label_B1": eta0, "label": d["label"],
                     "locked": locked, "theta": th_, "d_mode": cd(th_, mode_phi) if th_ is not None else None,
                     "persists": bool(locked and th_ is not None and cd(th_, mode_phi) < 0.02)})
    out["persistence"] = pers
    out["acceptance_e"] = {mode: next((r["persists"] for r in pers if r["mode"] == mode and abs(r["eta"] - 1e-3) < 1e-12), None)
                           for mode in ("in_phase", "anti_phase")}
    # (c) from R09
    s9 = json.load(open(R09 / "R09_V2_summary.json")) if (R09 / "R09_V2_summary.json").exists() else None
    if s9:
        out["acceptance_c"] = {k: v.get("stable_max_nontrivial_le_0.99") for k, v in s9["orbits"].items() if "r0.10" in k}
    L.write_json(R10 / "R10_V2_summary.json", out)
    return out


def sums():
    for f in (R08, R09, R10):
        if f.exists():
            L.write_sha256sums(f)


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "r08"
    if w == "r08":
        s = r08_summary()
        print(json.dumps({k: s[k] for k in ("task1", "task2")}, indent=1, default=str))
        print(json.dumps(s["task3"]["acceptance"], default=str))
        print(s["task4"]["label_counts"], s["task4"]["labels_unchanged_all"], s["task4"]["ET_EV_pass_1e-6"], s["task4"]["costs"])
        print({f: {k: s["task5"][f][k] for k in ("n_in_phase", "n_anti_phase", "acceptance")} for f in ("A", "B")}, s["task5"]["A_vs_B_n_disagree"])
    elif w == "r10":
        s = r10_summary()
        print(json.dumps({k: s[k] for k in s if k not in ("b1_label_grid_rows_k64_cols_dV2", "validation")}, indent=1, default=str))
        print(json.dumps({k: s["validation"][k] for k in ("n_starts", "acceptance_b", "acceptance_f_C5", "missing")}, indent=1, default=str))
    elif w == "sums":
        sums()
