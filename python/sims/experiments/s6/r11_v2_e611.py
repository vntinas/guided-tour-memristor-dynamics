#!/usr/bin/env python3
"""R11-V2 = E6.11 on the V2 NETWORK G-K3, GL-0, at PS-G-V2 (fallback B, A06.16 / A06.37 (b)).  PRIMARY.

newspec_section06.md E6.11 with §3.5 (V2 text) and §5.6, on PS-G-V2 (= PS-G with C across M*):
V_in = 1.2 V, R_L = 1 kOhm, R_e = 300 Ohm, C = 100 pF across M*, C_c = 10 pF per edge between the
TERMINAL nodes (C_c/C = 0.1), loading GL-0 (Cl = 0 for K3).  Equations and decoders: v2net_lib.py.

Declared before any R11-V2 trajectory run (2026-11-28, before the laptop smoke test):
  * Pre-run checks (run again as the first step of every 'run' call, exit 1 on failure): every row of
    specs/testvec_s06_network_V2.csv (84 rows; K3 GL-0 rows NV013-NV028 also by FastNet); FastNet
    against GraphNet and against a central-FD Jacobian; K2 GL-0 GraphNet against the gated V2 pair;
    the G8 rows (V2 pair tie-in) via v2pair_lib.g8_check; decoder self-test.
  * Isolated-cycle reference per form (v2pair_lib.isolated_reference: (0.9 V, 300 K), 10 us,
    production tolerances): P0 (horizon unit) and V* (E_V events, secondary record only).  Computed
    once on the laptop and shipped in R11_V2_starts.json (hashed job input).
  * N_IC = 64 power-on states for G-K3: T_i(0) = 300 K, V_i(0) = V_in u_i, u_i ~ U[0.35, 0.65],
    a fresh numpy.random.default_rng(20261031), nothing else drawn from it first:
    for ic in range(64): u = rng.uniform(0.35, 0.65, size=3).
  * The 16 compared starts (spec: "pilot 8 + 8 random"; the spec gives no draw rule, so this one is
    declared here): ic 0..7 (pilot) plus the 8 indices
    8 + numpy.random.default_rng(20261031).choice(56, size=8, replace=False) (a separate fresh
    generator; sorted).  The validation subset of "2x horizon (on the validation subset)" is read as
    these same 16 starts (run list R11: about 0.7 CPU-h = 16 starts x 600 periods).
  * Runs (production tolerances: rtol 1e-9, atol 1e-10 V / 1e-6 K, max_step 2 ns; basin-grade
    tolerances NOT used):
      A1x  Form A, all 64 starts, horizon 300 isolated periods (300 P0_A);
      B1x  Form B, the 16 compared starts, horizon 300 P0_B (its own isolated period);
      A2x  Form A, the 16, fresh run with horizon 600 P0_A (2x horizon, as R10-V2's C1);
      B2x  Form B, the 16, fresh run with horizon 600 P0_B.
    Each run: LD (§5.6) of every pair (1, i) on E_T events (label), on E_V events (record only);
    any pair not locked -> continuation to 4x its horizon; still not locked -> 'undecided'.
  * Pass for one start (summarize): LD-locked, D2 valid, k_D2 = chi = 3, k_D1 = 3; on the 16 also
    "the same classes after 2x horizon" (D2 class partition of the 2x run equal to the 1x run).
    Pass is reported with and without the 2x clause.
  * Pool size from PARTII_WORKERS (default 4; 16 on HomePower); OMP/BLAS threads = 1.
Run:   python3 experiments/s6/r11_v2_e611.py prepare
       python3 experiments/s6/r11_v2_e611.py check
       python3 experiments/s6/r11_v2_e611.py smoke <form> <ic> <periods>
       python3 experiments/s6/r11_v2_e611.py run <set>[,<set>...]     sets: A1x B1x A2x B2x (or all)
       python3 experiments/s6/r11_v2_e611.py summarize
Output: data/s6/R11_V2/primary/ (R11_V2_starts.json, pre_run_checks*.json, runs/<set>/*.json + .npz,
        pool/, R11_V2_summary.json, SHA256SUMS).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2net_lib as N   # noqa: E402

L = N.L
SCRIPT = "experiments/s6/r11_v2_e611.py"
OUT = L.ROOT / "data" / "s6" / "R11_V2" / "primary"
STARTS = OUT / "R11_V2_starts.json"
GRAPH, RULE = "K3", "GL-0"
H_LABEL = 300.0
SETS = ("A1x", "B1x", "A2x", "B2x")


def code_hashes():
    return {f: L.sha256_file(L.ROOT / f) for f in N.CODE_FILES + [SCRIPT]}


def pre_run_checks() -> dict:
    nv = N.network_vector_check()
    fc = N.fastnet_check()
    k2 = N.k2_equals_pair_check()
    g8 = L.g8_check()
    ds = N.decoder_selftest()
    ok = bool(nv["all_pass"] and nv["fast_all_pass"] and fc["pass"] and k2["pass"] and g8["all_pass"] and ds["all_pass"])
    return {"all_pass": ok, "network_vectors": nv, "fastnet": fc, "K2_vs_gated_pair": k2,
            "G8": g8, "decoder_selftest": ds, "platform": L.platform_info(), "code_sha256": code_hashes(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def _brief_checks(c):
    nv = c["network_vectors"]
    return {"all_pass": c["all_pass"], "vectors": f"{nv['n_pass']}/{nv['n']}", "K3_GL0": nv["K3_GL0_all_pass"],
            "fast_rows": f"{nv['fast_n']} all_pass={nv['fast_all_pass']}", "fastnet": c["fastnet"]["pass"],
            "fastnet_worst": [c["fastnet"]["worst_rhs_rel"], c["fastnet"]["worst_jac_rel"], c["fastnet"]["worst_fd_rel"]],
            "K2": c["K2_vs_gated_pair"]["max_rel"], "G8": f"{c['G8']['n_pass']}/{c['G8']['n']}",
            "decoders": c["decoder_selftest"]["all_pass"]}


def starts_64():
    rng = np.random.default_rng(20261031)
    U = []
    for ic in range(64):
        U.append(rng.uniform(0.35, 0.65, size=3))
    return np.array(U)


def compared_16():
    extra = 8 + np.random.default_rng(20261031).choice(56, size=8, replace=False)
    return list(range(8)) + sorted(int(v) for v in extra)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    chk = pre_run_checks()
    L.write_json(OUT / "pre_run_checks_laptop.json", chk)
    print(json.dumps(_brief_checks(chk)))
    if not chk["all_pass"]:
        raise SystemExit("pre-run checks failed")
    refs = {f: L.isolated_reference(f) for f in ("A", "B")}
    U = starts_64()
    comp = compared_16()
    tasks = []
    for ic in range(64):
        x0 = [float(L.VIN * u) for u in U[ic]] + [300.0, 300.0, 300.0]
        sets = [("A1x", "A", H_LABEL)]
        if ic in comp:
            sets += [("B1x", "B", H_LABEL), ("A2x", "A", 2 * H_LABEL), ("B2x", "B", 2 * H_LABEL)]
        for s, form, hp in sets:
            tasks.append({"id": f"{s}_ic{ic:02d}", "set": s, "form": form, "ic": ic, "x0": x0,
                          "u": [float(v) for v in U[ic]], "horizon_periods": hp, "compared": ic in comp,
                          "pilot": ic < 8})
    doc = {"run": "R11-V2", "experiment": "E6.11 on the V2 network (fallback B)", "graph": GRAPH, "loading": RULE,
           "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "cell": {"Vin_V": L.VIN, "RL_ohm": L.RL, "Re_ohm": L.P.Re, "C_F_across_Mstar": L.C,
                    "Cc_F_per_edge": N.CC_RATIO * L.C, "Cc_over_C": N.CC_RATIO,
                    "Cl_F": list(N.loading(GRAPH, RULE, N.CC_RATIO * L.C)),
                    "coupling_node": "terminal nodes V_i (V2 network, pre-amendment §3.5)",
                    "Laplacian": N.LAP[GRAPH], "chi": N.CHI[GRAPH]},
           "refs": {f: {k: v for k, v in r.items() if k != "traj"} for f, r in refs.items()},
           "starts_rule": "fresh numpy.random.default_rng(20261031); for ic in range(64): u = rng.uniform(0.35, 0.65, size=3); V_i(0) = Vin*u_i, T_i(0) = 300 K",
           "u": U.tolist(),
           "compared_16_rule": "ic 0..7 (pilot) + sorted(8 + numpy.random.default_rng(20261031).choice(56, size=8, replace=False))",
           "compared_16": comp, "validation_subset": comp,
           "tolerances": {"production": L.PRODUCTION.as_dict()},
           "pre_run_checks_brief": _brief_checks(chk),
           "code_sha256": code_hashes(), "platform": L.platform_info(), "tasks": tasks}
    L.write_json(STARTS, doc)
    print(f"prepared {len(tasks)} tasks; P0 A {refs['A']['P0_s']:.9e} B {refs['B']['P0_s']:.9e}; "
          f"V* A {refs['A']['V_star_V']:.6f} B {refs['B']['V_star_V']:.6f}; compared {comp}; sha256 {L.sha256_file(STARTS)}")


def task(args):
    t, refs, code_hash = args
    path = OUT / "runs" / t["set"] / f"{t['id']}.json"
    if path.exists():
        try:
            old = json.load(open(path))
            if old.get("code_sha256_combined") == code_hash and old.get("status") == "ok":
                return {"id": t["id"], "skipped": True, "label": old.get("label")}
        except Exception:   # noqa: BLE001
            pass
    ref = refs[t["form"]]
    net = N.fast_net(GRAPH, t["form"], RULE)
    res = L.safe(N.run_net_LD, net, np.array(t["x0"]), ref["P0_s"], ref["V_star_V"],
                 horizon_periods=t["horizon_periods"], tol=L.PRODUCTION)
    trc = res.pop("_traces", None)
    out = {"id": t["id"], "task": t, "code_sha256_combined": code_hash, "platform": L.platform_info(),
           "net": {"class": type(net).__name__, "graph": GRAPH, "loading": RULE, "form": t["form"], "Cc_F": net.Cc,
                   "Cl_F": list(net.Cl)}}
    out.update(res)
    if trc is not None:
        np.savez_compressed(path.with_suffix(".npz"), time_s=trc["time_s"], states=trc["states"])
        out["traces_npz"] = path.with_suffix(".npz").name
    L.write_json(path, out)
    return {"id": t["id"], "label": out.get("label"), "psi": [round(v, 5) if isinstance(v, float) else v for v in (out.get("psi_ET") or [])],
            "status": out.get("status"), "wall_s": round(out.get("task_wall_s", 0), 1),
            "nfev": (out.get("stats") or {}).get("nfev"), "njev": (out.get("stats") or {}).get("njev")}


def run_sets(sets):
    chk = pre_run_checks()
    tag = os.environ.get("HOMEPOWER_JOB_ID", "local")
    L.write_json(OUT / "pool" / f"pre_run_checks_{tag}.json", chk)
    print(json.dumps(_brief_checks(chk)), flush=True)
    if not chk["all_pass"]:
        print("pre-run checks FAILED", flush=True)
        sys.exit(1)
    doc = json.load(open(STARTS))
    refs = doc["refs"]
    hashes = code_hashes()
    code_hash = L.combined_hash(hashes)
    tasks = [t for t in doc["tasks"] if t["set"] in sets]
    tasks.sort(key=lambda t: -t["horizon_periods"] * (1.3 if t["form"] == "B" else 1.0))   # longest first
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    for s in sets:
        (OUT / "runs" / s).mkdir(parents=True, exist_ok=True)
    print(f"R11-V2 {sets}: {len(tasks)} tasks, {workers} workers, code {code_hash[:12]}", flush=True)
    t0 = time.perf_counter()
    res = []
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(task, [(t, refs, code_hash) for t in tasks]):
            res.append(r)
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    wall = time.perf_counter() - t0
    meta = {"script": SCRIPT, "sets": sets, "n_tasks": len(tasks), "workers": workers, "wall_s": wall,
            "sum_task_wall_s": sum(r.get("wall_s") or 0 for r in res),
            "n_status_ok": sum(1 for r in res if r.get("status") == "ok" or r.get("skipped")),
            "code_sha256": hashes, "code_sha256_combined": code_hash, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": L.platform_info(), "starts_sha256": L.sha256_file(STARTS)}
    L.write_json(OUT / "pool" / f"pool_{tag}_{'-'.join(sets)}_{time.strftime('%Y%m%d-%H%M%S')}.json", meta)
    print(json.dumps({k: meta[k] for k in ("sets", "n_tasks", "workers", "wall_s", "n_status_ok")}), flush=True)


def smoke(form, ic, periods):
    doc = json.load(open(STARTS))
    t = next(x for x in doc["tasks"] if x["ic"] == int(ic))
    ref = doc["refs"][form]
    net = N.fast_net(GRAPH, form, RULE)
    t0 = time.perf_counter()
    R = L.tr.integrate(net, np.array(t["x0"]), float(periods) * ref["P0_s"], L.PRODUCTION, V_star=ref["V_star_V"],
                       extrema=False)
    w = time.perf_counter() - t0
    n_up = [len(R.events["ETup"][j]) for j in range(3)]
    print(json.dumps({"form": form, "ic": int(ic), "periods": float(periods), "wall_s": w, "s_per_period": w / float(periods),
                      "stats": R.stats, "n_ETup": n_up, "n_switches": len(R.switches), "x_end": R.x_end.tolist()}))


def summarize():
    import glob
    doc = json.load(open(STARTS))
    A = N.adjacency(GRAPH)
    chi = N.CHI[GRAPH]
    runs = {}
    for f in glob.glob(str(OUT / "runs" / "*" / "*.json")):
        r = json.load(open(f))
        runs[r["id"]] = r
    per = {}
    for t in doc["tasks"]:
        r = runs.get(t["id"])
        if r is None:
            per[t["id"]] = {"missing": True}
            continue
        if r.get("status") != "ok":
            per[t["id"]] = {"status": r.get("status"), "exception": r.get("exception")}
            continue
        locked = bool(r["LD_locked_all"])
        psi = r["psi_ET"]
        rec = {"set": t["set"], "ic": t["ic"], "form": t["form"], "label": r["label"], "LD_locked_all": locked,
               "extended_4x": r["extended_4x"], "label_horizon_periods": r["label_horizon_periods"],
               "psi": psi, "pair_labels": r["pair_labels_ET"], "psi_EV": r["psi_EV"], "LD_locked_all_EV": r["LD_locked_all_EV"],
               "wall_s": r.get("task_wall_s"), "cpu_s": r.get("task_cpu_s"), "stats": r.get("stats"),
               "n_switches": r.get("n_switches"), "n_grazing": r.get("n_grazing")}
        if locked:
            d1 = N.decode_D1(psi, A)
            d2 = N.decode_D2(psi, A)
            rec.update({"D1": d1, "D2": d2, "k_D1": d1["k_D1"], "k_D2": d2["k_D2"], "D2_valid": d2["valid"],
                        "pattern": N.pattern_K3(psi, True),
                        "pass_base": bool(d2["valid"] and d2["k_D2"] == chi and d1["k_D1"] == chi),
                        "max_cluster_diameter_cycles": d2["max_cluster_diameter_cycles"],
                        "L_metrics": [{k: ld.get(k) for k in ("L1_max_circ_spread", "L2_period_ratio_dev",
                                                              "L3_node1_period_rel_spread", "L4_drift_cycles")} for ld in r["LD_ET"]]})
            if r.get("LD_locked_all_EV"):
                rec["ET_vs_EV_psi_max_circ_dist"] = max(N.circ_dist(a, b) for a, b in zip(psi, r["psi_EV"]))
        else:
            rec.update({"pattern": "undecided", "pass_base": False})
        rec["settling"] = N.settling_time(r["events"]["ETup"], A)
        P0 = doc["refs"][t["form"]]["P0_s"]
        if rec["settling"].get("defined"):
            rec["settling"]["settling_time_P0"] = rec["settling"]["settling_time_s"] / P0
        rec["checks"] = {k: r["checks"].get(k) for k in ("kcl_residual_max_A", "kcl_pass_lt_1e-12_A", "max_abs_core_v_V",
                                                         "min_T_K", "max_T_K", "domain_respected_S6_5_3")} if "checks" in r and "error" not in r["checks"] else r.get("checks")
        er = r.get("exit_report") or {}
        rec["exit_report"] = er
        bl = r.get("balance_last_period") or {}
        rec["balance"] = {k: bl.get(k) for k in ("electrical_rel_residual", "electrical_rel_residual_with_dW",
                                                 "thermal_rel_residual", "stored_cap_energy_change_J", "pass_rel_1e-6")} if bl else None
        per[t["id"]] = rec
    # assemble per start
    comp = doc["compared_16"]
    starts = []
    for ic in range(64):
        a = per.get(f"A1x_ic{ic:02d}", {})
        s = {"ic": ic, "u": doc["u"][ic], "compared": ic in comp, "A1x": {k: a.get(k) for k in ("label", "pattern", "psi", "k_D1", "k_D2", "D2_valid", "pass_base", "extended_4x")}}
        if "D2" in a:
            s["A1x"]["classes"] = a["D2"]["classes"]
        s["pass_A_no2x"] = bool(a.get("pass_base"))
        if ic in comp:
            for key in ("B1x", "A2x", "B2x"):
                b = per.get(f"{key}_ic{ic:02d}", {})
                s[key] = {k: b.get(k) for k in ("label", "pattern", "psi", "k_D1", "k_D2", "D2_valid", "pass_base", "extended_4x")}
                if "D2" in b:
                    s[key]["classes"] = b["D2"]["classes"]
            same_A = bool(s["A1x"].get("classes") is not None and s["A1x"].get("classes") == s["A2x"].get("classes"))
            same_B = bool(s["B1x"].get("classes") is not None and s["B1x"].get("classes") == s["B2x"].get("classes"))
            s["same_classes_2x_A"], s["same_classes_2x_B"] = same_A, same_B
            s["pass_A"] = bool(s["pass_A_no2x"] and same_A)
            s["pass_B_no2x"] = bool(s["B1x"].get("pass_base"))
            s["pass_B"] = bool(s["pass_B_no2x"] and same_B)
            s["AB_pass_agree"] = s["pass_A"] == s["pass_B"]
            s["AB_pass_agree_no2x"] = s["pass_A_no2x"] == s["pass_B_no2x"]
            s["AB_pattern_agree"] = s["A1x"].get("pattern") == s["B1x"].get("pattern")
            pa, pb = s["A1x"].get("psi"), s["B1x"].get("psi")
            if s["A1x"].get("label") == "locked" and s["B1x"].get("label") == "locked":
                s["AB_psi_max_circ_dist"] = max(N.circ_dist(x, y) for x, y in zip(pa, pb))
            if s["A1x"].get("label") == "locked" and s["A2x"].get("label") == "locked":
                s["A_1x_vs_2x_psi_max_circ_dist"] = max(N.circ_dist(x, y) for x, y in zip(pa, s["A2x"]["psi"]))
            if s["B1x"].get("label") == "locked" and s["B2x"].get("label") == "locked":
                s["B_1x_vs_2x_psi_max_circ_dist"] = max(N.circ_dist(x, y) for x, y in zip(pb, s["B2x"]["psi"]))
        else:
            s["pass_A"] = s["pass_A_no2x"]     # the 2x clause applies on the validation subset only
        starts.append(s)
    n_pass = sum(s["pass_A"] for s in starts)
    pats = {}
    for s in starts:
        pats[s["A1x"].get("pattern")] = pats.get(s["A1x"].get("pattern"), 0) + 1
    cs = [s for s in starts if s["compared"]]
    first_pass = next((s["ic"] for s in starts if s["pass_A"]), None)
    summ = {"run": "R11-V2", "graph": GRAPH, "loading": RULE, "chi": chi, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "starts_sha256": L.sha256_file(STARTS), "code_sha256": code_hashes(),
            "n_runs_found": len(runs), "n_tasks": len(doc["tasks"]),
            "n_runs_ok": sum(1 for r in runs.values() if r.get("status") == "ok"),
            "success_A": N.wilson(n_pass, 64), "success_A_without_2x_clause": N.wilson(sum(s["pass_A_no2x"] for s in starts), 64),
            "outcome_distribution_A1x": pats,
            "n_undecided_A1x": pats.get("undecided", 0),
            "n_extended_4x": {k: sum(1 for v in per.values() if v.get("set") == k and v.get("extended_4x")) for k in SETS},
            "first_passing_start_seeded_order": first_pass,
            "colouring_presented_s_ge_0p5": bool(n_pass / 64 >= 0.5),
            "AB_compared": {"n": len(cs), "pass_agree": sum(s.get("AB_pass_agree", False) for s in cs),
                            "pass_agree_without_2x_clause": sum(s.get("AB_pass_agree_no2x", False) for s in cs),
                            "pattern_agree": sum(s.get("AB_pattern_agree", False) for s in cs),
                            "acceptance_ge_15_of_16": bool(sum(s.get("AB_pass_agree", False) for s in cs) >= 15),
                            "max_psi_circ_dist_A_vs_B": max([s["AB_psi_max_circ_dist"] for s in cs if "AB_psi_max_circ_dist" in s] or [None], key=lambda v: -1 if v is None else v)},
            "horizon_2x": {"same_classes_A": sum(s.get("same_classes_2x_A", False) for s in cs),
                           "same_classes_B": sum(s.get("same_classes_2x_B", False) for s in cs),
                           "max_psi_change_A": max([s["A_1x_vs_2x_psi_max_circ_dist"] for s in cs if "A_1x_vs_2x_psi_max_circ_dist" in s] or [None], key=lambda v: -1 if v is None else v),
                           "max_psi_change_B": max([s["B_1x_vs_2x_psi_max_circ_dist"] for s in cs if "B_1x_vs_2x_psi_max_circ_dist" in s] or [None], key=lambda v: -1 if v is None else v)},
            "starts": starts, "runs": per}
    L.write_json(OUT / "R11_V2_summary.json", summ)
    L.write_sha256sums(OUT)
    print(json.dumps({k: summ[k] for k in ("n_runs_found", "n_runs_ok", "success_A", "success_A_without_2x_clause",
                                           "outcome_distribution_A1x", "n_extended_4x", "first_passing_start_seeded_order",
                                           "AB_compared", "horizon_2x")}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "check":
        c = pre_run_checks()
        print(json.dumps(_brief_checks(c)))
        sys.exit(0 if c["all_pass"] else 1)
    elif cmd == "smoke":
        smoke(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "run":
        arg = sys.argv[2]
        run_sets(list(SETS) if arg == "all" else arg.split(","))
    elif cmd == "summarize":
        summarize()
    else:
        raise SystemExit(__doc__)
