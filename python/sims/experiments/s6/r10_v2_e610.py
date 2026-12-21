#!/usr/bin/env python3
"""R10-V2 = E6.10 on the V2 PAIR under fallback B (A06.16, A06.37 (b)).  PRIMARY lineage (Python).

newspec_section06.md E6.10 (and §5.6 LD, §5.9 ladder step 1), run on PS-1-V2 (A06.5): V_in = 1.2 V,
R_L = 1 kOhm, R_e = 300 Ohm, C = 100 pF across M*, C_c = 10 pF between the terminal nodes (C_c/C = 0.1).
Equations: the V2 pair (pre-amendment §3.4 = model_nbo2.md §5.3), see v2pair_lib.py.

Declared before any V2-pair trajectory run (2026-11-28, before the B1 pilot):
  * Isolated-cycle reference per form (v2pair_lib.isolated_reference): (0.9 V, 300 K), 10 us,
    production tolerances; x_cyc(phi) on the last complete E_T cycle; V* for E_V.  The reference
    states are computed once on the laptop and shipped in R10_V2_starts.json (hashed input of the
    HomePower job), so both machines start from bit-identical states.
  * B1 (full): node 1 at x_cyc(0.2), node 2 at x_cyc(0.2 + dphi) with V2 += dV2,
    dphi = k/64 (k = 0..63), dV2 in {-40, -35, ..., +40} mV (17): 1088 starts; (0, 0) is 'invariant'
    (not integrated, excluded from fractions).  Form A, production tolerances (rtol 1e-9,
    atol 1e-10 V / 1e-6 K, max_step 2 ns; basin-grade tolerances NOT used), horizon 200 isolated
    periods (P0 of Form A), LD on E_T (label) and E_V (C3); not locked -> 4x horizon (continuation);
    still not locked -> 'undecided'.
  * B1 pilot (= first half of the validation subset): dphi = k/12 (k = 0..11), dV2 in {0, +20 mV}
    = 24 starts, (0, 0) invariant; run at the full label horizon (200 periods), so the pilot runs
    are the validation base runs.  (The spec's "150 cycles" is its cost estimate.)
  * B2 random subset (second half of the validation subset): B2 grid T1 = T2 = 300 K,
    V1, V2 in {0, 0.05, ..., 1.20} V; the 600 off-diagonal points in row-major order
    (i = V1 index, j = V2 index, i != j); 16 drawn by numpy.random.default_rng(20261031).choice(600,
    size=16, replace=False).  Same physical states for both forms.
  * Convergence checks on the validation subset (39 non-invariant starts):
      C1 horizon x2 (400 periods); C2 rtol 1e-11 with atol/100 (the §5.2 ladder end) and
      max_step 1 ns; C3 E_T <-> E_V labels of the base run; C5 Form B (its own isolated cycle for B1
      starts, identical states for B2 starts), horizon 200 periods of the Form B isolated period.
      C4 (Julia) belongs to the other lineage.
  * Persistence: C2 = C (1 + eta), eta in {1e-4, 1e-3, 1e-2}, from one start per mode, declared:
    in-phase start (dphi, dV2) = (1/64, 0), anti-phase start (32/64, 0) (both B1 grid points, whose
    eta = 0 labels come from B1 full).  Form A, horizon 200 periods, LD; persists if LD-locked with
    d(theta_mean, mode) < 0.02 cycles.
  * Speed: the pair is integrated with v2pair_lib.FastPair (same equations as the gated
    nbo2.Network, scalar arithmetic; rhs/jac agree to 5e-16 of the term scale, G8 rows pass).
  * Pool size from PARTII_WORKERS (default 4; 16 on HomePower); OMP/BLAS threads = 1.
Run:   python3 experiments/s6/r10_v2_e610.py prepare
       python3 experiments/s6/r10_v2_e610.py run <set>[,<set>...]     sets: b1pilot b1full valid pers
       python3 experiments/s6/r10_v2_e610.py summarize
Output: data/s6/R10_V2/primary/ (R10_V2_starts.json, runs/<set>/*.json, summary, SHA256SUMS).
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
import v2pair_lib as L   # noqa: E402

SCRIPT = "experiments/s6/r10_v2_e610.py"
OUT = L.ROOT / "data" / "s6" / "R10_V2" / "primary"
STARTS = OUT / "R10_V2_starts.json"
H_LABEL = 200.0
C2_TOL = L.tr.Tolerances(rtol=1e-11, atol_V=1e-12, atol_T=1e-8, max_step_s=1e-9)
DV2_MV = list(range(-40, 41, 5))
PERS_STARTS = {"in_phase": (1, 0), "anti_phase": (32, 0)}   # (k of k/64, dV2 mV)
ETAS = [1e-4, 1e-3, 1e-2]


def _pstate(ref_state):
    return [float(v) for v in ref_state]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    g8 = L.g8_check()
    fp = L.fastpair_check()
    if not (g8["all_pass"] and fp["pass_rel_1e-13"]):
        raise SystemExit(f"pre-run checks failed: G8 {g8['n_pass']}/{g8['n']}, FastPair {fp['worst']}")
    refs = {}
    for form in ("A", "B"):
        r = L.isolated_reference(form)
        refs[form] = r
    tasks = []

    def add(tid, set_, form, x0, kind, meta, tol="production", horizon=H_LABEL, eta=0.0):
        tasks.append({"id": tid, "set": set_, "form": form, "x0": [float(v) for v in x0], "kind": kind, "meta": meta,
                      "tol": tol, "horizon_periods": horizon, "eta": eta})

    # B1 full
    for k in range(64):
        for mv in DV2_MV:
            tid = f"B1_k{k:02d}_dV{mv:+03d}"
            x0 = L.pair_start(refs["A"], 0.2, k / 64.0, mv * 1e-3)
            add(tid, "b1full", "A", x0, "invariant" if (k == 0 and mv == 0) else "run",
                {"slice": "B1", "k64": k, "dphi": k / 64.0, "dV2_mV": mv})
    # B1 pilot (validation base) + checks
    val_starts = []
    for k in range(12):
        for mv in (0, 20):
            meta = {"slice": "B1pilot", "k12": k, "dphi": k / 12.0, "dV2_mV": mv}
            inv = (k == 0 and mv == 0)
            base = f"P1_k{k:02d}of12_dV{mv:+03d}"
            add(base + "_base", "b1pilot", "A", L.pair_start(refs["A"], 0.2, k / 12.0, mv * 1e-3),
                "invariant" if inv else "run", meta)
            if not inv:
                val_starts.append((base, meta, L.pair_start(refs["A"], 0.2, k / 12.0, mv * 1e-3),
                                   L.pair_start(refs["B"], 0.2, k / 12.0, mv * 1e-3)))
    rng = np.random.default_rng(20261031)
    grid = [(i, j) for i in range(25) for j in range(25) if i != j]
    pick = rng.choice(600, size=16, replace=False)
    b2 = []
    for q in pick:
        i, j = grid[int(q)]
        x0 = np.array([0.05 * i, 0.05 * j, 300.0, 300.0])
        meta = {"slice": "B2sub", "i": i, "j": j, "V1_0": 0.05 * i, "V2_0": 0.05 * j, "draw_index": int(q)}
        b2.append(meta)
        base = f"B2_i{i:02d}_j{j:02d}"
        add(base + "_base", "valid", "A", x0, "run", meta)
        val_starts.append((base, meta, x0, x0))
    for base, meta, xA, xB in val_starts:
        add(base + "_C1", "valid", "A", xA, "run", {**meta, "check": "C1 horizon x2"}, horizon=2 * H_LABEL)
        add(base + "_C2", "valid", "A", xA, "run", {**meta, "check": "C2 rtol 1e-11, max_step 1 ns"}, tol="C2")
        add(base + "_C5B", "valid", "B", xB, "run", {**meta, "check": "C5 Form B"})
    for mode, (k, mv) in PERS_STARTS.items():
        x0 = L.pair_start(refs["A"], 0.2, k / 64.0, mv * 1e-3)
        for eta in ETAS:
            add(f"PERS_{mode}_eta{eta:.0e}", "pers", "A", x0, "run",
                {"mode_expected": mode, "k64": k, "dV2_mV": mv, "eta": eta}, eta=eta)
    doc = {"run": "R10-V2", "experiment": "E6.10 on the V2 pair (fallback B)", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "cell": {"Vin_V": L.VIN, "RL_ohm": L.RL, "Re_ohm": L.P.Re, "C_F_across_Mstar": L.C, "Cc_F": L.CC_RATIO * L.C,
                    "Cc_over_C": L.CC_RATIO, "coupling_node": "terminal nodes V1, V2 (V2 pair, pre-amendment §3.4)"},
           "refs": {f: {k: v for k, v in r.items() if k != "traj"} for f, r in refs.items()},
           "x_cyc_0p2": {f: _pstate(L.x_cyc(r, 0.2)) for f, r in refs.items()},
           "b2_draw": {"seed": 20261031, "rule": "default_rng(20261031).choice(600, size=16, replace=False) over the off-diagonal B2 grid in row-major order", "picked": b2},
           "pre_run_checks": {"G8": {k: g8[k] for k in ("n", "n_pass", "all_pass")}, "FastPair": fp["worst"]},
           "tolerances": {"production": L.PRODUCTION.as_dict(), "C2": C2_TOL.as_dict()},
           "code_sha256": L.code_hashes([SCRIPT]), "platform": L.platform_info(), "tasks": tasks}
    L.write_json(STARTS, doc)
    L.write_json(OUT / "pre_run_checks.json", {"G8": g8, "FastPair": fp})
    print(f"prepared {len(tasks)} tasks; refs P0 A {refs['A']['P0_s']:.6e} B {refs['B']['P0_s']:.6e}; "
          f"sha256 {L.sha256_file(STARTS)}")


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
    if t["kind"] == "invariant":
        out = {"id": t["id"], "status": "ok", "label": "invariant", "task": t, "code_sha256_combined": code_hash,
               "note": "start on the in-phase set; not integrated (§5.6 'Invariant starts')"}
        L.write_json(path, out)
        return {"id": t["id"], "label": "invariant"}
    ref = refs[t["form"]]
    tol = L.PRODUCTION if t["tol"] == "production" else C2_TOL
    net = L.fast_pair_net(t["form"], L.CC_RATIO, eta=t["eta"])
    res = L.safe(L.run_pair_LD, net, np.array(t["x0"]), ref["P0_s"], ref["V_star_V"],
                 horizon_periods=t["horizon_periods"], tol=tol)
    out = {"id": t["id"], "task": t, "code_sha256_combined": code_hash, "platform": L.platform_info(),
           "net": {"class": type(net).__name__, "form": t["form"], "Cc_F": net.Cc, "eta": t["eta"]}}
    out.update(res)
    L.write_json(path, out)
    return {"id": t["id"], "label": out.get("label"), "status": out.get("status"),
            "wall_s": round(out.get("task_wall_s", 0), 1), "nfev": (out.get("stats") or {}).get("nfev")}


def run_sets(sets):
    doc = json.load(open(STARTS))
    refs = doc["refs"]
    hashes = L.code_hashes([SCRIPT])
    code_hash = L.combined_hash(hashes)
    tasks = [t for t in doc["tasks"] if t["set"] in sets]
    # longest first: C2 and C1 checks, then the rest
    prio = lambda t: (0 if t["id"].endswith("_C2") else 1 if t["id"].endswith("_C1") else 2)   # noqa: E731
    tasks.sort(key=prio)
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    for s in sets:
        (OUT / "runs" / s).mkdir(parents=True, exist_ok=True)
    print(f"R10-V2 {sets}: {len(tasks)} tasks, {workers} workers, code {code_hash[:12]}", flush=True)
    t0 = time.perf_counter()
    res = []
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(task, [(t, refs, code_hash) for t in tasks]):
            res.append(r)
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    wall = time.perf_counter() - t0
    meta = {"script": SCRIPT, "sets": sets, "n_tasks": len(tasks), "workers": workers, "wall_s": wall,
            "code_sha256": hashes, "code_sha256_combined": code_hash, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": L.platform_info(), "starts_sha256": L.sha256_file(STARTS)}
    tag = os.environ.get("HOMEPOWER_JOB_ID", "local") + "_" + "-".join(sets) + "_" + time.strftime("%Y%m%d-%H%M%S")
    L.write_json(OUT / "pool" / f"pool_{tag}.json", meta)
    print(json.dumps({k: meta[k] for k in ("sets", "n_tasks", "workers", "wall_s")}), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "run":
        run_sets(sys.argv[2].split(","))
    else:
        raise SystemExit(__doc__)
