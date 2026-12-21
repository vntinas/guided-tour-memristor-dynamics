#!/usr/bin/env python3
"""R06-V2 = E6.06 PILOT on V2 under fallback B (A06.16; A06.37 (b), (c); spec E6.06 with A06.20,
A06.32 §5.10, A06.17 §8.2a, A06.14, A06.23; run list row R06).  PRIMARY code (Python, SciPy Radau).

Declared before any R06-V2 run (2026-11-28), "exactly as specified for the AC" (the wave-1 R06
protocol, experiments/s6/r06_e606.py), on V2's counterpart parameter set:
  * Cell: V2 (spec §3.1-V2, C across M* = R_e + M): s6v2_lib.v2_net = the gated nbo2.Network
    (n = 1, default parameters, R_e = 300 Ohm), R_L = 1 kOhm, C = 100 pF (PS-1-V2, A06.5).
    State (V, T) with V the terminal node voltage across C and M*.
  * Vin list (§5.10 from G2-V2, reports/s6/g2v2_judge.md §1): the 20 listed values + n_add = 8
    (1.55 ... 1.90 V) = 28 values.  ICs: IC1 cold (V, T) = (0.9 V, 300 K), IC3 hot (0.80 V, 1500 K).
    Forms A (event-resolved) and B.  28 x 2 x 2 = 112 runs.
  * Horizon: H0 = 10 us (as wave 1); s6_lib horizon rule: if oscillating, equilibrium tests
    failing and H0 < 60 P -> H = 62 P rounded up to 0.5 us; 'undecided' rule: one rerun at 4 H.
    A cycle without T_C crossings stays 'undecided' (diagnostics reported; no extra label path).
  * Labels and tests: E6.06 (equilibrium / latch_hot / transient_oscillation(n) / cycle with
    C1-C6 / undecided) by s6_lib.regime_pipeline unchanged; C4 = 2H run + rtol 1e-11 run per
    cycle-labelled run; C5 mu2 by s6_lib.monodromy_qr (the declared mu_ref, continuous-QR
    variational with saltation at rtol 1e-11) plus planar closed form, gated plain eigenvalue and
    FD return map; C6 balance identities (gated V2 routine, with the I^2 R_e term).
  * §5.3 current balance: V2 closed-form split residual max |I - G (V - R_e I)| < 1e-12 A
    (s6v2_lib.run_checks_v2).  Exit report (A06.14) on every run, core v = V/(1 + R_e G) and
    i = G v (V2Net hooks).  Wall time, CPU time, nfev, njev, nlu per run.
  * Within-primary Form A vs Form B (a T1 comparison, A06.16 / A06.36, §8.2a), in the separate
    summary script r06_v2_summary.py: labels (5 mV boundary exclusion of E6.06 acceptance), periods
    rel 1e-3, ln test |ln|mu2_A| - ln|mu2_B|| <= 1e-3 at every (Vin, IC), no exemption.  Under
    fallback B a trigger in a V2 run is DR6b: reported as found, nothing changed or stopped.
  * Pool size from PARTII_WORKERS (default 4; laptop 5-6, HomePower 16); OMP/BLAS threads = 1.
Run:  PARTII_WORKERS=6 nice -n 10 python3 experiments/s6/r06_v2_e606.py [--only VIN,IC,FORM]
      (resumable: finished runs with the same code hash are skipped)
Output: data/s6/R06_V2/primary/ (runs/*.json, traces/*.npz, pool_invocations.json).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import platform
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L      # noqa: E402
import s6v2_lib as V2   # noqa: E402

OUT = L.ROOT / "data" / "s6" / "R06_V2" / "primary"
SCRIPT = "experiments/s6/r06_v2_e606.py"
VIN_LIST = V2.VIN_LIST_V2
ICS = {"IC1": (0.9, 300.0), "IC3": (0.80, 1500.0)}
FORMS = ("A", "B")
H0 = 10e-6
RL, C = V2.RL1, V2.C1
EXTRA_CODE = [SCRIPT] + V2.CODE_FILES_V2


def run_id(vin, ic, form):
    return f"R06V2_Vin{vin}_{ic}_{form}"


def code_hash_now():
    hashes = L.code_hashes(EXTRA_CODE)
    return hashes, L.hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def task(args):
    vin, ic, form, code_hash = args
    rid = run_id(vin, ic, form)
    jpath = OUT / "runs" / f"{rid}.json"
    if jpath.exists():
        try:
            old = json.load(open(jpath))
            if old.get("code_sha256_combined") == code_hash and old.get("status") == "ok":
                return {"run_id": rid, "skipped": True, "label": old.get("label"), "task_wall_s": old.get("task_wall_s")}
        except Exception:   # noqa: BLE001
            pass
    logs = []
    log = lambda s: logs.append(f"{time.strftime('%H:%M:%S')} {s}")   # noqa: E731
    net = V2.v2_net(float(vin), form, RL=RL, C=C)
    x0 = ICS[ic]
    cfg = {"run": "R06-V2", "experiment": "E6.06 pilot on V2 (fallback B)", "run_id": rid, "cell": "V2", "Vin_V": vin, "RL_ohm": RL,
           "Re_ohm": V2.RE, "C_F": C, "C_placement": "across M*", "IC": ic, "x0_V_T": x0, "form": form, "H0_s": H0,
           "tolerances_production": L.PRODUCTION.as_dict(), "tolerances_tight": L.LADDER_TIGHT.as_dict()}
    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    res = L.run_safely(V2.regime_pipeline_v2, net, np.array(x0), H0, log=log)
    out = {"config": cfg, "config_sha256": L.hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
           "code_sha256": L.code_hashes(EXTRA_CODE), "code_sha256_combined": code_hash,
           "variant_tag": f"V2 form {form} ({L.nb.FORM_ALIASES[form]})",
           "parameters": {k: {"value": v, "provenance": L.PARAM_PROVENANCE.get(k, "derived")} for k, v in L.P64.as_dict().items()},
           "platform": L.platform_info(), "host": platform.node(), "homepower_job": os.environ.get("HOMEPOWER_JOB_ID"),
           "task_started": t_start, "log": logs}
    traj = res.pop("_final_traj", None)
    extra = res.pop("_extra", {}) or {}
    res.pop("_final_cs", None)
    out.update(res)
    out["run_id"] = rid
    out["task_finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if traj is not None:
        fine = None
        if vin == "1.20" and ic == "IC1" and res.get("label") == "cycle":
            b = traj.event_times("ETup")
            fine = (float(b[-21]), float(b[-1]))
        L.save_traj_npz(OUT / "traces" / f"{rid}.npz", traj, dt=1e-9, accepted=True, fine_window=fine)
        out["trace_file"] = f"traces/{rid}.npz"
    for k, R in extra.items():
        L.save_events_npz(OUT / "traces" / f"{rid}_{k}_events.npz", R)
    L.write_json(jpath, out)
    return {"run_id": rid, "label": out.get("label"), "status": out.get("status"), "task_wall_s": out.get("task_wall_s"),
            "task_cpu_s": out.get("task_cpu_s")}


def main():
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    hashes, code_hash = code_hash_now()
    tasks = [(v, ic, f, code_hash) for v in VIN_LIST for ic in ICS for f in FORMS]
    if only:
        tasks = [t for t in tasks if (t[0], t[1], t[2]) == tuple(only)]
    t0 = time.perf_counter()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"R06-V2: {len(tasks)} tasks, {workers} workers, code hash {code_hash[:12]}", flush=True)
    res = []
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(task, tasks):
            res.append(r)
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    wall = time.perf_counter() - t0
    meta = {"script": SCRIPT, "code_sha256": hashes, "code_sha256_combined": code_hash, "n_tasks": len(tasks), "only": only,
            "pool_workers": workers, "pool_wall_s_this_invocation": wall, "started": started,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(), "homepower_job": os.environ.get("HOMEPOWER_JOB_ID"),
            "sum_task_wall_s": sum(r.get("task_wall_s") or 0 for r in res if not r.get("skipped")),
            "sum_task_cpu_s": sum(r.get("task_cpu_s") or 0 for r in res if not r.get("skipped")),
            "n_skipped": sum(1 for r in res if r.get("skipped")), "platform": L.platform_info()}
    tag = os.environ.get("HOMEPOWER_JOB_ID") or "local"
    prev = OUT / f"pool_invocations_{tag}.json"
    inv = json.load(open(prev)) if prev.exists() else []
    inv.append(meta)
    L.write_json(prev, inv)
    print(f"R06-V2 pool done in {wall:.1f} s", flush=True)


if __name__ == "__main__":
    main()
