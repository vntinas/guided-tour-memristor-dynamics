#!/usr/bin/env python3
"""R06 = E6.06 PILOT on the analysis cell AC (newspec_section06.md E6.06 with A06.20, A06.32 §5.10,
A06.17 §8.2a, A06.14, A06.23; run list A06_runlist.md row R06).  PRIMARY code (Python, SciPy Radau).

Declared before any run (2026-11-26):
  * Cell: AC by substitution S (s6_lib.ac_net): R_L = 1 kOhm, R_e = 300 Ohm (Rs = 1300 Ohm), C = 100 pF.
  * Vin list (§5.10 from G2, reports/s6/g2_judge.md §1): the 20 listed values + n_add = 7
    (1.55 ... 1.85 V) = 27 values.  ICs: IC1 cold (v, T) = (0.9 V, 300 K), IC3 hot (0.80 V, 1500 K).
    Forms A (event-resolved) and B.  27 x 2 x 2 = 108 runs.
  * Horizon: H0 = 10 us (the spec pilot text says 8 us; 10 us declared here); s6_lib horizon rule:
    if oscillating, equilibrium tests failing and H0 < 60 P -> H = 62 P rounded up to 0.5 us;
    'undecided' rule: one rerun at 4 H.  A cycle without T_C crossings stays 'undecided'
    (diagnostics reported; no extra label path).
  * Labels and tests: E6.06 (equilibrium / latch_hot / transient_oscillation(n) / cycle with
    C1-C6 / undecided); C4 = 2H run + rtol 1e-11 run per cycle-labelled run; C5 mu2 by
    monodromy_qr (declared mu_ref, s6_lib docstring), plus planar closed form, gated plain
    eigenvalue and FD return map; C6 balance identities.
  * Exit report (A06.14) on every run.  Wall time, CPU time, nfev, njev, nlu per run.
  * Within-primary Form A vs Form B (a T1 comparison, A06.16/A06.36, §8.2a): labels (5 mV
    boundary exclusion of E6.06 acceptance), periods rel 1e-3, ln test |ln|mu2_A| - ln|mu2_B|| <= 1e-3
    at every (Vin, IC) (no exemption; a multiplier in one form only fails the test).  Reported, not
    acted on.
  * Pool of 4 worker processes (task limit); OMP/BLAS threads = 1.
Run:  python3 experiments/s6/r06_e606.py [--only VIN,IC,FORM]   (resumable: finished runs with the
      same code hash are skipped)
Output: data/s6/R06/primary/ (runs/*.json, traces/*.npz, summary json/csv, SHA256SUMS).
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
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402

OUT = L.ROOT / "data" / "s6" / "R06" / "primary"
SCRIPT = "experiments/s6/r06_e606.py"
LISTED = ["1.00", "1.05", "1.07", "1.075", "1.085", "1.09", "1.10", "1.15", "1.20", "1.25", "1.30", "1.32", "1.33",
          "1.35", "1.40", "1.45", "1.48", "1.485", "1.49", "1.50"]
ADDED = ["1.55", "1.60", "1.65", "1.70", "1.75", "1.80", "1.85"]
VIN_LIST = LISTED + ADDED
ICS = {"IC1": (0.9, 300.0), "IC3": (0.80, 1500.0)}
FORMS = ("A", "B")
H0 = 10e-6
RL, C = 1000.0, 1e-10
# algebraic regime boundaries known before the runs (G2 / judge report): Hopf points, Vin* and the
# upper boundary-equilibrium threshold of Form A (end of the insulating unstable interval)
H_SET = [Decimal("1.072422801574116771700527536265879714719"), Decimal("1.796121029158688223809625669257861183623")]
ALG_BOUNDARIES = {"H1": 1.0724228015741168, "H2": 1.7961210291586882, "Vin*_formA": 1.4860445301, "Vin_upper_formA": 1.8224123365,
                  "Vin*_formB_fold": 1.48709373040, "Vin_upper_formB_fold": 1.82106502090}


def run_id(vin, ic, form):
    return f"R06_Vin{vin}_{ic}_{form}"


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
    net = L.ac_net(float(vin), form, RL=RL, C=C)
    x0 = ICS[ic]
    cfg = {"run": "R06", "experiment": "E6.06 pilot", "run_id": rid, "Vin_V": vin, "RL_ohm": RL, "Re_ohm": L.RE, "Rs_ohm": RL + L.RE,
           "C_F": C, "IC": ic, "x0": x0, "form": form, "H0_s": H0, "tolerances_production": L.PRODUCTION.as_dict(),
           "tolerances_tight": L.LADDER_TIGHT.as_dict()}
    res = L.run_safely(L.regime_pipeline, net, np.array(x0), H0, log=log)
    out = {"config": cfg, "config_sha256": L.hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
           "code_sha256": L.code_hashes([SCRIPT]), "code_sha256_combined": code_hash, "variant_tag": f"AC form {form} ({L.nb.FORM_ALIASES[form]})",
           "parameters": {k: {"value": v, "provenance": L.PARAM_PROVENANCE.get(k, "derived")} for k, v in L.P64.as_dict().items()},
           "platform": L.platform_info(), "log": logs}
    traj = res.pop("_final_traj", None)
    extra = res.pop("_extra", {}) or {}
    res.pop("_final_cs", None)
    out.update(res)
    out["run_id"] = rid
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
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    hashes = L.code_hashes([SCRIPT])
    code_hash = L.hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    tasks = [(v, ic, f, code_hash) for v in VIN_LIST for ic in ICS for f in FORMS]
    if only:
        tasks = [t for t in tasks if (t[0], t[1], t[2]) == tuple(only)]
    t0 = time.perf_counter()
    print(f"R06: {len(tasks)} tasks, code hash {code_hash[:12]}", flush=True)
    with get_context("spawn").Pool(4) as pool:
        for r in pool.imap_unordered(task, tasks):
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    wall = time.perf_counter() - t0
    meta = {"script": SCRIPT, "code_sha256": hashes, "code_sha256_combined": code_hash, "n_tasks": len(tasks),
            "pool_workers": 4, "pool_wall_s_this_invocation": wall, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": L.platform_info()}
    prev = OUT / "pool_invocations.json"
    inv = json.load(open(prev)) if prev.exists() else []
    inv.append(meta)
    L.write_json(prev, inv)
    print(f"R06 pool done in {wall:.1f} s", flush=True)


if __name__ == "__main__":
    main()
