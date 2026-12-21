#!/usr/bin/env python3
"""SUPPLEMENT to R08-V2 task 5 (added AFTER the declared task-5 result; labelled separately; it does not
change the declared count).  PRIMARY lineage, V2 pair, PS-1-V2 (C_c/C = 0.1).

The spec's named probe comparison starts (newspec_section06.md §2.4, "Probe initial conditions",
S-PCFG lines 17-19): pair phases {0.001, 0.499, 0.501, 0.999} cycles, first node at 0.2 cycles,
second-node voltage perturbation 1e-5 V.  Implemented as node 1 at x_cyc(0.2), node 2 at
x_cyc(0.2 + Phi) with V2 += 1e-5 V (the probe used voltage maxima as phase origin, §5.6, so these are
the same named cases, not the probe's exact states).  Forms A and B (own isolated cycles), horizon
300 isolated periods, LD with the 4x rule (v2pair_lib.run_pair_LD, unchanged).
Reason (recorded): the declared task-5 starts are 0.05 apart and the R09-V2 in-phase orbit is stable
(mu = 0.915) with a lag basin narrower than ~ +-0.012 (R08-V2 task 3 lag sequences), so the declared
design cannot reach in-phase; these named cases test whether in-phase is reached from starts that
are not on the invariant set.
Output: data/s6/R08_V2/primary/supplement_probe_starts/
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

SCRIPT = "experiments/s6/r08_v2_supp_probe_starts.py"
OUT = L.ROOT / "data" / "s6" / "R08_V2" / "primary" / "supplement_probe_starts"
PHIS = [0.001, 0.499, 0.501, 0.999]


def task(args):
    t, ref, ch = args
    net = L.fast_pair_net(t["form"], 0.1)
    res = L.safe(L.run_pair_LD, net, np.array(t["x0"]), ref["P0_s"], ref["V_star_V"], horizon_periods=300.0)
    out = {"id": t["id"], "task": t, "code_sha256_combined": ch, "platform": L.platform_info(),
           "supplement": "added after the declared task-5 result; not part of the declared count"}
    out.update(res)
    L.write_json(OUT / f"{t['id']}.json", out)
    return {"id": t["id"], "label": out.get("label"), "theta": out.get("theta_mean_ET"), "wall_s": round(out.get("task_wall_s", 0), 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = L.code_hashes([SCRIPT])
    ch = L.combined_hash(hashes)
    tasks = []
    refs = {}
    for form in ("A", "B"):
        r = L.isolated_reference(form)
        refs[form] = {"P0_s": r["P0_s"], "V_star_V": r["V_star_V"]}
        for phi in PHIS:
            x0 = L.pair_start(r, 0.2, phi, 1e-5)
            tasks.append(({"id": f"SUPP_Phi{phi:.3f}_dV2_1e-5_{form}", "form": form, "Phi0": phi, "dV2_V": 1e-5,
                           "x0": x0.tolist(), "horizon_periods": 300.0}, refs[form], ch))
    t0 = time.perf_counter()
    with get_context("spawn").Pool(int(os.environ.get("PARTII_WORKERS", "4"))) as pool:
        for r in pool.imap_unordered(task, tasks):
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    L.write_json(OUT / "pool.json", {"script": SCRIPT, "code_sha256": hashes, "code_sha256_combined": ch, "refs": refs,
                                     "wall_s": time.perf_counter() - t0, "platform": L.platform_info()})


if __name__ == "__main__":
    main()
