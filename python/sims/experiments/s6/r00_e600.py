#!/usr/bin/env python3
"""R00a / R00b = E6.00 (A06.18): Messaris Fig. 11(d) as published (F11) and its placement variant
(F11-V1).  PRIMARY code (Python, SciPy Radau).

Declared before any run (2026-11-26):
  * F11: C dv/dt = I0 - G v (C across the bare core, no R_e at the capacitor node), I0 = 0.34 mA,
    C = 0.1 nF.  F11-V1: C across M* = R_e + M.  Form B primary (the law Messaris simulated),
    Form A twin.  Start (0 V, 300 K) as published.
  * Pre-run gate (G4 for E6.00): the F11_rhs / F11V1_rhs rows NB294-NB311 of testvec_nbo2.csv
    must pass against the nets used here, else no run.
  * Per cell and form: the s6_lib regime pipeline from (0 V, 300 K) with H0 = 10 us and the
    horizon rule (>= 60 periods: H = 62 P rounded up to 0.5 us); window W = last 20 complete
    cycles between E_T events; C1-C6 incl. C4 (2H run, rtol 1e-11 run); plus the first rung of
    the §5.2 rtol ladder (rtol 1e-7, same horizon) reported beside it.  So 4 integrations per cell
    and form (1e-7, 1e-9, 1e-11, 2H at 1e-9), plus the monodromy and FD runs.
  * Outputs: period, v and T extremes, mu2 (monodromy_qr = declared mu_ref; closed form; gated plain;
    FD), the A06.14 exit report over W, waveform v(t), T(t), i(t) over W (0.1 ns samples).
  * Not done here: the Fig. 11(e) comparison (A06.18 Acceptance bullet 3) needs the source PDF,
    which is outside this implementer's reading rule; it is owed.
Run:  python3 experiments/s6/r00_e600.py
Output: data/s6/R00a/primary/ (F11) and data/s6/R00b/primary/ (F11-V1).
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
import s6_lib as L   # noqa: E402
from s6_lib import tr   # noqa: E402

SCRIPT = "experiments/s6/r00_e600.py"
H0 = 10e-6
X0 = (0.0, 300.0)
CELLS = {"R00a": "F11", "R00b": "F11-V1"}


def task(args):
    run, form, code_hash = args
    variant = CELLS[run]
    out_dir = L.ROOT / "data" / "s6" / run / "primary"
    rid = f"{run}_{variant}_form{form}"
    logs = []
    log = lambda s: logs.append(f"{time.strftime('%H:%M:%S')} {s}")   # noqa: E731
    net = L.F11Net(variant, form)
    cfg = {"run": run, "experiment": "E6.00", "run_id": rid, "cell": variant, "I0_A": net.cell.I0, "C_F": net.cell.C,
           "Re_at_capacitor_node_ohm": net.Re_node, "form": form, "x0": X0, "H0_s": H0,
           "primary_form": "B (A06.18)", "tolerances_production": L.PRODUCTION.as_dict()}
    t0, c0 = time.perf_counter(), time.process_time()
    res = L.run_safely(L.regime_pipeline, net, np.array(X0), H0, log=log)
    traj = res.pop("_final_traj", None)
    extra = res.pop("_extra", {}) or {}
    cs = res.pop("_final_cs", None)
    out = {"config": cfg, "config_sha256": L.hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
           "code_sha256": L.code_hashes([SCRIPT]), "code_sha256_combined": code_hash,
           "variant_tag": f"{variant} form {form} ({L.nb.FORM_ALIASES[form]})",
           "parameters": {k: {"value": v, "provenance": L.PARAM_PROVENANCE.get(k, "derived")} for k, v in L.P64.as_dict().items()},
           "platform": L.platform_info()}
    out.update(res)
    # first rung of the rtol ladder (1e-7), same horizon as the labelled run
    if traj is not None and res.get("status") == "ok":
        H = res["horizon_used_s"]
        log(f"  rtol ladder rung 1e-7, H = {H:.3e} s")
        try:
            Rl, cl = L.integrate_timed(net, np.array(X0), H, L.LADDER_LOOSE)
            csl = tr.cycle_stats(Rl)
            out["ladder_rtol1e-7"] = {"run": L.traj_summary(Rl, cl),
                                      "period_mean_s": csl.get("period_mean_s"), "period_rel_spread": csl.get("period_rel_spread"),
                                      "last_cycle": csl.get("last_cycle"),
                                      "rel_change_vs_rtol1e-9": (abs(csl["period_mean_s"] / cs["period_mean_s"] - 1)
                                                                 if csl.get("period_mean_s") and cs and cs.get("period_mean_s") else None)}
            L.save_events_npz(out_dir / "traces" / f"{rid}_Rloose_events.npz", Rl)
        except Exception as ex:   # noqa: BLE001
            out["ladder_rtol1e-7"] = {"error": repr(ex)}
        if cs and cs.get("period_mean_s"):
            out["outputs"] = {"period_mean_W_s": cs["period_mean_s"], "period_rel_spread_W": cs["period_rel_spread"],
                              "W_t_s": cs.get("window_t_s"), "last_cycle_extremes": cs.get("last_cycle"),
                              "W_half_extremes": [cs.get("window_half1"), cs.get("window_half2")]}
        fine = None
        if res.get("label") == "cycle":
            b = traj.event_times("ETup")
            fine = (float(b[-21]), float(b[-1]))
        L.save_traj_npz(out_dir / "traces" / f"{rid}.npz", traj, dt=1e-9, accepted=True, fine_window=fine, fine_dt=1e-10)
        out["trace_file"] = f"traces/{rid}.npz"
    for k, R in extra.items():
        L.save_events_npz(out_dir / "traces" / f"{rid}_{k}_events.npz", R)
    out["run_id"] = rid
    out["log"] = logs
    out["task_wall_total_s"] = time.perf_counter() - t0
    out["task_cpu_total_s"] = time.process_time() - c0
    L.write_json(out_dir / "runs" / f"{rid}.json", out)
    return {"run_id": rid, "label": out.get("label"), "status": out.get("status"), "wall_s": out["task_wall_total_s"]}


def main():
    tv = L.testvec_check_cells()
    f11_rows = [r for r in tv["rows"] if r["group"] in ("F11_rhs", "F11V1_rhs")]
    gate = {"rows": f11_rows, "n": len(f11_rows), "all_pass": all(r["pass"] for r in f11_rows)}
    for run in CELLS:
        L.write_json(L.ROOT / "data" / "s6" / run / "primary" / "pre_run_testvectors_F11.json", gate)
    if not gate["all_pass"] or gate["n"] != 18:
        print("F11 test vectors do not pass: no run", gate, flush=True)
        return
    hashes = L.code_hashes([SCRIPT])
    code_hash = L.hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    tasks = [(run, form, code_hash) for run in CELLS for form in ("B", "A")]
    t0 = time.perf_counter()
    with get_context("spawn").Pool(4) as pool:
        for r in pool.imap_unordered(task, tasks):
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    wall = time.perf_counter() - t0
    for run in CELLS:
        d = L.ROOT / "data" / "s6" / run / "primary"
        L.write_json(d / "pool_meta.json", {"script": SCRIPT, "code_sha256": hashes, "pool_workers": 4,
                                             "pool_wall_s": wall, "date": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"R00 pool done in {wall:.1f} s", flush=True)


if __name__ == "__main__":
    main()
