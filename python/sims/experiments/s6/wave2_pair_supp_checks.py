#!/usr/bin/env python3
"""SUPPLEMENTARY checks for the wave-2 V2-pair primary report (added after the declared results; labelled).

1. E6.09 method 6 for in-phase: per-cycle log-slope contraction of |theta_k - 0| from the LD-locked in-phase
   runs that exist only after the declared runs: the R08-V2 supplement (probe starts 0.001, 0.999; Forms A
   and B) and the 10 B1-full in-phase cells (Form A).  Uses r09_v2_e609.lag_contraction unchanged.
2. Cross-host check: B1 pilot starts run on the laptop that coincide with B1-full starts run on HomePower
   (identical x0 from R10_V2_starts.json): label, theta, P1, final state.
3. Exception count (T2 evidence) across R08_V2, R09_V2, R10_V2 primary outputs; HomePower code hash.
Output: data/s6/R10_V2/primary/supplement_checks.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2pair_lib as L          # noqa: E402
import r09_v2_e609 as R9        # noqa: E402  (main() is guarded; nothing runs on import)

D = L.ROOT / "data" / "s6"


def main():
    out = {}
    s9 = json.load(open(D / "R09_V2" / "primary" / "R09_V2_summary.json"))
    mu = {f: s9["orbits"][f"R09_in_phase_r0.10_{f}"]["dominant_transverse_mu"] for f in ("A", "B")}
    mu = {f: (complex(v["re"], v["im"]) if isinstance(v, dict) else complex(v)) for f, v in mu.items()}
    supp = sorted((D / "R08_V2" / "primary" / "supplement_probe_starts").glob("SUPP_*.json"))
    b1 = []
    for p in sorted((D / "R10_V2" / "primary" / "runs" / "b1full").glob("B1_*.json")):
        d = json.load(open(p))
        if d.get("label") == "in_phase":
            b1.append(p)
    m6 = {}
    for form in ("A", "B"):
        files = [p for p in supp if p.stem.endswith(f"_{form}")] + (b1 if form == "A" else [])
        rows = R9.lag_contraction(0.0, files)
        fits = [r for r in rows if "factor_abs" in r]
        med = float(np.median([r["factor_abs"] for r in fits])) if fits else None
        m6[form] = {"runs": rows, "n_fits": len(fits), "factor_median": med, "mu_in_phase_R09": abs(mu[form]),
                    "abs_diff": abs(med - abs(mu[form])) if med is not None else None,
                    "pass_0.02": bool(med is not None and abs(med - abs(mu[form])) < 0.02),
                    "factors": [r["factor_abs"] for r in fits]}
    out["method6_in_phase_supplement"] = m6
    # cross-host
    pairs = []
    pil = D / "R10_V2" / "primary" / "runs" / "b1pilot"
    full = D / "R10_V2" / "primary" / "runs" / "b1full"
    for k12 in range(12):
        if (k12 * 64) % 12:
            continue
        k64 = k12 * 64 // 12
        for mv in (0, 20):
            a = pil / f"P1_k{k12:02d}of12_dV{mv:+03d}_base.json"
            b = full / f"B1_k{k64:02d}_dV{mv:+03d}.json"
            if not (a.exists() and b.exists()):
                continue
            da, db = json.load(open(a)), json.load(open(b))
            if da["label"] == "invariant":
                continue
            same_x0 = bool(np.array_equal(np.array(da["task"]["x0"]), np.array(db["task"]["x0"])))
            pairs.append({"pilot": a.stem, "b1": b.stem, "same_x0": same_x0, "label": [da["label"], db["label"]],
                          "theta": [da["theta_mean_ET"], db["theta_mean_ET"]],
                          "theta_circ_diff": L.tr.circ_dist(da["theta_mean_ET"], db["theta_mean_ET"]),
                          "P1_rel_diff": abs(da["LD_ET"]["P1_mean_s"] / db["LD_ET"]["P1_mean_s"] - 1),
                          "final_state_max_abs_diff_scaled": float(np.max(np.abs((np.array(da["final_state"]) - np.array(db["final_state"])) / np.array([1, 1, 1000, 1000])))),
                          "hosts": [da["platform"]["host"], db["platform"]["host"]],
                          "nfev": [da["stats"]["nfev"], db["stats"]["nfev"]]})
    out["cross_host"] = pairs
    # exceptions and code hash
    exc = {}
    for sub in ("R08_V2", "R09_V2", "R10_V2"):
        n_ok = n_bad = 0
        bad = []
        for p in (D / sub / "primary").rglob("*.json"):
            try:
                d = json.load(open(p))
            except Exception:   # noqa: BLE001
                continue
            if isinstance(d, dict) and "status" in d:
                if d["status"] == "ok":
                    n_ok += 1
                else:
                    n_bad += 1
                    bad.append(p.name)
        exc[sub] = {"status_ok": n_ok, "status_not_ok": n_bad, "not_ok_files": bad}
    out["status_counts"] = exc
    d = json.load(open(full / "B1_k10_dV+05.json"))
    out["homepower_code_hash"] = d["code_sha256_combined"]
    out["homepower_platform"] = d["platform"]
    L.write_json(D / "R10_V2" / "primary" / "supplement_checks.json", out)
    print(json.dumps({"m6": {f: {k: m6[f][k] for k in ("n_fits", "factor_median", "mu_in_phase_R09", "abs_diff", "pass_0.02")} for f in m6},
                      "cross_host": [{k: p[k] for k in ("pilot", "same_x0", "label", "theta_circ_diff", "P1_rel_diff", "final_state_max_abs_diff_scaled", "hosts")} for p in pairs],
                      "status": exc, "hp_hash": out["homepower_code_hash"][:16]}, indent=1, default=str))


if __name__ == "__main__":
    main()
