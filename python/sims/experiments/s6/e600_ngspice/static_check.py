"""E6.00 ngspice lineage: static check of the netlist device lines against the spec test vectors.

Each state (V, T) is forced with DC voltage sources, ngspice 'op' evaluates the three behavioural
sources, and dV/dt = (I0 - I_core)/C, dT/dt = (I_heat - I_cool)/Cth are compared with the rows of
specs/testvec_nbo2.csv (A06.24 groups F11_rhs, F11V1_rhs; G4_Rth and G6_dTdt Form B rows, which
use the same M* device law as F11-V1; NB104 core only). Pass rule of model_nbo2.md §8:
|x - value| <= max(rel_tol*|value|, abs_tol).

Usage: python3 -I static_check.py <testvec_csv> <scratch_dir> <out_json>
"""
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e600_lib as L  # noqa: E402

TV, SCR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SCR.mkdir(parents=True, exist_ok=True)
rows = {r["id"]: r for r in csv.DictReader(TV.open())}


def ng_op(cell, V, T):
    net = SCR / f"static_{cell}_{V}_{T}.cir"
    net.write_text(L.static_netlist(cell, V, T))
    p = subprocess.run(["ngspice", "-b", str(net)], capture_output=True, text=True, check=True)
    vals = {}
    for name in ("bcore", "bheat", "bcool"):
        m = re.search(r"@%s\[i\]\s*=\s*([-+0-9.eE]+)" % name, p.stdout)
        vals[name] = float(m.group(1))
    return vals


def check(row_id, x):
    r = rows[row_id]
    val = float(r["value"])
    tol = max(float(r["rel_tol"] or 0) * abs(val), float(r["abs_tol"] or 0))
    return {"id": row_id, "quantity": r["quantity"], "form": r["rth_form"], "Re_ohm": r["Re_ohm"],
            "inputs": {"v_m_V": r["v_m_V"], "v_core_V": r["v_core_V"], "T_K": r["T_K"]},
            "ngspice": x, "testvec": val, "abs_diff": abs(x - val), "tol": tol, "pass": abs(x - val) <= tol}


results = []
# F11 RHS rows (Form B rows and the form-independent dv/dt rows)
for vid_v, vid_T, V, T in [("NB294", "NB296", 0.0, 300.0), ("NB297", "NB299", 0.9, 300.0),
                           ("NB300", "NB302", 0.80, 1500.0)]:
    s = ng_op("F11", V, T)
    results.append(check(vid_v, (L.I0 - s["bcore"]) / L.Ccap))
    results.append(check(vid_T, (s["bheat"] - s["bcool"]) / L.Cth))
for vid_v, vid_T, V, T in [("NB303", "NB305", 0.0, 300.0), ("NB306", "NB308", 0.9, 300.0),
                           ("NB309", "NB311", 0.80, 1500.0)]:
    s = ng_op("F11V1", V, T)
    results.append(check(vid_v, (L.I0 - s["bcore"]) / L.Ccap))
    results.append(check(vid_T, (s["bheat"] - s["bcool"]) / L.Cth))
# G6 Form B rows with Re = 300 (same M* law as F11-V1), incl. the 0.1 K band
for rid in ["NB080", "NB083", "NB086", "NB089", "NB092", "NB095", "NB098", "NB101"]:
    r = rows[rid]
    s = ng_op("F11V1", float(r["v_m_V"]), float(r["T_K"]))
    results.append(check(rid, (s["bheat"] - s["bcool"]) / L.Cth))
# NB104 core only (Re = 0): F11 device law
s = ng_op("F11", 0.8, 648.6)
results.append(check("NB104", (s["bheat"] - s["bcool"]) / L.Cth))
# G4 Form B Rth rows: Rth = (T - Tamb)/I_cool at V = 0
for rid in ["NB034", "NB037", "NB040", "NB043", "NB046", "NB049"]:
    T = float(rows[rid]["T_K"])
    s = ng_op("F11", 0.0, T)
    results.append(check(rid, (T - L.Tamb) / s["bcool"]))

const = {"G0": L.G0, "G0_spec": L.SPEC_G0, "G0_rel_diff": abs(L.G0 / L.SPEC_G0 - 1),
         "gamma": L.GAMMA, "gamma_spec": L.SPEC_GAMMA, "gamma_rel_diff": abs(L.GAMMA / L.SPEC_GAMMA - 1)}
out = {"what": "E6.00 ngspice netlist static check against testvec_nbo2.csv",
       "testvec_sha256": hashlib.sha256(TV.read_bytes()).hexdigest(),
       "ngspice_version": subprocess.run(["ngspice", "-v"], capture_output=True, text=True).stdout.strip().splitlines()[1:2],
       "constants": const, "n_rows": len(results), "n_pass": sum(r["pass"] for r in results),
       "all_pass": all(r["pass"] for r in results), "rows": results,
       "date": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("n_rows", "n_pass", "all_pass", "constants")}, indent=1))
for r in results:
    print(r["id"], r["quantity"][:28], f"{r['ngspice']:.17g}", f"{r['testvec']:.17g}", f"{r['abs_diff']:.3g}", f"{r['tol']:.3g}", r["pass"])
