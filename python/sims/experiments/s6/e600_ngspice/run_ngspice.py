"""E6.00 ngspice lineage: run one Form B transient of F11 or F11-V1 and store the accepted points.

Usage:
  python3 -I run_ngspice.py <cell F11|F11V1> <run_id> <tstop_s> <reltol> <tmax_s> <data_dir> <scratch_dir> [traj_dir] [--opts "<extra .options>"]

Writes <data_dir>/<run_id>.cir (the netlist), <run_id>.log (ngspice stdout), <run_id>_traj.npz
(accepted time points: time_s, V_state_V, T_K; in traj_dir if given, default data_dir) and <run_id>_run.json (settings, wall time, ngspice
counters, hashes). ngspice runs as a single process under nice 10.
"""
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e600_lib as L  # noqa: E402

EXTRA = ""
if "--opts" in sys.argv:
    k = sys.argv.index("--opts")
    EXTRA = sys.argv[k + 1]
    del sys.argv[k:k + 2]
cell, run_id = sys.argv[1], sys.argv[2]
tstop, reltol, tmax = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
DATA, SCR = Path(sys.argv[6]), Path(sys.argv[7])
TRAJ = Path(sys.argv[8]) if len(sys.argv) > 8 else DATA
TRAJ.mkdir(parents=True, exist_ok=True)
assert cell in L.CELLS
DATA.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)

raw = SCR / f"{run_id}.raw"
if raw.exists():
    raw.unlink()
title = f"E6.00 {('R00a F11' if cell == 'F11' else 'R00b F11-V1')} Form B, run {run_id}"
net_txt = L.transient_netlist(cell, tstop, str(raw), title, reltol=reltol, tmax=tmax, tstep=10e-12, extra_opts=EXTRA)
net = DATA / f"{run_id}.cir"
net.write_text(net_txt)

env = dict(os.environ, OMP_NUM_THREADS="1", JULIA_NUM_THREADS="1")
t0 = time.time()
p = subprocess.run(["nice", "-n", "10", "ngspice", "-b", str(net)], capture_output=True, text=True, env=env)
wall = time.time() - t0
log = p.stdout + "\n--- stderr ---\n" + p.stderr
(DATA / f"{run_id}.log").write_text(log)
if p.returncode != 0 or not raw.exists():
    print(log[-3000:])
    raise SystemExit(f"ngspice failed, rc={p.returncode}")


def grab(key, cast=float):
    m = re.search(re.escape(key) + r"\s*=\s*([-+0-9.eE]+)", p.stdout)
    return cast(m.group(1)) if m else None


counters = {
    "total_iterations": grab("Total iterations", int),
    "transient_iterations": grab("Transient iterations", int),
    "transient_timepoints": grab("Transient timepoints", int),
    "accepted_timepoints": grab("Accepted timepoints", int),
    "rejected_timepoints": grab("Rejected timepoints", int),
    "total_analysis_time_s": grab("Total analysis time (seconds)"),
    "matrix_load_time_s": grab("Matrix load time"),
    "matrix_factor_time_s": grab("Matrix factor time"),
    "transient_trunc_time_s": grab("Transient trunc time"),
}
names, arr, header = L.read_raw(raw)
assert names[:3] == ["time", "v(vc)", "v(t)"], names
t, V, T = arr[:, 0].copy(), arr[:, 1].copy(), arr[:, 2].copy()
assert np.all(np.diff(t) > 0)
traj_path = TRAJ / f"{run_id}_traj.npz"
np.savez_compressed(traj_path, time_s=t, V_state_V=V, T_K=T)

sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
ver = subprocess.run(["ngspice", "-v"], capture_output=True, text=True).stdout.strip().splitlines()
meta = {
    "run_id": run_id, "experiment": "E6.00", "run_list_row": "R00a" if cell == "F11" else "R00b",
    "cell": cell, "form": "B (Messaris Eq. 11, tanh form of spec §8.3)", "code": "ngspice (third code, A06.18)",
    "start": {"V_V": L.V_START, "T_K": L.T_START},
    "parameters": {"I0_A": L.I0, "C_F": L.Ccap, "Re_ohm": (L.Re if cell == "F11V1" else None),
                   "Cth_JperK": L.Cth, "TC_K": L.TC, "Tamb_K": L.Tamb, "Rth_ins": L.Rins, "Rth_met": L.Rmet,
                   "G0_S": L.G0, "gamma_K": L.GAMMA, "k_slope_perK": L.K_SLOPE,
                   "G0_expr": L.G0_EXPR, "gamma_expr": L.GAMMA_EXPR,
                   "provenance": "spec §2.2 / model_nbo2.md §4 (Table I, kB = 8.62e-5); PS-F11 / PS-F11-V1 (A06.5)"},
    "solver": {"method": "gear", "reltol": reltol, "abstol": 1e-15, "vntol": 1e-9, "trtol": "default" if "trtol" not in EXTRA else EXTRA, "extra_options": EXTRA,
               "tran": f"tran 10p {tstop:g} 0 {tmax:g} uic", "tstop_s": tstop, "tmax_s": tmax},
    "wall_time_s": wall, "ngspice_counters": counters,
    "nfev_njev_mapping": ("ngspice has no nfev/njev counters. Every Newton iteration loads all devices once "
                          "(RHS and Jacobian together) and factors the 3x3 matrix once, so "
                          "nfev = njev = nlu = transient_iterations is reported."),
    "nfev": counters["transient_iterations"], "njev": counters["transient_iterations"],
    "nlu": counters["transient_iterations"],
    "n_accepted_points_in_raw": int(t.size),
    "ngspice_version": ver[1] if len(ver) > 1 else ver,
    "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
    "sha256": {"netlist": sha(net), "e600_lib.py": sha(HERE / "e600_lib.py"),
               "run_ngspice.py": sha(HERE / "run_ngspice.py"),
               "traj_npz": sha(traj_path)},
    "traj_path": str(traj_path.resolve()),
    "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
(DATA / f"{run_id}_run.json").write_text(json.dumps(meta, indent=1))
raw.unlink()
print(json.dumps({k: meta[k] for k in ("run_id", "wall_time_s", "nfev", "n_accepted_points_in_raw")}),
      json.dumps(counters))
