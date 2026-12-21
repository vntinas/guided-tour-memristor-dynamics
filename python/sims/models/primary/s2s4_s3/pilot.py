"""Pilot of unit s3: wall time per unit of work before any grid (inventory.md 3.1).  Writes pilot_timings.json.

Run (from models/primary, through the slot limiter):
    tools/slot.sh --wait 240 -- python3 -B -m s2s4_s3.pilot
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import core, flows

OUT = Path(__file__).resolve().parents[3] / "data" / "s2s4" / "s3" / "primary" / "checkpoints" / "pilot_timings.json"


def main() -> int:
    rec = {}
    for integ in ("DOP853", "Radau"):
        mon = flows.Monitor()
        r = flows.integrate_segment(0.7, 0.6, 0.2, 5e-6, integ=integ, mon=mon)
        rec[f"write_5us_x0.2_{integ}"] = dict(x_end=r.x_end, nfev=r.nfev, njev=r.njev, nsteps=r.nsteps, wall_s=r.wall_s,
                                             wall_per_rhs_ms=1e3 * r.wall_s / max(r.nfev, 1),
                                             max_abs_R=mon.max_abs_R)
        t0 = time.perf_counter()
        rr = flows.integrate_segment(0.2, 0.6, r.x_end, 1e-6, integ=integ)
        hh = flows.integrate_segment(0.0, 0.6, r.x_end, 4e-6, integ=integ)
        rec[f"read_1us_{integ}"] = dict(z=rr.z_end, nfev=rr.nfev, wall_s=rr.wall_s)
        rec[f"hold_4us_{integ}"] = dict(z=hh.z_end, nfev=hh.nfev, wall_s=hh.wall_s)
        t0 = time.perf_counter()
        phi, eta, nfev = flows.integrate_variational(0.7, 0.6, 0.2, 5e-6, integ=integ)
        rec[f"variational_{integ}"] = dict(phi=phi, eta=eta, nfev=nfev, wall_s=time.perf_counter() - t0)
    t0 = time.perf_counter()
    e = flows.endpoint_tof(0.7, 0.6, 0.2, 5e-6)
    rec["tof_endpoint_GL_Ridders"] = dict(e, wall_s=time.perf_counter() - t0)
    t0 = time.perf_counter()
    xs = np.linspace(0.04, 0.65, 2001)
    gv, op = core.g(0.7, 0.6, xs)
    rec["scan_2001_g"] = dict(wall_s=time.perf_counter() - t0, max_abs_R=float(np.max(np.abs(op.R))),
                              max_iter=int(op.n_iter.max()))
    rec["delta_DOP853_Radau_write"] = rec["write_5us_x0.2_DOP853"]["x_end"] - rec["write_5us_x0.2_Radau"]["x_end"]
    rec["delta_DOP853_GL_write"] = rec["write_5us_x0.2_DOP853"]["x_end"] - e["x_end"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
