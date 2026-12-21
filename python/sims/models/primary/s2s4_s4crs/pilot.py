"""Pilot runs of unit s4crs (wall time per unit of work, solver behaviour) before the full phase plan.

Usage (from models/primary, through tools/slot.sh):  python3 -B -m s2s4_s4crs.pilot <name> [rtol] [atol]
Writes logs/s2s4/s4crs_primary/pilot_<name>_<rtol>.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from .common import LOG_DIR, dump_json, BIT0, BIT1
from . import crs_ode


def main(argv):
    name = argv[0]
    rtol = float(argv[1]) if len(argv) > 1 else 1e-10
    atol = float(argv[2]) if len(argv) > 2 else 1e-15
    t_end = float(argv[3]) if len(argv) > 3 else 1e-4
    t_split = None if (len(argv) > 4 and argv[4] == "none") else (float(argv[4]) if len(argv) > 4 else 1e-9)
    cases = {"wp0": (2.0, BIT0), "wp1": (2.0, BIT1), "wm1": (-2.0, BIT1), "wm0": (-2.0, BIT0),
             "ai0": (1.2, BIT0)}
    U, x0 = cases[name]
    w0 = time.perf_counter()
    res = crs_ode.integrate_crs_bdf(U, x0, t_end, rtol=rtol, atol=atol, t_split=t_split)
    wall = time.perf_counter() - w0
    keep = {k: v for k, v in res.items() if k not in ("t", "y", "dense", "rhs")}
    keep["x_end"] = res["y"][:, -1].tolist()
    keep["wall_total_s"] = wall
    keep["wall_per_rhs_ms"] = 1e3 * wall / max(res["counters"]["nfev_rhs"], 1)
    dump_json(LOG_DIR / f"pilot_{name}_{rtol:g}_{t_end:g}_split{t_split}.json", keep)
    print({k: keep[k] for k in ("status", "message", "n_accepted", "nfev_solver", "njev", "nlu", "wall_total_s",
                                "wall_per_rhs_ms", "x_end")})
    for ph in keep["phases"]:
        print("  ", ph)
    print("restarts", keep["restarts"])
    for k in ("A@0.5", "B@0.4", "B@0.7", "A@0.7"):
        print(k, keep["crossings"][k]["t"])
    for d in ("A", "B"):
        print("rapid", d, keep["rapid_crossings"][d]["t"], keep["rapid_crossings"][d]["direction"])
    print("rapid t0", keep["rapid_crossings"]["at_t0"])


if __name__ == "__main__":
    main(sys.argv[1:])
