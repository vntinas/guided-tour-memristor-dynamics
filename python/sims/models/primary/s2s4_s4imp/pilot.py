"""Pilot of unit s4imp: cost of one IMPLY trajectory (DOP853 in ln t to 1 ms) and of a vectorised read batch.

Run:  tools/slot.sh --wait 240 -- python3 -B -m s2s4_s4imp.pilot   (from models/primary)
Writes logs/s2s4/s4imp_primary/pilot.json.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
from scipy.optimize import ridder

from .common import LOGS, V_P, V_Q, R_SEL, write_json, BIN_LEVELS, scan_grid
from . import device as dev
from . import reads as rd
from . import traj as tj


def main():
    out = {}
    t = time.perf_counter()
    pre, sh, rt = rd.preimage([0.2, 0.4])
    out["preimages"] = dict(R_inv_0p2=float(pre[0]), R_inv_0p4=float(pre[1]), roundtrip=rt.tolist(),
                            wall_s=time.perf_counter() - t)
    target = V_P / R_SEL
    xs = ridder(lambda x: float(dev.I_port(V_Q - V_P, x)) - target, 0.0, 1.0, xtol=1e-17, rtol=8.9e-16)
    out["x_Q_star"] = xs
    lq = {"Rinv0.2": float(pre[0]), "Rinv0.4": float(pre[1]), "xQstar": xs}
    lq.update({f"bin{b:.1f}": b for b in BIN_LEVELS})
    for pq, x0 in (("00", (0.1, 0.1)), ("10", (0.8, 0.1)), ("01", (0.1, 0.8)), ("11", (0.8, 0.8))):
        t = time.perf_counter()
        res = tj.integrate(R_SEL, x0, levels_Q=lq, levels_P={"Rinv0.2": float(pre[0]), "Rinv0.4": float(pre[1])})
        wall = time.perf_counter() - t
        out[pq] = dict(wall_s=wall, n_steps=res["n_steps"], nfev_solver=res["nfev_solver"], counters=res["counters"],
                       events={k: v["t"] for k, v in res["events"].items()},
                       x_end=res["y_acc"][:, -1].tolist())
        print(pq, wall, res["n_steps"], res["nfev_solver"], {k: v["t"] for k, v in res["events"].items() if v["t"]},
              flush=True)
        if pq == "00":
            g = scan_grid()
            t = time.perf_counter()
            X = tj.states_at(res, g)
            sP, dP, iP = rd.read_map(X[0])
            sQ, dQ, iQ = rd.read_map(X[1])
            out["read_batch"] = dict(n_reads=int(2 * g.size), wall_s=time.perf_counter() - t,
                                     nfev=[iP["nfev"], iQ["nfev"]], max_increment=float(max(dQ.max(), dP.max())))
            t = time.perf_counter()
            E = tj.electrical_vec(R_SEL, X[0], X[1])
            out["electrical_vec"] = dict(n=int(g.size), wall_s=time.perf_counter() - t,
                                         max_abs_g=float(np.max(np.abs(E["g"]))))
    write_json(LOGS / "pilot.json", out)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
