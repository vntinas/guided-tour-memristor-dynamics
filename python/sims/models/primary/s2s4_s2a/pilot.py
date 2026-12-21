"""Pilot of unit s2a: wall time per unit of work before any full grid (inventory.md 3.1, laptop rules).

Writes ``data/s2s4/s2a/primary/partial/pilot.json``.
"""
from __future__ import annotations

import time

import numpy as np

from . import cells, common, traj
from partii_models import jart

UE, OOR = common.USE_EXPM1, common.OOR


def main():
    out = {}
    # 1. one Newton operating point per cell kind (median of 50)
    for kind in ("R", "T"):
        c = cells.Cell(kind)
        ts = []
        for x in np.linspace(0.05, 0.95, 50):
            t0 = time.perf_counter()
            cells.op_point(c, float(x), use_expm1=UE, oor=OOR)
            ts.append(time.perf_counter() - t0)
        out[f"op_point_{kind}_s"] = dict(median=float(np.median(ts)), max=float(np.max(ts)))
    # 2. a 2001 x 2 vectorised device evaluation
    t0 = time.perf_counter()
    xg = np.linspace(0, 1, 2001)
    jart.evaluate(-0.7, jart.N_of_x(xg), use_expm1=UE, oor=OOR)
    out["evaluate_2001_s"] = time.perf_counter() - t0
    # 3. one isolated-route quadrature and one loaded BDF trajectory (resistor, rtol 1e-12)
    fl = cells.Flow(cells.Cell("iso"), use_expm1=UE, oor=OOR)
    gvec = lambda x: np.asarray(jart.f(0.7, x, use_expm1=UE, oor=OOR))  # noqa: E731
    q = traj.flight_time_quad(gvec, 0.1, common.X_TERM, mapped=True)
    out["quad_isolated_flight"] = q
    t0 = time.perf_counter()
    sol, info = traj.bdf_trajectory(fl, 0.1, 2.0 * q["value"], rtol=1e-12, atol=1e-14)
    out["bdf_isolated"] = info
    fr = cells.Flow(cells.Cell("R"), use_expm1=UE, oor=OOR)
    sol, info = traj.bdf_trajectory(fr, 0.1, common.T_END, rtol=1e-12, atol=1e-14)
    info["rhs_calls"] = fr.n_calls
    info["wall_per_rhs_s"] = info["wall_s"] / max(fr.n_calls, 1)
    out["bdf_resistor"] = info
    common.write_json(common.PARTIAL / "pilot.json", out)
    print(out)


if __name__ == "__main__":
    main()
