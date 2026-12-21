"""Row S2-R-LOAD, trajectory part (claims S2-L-08, S2-L-09, S2-L-10) and FIG-S2-LOAD panels (d)-(f).

Usage (each step < 5 min, checkpointed to partial/traj_<label>.json + arrays/traj_<label>.npz):
    python -B -m s2s4_s2a.run_traj --only iso|R|T0.6
    python -B -m s2s4_s2a.run_traj --claims
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import cells, common, trajlib

ROW = "S2-R-LOAD"
C = common.claim
CELLS = {"iso": (cells.Cell("iso"), None), "R": (cells.Cell("R"), common.T_END),
         "T0.6": (cells.Cell("T", Vg=0.6), common.T_END)}
NAMES = {"iso": "isolated", "R": "resistor", "T0.6": "transistor"}


def run_one(label: str) -> None:
    cell, t_end = CELLS[label]
    res = trajlib.run_cell(cell, label, t_end=t_end, mp_ref=(label == "iso"))
    s, a = res.pop("samples"), res.pop("accepted")
    common.save_npz(common.ARRAYS / f"traj_{label}.npz", t=s["t"], state=s["x"], trace_voltage=s["vm"],
                    trace_current=s["i"], trace_rate=s["rate"], accepted_t=a["t"], accepted_x=a["x"])
    res["accepted_x_range"] = [a["x_min"], a["x_max"]]
    res["band"] = trajlib.band_from_run(dict(res, samples=s))
    common.write_json(common.PARTIAL / f"traj_{label}.json", res)
    print(label, f"{res['wall_s']:.1f} s")


def claims_step() -> None:
    T0 = time.perf_counter()
    R = {k: common.read_json(common.PARTIAL / f"traj_{k}.json") for k in CELLS}
    A = {k: np.load(common.ARRAYS / f"traj_{k}.npz") for k in CELLS}
    claims, checks, bands = {}, {}, []
    integ = common.INT_BDF + " (rtol 1e-12, atol 1e-14)"
    # S2-L-08
    ev = {}
    for k in CELLS:
        ev[NAMES[k]] = {z: (R[k]["event_summary"][z].get("t_bdf_dense") if R[k]["event_summary"][z]["reached"] else None)
                        for z in ("0.2", "0.3", "0.5", "0.8", "0.9")}
    claims["S2-L-08"] = C(
        ROW, quantity="arrival times at x = 0.3 (and 0.2, 0.5, 0.8, 0.9 where reached) from x_i = 0.1, constant U = 0.7 V",
        value=dict(t_0p3_s={NAMES[k]: R[k]["event_summary"]["0.3"]["t_bdf_dense"] for k in CELLS}, event_times_s=ev),
        units="s", integrator=integ, root=common.ROOT_CHANDRUPATLA + " on the dense output; " + common.ROOT_NEWTON,
        quadrature=common.QUAD_TS + " clock (cross-check)",
        other="cross-checks: BDF tol/10, reversed variable dt/dx = 1/f by BDF, tanh-sinh clock, mp30 (isolated)",
        supporting={NAMES[k]: R[k]["event_summary"] for k in CELLS},
        arrays=[f"arrays/traj_{k}.npz" for k in CELLS],
        notes="validity: isolated 0.7 V in the SET band; loaded routes leave the band at x ~ 0.124 (R) / 0.152 (1T1R). "
              "The isolated primary BDF integrates the state u = -ln(1-x) (an absolute tolerance on x cannot resolve "
              "1 - x near 1 - 1e-8); its x-state BDF run is reported as t_bdf_x_state in supporting.")
    # S2-L-09
    iso_end = R["iso"]["end_state"]

    def acc_range(k):
        """accepted BDF states with t <= end time (10 ms, or the terminal crossing of the isolated flight)"""
        t_e = iso_end["t_terminal_bdf_dense"] if k == "iso" else common.T_END
        m = A[k]["accepted_t"] <= t_e
        return [float(A[k]["accepted_x"][m].min()), float(A[k]["accepted_x"][m].max())]
    claims["S2-L-09"] = C(
        ROW, quantity="end points: isolated trace time at x = 1 - 1e-8; loaded x at t = 10 ms; accepted-state range",
        value=dict(isolated_t_terminal_s=iso_end["t_terminal_bdf_dense"],
                   resistor_x_10ms=R["R"]["end_state"]["x_end_bdf"],
                   transistor_x_10ms=R["T0.6"]["end_state"]["x_end_bdf"],
                   accepted_state_range_up_to_end={NAMES[k]: acc_range(k) for k in CELLS}),
        units="s, -", integrator=integ, root=common.ROOT_CHANDRUPATLA + " (terminal level on the dense output)",
        quadrature=common.QUAD_TS,
        supporting=dict(isolated=iso_end, resistor=R["R"]["end_state"], transistor=R["T0.6"]["end_state"],
                        bdf_info={NAMES[k]: R[k]["bdf"]["info"] for k in CELLS},
                        bdf_tol10_info={NAMES[k]: R[k]["bdf_tol10"]["info"] for k in CELLS},
                        accepted_state_range_whole_integration={NAMES[k]: R[k]["accepted_x_range"] for k in CELLS},
                        isolated_integration_note="isolated flight integrated to (1 + 1e-4) x the tanh-sinh terminal "
                                                  "time in u = -ln(1-x); the terminal crossing is located on the dense "
                                                  "output"),
        arrays=[f"arrays/traj_{k}.npz" for k in CELLS],
        notes="validity: loaded circuits below band after x ~ 0.13-0.15. The isolated primary BDF integrates the state "
              "u = -ln(1-x); the x-state BDF terminal time (limited by the absolute tolerance on x) is in "
              "supporting.isolated / S2-L-08 supporting t_bdf_x_state.")
    claims["S2-L-10"] = C(
        ROW, quantity="state after the same 10 ms pulse from x_i = 0.1: 1T1R (V_g = 0.6 V) and resistor",
        value=dict(transistor_x_10ms=R["T0.6"]["end_state"]["x_end_bdf"], resistor_x_10ms=R["R"]["end_state"]["x_end_bdf"]),
        units="-", integrator=integ, quadrature=common.QUAD_TS + " clock + Newton end-state correction (cross-check)",
        supporting=dict(resistor=R["R"]["end_state"], transistor=R["T0.6"]["end_state"]),
        arrays=["arrays/traj_R.npz", "arrays/traj_T0.6.npz"], notes="validity: below band")
    # FIG-S2-LOAD (d)-(f)
    fig = common.FIG / "FIG-S2-LOAD"
    common.save_npz(fig / "panel_def_traces.npz",
                    **{f"{NAMES[k]}_{q}": A[k][q] for k in CELLS for q in ("t", "state", "trace_voltage", "trace_current")},
                    event_t_0p3=np.array([R[k]["event_summary"]["0.3"]["t_bdf_dense"] for k in CELLS]),
                    event_order=np.array([NAMES[k] for k in CELLS]))
    for k in CELLS:
        bands.append(R[k]["band"])
        checks[f"trajectory_{NAMES[k]}"] = dict(
            events=R[k]["event_summary"], bdf_vs_tol10_end=R[k]["end_state"],
            quad_intervals=R[k]["quad_clock"]["intervals"],
            kcl_max_abs_residual_A=R[k]["bdf"]["info"]["flow"]["max_abs_kcl_residual_A"],
            jart_guard=R[k]["bdf"]["info"]["flow"]["jart_guard"])
    out = dict(row=ROW, part="trajectories", claims=claims, self_checks=checks, validity_bands=bands,
               timings_s={k: R[k]["wall_s"] for k in CELLS}, wall_s=time.perf_counter() - T0 + sum(R[k]["wall_s"] for k in CELLS),
               arrays=[f"arrays/traj_{k}.npz" for k in CELLS], a01=common.a01_record())
    common.write_json(common.PARTIAL / f"claims_{ROW}_traj.json", out)
    print("claims", list(claims))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(CELLS))
    ap.add_argument("--claims", action="store_true")
    a = ap.parse_args()
    if a.only:
        run_one(a.only)
    if a.claims:
        claims_step()
