"""Stage D of unit s4imp: convergence studies of the trajectory route (self_checks.json).

For a set of limiting cases: reruns at rtol/10 (1e-13, atol 1e-16), at rtol x 10 (1e-11, atol 1e-14, the FEAS-1
setting), with t0/10 (1e-16 s) and without the restart at the P-branch kink; comparison of the decision-level event
times, of the states at tau_sel and at 1 ms, and of the dense states on the scan grid.  Reads at rtol/10 and the
path-parametrised route at rtol/10 for the window levels.

Run (from models/primary): python3 -B -m s2s4_s4imp.stage_selfcheck
"""
from __future__ import annotations

import pickle
import sys
import time

import numpy as np

from .common import ARRAYS, CASES, R_SEL, scan_grid, write_json, read_json, Timer, case_name
from . import traj as tj
from . import reads as rd
from . import levels as lv

CASES_CHECK = ["R28000_00_zz", "R28000_10_zz", "R28000_01_zz", "R28000_11_zz", "R28000_00_mm", "R28000_10_mp",
               "R26000_00_mm", "R26000_10_mp", "R27000_00_mm", "R27000_10_mp", "R35000_00_mz", "R25000_10_zz",
               "R30000_00_zz"]
KEYS = ["xQ:Rinv0.2", "xQ:Rinv0.4", "xQ:xQstar", "vP=0", "vQ=0.6", "xQ:bin0.3", "maxf=1e8"]


def _rel(a, b):
    return abs(a - b) / abs(b) if b else abs(a - b)


def main():
    T = Timer()
    levels = lv.compute()
    agg = read_json(ARRAYS / "agg.json")
    tau = agg["tau_sel_s"]
    G = scan_grid()
    out = dict(tau_sel_s=tau, cases={})
    for name in CASES_CHECK:
        if not (CASES / f"{name}.json").exists():
            continue
        c = read_json(CASES / f"{name}.json")
        with open(CASES / f"{name}.pkl", "rb") as fh:
            base = pickle.load(fh)
        R = c["R_ohm"]
        x0 = c["x0"]
        lq = {k: v for k, v in c["levels_Q"].items() if k not in c["levels_at_start"]}
        lp = c["levels_P"]
        Xb = tj.states_at(base, G)
        xb_tau = tj.states_at(base, np.array([tau]))[:, 0]
        xb_end = tj.states_at(base, np.array([1e-3]))[:, 0]
        rec = {}
        for tag, kw in (("rtol_div10", dict(rtol=1e-13, atol=1e-16)), ("rtol_x10", dict(rtol=1e-11, atol=1e-14)),
                        ("t0_div10", dict(t0=1e-16)), ("no_restart", dict(restart_at_kink=False))):
            t1 = time.perf_counter()
            r = tj.integrate(R, x0, levels_Q=lq, levels_P=lp, **kw)
            X = tj.states_at(r, G)
            ev = {}
            for k in KEYS:
                a = c["events"].get(k, [])
                b = r["events"].get(k, {}).get("t", [])
                if a and b:
                    ev[k] = dict(base_s=a[0], rerun_s=b[0], rel_change=_rel(b[0], a[0]))
                elif a or b:
                    ev[k] = dict(base_s=a[0] if a else None, rerun_s=b[0] if b else None, rel_change=None,
                                 note="event present in one run only")
            rec[tag] = dict(settings=kw, events=ev,
                            max_abs_state_change_scan_grid=float(np.max(np.abs(X - Xb))),
                            state_change_at_tau_sel=(tj.states_at(r, np.array([tau]))[:, 0] - xb_tau).tolist(),
                            state_change_at_1ms=(tj.states_at(r, np.array([1e-3]))[:, 0] - xb_end).tolist(),
                            nfev=r["counters"]["nfev_rhs"], wall_s=time.perf_counter() - t1)
        # path-parametrised at rtol/10 for the window levels
        tg = [v for k, v in lq.items() if k in ("Rinv0.2", "Rinv0.4") and v > x0[1]]
        reach = [v for v in tg if c["events"].get("xQ:" + [k for k, vv in lq.items() if vv == v][0])]
        if reach:
            p1 = tj.path_parametrised(R, x0, reach, rtol=1e-12)
            p2 = tj.path_parametrised(R, x0, reach, rtol=1e-13, atol_t=1e-26, atol_x=1e-17)
            rec["path_parametrised_rtol_div10"] = {k: dict(t_rtol12_s=p1["points"][k]["t"], t_rtol13_s=v["t"],
                                                           rel_change=_rel(v["t"], p1["points"][k]["t"]))
                                                   for k, v in p2["points"].items()}
        # reads at the DOP853 floor (rtol 2.3e-14) vs production (1e-13) at the tau_sel state
        s1, _, _ = rd.read_map(xb_tau)
        s2, _, _ = rd.read_map(xb_tau, rtol=2.3e-14)
        rec["read_rtol_floor_change_at_tau_sel"] = (s2 - s1).tolist()
        out["cases"][name] = rec
        print(name, {k: (max([e["rel_change"] for e in v["events"].values() if e.get("rel_change") is not None],
                             default=None) if isinstance(v, dict) and "events" in v else None)
                     for k, v in rec.items()}, flush=True)
    # summary
    summ = {}
    for tag in ("rtol_div10", "rtol_x10", "t0_div10", "no_restart"):
        vals = []
        for name, rec in out["cases"].items():
            for k, e in rec[tag]["events"].items():
                if e.get("rel_change") is not None and k.startswith("xQ:Rinv"):
                    vals.append((name, k, e["rel_change"]))
        allv = [(name, k, e["rel_change"]) for name, rec in out["cases"].items() for k, e in rec[tag]["events"].items()
                if e.get("rel_change") is not None]
        summ[tag] = dict(max_rel_change_window_levels=max((v[2] for v in vals), default=None),
                         worst_window=max(vals, key=lambda v: v[2]) if vals else None,
                         max_rel_change_all_events=max((v[2] for v in allv), default=None),
                         worst_all=max(allv, key=lambda v: v[2]) if allv else None,
                         max_abs_state_change_scan_grid=max(rec[tag]["max_abs_state_change_scan_grid"]
                                                            for rec in out["cases"].values()))
    out["summary"] = summ
    out["wall_s"] = T()
    write_json(ARRAYS / "selfcheck_traj.json", out)
    print("selfcheck done", T(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
