"""Stage F of unit s4imp: extra checks for self_checks.json.

* A02.1 applied directly to the reported node Jacobian dg/dw: analytic dg/dw versus a 50-digit mpmath derivative of the
  gate-passed residual transcription, at the four nominal 28 kOhm roots and at the grid point of S4-D04 where dg/dw is
  largest (closest to zero).
* The interior local-rate violation(s): starts whose first max|f| = 1e8 crossing is after t = 0.

Run (from models/primary): python3 -B -m s2s4_s4imp.stage_extra
"""
from __future__ import annotations

import sys

import mpmath as mp
import numpy as np

from .common import ARRAYS, CASES, V_P, V_Q, R_SEL, jart, write_json, read_json
from . import device as dev
from . import node as nd


def main():
    mp.mp.dps = 50
    out = {}
    # locate the max of dg/dw on the S4-D04 grid (201 x 201 states x 4001 w)
    w = np.linspace(0.0, 2.0, 4001)
    xs = np.linspace(0.0, 1.0, 201)
    N = jart.N_of_x(xs)
    WW, NN = np.meshgrid(w, N, indexing="ij")
    dA = dev.dIJ_dV(WW - V_P, NN).T
    dB = dev.dIJ_dV(WW - V_Q, NN).T
    best = (-np.inf, None)
    for i in range(201):
        dg = -(dA[i][None, :] + dB) - 1.0 / R_SEL
        k = int(np.argmax(dg))
        jq, jw = np.unravel_index(k, dg.shape)
        if dg[jq, jw] > best[0]:
            best = (float(dg[jq, jw]), (float(xs[i]), float(xs[jq]), float(w[jw])))
    pts = []
    st = read_json(ARRAYS / "static.json")["nominal_states_28k"]
    for pq, v in st.items():
        pts.append((f"nominal_{pq}_root", v["x"][0], v["x"][1], v["w_V"]))
    pts.append(("S4-D04_max_dgdw_grid_point", best[1][0], best[1][1], best[1][2]))
    rows = []
    for lab, x1, x2, ww in pts:
        g, dg = nd.residual_and_slope(V_P, V_Q, R_SEL, jart.N_of_x(x1), jart.N_of_x(x2), np.array([ww]))
        ref = mp.diff(lambda z: nd.residual_mp(V_P, V_Q, R_SEL, x1, x2, z), mp.mpf(ww))
        fd = float((nd.residual(V_P, V_Q, R_SEL, jart.N_of_x(x1), jart.N_of_x(x2), ww + 1e-4)
                    - nd.residual(V_P, V_Q, R_SEL, jart.N_of_x(x1), jart.N_of_x(x2), ww - 1e-4)) / 2e-4)
        rows.append(dict(point=lab, x_P=x1, x_Q=x2, w_V=ww, dgdw_analytic_S=float(dg[0]), dgdw_mp50_S=float(ref),
                         rel_analytic_vs_mp=float(abs(mp.mpf(float(dg[0])) - ref) / abs(ref)),
                         A01_3_central_difference_S=fd))
    out["A02_1_dgdw"] = dict(points=rows, max_rel=max(r["rel_analytic_vs_mp"] for r in rows), tolerance_rel=1e-6,
                             reference="mpmath diff (50 digits) of the residual built from jart_mpmath.evaluate_mp",
                             max_dgdw_on_grid_S=best[0])
    # interior rate violations
    agg = read_json(ARRAYS / "agg.json")
    inter = {}
    for p in sorted(CASES.glob("*.json")):
        c = read_json(p)
        t = c["screens"]["first_rate_violation_s"]
        if t not in (None, 0.0):
            pm = agg["prefix_metrics"].get(c["name"])
            inter[c["name"]] = dict(first_rate_violation_s=t, initial_max_abs_f_per_s=c["screens"]["max_abs_f_t0_per_s"],
                                    prefix_metrics_t_max_abs_f_s=(pm["t_max_abs_f_s"] if pm else None),
                                    prefix_metrics_max_abs_f_per_s=(pm["max_abs_f_per_s"] if pm else None),
                                    prefix_t_op_s=(pm["t_op_s"] if pm else None))
    out["interior_rate_violations"] = inter
    write_json(ARRAYS / "extra_checks.json", out)
    print(out["A02_1_dgdw"]["max_rel"], inter, flush=True)


if __name__ == "__main__":
    sys.exit(main())
