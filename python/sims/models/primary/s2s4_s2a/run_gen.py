"""Claim S2-GEN-01 (row S2-R-MOD): the unreduced index-1 DAE  {x' = f(v, x); 0 = h(U - v) - i_m(v, x)}  of the
series-resistor and 1T1R (V_g = 0.6 V) cells, integrated with the variable-order BDF DAE integrator ``dae_bdf``
(differential and algebraic rows solved together), compared with the reduced scalar trajectory of run_traj.py.

Needs partial/traj_R.json and partial/traj_T0.6.npz (run_traj --only R / T0.6) first.
Writes partial/claims_S2-R-MOD_gen.json, arrays/gen_dae_<label>.npz.
"""
from __future__ import annotations

import time

import numpy as np

from . import cells, common, dae_bdf, deriv
from partii_models import jart, mosfet

ROW = "S2-R-MOD"
UE, OOR = common.USE_EXPM1, common.OOR
U = common.U_NOM


def make_system(cell: cells.Cell):
    if cell.kind == "R":
        load = lambda d: d / cell.Rs                                    # noqa: E731
        load_slope = lambda d: 1.0 / cell.Rs                            # noqa: E731
    else:
        load = lambda d: mosfet.channel_current_scalar(cell.Vg, d, cell.K, cell.Vth)          # noqa: E731
        load_slope = lambda d: float(mosfet.channel_slope(cell.Vg, d, cell.K, cell.Vth))      # noqa: E731
    vm_seen = [np.inf, -np.inf]

    def rate(v, x):
        return float(jart.f(v, x, use_expm1=UE, oor=OOR)) + 0.0

    def alg(v, x):
        return load(U - v) - float(-jart.current(-v, float(jart.N_of_x(x)), use_expm1=UE))

    def F(t, y):
        x, v = float(y[0]), float(y[1])
        vm_seen[0], vm_seen[1] = min(vm_seen[0], v), max(vm_seen[1], v)
        return np.array([rate(v, x), alg(v, x)])

    def J(t, y):
        x, v = float(y[0]), float(y[1])
        hv, hx = 1e-7, 1e-7
        fv = (rate(v + hv, x) - rate(v - hv, x)) / (2 * hv)
        fx = (rate(v, x + hx) - rate(v, x - hx)) / (2 * hx)
        iv, ix = deriv.port_slopes_scalar(v, float(jart.N_of_x(x)))
        gv = -load_slope(U - v) - iv
        gx = -ix
        return np.array([[fx, fv], [gx, gv]])

    return F, J, rate, alg, load_slope, vm_seen


def run(label: str, cell: cells.Cell, rtol: float) -> dict:
    T0 = time.perf_counter()
    F, J, rate, alg, load_slope, vm_seen = make_system(cell)
    x0 = common.X_INIT
    p0 = cells.op_point(cell, x0, use_expm1=UE, oor=OOR)
    v0 = p0.vm
    xp0 = rate(v0, x0)
    iv, ix = deriv.port_slopes_scalar(v0, float(jart.N_of_x(x0)))
    gv, gx = -load_slope(U - v0) - iv, -ix
    vp0 = -gx * xp0 / gv
    res = dae_bdf.integrate(F, J, 0.0, [x0, v0], [xp0, vp0], common.T_END, n_diff=1, rtol=rtol,
                            atol=np.array([1e-13, 1e-13]), first_step=1e-3 / xp0,
                            alg_res=lambda t, y: np.array([alg(float(y[1]), float(y[0]))]))
    return dict(res=res, wall_s=time.perf_counter() - T0, v0=v0, xp0=xp0, vp0=vp0, vm_range=list(vm_seen),
                initial_residual_A=alg(v0, x0))


def main():
    T0 = time.perf_counter()
    out_cmp, checks, bands = {}, {}, []
    for label, cell in (("R", cells.Cell("R")), ("T0.6", cells.Cell("T", Vg=0.6))):
        ref = np.load(common.ARRAYS / f"traj_{label}.npz")
        ref_json = common.read_json(common.PARTIAL / f"traj_{label}.json")
        r1 = run(label, cell, 1e-10)
        r2 = run(label, cell, 1e-11)
        ts = ref["t"]
        xd = np.array([r1["res"].sol(t)[0] for t in ts])
        xd2 = np.array([r2["res"].sol(t)[0] for t in ts])
        vd = np.array([r1["res"].sol(t)[1] for t in ts])
        dx = np.abs(xd - ref["state"])
        dv = np.abs(vd - ref["trace_voltage"])
        x_end_ref = ref_json["end_state"]["x_end_bdf"]
        common.save_npz(common.ARRAYS / f"gen_dae_{label}.npz", t=ts, x_dae=xd, v_dae=vd, x_dae_tol10=xd2,
                        x_reduced=ref["state"], accepted_t=r1["res"].t, accepted_x=r1["res"].y[:, 0],
                        accepted_v=r1["res"].y[:, 1])
        out_cmp[label] = dict(
            max_abs_dx_451_samples=float(dx.max()), t_at_max_dx=float(ts[int(np.argmax(dx))]),
            max_abs_dv_451_samples_V=float(dv.max()),
            x_end_dae=float(r1["res"].y[-1, 0]), x_end_dae_tol10=float(r2["res"].y[-1, 0]), x_end_reduced=x_end_ref,
            end_state_diff=float(r1["res"].y[-1, 0] - x_end_ref),
            end_state_diff_tol10=float(r2["res"].y[-1, 0] - x_end_ref),
            max_abs_dx_tol10_samples=float(np.max(np.abs(xd2 - ref["state"]))),
            dae=dict(rtol=1e-10, atol=[1e-13, 1e-13], n_steps=r1["res"].n_steps, n_rejected=r1["res"].n_rejected,
                     n_newton_fail=r1["res"].n_newton_fail, nfev=r1["res"].nfev, njev=r1["res"].njev,
                     max_alg_residual_A=r1["res"].max_alg_residual, wall_s=r1["wall_s"],
                     initial=dict(v0=r1["v0"], xp0=r1["xp0"], vp0=r1["vp0"], residual_A=r1["initial_residual_A"])),
            dae_tol10=dict(rtol=1e-11, n_steps=r2["res"].n_steps, n_rejected=r2["res"].n_rejected,
                           n_newton_fail=r2["res"].n_newton_fail, max_alg_residual_A=r2["res"].max_alg_residual,
                           wall_s=r2["wall_s"]))
        bands.append(common.band_record(f"S2-GEN-01 DAE {label}", r1["vm_range"][0], r1["vm_range"][1]))
    pred = all(v["max_abs_dx_451_samples"] <= 1e-5 and abs(v["end_state_diff"]) <= 1e-5 for v in out_cmp.values())
    claim = common.claim(
        ROW, quantity=("index-1 DAE {x' = f(U-d,x); 0 = I(U-d,x) - T(V_g,d)} and {0 = U - v - R_s I} integrated by a "
                       "DAE BDF reproduce the reduced scalar trajectory (x_i = 0.1 to 10 ms) to the state gate"),
        value={"predicate_within_state_gate_1e-5": bool(pred),
               "max_abs_dx_resistor": out_cmp["R"]["max_abs_dx_451_samples"],
               "max_abs_dx_1t1r": out_cmp["T0.6"]["max_abs_dx_451_samples"],
               "end_state_diff_resistor": out_cmp["R"]["end_state_diff"],
               "end_state_diff_1t1r": out_cmp["T0.6"]["end_state_diff"]},
        units="-", integrator=("own variable-order BDF (orders 1-5, kappa = 0) for M y' = F(y), M = diag(1,0), Newton on "
                               "the full (x, v) system (dae_bdf.py); reference = reduced scalar ODE by scipy BDF"),
        root="simplified Newton inside the BDF corrector (algebraic row solved with the differential row)",
        other="consistent initial values: v0 by Newton-Chandrupatla, v'0 by implicit differentiation",
        supporting=out_cmp, arrays=["arrays/gen_dae_R.npz", "arrays/gen_dae_T0.6.npz"],
        notes="SUNDIALS IDA is not available in the Python environment; the DAE integrator is new code of this unit, "
              "tested on linear and nonlinear index-1 DAEs with closed-form solutions (tests/test_s2a.py)")
    out = dict(row=ROW, part="gen", claims={"S2-GEN-01": claim}, self_checks=dict(dae=out_cmp), validity_bands=bands,
               wall_s=time.perf_counter() - T0, arrays=claim["arrays"], a01=common.a01_record())
    common.write_json(common.PARTIAL / f"claims_{ROW}_gen.json", out)
    print("S2-GEN-01", out_cmp, f"{out['wall_s']:.1f} s")


if __name__ == "__main__":
    main()
