"""Row S2-R-LOAD, static part (claims S2-L-01..07, S2-L-11, S2-L-12): series-resistor and 1T1R routes on 601 states,
incremental conductance, feedback derivative, anchors.  Trajectory claims S2-L-08..10 are in run_traj.py.
Writes partial/claims_S2-R-LOAD_static.json, arrays/load_routes.npz, fig/FIG-S2-LOAD/panel_abc_routes.npz.
"""
from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np

from . import cells, common, deriv, mpref, roots
from partii_models import jart, mosfet, t1r_mpref

ROW = "S2-R-LOAD"
UE, OOR, LIT = common.USE_EXPM1, common.OOR, common.LITERAL
C = common.claim
U = common.U_NOM


def _maxrel(a, b, mask=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = (b != 0) if mask is None else (mask & (b != 0))
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m]))) if m.any() else 0.0


def route_with_slopes(cell, xs, log):
    r = cells.route(cell, xs, use_expm1=UE, oor=OOR, log=log)
    iv, ix = deriv.port_slopes(r["vm"], xs)
    r["i_v"], r["i_x"] = iv, ix
    if cell.kind == "R":
        r["dvdx_formula"] = -cell.Rs * ix / (1.0 + cell.Rs * iv)
    elif cell.kind == "T":
        Td = np.asarray(mosfet.channel_slope(cell.Vg, r["d"], cell.K, cell.Vth), float)
        r["T_d"] = Td
        r["dvdx_formula"] = -ix / (iv + Td)
    r["rate_literal"] = np.array([float(jart.f(v, x, use_expm1=LIT, oor=OOR)) for v, x in zip(r["vm"], xs)])
    r["i_literal"] = np.array([float(jart.i_m(v, x, use_expm1=LIT)) for v, x in zip(r["vm"], xs)])
    return r


def main():
    t_row = time.perf_counter()
    claims, checks, bands, arrays_written = {}, {}, [], []
    x601 = np.linspace(0.0, 1.0, 601)
    cR, cT, cI = cells.Cell("R"), cells.Cell("T", Vg=0.6), cells.Cell("iso")
    logs = {k: jart.GuardLog() for k in ("iso", "R", "T")}
    t0 = time.perf_counter()
    rR = route_with_slopes(cR, x601, logs["R"])
    rT = route_with_slopes(cT, x601, logs["T"])
    rI = cells.route(cI, x601, use_expm1=UE, oor=OOR, log=logs["iso"])
    rI["rate_literal"] = np.asarray(jart.f(U, x601, use_expm1=LIT, oor=OOR), float)
    t_routes = time.perf_counter() - t0
    common.save_npz(common.ARRAYS / "load_routes.npz", x=x601,
                    **{f"{k}_{q}": r[q] for k, r in (("isolated", rI), ("resistor", rR), ("transistor", rT))
                       for q in ("vm", "i", "d", "rate", "residual_A") if q in r},
                    resistor_rate_literal=rR["rate_literal"], transistor_rate_literal=rT["rate_literal"],
                    isolated_rate_literal=rI["rate_literal"], resistor_i_literal=rR["i_literal"],
                    transistor_i_literal=rT["i_literal"], transistor_region=rT["region"].astype("U10"))
    arrays_written.append("arrays/load_routes.npz")
    fig = common.FIG / "FIG-S2-LOAD"
    common.save_npz(fig / "panel_abc_routes.npz", x=x601,
                    vm_isolated_V=rI["vm"], vm_resistor_V=rR["vm"], vm_1t1r_V=rT["vm"],
                    i_isolated_A=rI["i"], i_resistor_A=rR["i"], i_1t1r_A=rT["i"],
                    rate_isolated_per_s=rI["rate"], rate_resistor_per_s=rR["rate"], rate_1t1r_per_s=rT["rate"],
                    I_sat_1t1r_A=mosfet.saturation_current(0.6))
    for lab, r in (("resistor 5 kOhm route (601 states)", rR), ("1T1R Vg=0.6 route (601 states)", rT)):
        bands.append(common.band_record(lab, float(r["vm"].min()), float(r["vm"].max()),
                                        fraction_of_states_in_band=float(np.mean(common.in_fitted_band(r["vm"])))))
    bands.append(common.band_record("isolated 0.7 V route", 0.7, 0.7))

    # 50-digit KCL residual at the float roots and exact-root distance (subsample every 10th state)
    mpres = dict(R=0.0, T=0.0)
    mpdist = dict(R=0.0, T=0.0)
    for k, (c, r, load) in dict(R=(cR, rR, t1r_mpref.resistor_load_mp(cR.Rs)),
                                T=(cT, rT, t1r_mpref.t1r_load_mp(0.6))).items():
        for j in range(0, 601, 10):
            mpres[k] = max(mpres[k], abs(t1r_mpref.residual_at_float_root(U, float(x601[j]), load, float(r["d"][j]))))
            ex = (t1r_mpref.solve_exact_resistor(U, cR.Rs, float(x601[j]), float(r["vm"][j])) if k == "R"
                  else t1r_mpref.solve_exact_t1r(U, 0.6, float(x601[j]), float(r["vm"][j])))
            mpdist[k] = max(mpdist[k], abs(float(r["vm"][j]) - float(ex["s"])))
    checks["kcl_routes"] = dict(float64_max_abs_residual_A=dict(R=float(np.max(np.abs(rR["residual_A"]))),
                                                                 T=float(np.max(np.abs(rT["residual_A"])))),
                                mp50_residual_at_float_root_A=mpres, max_abs_vm_minus_exact_root_V=mpdist,
                                n_subsample=len(range(0, 601, 10)),
                                newton_iterations=dict(R=[int(rR["n_iter"].min()), int(rR["n_iter"].max())],
                                                       T=[int(rT["n_iter"].min()), int(rT["n_iter"].max())]),
                                safeguard_steps_total=dict(R=int(rR["n_safeguard"].sum()), T=int(rT["n_safeguard"].sum())))

    # ------------------------------------------------------------------ S2-L-01 KVL
    H0 = -U * np.ones_like(x601)                         # H(0) = 0 + R_s I(0,x) - U = -U
    HU = cR.Rs * np.asarray(jart.i_m(U, x601, use_expm1=UE), float)   # H(U) = R_s I(U,x)
    claims["S2-L-01"] = C(
        ROW, quantity="KVL U = v + R_s I(v,x): root v_R on 601 states; current-balance residual; bracket sign change",
        value=dict(predicate=bool(np.all(H0 < 0) and np.all(HU > 0)),
                   max_abs_residual_A=float(np.max(np.abs(rR["residual_A"]))),
                   max_abs_residual_mp50_A=mpres["R"], v_R_x0_V=float(rR["vm"][0]), v_R_x1_V=float(rR["vm"][-1])),
        units="A, V", root=common.ROOT_NEWTON,
        supporting=dict(H_at_0_max=float(H0.max()), H_at_U_min_V=float(HU.min()), kcl=checks["kcl_routes"],
                        uniqueness="H_v = 1 + R_s i_v >= 1 (S2-L-02)"),
        arrays=["arrays/load_routes.npz"])

    # ------------------------------------------------------------------ S2-L-02 incremental conductance
    v251, x121 = np.linspace(-1.0, 0.7, 251), np.linspace(0.0, 1.0, 121)
    Vg, Xg = np.meshgrid(v251, x121)
    Ig = np.asarray(jart.i_m(Vg, Xg, use_expm1=UE), float)
    Ig_l = np.asarray(jart.i_m(Vg, Xg, use_expm1=LIT), float)
    fd = np.diff(Ig, axis=1) / np.diff(v251)[None, :]
    fd_l = np.diff(Ig_l, axis=1) / np.diff(v251)[None, :]
    kfd = np.unravel_index(np.argmin(fd), fd.shape)
    an, _ = deriv.port_slopes(Vg, Xg)
    kan = np.unravel_index(np.argmin(an), an.shape)
    # A02.1: analytic slope at the reported points vs 50-digit mp.diff
    a02 = []
    for (r_, c_) in (kan, kfd, (kfd[0], kfd[1] + 1), (0, 0), (60, 125), (120, 250)):
        vv, xx = float(v251[c_]), float(x121[r_])
        ref = float(mpref.di_dv_mp(vv, xx)) if 0 < xx < 1 else float(mpref.dIdV_mp(-vv, float(jart.N_of_x(xx))))
        a02.append(dict(v=vv, x=xx, analytic=float(an[r_, c_]), mp50=ref, rel=abs(float(an[r_, c_]) - ref) / abs(ref)))
    checks["A02.1_dIdv_at_reported_points"] = a02
    claims["S2-L-02"] = C(
        ROW, quantity="min over the 251x121 grid ([-1,0.7] V x [0,1]) of forward-difference dI/dv (np.diff "
                      "definition); analytic min; H_v >= 1",
        value=dict(predicate=bool(fd.min() > 0 and an.min() > 0), min_fd_dIdv_S=float(fd.min()),
                   min_fd_location=dict(x=float(x121[kfd[0]]), v_left=float(v251[kfd[1]]),
                                        v_right=float(v251[kfd[1] + 1]),
                                        v_mid=float(0.5 * (v251[kfd[1]] + v251[kfd[1] + 1]))),
                   min_analytic_dIdv_S=float(an.min()),
                   min_analytic_location=dict(x=float(x121[kan[0]]), v=float(v251[kan[1]])),
                   min_H_v=float(1.0 + cR.Rs * an.min())),
        units="S", other="forward differences of jart.i_m; analytic di/dv (deriv.port_slopes), A02.1-checked",
        supporting=dict(min_fd_literal_form_S=float(fd_l.min()),
                        rel_fd_min_expm1_vs_literal=abs(fd.min() - fd_l.min()) / abs(fd_l.min()), A02_1=a02),
        notes="the minimum value is a property of the grid (finite-difference definition), the sign is the claim")

    # ------------------------------------------------------------------ S2-L-03 feedback derivative
    h = 1e-5
    fdv = {}
    for k, c in (("R", cR), ("T", cT)):
        vp = np.array([cells.op_point(c, float(x) + h, use_expm1=UE, oor=OOR).vm for x in x601])
        vmn = np.array([cells.op_point(c, float(x) - h, use_expm1=UE, oor=OOR).vm for x in x601])
        fdv[k] = (vp - vmn) / (2 * h)
    relR = np.abs(fdv["R"] - rR["dvdx_formula"]) / np.abs(rR["dvdx_formula"])
    relT = np.abs(fdv["T"] - rT["dvdx_formula"]) / np.abs(rT["dvdx_formula"])
    a02x = []
    for j in (0, 60, 150, 300, 450, 600):
        for k, r in (("R", rR), ("T", rT)):
            vv, xx = float(r["vm"][j]), float(x601[j])
            if 0 < xx < 1:
                rx, rv = float(mpref.di_dx_mp(vv, xx)), float(mpref.di_dv_mp(vv, xx))
            else:
                N = float(jart.N_of_x(xx))
                rx, rv = -float(mpref.dIdL_mp(-vv, N)) * jart.LN_RANGE, float(mpref.dIdV_mp(-vv, N))
            a02x.append(dict(circuit=k, x=xx, v=vv, i_x=float(r["i_x"][j]), i_x_mp50=rx,
                             rel_i_x=abs(float(r["i_x"][j]) - rx) / abs(rx), i_v=float(r["i_v"][j]), i_v_mp50=rv,
                             rel_i_v=abs(float(r["i_v"][j]) - rv) / abs(rv)))
    checks["A02.1_route_slopes"] = a02x
    claims["S2-L-03"] = C(
        ROW, quantity="dv_R/dx = -R_s I_x/(1+R_s I_v) vs finite difference (relative); v_R(x) strictly decreasing; "
                      "end values (resistor and 1T1R)",
        value=dict(predicate=bool(relR.max() <= 1e-5 and relT.max() <= 1e-5 and np.all(np.diff(rR["vm"]) < 0)
                                  and np.all(np.diff(rT["vm"]) < 0) and np.all(rR["i_x"] > 0)),
                   max_rel_formula_vs_fd_resistor=float(relR.max()), max_rel_formula_vs_fd_1t1r=float(relT.max()),
                   v_resistor_x0_V=float(rR["vm"][0]), v_resistor_x1_V=float(rR["vm"][-1]),
                   v_1t1r_x0_V=float(rT["vm"][0]), v_1t1r_x1_V=float(rT["vm"][-1]),
                   resistor_strictly_decreasing=bool(np.all(np.diff(rR["vm"]) < 0)),
                   t1r_strictly_decreasing=bool(np.all(np.diff(rT["vm"]) < 0))),
        units="V, -", root=common.ROOT_NEWTON,
        other=f"central difference of re-solved v(x +- {h}) on 601 states; 1T1R formula -I_x/(I_v + T_d)",
        supporting=dict(min_i_x_resistor=float(rR["i_x"].min()), min_i_x_1t1r=float(rT["i_x"].min()),
                        max_diff_v_resistor=float(np.diff(rR["vm"]).max()), max_diff_v_1t1r=float(np.diff(rT["vm"]).max()),
                        A02_1_route_slopes=a02x),
        arrays=["arrays/load_routes.npz"])

    # ------------------------------------------------------------------ anchors (S2-L-04..07)
    anc = {}
    for z in (0.3, 0.5, 0.9):
        pI = cells.op_point(cI, z, use_expm1=UE, oor=OOR)
        pR = cells.op_point(cR, z, use_expm1=UE, oor=OOR)
        pT = cells.op_point(cT, z, use_expm1=UE, oor=OOR)
        exR = t1r_mpref.solve_exact_resistor(U, cR.Rs, z, pR.vm)
        exT = t1r_mpref.solve_exact_t1r(U, 0.6, z, pT.vm)
        anc[z] = dict(isolated=dict(vm=pI.vm, i=pI.i, rate=pI.rate, rate_literal=float(jart.f(U, z, use_expm1=LIT, oor=OOR)),
                                    rate_mp50=float(mpref.rate_x_mp(U, z))),
                      resistor=dict(vm=pR.vm, i=pR.i, rate=pR.rate, residual_A=pR.residual_A,
                                    rate_literal=float(jart.f(pR.vm, z, use_expm1=LIT, oor=OOR)),
                                    vm_mp50=float(exR["s"]), i_mp50=float(exR["I"]), rate_mp50=float(exR["f"])),
                      transistor=dict(vm=pT.vm, i=pT.i, rate=pT.rate, residual_A=pT.residual_A, region=pT.region,
                                      rate_literal=float(jart.f(pT.vm, z, use_expm1=LIT, oor=OOR)),
                                      vm_mp50=float(exT["s"]), i_mp50=float(exT["I"]), rate_mp50=float(exT["f"])))
    a5 = anc[0.5]
    claims["S2-L-04"] = C(ROW, quantity="x=0.5, U=0.7 V, R_s=5 kOhm: v_m, f(v_m,0.5); isolated f(0.7,0.5)",
                          value=dict(vm_V=a5["resistor"]["vm"], rate_per_s=a5["resistor"]["rate"],
                                     isolated_rate_per_s=a5["isolated"]["rate"]),
                          units="V, 1/s", root=common.ROOT_NEWTON,
                          supporting=dict(mp50=dict(vm_V=a5["resistor"]["vm_mp50"], rate=a5["resistor"]["rate_mp50"],
                                                    isolated_rate=a5["isolated"]["rate_mp50"]),
                                          literal_form=dict(rate=a5["resistor"]["rate_literal"],
                                                            isolated_rate=a5["isolated"]["rate_literal"]),
                                          residual_A=a5["resistor"]["residual_A"]),
                          notes="validity: v_m below the SET band (extrapolated kinetics); isolated 0.7 V in band")
    fR3, fR9 = anc[0.3]["resistor"]["rate"], anc[0.9]["resistor"]["rate"]
    claims["S2-L-05"] = C(ROW, quantity="resistor route f_R(0.3), f_R(0.9), decades log10(f_R(0.3)/f_R(0.9)) >= 10; "
                                        "isolated f(0.7,0.3), f(0.7,0.9)",
                          value=dict(predicate=bool(math.log10(fR3 / fR9) >= 10), f_R_0p3=fR3, f_R_0p9=fR9,
                                     decades=math.log10(fR3 / fR9), f_iso_0p3=anc[0.3]["isolated"]["rate"],
                                     f_iso_0p9=anc[0.9]["isolated"]["rate"],
                                     decades_isolated=math.log10(anc[0.3]["isolated"]["rate"] / anc[0.9]["isolated"]["rate"])),
                          units="1/s", root=common.ROOT_NEWTON,
                          supporting=dict(mp50=dict(f_R_0p3=anc[0.3]["resistor"]["rate_mp50"],
                                                    f_R_0p9=anc[0.9]["resistor"]["rate_mp50"]),
                                          literal_form=dict(f_R_0p3=anc[0.3]["resistor"]["rate_literal"],
                                                            f_R_0p9=anc[0.9]["resistor"]["rate_literal"]),
                                          v_R_0p3=anc[0.3]["resistor"]["vm"], v_R_0p9=anc[0.9]["resistor"]["vm"]),
                          notes="validity: below band for most of the route")
    ci, cr = a5["isolated"]["i"] / a5["resistor"]["i"], a5["isolated"]["rate"] / a5["resistor"]["rate"]
    claims["S2-L-06"] = C(ROW, quantity="x=0.5: current ratio I_iso/I_R and rate ratio f_iso/f_R; rate ratio / current "
                                        "ratio > 1e6",
                          value=dict(predicate=bool(cr / ci > 1e6), current_ratio=ci, rate_ratio=cr,
                                     rate_over_current_ratio=cr / ci),
                          units="-", root=common.ROOT_NEWTON)
    claims["S2-L-07"] = C(ROW, quantity="(v_m, i_m, x_dot) at x=0.5 for isolated (0.7 V), resistor (5 kOhm), "
                                        "1T1R (V_g=0.6)",
                          value={k: dict(vm_V=a5[k]["vm"], i_uA=a5[k]["i"] * 1e6, rate_per_s=a5[k]["rate"])
                                 for k in ("isolated", "resistor", "transistor")},
                          units="V, uA, 1/s", root=common.ROOT_NEWTON,
                          supporting=dict(mp50={k: dict(vm=a5[k].get("vm_mp50", common.U_NOM),
                                                        i=a5[k].get("i_mp50"), rate=a5[k]["rate_mp50"])
                                                for k in ("isolated", "resistor", "transistor")},
                                          literal_form_rate={k: a5[k]["rate_literal"] for k in a5},
                                          transistor_region=a5["transistor"]["region"]),
                          notes="validity: resistor and 1T1R voltages below the SET band")

    # ------------------------------------------------------------------ S2-L-11 ceiling
    Isat = mosfet.saturation_current(0.6)
    sat = rT["d"] >= 0.6 - common.VTH_NOM
    dev = np.abs(rT["i"][sat] - Isat) / Isat
    claims["S2-L-11"] = C(ROW, quantity="1T1R ceiling K (V_g - V_th)^2 and the sampled current on the saturated samples",
                          value=dict(I_sat_uA=Isat * 1e6, I_sat_A=Isat, predicate=bool(dev.max() <= 1e-12),
                                     max_rel_dev_saturated=float(dev.max()), n_saturated=int(sat.sum()),
                                     first_saturated_x=float(x601[np.flatnonzero(sat)[0]])),
                          units="A", root=common.ROOT_NEWTON,
                          supporting=dict(K=common.K_NOM, Vth=common.VTH_NOM, Vg=0.6,
                                          I_sat_mp50=str(mp.mpf(common.K_NOM) * (mp.mpf(0.6) - mp.mpf(common.VTH_NOM)) ** 2)))

    # ------------------------------------------------------------------ S2-L-12 band crossing
    cr12 = {}
    for k, c, r in (("resistor", cR, rR), ("transistor", cT, rT)):
        j = int(np.flatnonzero(r["vm"] < 0.6)[0])
        g = lambda x, c=c: cells.op_point(c, x, use_expm1=UE, oor=OOR).vm - 0.6  # noqa: E731
        rr = roots.chandrupatla(g, float(x601[j - 1]), float(x601[j]), rtol=2 * roots.EPS)
        cr12[k] = dict(x_cross=float(rr.x), first_grid_x_below=float(x601[j]),
                       v_at_x0p1=cells.op_point(c, 0.1, use_expm1=UE, oor=OOR).vm,
                       max_v_for_x_ge_0p2=float(r["vm"][x601 >= 0.2].max()),
                       stays_below_after_crossing=bool(np.all(r["vm"][j:] < 0.6)))
    claims["S2-L-12"] = C(ROW, quantity="device voltage falls below 0.6 V at x_cross and stays below; v_m(0.1); predicate "
                                        "v_R(x) < 0.6 V for all x >= 0.2 (both circuits)",
                          value=dict(predicate=bool(cr12["resistor"]["max_v_for_x_ge_0p2"] < 0.6
                                                    and cr12["transistor"]["max_v_for_x_ge_0p2"] < 0.6),
                                     resistor=cr12["resistor"], transistor=cr12["transistor"]),
                          units="-, V", root=common.ROOT_CHANDRUPATLA + " in x on the Newton route")
    for k in cr12:
        bands[-3 if k == "resistor" else -2]["x_where_vm_leaves_SET_band"] = cr12[k]["x_cross"]

    checks["routes_expm1_vs_literal"] = dict(rate=dict(R=_maxrel(rR["rate"], rR["rate_literal"]),
                                                       T=_maxrel(rT["rate"], rT["rate_literal"]),
                                                       iso=_maxrel(rI["rate"], rI["rate_literal"])),
                                             current=dict(R=_maxrel(rR["i"], rR["i_literal"]),
                                                          T=_maxrel(rT["i"], rT["i_literal"])))
    checks["guard_logs"] = {k: v.as_dict() for k, v in logs.items()}
    out = dict(row=ROW, part="static", claims=claims, self_checks=checks, validity_bands=bands,
               timings_s=dict(routes_601x3=t_routes), wall_s=time.perf_counter() - t_row, arrays=arrays_written,
               a01=common.a01_record())
    common.write_json(common.PARTIAL / f"claims_{ROW}_static.json", out)
    print(f"{ROW} static: {len(claims)} claims, {out['wall_s']:.1f} s")


if __name__ == "__main__":
    main()
