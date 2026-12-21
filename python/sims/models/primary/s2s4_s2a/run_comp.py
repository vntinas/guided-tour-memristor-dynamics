"""Row S2-R-COMP (claims S2-T-01..10): 1T1R gate family V_g in {0.5, 0.6, 0.8} V, channel-law predicates,
saturation onset, 10 ms end states; FIG-S2-COMP arrays.

Usage (each step < 5 min, checkpointed):
    python -B -m s2s4_s2a.run_comp --traj 0.5|0.8      (V_g = 0.6 is reused from run_traj --only T0.6)
    python -B -m s2s4_s2a.run_comp --claims
"""
from __future__ import annotations

import argparse
import csv
import math
import time

import mpmath as mp
import numpy as np

from . import cells, common, deriv, roots, trajlib
from partii_models import jart, mosfet, t1r_mpref

ROW = "S2-R-COMP"
UE, OOR = common.USE_EXPM1, common.OOR
C = common.claim
U = common.U_NOM
VGS = common.VG_FAMILY
K, VTH = common.K_NOM, common.VTH_NOM


def traj_label(vg: float) -> str:
    return f"T{vg}"


def run_traj(vg: float) -> None:
    lab = traj_label(vg)
    res = trajlib.run_cell(cells.Cell("T", Vg=vg), lab, t_end=common.T_END)
    s, a = res.pop("samples"), res.pop("accepted")
    common.save_npz(common.ARRAYS / f"traj_{lab}.npz", t=s["t"], state=s["x"], trace_voltage=s["vm"],
                    trace_current=s["i"], trace_rate=s["rate"], accepted_t=a["t"], accepted_x=a["x"])
    res["accepted_x_range"] = [a["x_min"], a["x_max"]]
    res["band"] = trajlib.band_from_run(dict(res, samples=s))
    common.write_json(common.PARTIAL / f"traj_{lab}.json", res)
    print(lab, f"{res['wall_s']:.1f} s")


def _mosfet_vectors():
    rows = list(csv.DictReader(open(common.ROOT / "specs" / "testvec_mosfet.csv")))
    out = []
    for r in rows:
        vg, d = float(r["vg_V"]), float(r["d_V"])
        out.append(dict(vg=vg, d=d, T_ngspice=float(r["T_ngspice_A"]), T_spec=float(r["T_spec_A"])))
    return out


def claims_step() -> None:
    T0 = time.perf_counter()
    claims, checks, bands, arrays_written = {}, {}, [], []
    x601 = np.linspace(0.0, 1.0, 601)
    routes = {}
    for vg in VGS:
        c = cells.Cell("T", Vg=vg)
        lg = jart.GuardLog()
        r = cells.route(c, x601, use_expm1=UE, oor=OOR, log=lg)
        iv, ix = deriv.port_slopes(r["vm"], x601)
        Td = np.asarray(mosfet.channel_slope(vg, r["d"], K, VTH), float)
        r.update(i_v=iv, i_x=ix, T_d=Td, guard=lg.as_dict())
        r["rate_literal"] = np.array([float(jart.f(v, x, use_expm1=common.LITERAL, oor=OOR)) for v, x in zip(r["vm"], x601)])
        routes[vg] = r
        bands.append(common.band_record(f"1T1R Vg={vg} route (601 states)", float(r["vm"].min()), float(r["vm"].max()),
                                        fraction_of_states_in_band=float(np.mean(common.in_fitted_band(r["vm"])))))
    TR = {vg: common.read_json(common.PARTIAL / f"traj_{traj_label(vg)}.json") for vg in VGS}
    TA = {vg: np.load(common.ARRAYS / f"traj_{traj_label(vg)}.npz") for vg in VGS}
    for vg in VGS:
        bands.append(TR[vg]["band"])

    # arrays
    common.save_npz(common.ARRAYS / "comp_routes.npz", x=x601,
                    **{f"g{vg:.2f}_{q}": routes[vg][q] for vg in VGS for q in ("vm", "i", "d", "rate", "residual_A")},
                    **{f"g{vg:.2f}_rate_literal": routes[vg]["rate_literal"] for vg in VGS},
                    **{f"g{vg:.2f}_region": routes[vg]["region"].astype("U10") for vg in VGS})
    arrays_written.append("arrays/comp_routes.npz")

    # ------------------------------------------------------------------ S2-T-01 channel law
    tv = _mosfet_vectors()
    sel = [r for r in tv if round(r["vg"], 2) in (-0.20, 0.02, 0.22, 0.32, 0.60, 1.20)]
    dng = [abs(mosfet.channel_current_scalar(r["vg"], r["d"]) - r["T_ngspice"]) for r in sel]
    dsp = [abs(mosfet.channel_current_scalar(r["vg"], r["d"]) - r["T_spec"]) for r in sel]
    red = [abs(float(mosfet.channel_current(r["vg"], r["d"])) - float(mosfet.channel_current_reduced(r["vg"], r["d"])))
           for r in sel]
    cont, mono, rev, t0z = {}, {}, {}, {}
    dfine = np.linspace(-1.5, 1.5, 30001)
    for vg in sorted(set([-0.2, 0.02, 0.22, 0.32, 0.5, 0.6, 0.8, 1.2])):
        b = vg - VTH
        t0z[str(vg)] = float(mosfet.channel_current(vg, 0.0))
        Tf = np.asarray(mosfet.channel_current(vg, dfine), float)
        mono[str(vg)] = float(np.min(np.diff(Tf)))
        if b > 0:
            dlt = 1e-12 * b
            jump = abs(mosfet.channel_current_scalar(vg, b + dlt) - mosfet.channel_current_scalar(vg, b - dlt)) / (K * b * b)
            with mp.workdps(50):
                a = mp.mpf(vg) - mp.mpf(VTH)
                ident = float(abs(mp.mpf(K) * (2 * a - a) * a - mp.mpf(K) * a * a))
            cont[str(vg)] = dict(rel_jump_at_w_eq_a=jump, mp50_branch_difference_at_w_eq_a=ident,
                                 T_at_b_triode_formula=K * (2 * b - b) * b, T_at_b_sat_formula=K * b * b)
            dn = dfine[dfine < 0]
            Tn = np.abs(np.asarray(mosfet.channel_current(vg, dn), float))
            rev[str(vg)] = dict(abs_T_increasing_with_abs_d=bool(np.all(np.diff(Tn[::-1]) > 0)),
                                min_increment=float(np.min(np.diff(Tn[::-1]))))
    claims["S2-T-01"] = C(
        ROW, quantity="channel law T(V_g,d): continuity at w=a, T(V_g,0)=0, nondecreasing in d, reverse |T| grows with "
                      "|d|; vs the GATE-MOS ngspice vectors (V_g in {-0.2,0.02,0.22,0.32,0.6,1.2})",
        value=dict(predicate=bool(all(v["rel_jump_at_w_eq_a"] < 1e-12 for v in cont.values())
                                  and all(v == 0 for v in t0z.values()) and all(v >= 0 for v in mono.values())
                                  and all(v["abs_T_increasing_with_abs_d"] for v in rev.values())),
                   n_vector_points=len(sel), max_abs_vs_ngspice_A=max(dng), max_abs_vs_spec_column_A=max(dsp)),
        units="A", other="gate-passed mosfet.channel_current; specs/testvec_mosfet.csv ngspice column; 30001-point d grid",
        supporting=dict(continuity=cont, T_at_d0=t0z, min_dT_on_grid=mono, reverse=rev,
                        max_abs_vs_independent_reduction_A=max(red), K=K, Vth=VTH),
        notes="the original 78-point deck list is not available behind the barrier; the 156-row GATE-MOS vector file "
              "(ngspice LEVEL=1, bulk at the lower channel terminal) restricted to the six claim gate voltages is used")

    # ------------------------------------------------------------------ S2-T-02 KCL, bracket, uniqueness
    kcl = {}
    dgrid = np.linspace(0.0, U, 201)
    for vg in VGS:
        r = routes[vg]
        r0 = np.asarray(jart.i_m(U, x601, use_expm1=UE), float) - 0.0          # r(0) = I(U,x) - T(Vg,0)
        rU = 0.0 - mosfet.saturation_current(vg) * 0 - np.array([mosfet.channel_current_scalar(vg, U)] * 601)
        Dd, Xx = np.meshgrid(dgrid, x601)
        ivg, _ = deriv.port_slopes(U - Dd, Xx)
        Tdg = np.asarray(mosfet.channel_slope(vg, Dd, K, VTH), float)
        slope_min = float(np.min(ivg + Tdg))
        mpr = 0.0
        for j in range(0, 601, 20):
            mpr = max(mpr, abs(t1r_mpref.residual_at_float_root(U, float(x601[j]), t1r_mpref.t1r_load_mp(vg),
                                                                float(r["d"][j]))))
        kcl[str(vg)] = dict(max_abs_residual_A=float(np.max(np.abs(r["residual_A"]))), mp50_residual_A=mpr,
                            min_r_at_d0_A=float(r0.min()), max_r_at_dU_A=float(rU.max()),
                            min_I_v_plus_T_d_on_grid_S=slope_min, newton_iter_range=[int(r["n_iter"].min()),
                                                                                    int(r["n_iter"].max())])
    claims["S2-T-02"] = C(
        ROW, quantity="1T1R KCL I(U-d,x) = T(V_g,d) on 601 states x 3 V_g: r(0) >= 0, r(U) <= 0, unique sign change "
                      "(I_v + T_d > 0), |r(d*)| < 2e-11 A",
        value=dict(predicate=bool(all(v["min_r_at_d0_A"] >= 0 and v["max_r_at_dU_A"] <= 0
                                      and v["min_I_v_plus_T_d_on_grid_S"] > 0 and v["max_abs_residual_A"] < 2e-11
                                      for v in kcl.values())),
                   max_abs_residual_A=max(v["max_abs_residual_A"] for v in kcl.values()),
                   max_abs_residual_mp50_A=max(v["mp50_residual_A"] for v in kcl.values())),
        units="A, S", root=common.ROOT_NEWTON, supporting=kcl, arrays=["arrays/comp_routes.npz"])

    # ------------------------------------------------------------------ S2-T-03 I_sat
    isat = {str(vg): mosfet.saturation_current(vg) for vg in VGS}
    eq = {}
    for vg in VGS:
        r = routes[vg]
        satm = r["d"] >= vg - VTH
        eq[str(vg)] = dict(n_saturated=int(satm.sum()),
                           max_rel_dev=float(np.max(np.abs(r["i"][satm] - isat[str(vg)]) / isat[str(vg)])) if satm.any() else None)
    with mp.workdps(50):
        isat_mp = {str(vg): float(mp.mpf(K) * (mp.mpf(vg) - mp.mpf(VTH)) ** 2) for vg in VGS}
    claims["S2-T-03"] = C(ROW, quantity="I_sat = K (V_g - V_th)^2 for V_g in {0.5, 0.6, 0.8}; route current on the "
                                        "saturated samples equals I_sat",
                          value=dict(I_sat_uA={k: v * 1e6 for k, v in isat.items()}, I_sat_A=isat,
                                     saturated_equality=eq),
                          units="uA", other="arithmetic (mosfet.saturation_current); mp50",
                          supporting=dict(I_sat_mp50_A=isat_mp,
                                          rel_float_vs_mp={k: abs(isat[k] - isat_mp[k]) / isat_mp[k] for k in isat}))

    # ------------------------------------------------------------------ S2-T-04 anchor x = 0.5
    p = cells.op_point(cells.Cell("T", Vg=0.6), 0.5, use_expm1=UE, oor=OOR)
    ex = t1r_mpref.solve_exact_t1r(U, 0.6, 0.5, p.vm)
    claims["S2-T-04"] = C(ROW, quantity="x = 0.5, 1T1R V_g = 0.6 V: v_m, f, cell current vs the ceiling",
                          value=dict(vm_V=p.vm, rate_per_s=p.rate, i_uA=p.i * 1e6, region=p.region,
                                     rel_i_minus_Isat=(p.i - isat["0.6"]) / isat["0.6"],
                                     route_index300=dict(vm_V=float(routes[0.6]["vm"][300]),
                                                         rate=float(routes[0.6]["rate"][300]))),
                          units="V, 1/s, uA", root=common.ROOT_NEWTON,
                          supporting=dict(mp50=dict(vm_V=float(ex["s"]), rate=float(ex["f"]), i=float(ex["I"])),
                                          rate_literal=float(jart.f(p.vm, 0.5, use_expm1=common.LITERAL, oor=OOR))),
                          notes="validity: v_m far below the SET band (extrapolated kinetics)")

    # ------------------------------------------------------------------ S2-T-05 saturated segment
    r6 = routes[0.6]
    sat6 = r6["d"] >= 0.6 - VTH
    k_on = int(np.flatnonzero(sat6)[0])
    seg = np.arange(k_on, 601)
    dv = np.diff(r6["vm"][seg])
    lf = np.log(r6["rate"][seg[:-1]])                     # exclude x = 1 (rate 0 by the boundary zero)
    dlf = np.diff(lf)
    i_dev = np.abs(r6["i"][seg] / isat["0.6"] - 1.0)
    claims["S2-T-05"] = C(
        ROW, quantity="V_g = 0.6: on the saturated segment i = I_sat (1e-12 rel) while dv_m/dx < 0 and d ln f/dx < 0; "
                      "onset x, v_m from onset to x=1, f from onset to x = 1 - 1/600, decades",
        value=dict(predicate=bool(i_dev.max() <= 1e-12 and np.all(dv < 0) and np.all(dlf < 0)),
                   onset_x=float(x601[k_on]), vm_onset_V=float(r6["vm"][k_on]), vm_x1_V=float(r6["vm"][-1]),
                   rate_onset_per_s=float(r6["rate"][k_on]), rate_x599_per_s=float(r6["rate"][599]),
                   x599=float(x601[599]), decades=math.log10(r6["rate"][k_on] / r6["rate"][599])),
        units="V, 1/s", root=common.ROOT_NEWTON,
        supporting=dict(max_rel_i_dev=float(i_dev.max()), max_dv=float(dv.max()), max_dlnf=float(dlf.max()),
                        analytic_dvdx_max_on_segment=float(np.max(-r6["i_x"][seg] / (r6["i_v"][seg] + r6["T_d"][seg])))),
        notes="validity: below band")

    # ------------------------------------------------------------------ S2-T-06 end states
    ends = {str(vg): TR[vg]["end_state"]["x_end_bdf"] for vg in VGS}
    claims["S2-T-06"] = C(ROW, quantity="end states after 10 ms from x_i = 0.1 (U = 0.7 V) for V_g in {0.5,0.6,0.8}; "
                                        "monotone in V_g",
                          value=dict(x_10ms=ends, monotone_increasing=bool(ends["0.5"] < ends["0.6"] < ends["0.8"])),
                          units="-", integrator=common.INT_BDF + " (rtol 1e-12, atol 1e-14)",
                          quadrature=common.QUAD_TS + " clock + Newton end-state correction (cross-check)",
                          supporting={str(vg): TR[vg]["end_state"] for vg in VGS},
                          arrays=[f"arrays/traj_{traj_label(vg)}.npz" for vg in VGS], notes="validity: below band")

    # ------------------------------------------------------------------ S2-T-07 ordering
    inner = slice(1, 600)
    v5, v6, v8 = (routes[g]["vm"][inner] for g in VGS)
    f5, f6, f8 = (routes[g]["rate"][inner] for g in VGS)
    i5, i6, i8 = (routes[g]["i"][inner] for g in VGS)
    claims["S2-T-07"] = C(
        ROW, quantity="ordering with V_g at every interior x: v_m and f strictly increasing, I non-strictly; end states "
                      "ordered",
        value=dict(predicate=bool(np.all(v5 < v6) and np.all(v6 < v8) and np.all(f5 < f6) and np.all(f6 < f8)
                                  and np.all(i5 <= i6) and np.all(i6 <= i8) and ends["0.5"] < ends["0.6"] < ends["0.8"]),
                   min_vm_margin_V=dict(v06_minus_v05=float((v6 - v5).min()), v08_minus_v06=float((v8 - v6).min())),
                   min_log10_rate_margin=dict(g06_over_g05=float(np.log10(f6 / f5).min()),
                                              g08_over_g06=float(np.log10(f8 / f6).min())),
                   min_current_margin_A=dict(i06_minus_i05=float((i6 - i5).min()), i08_minus_i06=float((i8 - i6).min()))),
        units="V, -, A", root=common.ROOT_NEWTON)

    # ------------------------------------------------------------------ S2-T-08 saturation onset
    onset = {}
    for vg in VGS:
        r = routes[vg]
        ov = vg - VTH
        idx = np.flatnonzero(U - r["vm"] >= ov)
        if idx.size == 0:
            onset[str(vg)] = dict(grid_index=None, max_d_V=float(r["d"].max()), overdrive_V=ov,
                                  max_current_uA=float(r["i"].max() * 1e6), I_sat_uA=isat[str(vg)] * 1e6)
            continue
        k = int(idx[0])
        cg = cells.Cell("T", Vg=vg)
        g = lambda x, cg=cg, ov=ov: (U - cells.op_point(cg, x, use_expm1=UE, oor=OOR).vm) - ov  # noqa: E731
        rr = roots.chandrupatla(g, float(x601[k - 1]), float(x601[k]), rtol=2 * roots.EPS)
        onset[str(vg)] = dict(grid_index=k, grid_x=float(x601[k]), continuous_x=float(rr.x), residual_V=float(rr.fx),
                              x_star_in_window=bool(x601[k] - 1 / 600 < rr.x <= x601[k]), overdrive_V=ov)
    claims["S2-T-08"] = C(
        ROW, quantity="saturation onset: first 601-grid index with d = U - v_m >= V_g - V_th; continuous x*; V_g = 0.8: "
                      "none (max d, max current)",
        value=dict(onset_grid_x={k: v.get("grid_x") for k, v in onset.items()},
                   onset_grid_index={k: v.get("grid_index") for k, v in onset.items()},
                   continuous_x_star={k: v.get("continuous_x") for k, v in onset.items()},
                   predicate=bool(onset["0.8"]["grid_index"] is None and onset["0.5"]["x_star_in_window"]
                                  and onset["0.6"]["x_star_in_window"])),
        units="-", root=common.ROOT_CHANDRUPATLA + " in x on the Newton route", supporting=onset,
        notes="validity: v_m below band")

    # ------------------------------------------------------------------ S2-T-09 V_g = 0.8 triode
    r8 = routes[0.8]
    marg = r8["d"] - (0.8 - VTH)
    p1 = cells.op_point(cells.Cell("T", Vg=0.8), 1.0, use_expm1=UE, oor=OOR)
    claims["S2-T-09"] = C(ROW, quantity="V_g = 0.8 V stays in triode for all x in [0,1]: d(x) < V_g - V_th; v_m(x=1)",
                          value=dict(predicate=bool(np.all(marg < 0) and np.all(r8["region"] == "triode")),
                                     max_margin_d_minus_overdrive_V=float(marg.max()),
                                     x_at_max_margin=float(x601[int(np.argmax(marg))]), vm_x1_V=p1.vm,
                                     regions=sorted(set(r8["region"].tolist()))),
                          units="V", root=common.ROOT_NEWTON,
                          supporting=dict(vm_x1_mp50=float(t1r_mpref.solve_exact_t1r(U, 0.8, 1.0, p1.vm)["s"])))

    # ------------------------------------------------------------------ S2-T-10 reverse branch
    rv = {}
    for vg in (0.6, 1.2):
        rows_ = []
        for d in (-1.5, -0.98, -0.38, -0.1, -0.001):
            T = mosfet.channel_current_scalar(vg, d)
            with mp.workdps(50):
                cf = float(mp.mpf(K) * (2 * (mp.mpf(vg) - mp.mpf(VTH)) * mp.mpf(d) - mp.mpf(d) ** 2))
            ng = [r["T_ngspice"] for r in tv if abs(r["vg"] - vg) < 1e-12 and abs(r["d"] - d) < 1e-12]
            rows_.append(dict(d=d, T_A=T, closed_form_mp50_A=cf, abs_diff_A=abs(T - cf),
                              T_ngspice_A=ng[0] if ng else None, abs_diff_ngspice_A=abs(T - ng[0]) if ng else None))
        absT = [abs(r["T_A"]) for r in rows_]
        rv[str(vg)] = dict(points=rows_, abs_T_grows_with_abs_d=bool(all(a > b for a, b in zip(absT[:-1], absT[1:]))))
    claims["S2-T-10"] = C(ROW, quantity="reverse branch d<0, V_g>V_th: T = K[2(V_g-V_th)d - d^2] at d in "
                                        "{-1.5,-0.98,-0.38,-0.1,-0.001} for V_g in {0.6,1.2}; |T| grows with |d|",
                          value=dict(predicate=bool(all(v["abs_T_grows_with_abs_d"] for v in rv.values())
                                                    and max(p["abs_diff_A"] for v in rv.values() for p in v["points"]) <= 1e-12),
                                     max_abs_vs_closed_form_A=max(p["abs_diff_A"] for v in rv.values() for p in v["points"]),
                                     max_abs_vs_ngspice_A=max(p["abs_diff_ngspice_A"] for v in rv.values()
                                                              for p in v["points"] if p["abs_diff_ngspice_A"] is not None)),
                          units="A", other="gate-passed mosfet law vs 50-digit closed form and the GATE-MOS ngspice column",
                          supporting=rv)

    # ------------------------------------------------------------------ FIG-S2-COMP
    fig = common.FIG / "FIG-S2-COMP"
    common.save_npz(fig / "panel_abc_routes.npz", x=x601,
                    **{f"i_Vg{vg:.1f}_A": routes[vg]["i"] for vg in VGS},
                    **{f"vm_Vg{vg:.1f}_V": routes[vg]["vm"] for vg in VGS},
                    **{f"rate_Vg{vg:.1f}_per_s": routes[vg]["rate"] for vg in VGS},
                    I_sat_levels_A=np.array([isat[str(vg)] for vg in VGS]), Vg_values=np.array(VGS),
                    onset_grid_index=np.array([-1 if onset[str(vg)]["grid_index"] is None else onset[str(vg)]["grid_index"]
                                               for vg in VGS]))
    common.save_npz(fig / "panel_d_trajectories.npz",
                    **{f"t_Vg{vg:.1f}_s": TA[vg]["t"] for vg in VGS}, **{f"x_Vg{vg:.1f}": TA[vg]["state"] for vg in VGS},
                    end_states=np.array([ends[str(vg)] for vg in VGS]), Vg_values=np.array(VGS))
    common.save_npz(fig / "panel_e_regions.npz", x=x601,
                    **{f"saturated_Vg{vg:.1f}": (U - routes[vg]["vm"] >= vg - VTH) for vg in VGS},
                    **{f"region_Vg{vg:.1f}": routes[vg]["region"].astype("U10") for vg in VGS})
    for vg in VGS:
        checks[f"trajectory_Vg{vg}"] = dict(events=TR[vg]["event_summary"], end_state=TR[vg]["end_state"],
                                            quad_intervals=TR[vg]["quad_clock"]["intervals"],
                                            kcl_max_abs_residual_A=TR[vg]["bdf"]["info"]["flow"]["max_abs_kcl_residual_A"])
    checks["routes_expm1_vs_literal_rate"] = {
        str(vg): float(np.max(np.abs(routes[vg]["rate"] - routes[vg]["rate_literal"])[routes[vg]["rate_literal"] != 0]
                              / np.abs(routes[vg]["rate_literal"][routes[vg]["rate_literal"] != 0]))) for vg in VGS}
    checks["guard_logs"] = {str(vg): routes[vg]["guard"] for vg in VGS}
    out = dict(row=ROW, claims=claims, self_checks=checks, validity_bands=bands,
               timings_s={f"traj_Vg{vg}": TR[vg]["wall_s"] for vg in VGS},
               wall_s=time.perf_counter() - T0 + sum(TR[vg]["wall_s"] for vg in (0.5, 0.8)),
               arrays=arrays_written + [f"arrays/traj_{traj_label(vg)}.npz" for vg in VGS], a01=common.a01_record())
    common.write_json(common.PARTIAL / f"claims_{ROW}.json", out)
    print(f"{ROW}: {len(claims)} claims, {out['wall_s']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", type=float, choices=[0.5, 0.8])
    ap.add_argument("--claims", action="store_true")
    a = ap.parse_args()
    if a.traj is not None:
        run_traj(a.traj)
    if a.claims:
        claims_step()
