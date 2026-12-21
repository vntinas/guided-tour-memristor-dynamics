"""Assemble the deliverables of unit s2b (primary) from the parts: claims_values.json, metadata.json,
validity_bands.json, self_checks.json, figure arrays of FIG-S2-SETTLE (c)-(f), M9 panel, and the figure READMEs.

No simulation happens here: every number is read from parts/*.json and arrays/*.npz written by the tasks.
Raw quantities only; no PASS/FAIL against hidden values.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import common
from .common import OUT_DIR, ROOT, DELTA_X, X_I

ROWS = {
    "S2-R-JDYN": ["S2-I-01", "S2-I-02", "S2-I-03", "S2-I-04", "S2-I-05", "S2-I-06", "S2-I-07", "S2-I-08", "S2-I-09",
                  "S2-I-10", "S2-I-11", "S2-I-14"],
    "S2-R-SETNOM": ["S2-A-01", "S2-A-02", "S2-A-03", "S2-S-01", "S2-S-02", "S2-S-03", "S2-S-04", "S2-S-05", "S2-S-06",
                    "S2-S-08", "S2-S-12", "S2-S-13", "S2-S-14"],
    "S2-R-SETSWP": ["S2-S-07", "S2-S-09", "S2-S-10", "S2-S-11"],
    "S2-R-METH": [f"S2-V-{i:02d}" for i in range(1, 17)],
    "S2-N-M9": ["S2-NEW-M9"],
    "S2-N-M1": [],
}
FAM_NAME = {"R": "resistance", "G": "gate", "A": "aspect"}

M_QUAD = "own tanh-sinh rule on panels (x coordinate), level-doubling convergence"
M_QUAD_N = "own tanh-sinh rule, concentration coordinate int dN/|F_J| (coordinate-invariance route)"
M_BDF = "scipy BDF (variable order) stepper, rtol 1e-12 (fallback 3e-12 / 1e-11 when BDF stalls), atol 1e-17; event by dt/dx=1/F BDF remainder"
M_ROOT_OP = "Newton with analytic dI/dv (devderiv) + analytic dT/dd (mosfet.channel_slope), Chandrupatla safeguard"
M_CHAND = "Chandrupatla (scipy.optimize.elementwise.find_root)"


def P(name):
    p = common.part_path(name)
    return common.read_json(p) if p.exists() else None


def method(integrator=None, root=None, quadrature=None, other=None):
    return dict(integrator=integrator, root=root, quadrature=quadrature, other=other)


def main() -> dict:
    tm = common.Timer()
    red = common.read_json(ROOT / "specs" / "redacted" / "claims_section02.json")
    cmeta = {c["id"]: c for c in red["claims"]}
    parts = {p.stem: common.read_json(p) for p in sorted(common.PARTS_DIR.glob("*.json"))}
    claims = {}
    for row, ids in ROWS.items():
        for cid in ids:
            c = cmeta[cid]
            claims[cid] = dict(row=row, status="not_computed", quantity=c["quantity"], value=None, units=None,
                               precision="float64", method=method(), supporting={}, arrays=[],
                               notes="not yet computed", recipe=c.get("recipe"), method_blind=c.get("method_blind"),
                               tolerance=c.get("tolerance"))

    def put(cid, value, units, meth, supporting=None, arrays=(), notes="", status="computed", precision="float64"):
        claims[cid].update(status=status, value=value, units=units, method=meth, supporting=supporting or {},
                           arrays=list(arrays), notes=notes, precision=precision)

    jm, misc, amp, timing, m1 = parts.get("jdyn_map"), parts.get("jdyn_misc"), parts.get("jdyn_amp"), \
        parts.get("jdyn_timing"), parts.get("m1")
    traj = [parts.get(f"jdyn_traj_{j}") for j in range(6)]
    # ================================================================ S2-R-JDYN
    if jm:
        put("S2-I-01", jm["I01"]["predicate_exact_zero"], "bool (f in 1/s)",
            method(other="direct evaluation of jart.f (difference form) and jart.dNdt_factorized (factored form) at v_m=0"),
            jm["I01"], ["arrays/jdyn_map.npz"], "exact-zero test (count of nonzero entries), not |f|<tol")
        put("S2-I-02", jm["I02"]["predicate"], "bool", method(other="rate map 401 x 761 (zero voltage forced exact)"),
            jm["I02"], ["arrays/jdyn_map.npz", "fig/FIG-S2-DYN/panel_a_rate_map.npz"],
            "raw boundary values from jart.dxdt_from_N (no analytic zero); x=0, v<0 is exactly zero by F_lim(N_-)=0")
        put("S2-I-03", dict(f_vm_m1p0_x1_per_s=jm["I03"]["f_vm_m1p0_x1"], f_vm_p0p7_x0_per_s=jm["I03"]["f_vm_p0p7_x0"],
                            predicate=jm["I03"]["predicate"]), "1/s", method(other="direct evaluation"), jm["I03"])
        put("S2-I-10", dict(max_abs_f_map_per_s=jm["I10"]["max_abs_f_map"], predicate_max_below_vmax=jm["I10"]["predicate_max_below_vmax"],
                            slices_equal_map_rows=all(s["max_rel_diff_slice_vs_direct"] == 0.0 for s in jm["I10"]["slices"].values()),
                            all_slice_values_in_display_range=jm["I10"]["all_slice_values_in_display_range"]),
            "1/s", method(other="rate map recomputed; slices at grid rows 40, 200, 360"), jm["I10"],
            ["fig/FIG-S2-DYN/panel_a_rate_map.npz", "fig/FIG-S2-DYN/panel_b_slices.npz"],
            "SymLogNorm settings are renderer parameters (not recomputed); listed for reference")
    if all(traj):
        t08 = {}
        for r in traj:
            t08.setdefault(r["kind"], {})[f"{r['v_m']:g}"] = r["target_times_quad_x"]
        sup08 = dict(bdf_event_times={f"{r['v_m']:g}": r["target_times_bdf"] for r in traj},
                     N_coordinate_times={f"{r['v_m']:g}": r["target_times_quad_N"] for r in traj},
                     dtdx_terminal_times={f"{r['v_m']:g}": r["terminal_time_dtdx_bdf"] for r in traj},
                     max_rel_quad_vs_bdf=max(r["max_rel_quad_vs_bdf"] for r in traj),
                     max_rel_x_vs_N=max(r["max_rel_x_vs_N"] for r in traj),
                     clock_101_samples_max_rel=max(r["clock_101_samples_max_rel_vs_direct"] for r in traj),
                     clock_endpoint_max_rel=max(r["clock_endpoint_rel_vs_quad"] for r in traj),
                     bdf_rtol_used={f"{r['v_m']:g}": r["bdf_rtol_used"] for r in traj})
        put("S2-I-08", t08, "s", method(integrator=M_BDF, quadrature=M_QUAD), sup08,
            [f"arrays/jdyn_traj_{r['key']}.npz" for r in traj] + ["fig/FIG-S2-DYN/panel_c_set_trajectories.npz",
                                                                 "fig/FIG-S2-DYN/panel_d_reset_trajectories.npz"],
            "value: target and terminal times t_f(x_i -> target) by direct quadrature (each integrated from x_i); "
            "clock t(x) on 60001 equally spaced states saved in the arrays (cumulative fixed tanh-sinh, level 3)")
        put("S2-I-04", dict(max_rel_x_vs_N_coordinate=max(r["max_rel_x_vs_N"] for r in traj),
                            reset_flights_positive=all(r["positive"] for r in traj if r["kind"] == "reset"),
                            set_flights_positive=all(r["positive"] for r in traj if r["kind"] == "set")),
            "relative / bool", method(quadrature=f"{M_QUAD}; {M_QUAD_N}"),
            dict(n_target_times=18, max_rel_quad_vs_bdf_event=max(r["max_rel_quad_vs_bdf"] for r in traj)),
            notes="RESET integrand |f| over sorted limits; both coordinates evaluated independently")
    if misc and traj[2]:
        put("S2-I-05", misc["I05"]["t_f_quad_x"], "s", method(integrator=M_BDF, quadrature=M_QUAD),
            dict(t_f_quad_N=misc["I05"]["t_f_quad_N"], t_f_bdf_event=traj[2]["target_times_bdf"]["0.9"],
                 t_f_bdf_event_rtol_1em11=traj[2]["target_times_bdf_loose"]["0.9"],
                 t_f_dtdx_bdf=traj[2]["terminal_time_dtdx_bdf"],
                 t_f_quad_x_128_panels=traj[2]["target_times_quad_x_refined"]["0.9"],
                 rel_bdf_event_vs_quad=abs(traj[2]["target_times_bdf"]["0.9"] - misc["I05"]["t_f_quad_x"]) / misc["I05"]["t_f_quad_x"]),
            notes="value = tanh-sinh x-route; the ODE crossing (BDF) is reported as supporting")
        put("S2-I-06", misc["I06"]["t_f_quad_x"], "s", method(quadrature=f"{M_QUAD}; {M_QUAD_N}"), misc["I06"],
            notes="integrated directly over [0.5, 0.7]; difference of the 0.1-> flights given for comparison only")
        put("S2-I-07", misc["I07"]["ratio"], "dimensionless", method(quadrature=M_QUAD), misc["I07"])
        put("S2-I-11", misc["I11"]["t_end_ode_s_variable"], "s",
            method(integrator=M_BDF + " in s=-ln(1-x)", quadrature=M_QUAD + " in s=-ln(1-x)"),
            {k: v for k, v in misc["I11"].items() if k != "ode_s_guard"},
            notes=("value = BDF in s=-ln(1-x) from x=0.1, event at x=0.99999999 (no state can exceed 1); the x-variable "
                   f"BDF run deviates by {misc['I11']['rel_ode_x_vs_quad']:.2e} relative (resolution of 1-x near 1 at "
                   "rtol 1e-12), above the 2e-6 event gate, so it is a limitation of that route; the quadrature routes "
                   f"agree with the s-ODE to {misc['I11']['rel_ode_s_vs_quad']:.1e}"))
        put("S2-I-14", misc["I14"]["ratio"], "dimensionless", method(root=M_CHAND + " on central-difference df/dx",
                                                                       quadrature=M_QUAD), misc["I14"])
    if amp:
        put("S2-I-09", dict(taus_s=amp["taus_s"], set_a_eff_V=amp["set_a_eff_V"],
                            reset_a_eff_magnitude_V=amp["reset_a_eff_magnitude_V"]), "V",
            method(root=M_CHAND + " on log(t_f(a)/tau)", quadrature=M_QUAD, integrator=M_BDF + " (verification)"),
            {k: v for k, v in amp.items() if k not in ("bands", "task")},
            ["fig/FIG-S2-DYN/panel_e_set_arrival.npz", "fig/FIG-S2-DYN/panel_f_reset_arrival.npz"],
            "SET 0.1->0.9 on [0.3,0.7] V; RESET 0.9->0.1 on |v_m| in [0.6,1.2] V (v_m negative)")
    # ================================================================ S2-N-M1 (new row)
    new_rows = {}
    if m1:
        new_rows["S2-N-M1"] = dict(row="S2-N-M1", status="computed", claim_id=None, original_value=None,
                                   effective_amplitudes=m1["a_eff"], band_edge_durations=m1["band_edge_durations"],
                                   guard_at_2V=m1["guard_at_2V"], masks=m1["masks"],
                                   method=method(root=M_CHAND, quadrature=f"{M_QUAD}; {M_QUAD_N}", integrator=M_BDF),
                                   arrays=m1["arrays"] + ["fig/FIG-S2-DYN/panel_a_rate_map.npz",
                                                          "fig/FIG-S2-DYN/panel_e_set_arrival.npz",
                                                          "fig/FIG-S2-DYN/panel_f_reset_arrival.npz"],
                                   notes=("observation times 10 ns, 1 us, 100 us; brackets SET [0.3, 2.0] V, RESET |v_m| "
                                          "[0.6, 2.0] V (fit domain |V| <= 2 V); everything outside the fitted bands is "
                                          "model extrapolation (DEC-VALIDITY-BANDS)"))
    # ================================================================ S2-R-SETNOM
    prof = parts.get("setnom_profiles")
    nom = {n: parts.get(f"setnom_{n}") for n in ("resistor", "transistor")}
    win = {n: parts.get(f"setnom_windows_{n}") for n in ("resistor", "transistor")}
    sweep = {fam: [c for k in range(4) if parts.get(f"swp_{fam}_{k:02d}") for c in parts[f"swp_{fam}_{k:02d}"]["circuits"]]
             for fam in "RGA"}
    sweep_complete = all(len(sweep[f]) == 61 for f in "RGA")
    if prof:
        a01 = dict(nominal={n: prof[f"A01_{n}"] for n in ("resistor", "transistor")})
        pred = all(v["all_positive"] for n in ("resistor", "transistor") for v in prof[f"A01_{n}"].values())
        if sweep_complete:
            mins = {f"{fam}_{c['index']}": c["min_F_interior"] for fam in "RGA" for c in sweep[fam] if not c["cutoff"]}
            a01["sweep_min_F_interior_over_non_cutoff_circuits"] = min(mins.values())
            a01["sweep_n_non_cutoff_circuits"] = len(mins)
            a01["sweep_cutoff_circuits_F_identically_zero"] = all(c["F_all_zero"] for fam in "RGA" for c in sweep[fam] if c["cutoff"])
            pred = pred and min(mins.values()) > 0
        put("S2-A-01", pred, "bool", method(root=M_ROOT_OP, other="4001/8001 spec-5.3 grids to 1-1e-9; sign chain"),
            a01, notes="F evaluated on (x_i, 1-1e-9]; unwindowed native rate = dNdt_raw/F_lim")
        put("S2-A-02", bool(prof["A02"]["vm_all_exact_zero"] and prof["A02"]["I_all_exact_zero"] and prof["A02"]["F_all_exact_zero"]),
            "bool", method(root=M_ROOT_OP + " (exact endpoint root)"), prof["A02"])
        put("S2-S-01", dict(eps_f_per_s=prof["S01"]["eps_f_per_s"], delta_x_percent_of_interval=prof["S01"]["delta_x_percent_of_interval"]),
            "1/s, %", method(other="arithmetic"), prof["S01"])
        put("S2-S-02", prof["S02"]["rel_concentration_bound"], "dimensionless (relative)",
            method(other="expm1 at 50 digits (mpmath) and float64 expm1"), prof["S02"], precision="mp50")
        put("S2-S-12", dict(vR_strictly_decreasing_in_Rs=prof["S12"]["vR_strictly_decreasing_in_Rs"],
                            vm_strictly_increasing_in_Vg_050_060_080=prof["S12"]["vm_strictly_increasing_in_Vg_050_060_080"]),
            "bool", method(root=M_ROOT_OP), prof["S12"])
        put("S2-S-13", dict(x_cross_0p6V_resistor=prof["S13"]["resistor"]["x_cross_0p6V"],
                            x_cross_0p6V_transistor=prof["S13"]["transistor"]["x_cross_0p6V"],
                            vm_at_0p1_resistor_V=prof["S13"]["resistor"]["vm_at_0p1"],
                            vm_at_0p1_transistor_V=prof["S13"]["transistor"]["vm_at_0p1"],
                            predicate_vR_below_0p6_for_x_ge_0p2=prof["S13"]["resistor"]["vm_below_0p6_for_x_ge_0p2"]),
            "state / V", method(root=M_ROOT_OP + "; crossing by " + M_CHAND), prof["S13"])
    if all(nom.values()):
        sup03 = {n: {k: nom[n]["nominal"].get(k) for k in ("x_s", "F_at_xs_over_eps_minus_1", "F_at_xs_minus_1e4_over_eps",
                                                         "tail_sup_over_eps", "tail_ok", "vm_at_xs", "bracket", "chandrupatla_nit")}
                 for n in nom}
        for n in nom:
            sup03[n]["refine_8001_max_abs_dxs_all_42_taus"] = nom[n]["refine_8001_max_abs_dxs"]
            sup03[n]["refine_8001_x_s_nominal"] = nom[n]["refine_8001_x_s"][0]
        put("S2-S-03", {n: nom[n]["nominal"]["x_s"] for n in nom}, "normalised state",
            method(root=f"backward scan (4001 grid) + {M_CHAND}; operating points {M_ROOT_OP}"), sup03,
            notes="tau = 10 ms, delta_x = 1e-5, U = 0.7 V; resistor 5 kOhm, 1T1R V_g = 0.6 V")
        put("S2-S-04", {n: nom[n]["nominal"]["t_s_event"] for n in nom}, "s",
            method(integrator=M_BDF, quadrature=M_QUAD + " (cross-check)"),
            {n: dict(t_s_dtdx_bdf=nom[n]["nominal"]["t_s_dtdx"], t_s_tanh_sinh=nom[n]["nominal"]["t_s_quad"],
                     rel_event_vs_dtdx=abs(nom[n]["nominal"]["t_s_event"] - nom[n]["nominal"]["t_s_dtdx"]) / nom[n]["nominal"]["t_s_dtdx"],
                     rel_event_vs_quad=abs(nom[n]["nominal"]["t_s_event"] - nom[n]["nominal"]["t_s_quad"]) / nom[n]["nominal"]["t_s_quad"],
                     rtol_used=nom[n]["access"]["event_rtol_used"], bdf_steps=nom[n]["access"]["event_bdf_steps"]) for n in nom},
            notes="value = BDF time integration from x_i with the event at x_s (dt/dx remainder, no interpolant)")
        put("S2-S-08", {n: dict(x_s_tau_1ms=nom[n]["S08"]["x_s_first_last"][0], x_s_tau_100ms=nom[n]["S08"]["x_s_first_last"][1],
                                t_s_tau_1ms=nom[n]["S08"]["t_s_first_last"][0], t_s_tau_100ms=nom[n]["S08"]["t_s_first_last"][1],
                                scan_states_strictly_increasing=nom[n]["S08"]["scan_states_strictly_increasing"],
                                min_t_s_over_tau=nom[n]["S08"]["min_t_s_over_tau"],
                                t_s_over_tau_ge_1000_everywhere=nom[n]["S08"]["t_s_over_tau_ge_1000_everywhere"],
                                t_s_gt_tau_everywhere=bool(nom[n]["S08"]["min_t_s_over_tau"] > 1.0)) for n in nom},
            "state / s", method(integrator=M_BDF, root=M_CHAND),
            {n: dict(scan_x_s=[r["x_s"] for r in nom[n]["scan"]], scan_t_s=[r["t_s_event"] for r in nom[n]["scan"]],
                     scan_tau=[r["tau"] for r in nom[n]["scan"]]) for n in nom},
            [f"arrays/setnom_{n}_scan.npz" for n in nom] + ["fig/FIG-S2-SETTLE/panel_f_observation_scan.npz"],
            "41 tau = geomspace(1e-3, 0.1, 41)")
    if all(win.values()):
        put("S2-S-05", {n: dict(increment_from_xs=win[n]["S05"]["increment_from_xs"],
                                increment_from_xs_over_delta_x=win[n]["S05"]["increment_from_xs_over_delta_x"],
                                increment_from_xs_minus_0p01_over_delta_x=win[n]["S05"]["increment_from_xs_minus_0p01_over_delta_x"],
                                predicate=bool(win[n]["S05"]["all_fractions_le_delta_x"] and win[n]["S05"]["monotone_in_fraction"]
                                               and win[n]["S05"]["earlier_full_window_gt_delta_x"])) for n in win},
            "normalised state / multiples of delta_x", method(integrator=M_BDF + "; increment variable, segment restarts at the 101 fractions"),
            {n: win[n]["S05"] for n in win}, [f"arrays/setnom_{n}_windows.npz" for n in win] +
            ["fig/FIG-S2-SETTLE/panel_b_window_increments.npz"])
        put("S2-S-06", {n: dict(x_s_minus_x_c=win[n]["S06"]["x_s_minus_x_c"],
                                window_at_xs_over_delta_x=win[n]["S06"]["window_at_xs_over_delta_x"],
                                window_at_xs_minus_1e4_over_delta_x=win[n]["S06"]["window_at_xs_minus_1e4_over_delta_x"],
                                window_at_xs_minus_1e3_over_delta_x=win[n]["S06"]["window_at_xs_minus_1e3_over_delta_x"],
                                predicate=win[n]["S06"]["in_interval_1e6_1e5"]) for n in win},
            "normalised state / multiples of delta_x", method(integrator=M_BDF, root=M_CHAND + " on window(x)-delta_x"),
            {n: win[n]["S06"] for n in win})
        put("S2-A-03", {n: dict(min_slack_vs_delta_x=win[n]["A03"]["min_slack_delta_x"],
                                min_slack_vs_tau_sup_F=win[n]["A03"]["min_slack_bound"],
                                negative_control_x_s_minus_1e3_over_delta_x=win[n]["A03"]["negative_control_x_s_minus_1e3_over_delta_x"],
                                predicate=bool(win[n]["A03"]["all_le_delta_x"] and win[n]["A03"]["all_le_bound"])) for n in win},
            "normalised state", method(integrator=M_BDF), {n: win[n]["A03"] for n in win},
            notes="24 start states 1-(1-x_s)(1e-6/(1-x_s))^(k/23); sup F by dense scan (2001 linear + 1001 geometric)")
        put("S2-S-14", {n: dict(predicate=win[n]["S14"]["predicate"], min_increment=win[n]["S14"]["min_increment"],
                                max_increment_over_delta_x=win[n]["S14"]["max_increment_over_delta_x"],
                                sum_increments=win[n]["S14"]["sum_increments"]) for n in win},
            "normalised state", method(integrator=M_BDF), {n: win[n]["S14"] for n in win},
            [f"arrays/setnom_{n}_100windows.npz" for n in win])
    # ================================================================ S2-R-SETSWP and M9
    if sweep_complete:
        S = {}
        for fam in "RGA":
            cs = sorted(sweep[fam], key=lambda c: c["index"])
            ctrl = np.array([c["control"] for c in cs])
            xs = np.array([[r["x_s"] for r in c["rows"]] for c in cs])          # (61, 3)
            ts = np.array([[r["t_s_event"] for r in c["rows"]] for c in cs])
            S[fam] = dict(ctrl=ctrl, xs=xs, ts=ts, cs=cs)
        s07, s10, s11 = {}, {}, {}
        for fam in "RGA":
            xs, ts, ctrl = S[fam]["xs"], S[fam]["ts"], S[fam]["ctrl"]
            d = np.diff(xs, axis=0)
            rec = {}
            for j, tau in enumerate(common.TAUS):
                rec[f"{tau:g}"] = dict(x_s_min=float(xs[:, j].min()), x_s_max=float(xs[:, j].max()),
                                       max_diff=float(d[:, j].max()), min_diff=float(d[:, j].min()))
            tau_order = bool(np.all(xs[:, 0] <= xs[:, 1]) and np.all(xs[:, 1] <= xs[:, 2]))
            if fam == "R":
                pred = bool(np.all(d <= 1e-15))
            elif fam == "G":
                pred = bool(np.all(d >= -1e-15))
            else:
                pred = bool(np.all(d >= -1e-15))
                rec["strictly_increasing_all_tau"] = bool(np.all(d > 0))
            rec.update(predicate_direction=pred, tau_ordering_at_every_control=tau_order,
                       direction={"R": "non-increasing in R_s", "G": "non-decreasing in V_g", "A": "strictly increasing in rho"}[fam])
            s07[FAM_NAME[fam]] = rec
            s10[FAM_NAME[fam]] = {f"{tau:g}": int(np.sum(xs[:, j] == X_I)) for j, tau in enumerate(common.TAUS)}
            s10[FAM_NAME[fam]]["cutoff_rows_per_tau"] = int(sum(1 for c in S[fam]["cs"] if c["cutoff"]))
            s11[FAM_NAME[fam]] = {f"{tau:g}": dict(max_t_s_over_tau=float(np.max(ts[:, j] / tau)),
                                                    argmax_control=float(ctrl[np.argmax(ts[:, j] / tau)]))
                                  for j, tau in enumerate(common.TAUS)}
            s11[FAM_NAME[fam]]["t_s_zero_where_x_s_eq_x_i"] = bool(np.all(ts[xs == X_I] == 0.0))
        put("S2-S-07", s07, "normalised state", method(root=f"backward scan + {M_CHAND}; {M_ROOT_OP}", integrator=M_BDF),
            dict(n_rows=549, controls={"resistance": "geomspace(1e3,5e4,61) ohm", "gate": "linspace(0.22,1,61) V",
                                       "aspect": "geomspace(0.25,4,61), K = rho*3.75e-4 A/V^2"}),
            ["fig/FIG-S2-SETTLE/panel_cde_control_sweeps.npz", "arrays/swp_all.npz"])
        put("S2-S-10", s10, "count of rows with x_s == x_i", method(root=M_CHAND), {},
            ["arrays/swp_all.npz"], "aspect family: horizontal portions require x_s == x_i rows; counted per tau")
        put("S2-S-11", s11, "t_s/tau_obs (dimensionless)", method(integrator=M_BDF), {},
            ["fig/FIG-S2-SETTLE/panel_cde_control_sweeps.npz"])
        rho = S["A"]["ctrl"]
        Ks = np.array([c["circuit"]["K"] for c in S["A"]["cs"]])
        put("S2-S-09", dict(K0=common.K0, rho_min=float(rho[0]), rho_max=float(rho[-1]), n=61,
                            K_equals_rho_K0_exact=bool(np.all(Ks == common.K0 * rho)), K_min=float(Ks.min()), K_max=float(Ks.max()),
                            V_th=common.VTH, V_g=common.VG_NOM),
            "A/V^2", method(other="full channel law mosfet.channel_current with K = rho*K0 (no saturation shortcut)"))
        # M9
        m9 = {}
        from scipy.stats import theilslopes
        for fam in ("G", "A"):
            cs = sorted(sweep[fam], key=lambda c: c["index"])
            Rr, Isat, tri, xs_l, sat = [], [], 0, [], []
            for c in cs:
                r = c["rows"][1]                                   # tau = 10 ms
                if r["x_s"] > X_I and c["I_sat_A"] > 0:
                    Rr.append(r["R_read_at_xs_ohm"])
                    Isat.append(c["I_sat_A"])
                    xs_l.append(r["x_s"])
                    tri += int(r.get("region_at_xs") == "triode")
                    sat.append(r.get("region_at_xs") == "saturation")
            lx, ly = np.log(np.array(Isat)), np.log(np.array(Rr))
            A_ = np.vstack([lx, np.ones_like(lx)]).T
            sl, ic = np.linalg.lstsq(A_, ly, rcond=None)[0]
            ts_ = theilslopes(ly, lx)
            sat = np.array(sat, dtype=bool)
            if sat.sum() >= 3:
                As = np.vstack([lx[sat], np.ones(int(sat.sum()))]).T
                sl_sat = float(np.linalg.lstsq(As, ly[sat], rcond=None)[0][0])
            else:
                sl_sat = None
            m9[FAM_NAME[fam]] = dict(slope_ols=float(sl), intercept_ols=float(ic), slope_theil_sen=float(ts_[0]),
                                     n=len(Rr), I_sat_range_A=[float(min(Isat)), float(max(Isat))],
                                     R_read_range_ohm=[float(min(Rr)), float(max(Rr))], n_triode_at_x_s=tri,
                                     slope_ols_saturated_rows_only=sl_sat, n_saturated_at_x_s=int(sat.sum()),
                                     I_sat_range_saturated_A=([float(np.min(np.array(Isat)[sat])), float(np.max(np.array(Isat)[sat]))]
                                                              if sat.any() else None))
            S[fam]["m9"] = dict(I_sat=np.array(Isat), R_read=np.array(Rr), x_s=np.array(xs_l))
        put("S2-NEW-M9", dict(gate_slope=m9["gate"]["slope_ols"], aspect_slope=m9["aspect"]["slope_ols"]),
            "dimensionless (d ln R_r / d ln I_sat)", method(other="ordinary least squares on log-log (numpy lstsq); "
                                                                 "Theil-Sen (scipy.stats.theilslopes) as supporting"),
            m9, ["fig/FIG-S2-SETTLE/panel_M9_read_resistance_vs_Isat.npz"],
            "R_r(x_s; +0.1 V) = 0.1/i_m(0.1, x_s); rows with x_s > x_i at tau = 10 ms; region at x_s from mosfet.region")
        _write_settle_figs(S, nom, win)
    # ================================================================ S2-R-METH
    ms, mt = parts.get("meth_static"), parts.get("meth_traj")
    if ms:
        put("S2-V-01", ms["V01"], "grid facts", method(other="numpy linspace, zero entry forced exact"), {})
        v05 = dict(max_rel_float64_factored_vs_difference=ms["V05_float"]["max_rel_diff"] if ms.get("V05_float") else None,
                   max_rel_identity_residual_mp50=ms["V05_mp"]["max_rel_identity_residual_mp"])
        put("S2-V-05", v05, "relative", method(other="jart.dNdt_factorized vs jart.F_J on the nonzero map points (float64); "
                                                     "50-digit identity on a 301-point subsample (A01.2)"),
            dict(float64=ms.get("V05_float"), mp50=ms["V05_mp"]), notes="identity residual judged in 50-digit arithmetic (A01.2)")
        put("S2-V-06", dict(max_abs_kcl_residual_A=ms["V06"]["max_abs_residual_all_routes_A"],
                            min_analytic_dIdv_S=ms["V06"]["routes"]["dIdv_audit"]["min_analytic_dIdv_S"],
                            dIdv_positive_on_grid=ms["V06"]["routes"]["dIdv_audit"]["all_positive"]),
            "A / S", method(root=M_ROOT_OP, other="A02.1: analytic dI/dv checked against 50-digit mp.diff"), ms["V06"],
            ["arrays/meth_routes_601.npz"])
        put("S2-V-09", ms["V09"], "setup record", method(other="spec 5.3 grid formula"), {})
        put("S2-V-12", dict(R_pos_x0_ohm=ms["V12"]["R_pos_x0_ohm"], R_neg_x0_ohm=ms["V12"]["R_neg_x0_ohm"],
                            R_pos_x1_ohm=ms["V12"]["R_pos_x1_ohm"], R_neg_x1_ohm=ms["V12"]["R_neg_x1_ohm"],
                            all_positive=ms["V12"]["all_positive"]), "ohm", method(other="direct evaluation of jart.i_m"),
            ms["V12"], ["arrays/meth_read_profiles.npz"])
        put("S2-V-14", ms["V14"], "V / A", method(root=M_ROOT_OP), {},
            notes=("blind side of the 15 fixed-state electrical points; the JART_TUD_no_var.lib ngspice reference lives "
                   "outside the information barrier (JART_TUD_VCM_implementations), so the discrepancy itself is for the judge"))
    if timing:
        put("S2-V-02", timing["V02"], "s", method(quadrature=M_QUAD), {}, timing["arrays"])
        v03 = dict(timing["V03"])
        if all(traj):
            v03["clock_101_samples_max_rel"] = max(r["clock_101_samples_max_rel_vs_direct"] for r in traj)
            v03["clock_endpoint_max_rel"] = max(r["clock_endpoint_rel_vs_quad"] for r in traj)
        put("S2-V-03", v03, "relative", method(quadrature=f"{M_QUAD}; {M_QUAD_N}"), {},
            notes="this lineage's own discrepancies (x vs N coordinate; 64 vs 128 panels at rtol/10; clock vs direct)")
    if all(traj):
        ev = [dict(v_m=r["v_m"], target=k, bdf=r["target_times_bdf"][k], quad=r["target_times_quad_x"][k],
                   rel=abs(r["target_times_bdf"][k] - r["target_times_quad_x"][k]) / r["target_times_quad_x"][k])
              for r in traj for k in r["target_times_bdf"]]
        put("S2-V-04", max(e["rel"] for e in ev), "relative", method(integrator=M_BDF, quadrature=M_QUAD),
            dict(events=ev, max_rel_bdf_vs_bdf_rtol_1em11=max(r["max_rel_bdf_vs_loose"] for r in traj),
                 rtol_used={f"{r['v_m']:g}": r["bdf_rtol_used"] for r in traj}),
            notes="18 target events; BDF event times vs this lineage's tanh-sinh target times")
    if mt:
        put("S2-V-07", mt["V07"]["max_abs_dx_between_routes_matched"], "normalised state",
            method(integrator=M_BDF + " (dense output at the sample times)", root=M_CHAND + " (clock inversion)",
                   quadrature="fixed tanh-sinh cumulative clock"), mt["V07"], mt["arrays"],
            "three matched trajectories (isolated to 1-1e-8, resistor and 1T1R to 10 ms) on t=[0]+geomspace(1e-10,t_end,450)")
    if ms and mt and misc:
        put("S2-V-08", dict(gamma_clip_inactive=ms["V08_guard_diagnostic_grid"]["gamma_clip_inactive"],
                            T_floor_inactive=ms["V08_guard_diagnostic_grid"]["T_floor_inactive"],
                            max_abs_gamma_diagnostic_grid=ms["V08_guard_diagnostic_grid"]["max_abs_gamma"],
                            T_range_diagnostic_grid_K=[ms["V08_guard_diagnostic_grid"]["T_min_K"], ms["V08_guard_diagnostic_grid"]["T_max_K"]],
                            isolated_trial_states_outside_0_1=misc["V08_isolated_run"]["n_rhs_trial_states_outside_0_1"],
                            isolated_evaluated_state_range=misc["V08_isolated_run"]["evaluated_state_range"],
                            loaded_trial_states_outside_0_1={k: v["n_rhs_trial_states_outside_0_1"] for k, v in mt["V08_loaded_runs"].items()},
                            accepted_states_within_0_1=bool(misc["V08_isolated_run"]["accepted_states_within_0_1"] and
                                                            all(v["accepted_states_within_0_1"] for v in mt["V08_loaded_runs"].values()))),
            "bool / counts", method(integrator=M_BDF, other="guards asserted by jart.py on every evaluation; out-of-range rule "
                                                            "oor='legacy_zero' applied"),
            dict(guard_map_grid=jm["guard_map"] if jm else None, isolated=misc["V08_isolated_run"], loaded=mt["V08_loaded_runs"],
                 s_variable_route=dict(rel_x_vs_s=misc["V08_isolated_run"]["rel_x_vs_s_variable"])))
    if sweep_complete:
        allrows = [(fam, c, r) for fam in "RGA" for c in sweep[fam] for r in c["rows"]]
        chk = [parts.get(f"swpchk_{f}") for f in "RGA"]
        acc_ev_dx = [abs(r["t_s_event"] - r["t_s_dtdx"]) / r["t_s_dtdx"] for _, _, r in allrows if r["t_s_dtdx"]]
        acc_ev_q = [abs(r["t_s_event"] - r["t_s_quad"]) / r["t_s_quad"] for _, _, r in allrows if r["t_s_quad"]]
        refine = [c["refine_8001_max_abs_dxs"] for _, c, _ in allrows if c.get("refine_8001_max_abs_dxs") is not None]
        v10 = dict(n_rows=len(allrows), max_window_increment=max(r["window_increment"] for _, _, r in allrows),
                   max_window_over_delta_x=max(r["window_over_delta_x"] for _, _, r in allrows),
                   all_windows_le_delta_x_plus_1e9=all(r["window_ok"] for _, _, r in allrows),
                   max_tail_sup_over_eps=max(r["tail_sup_over_eps"] for _, _, r in allrows),
                   all_tail_ok=all(r["tail_ok"] for _, _, r in allrows),
                   max_rel_access_time_event_vs_dtdx=max(acc_ev_dx), max_rel_access_time_event_vs_tanh_sinh=max(acc_ev_q),
                   max_abs_x_s_change_4001_to_8001=max(refine), n_circuits_refined=len(set((f, c["index"]) for f, c, _ in allrows
                                                                                           if c.get("refine_8001_max_abs_dxs") is not None)),
                   max_abs_window_change_rtol_1e12_vs_1e11=max(c["max_abs_diff"] for c in chk) if all(chk) else None)
        put("S2-V-10", v10, "mixed", method(integrator=M_BDF, root=M_CHAND, quadrature=M_QUAD + " (cross-check)"))
        nomrows = [r for n in nom for r in ([nom[n]["nominal"]] + nom[n]["scan"])] if all(nom.values()) else []
        allst = [r for _, _, r in allrows] + nomrows
        v11 = dict(n_threshold_states=len(allst), n_sweep=len(allrows), n_scan_and_nominal=len(nomrows),
                   max_abs_x_s_change_grid_refinement=max(refine + [nom[n]["refine_8001_max_abs_dxs"] for n in nom if nom[n]]),
                   max_abs_window_change_rtol=v10["max_abs_window_change_rtol_1e12_vs_1e11"],
                   max_rel_access_time_event_vs_dtdx=max(abs(r["t_s_event"] - r["t_s_dtdx"]) / r["t_s_dtdx"] for r in allst if r["t_s_dtdx"]),
                   max_rel_access_time_event_vs_tanh_sinh=max(abs(r["t_s_event"] - r["t_s_quad"]) / r["t_s_quad"] for r in allst if r["t_s_quad"]),
                   max_abs_F_at_xs_over_eps_minus_1=max(abs(r.get("F_at_xs_over_eps_minus_1", 0.0)) for r in allst))
        put("S2-V-11", v11, "mixed", method(integrator=M_BDF, root=M_CHAND, quadrature=M_QUAD),
            notes="this lineage's own internal comparisons over the 633 threshold states (original-internal comparisons are not reproducible)")
    claims["S2-V-13"].update(status="not_computed", notes=(
        "the 78 DC points (data/section02_mosfet_points.csv) are in PartII_work, outside the information barrier; the "
        "channel law itself is gate-passed (GATE-MOS: TV-M1 vs ngspice-46 LEVEL=1, reports/gate_mos.md)"))
    claims["S2-V-15"].update(status="not_computed", notes=(
        "Tier F n/a; the claim's own recipe says the JART-TUD ngspice port is not a blind-kinetic verifier, and its "
        "library is outside the information barrier"))
    claims["S2-V-16"].update(status="non_numeric", value=("the primary conduction fit is the lineage's own transcription "
                                                          "of model_jart.md (partii_models/jart.py, GATE-JART PASS against "
                                                          "the official vectors); no shared original code is imported"),
                             notes="scope statement")
    for cid, c in claims.items():
        if c["status"] == "not_computed" and c["notes"] == "not yet computed":
            c["notes"] = "part missing at assembly time"
    out = dict(unit="s2b", lineage="primary", rows={k: v for k, v in ROWS.items()}, claims=claims, new_rows=new_rows,
               generated=time.strftime("%Y-%m-%d %H:%M:%S"),
               conventions=dict(voltage="tutorial v_m = V(OE) - V(AE) = -V_native (DEC-VOLT-CONV)", state="x = ln(N/0.008)/ln 2500",
                                A01=dict(use_expm1=True, oor="legacy_zero")))
    common.write_json(OUT_DIR / "claims_values.json", out)
    _write_fig_readmes()
    from .jdyn import write_traj_figs
    write_traj_figs()
    _write_validity(parts, sweep)
    _write_self_checks(parts, sweep)
    _write_metadata(parts)
    counts = {s: sum(1 for c in claims.values() if c["status"] == s) for s in ("computed", "not_computed", "non_numeric")}
    print("claims:", counts, "wall", tm())
    return counts


# ---------------------------------------------------------------------------------------------
def _write_settle_figs(S, nom, win):
    fig = common.FIG_DIR / "FIG-S2-SETTLE"
    arrs = {}
    for fam in "RGA":
        nm = FAM_NAME[fam]
        arrs[f"{nm}_control"] = S[fam]["ctrl"]
        for j, tau in enumerate(common.TAUS):
            arrs[f"{nm}_{j}_state"] = S[fam]["xs"][:, j]
            arrs[f"{nm}_{j}_arrival_time_s"] = S[fam]["ts"][:, j]
            arrs[f"{nm}_{j}_arrival_over_tau"] = S[fam]["ts"][:, j] / tau
    arrs["tau_s"] = np.array(common.TAUS)
    common.save_npz(fig / "panel_cde_control_sweeps.npz", **arrs)
    common.save_npz(common.ARR_DIR / "swp_all.npz", **arrs)
    if all(win.values()):
        b = {}
        for n in win:
            d = np.load(common.ARR_DIR / f"setnom_{n}_windows.npz")
            b["window_fraction"] = d["window_fraction"]
            b[f"{n}_qualified_window_change_over_delta_x"] = d["qualified_window_change"] / DELTA_X
            b[f"{n}_earlier_window_change_over_delta_x"] = d["earlier_window_change"] / DELTA_X
        common.save_npz(fig / "panel_b_window_increments.npz", **b)
    if all(nom.values()):
        f = {"observation_scan": np.array([r["tau"] for r in nom["resistor"]["scan"]])}
        for n in nom:
            f[f"{n}_scan_state"] = np.array([r["x_s"] for r in nom[n]["scan"]])
            f[f"{n}_scan_arrival_time"] = np.array([r["t_s_event"] for r in nom[n]["scan"]])
            f[f"{n}_nominal_x_s"] = np.array(nom[n]["nominal"]["x_s"])
            f[f"{n}_nominal_t_s"] = np.array(nom[n]["nominal"]["t_s_event"])
        common.save_npz(fig / "panel_f_observation_scan.npz", **f)
    m = {}
    for fam in ("G", "A"):
        if "m9" in S[fam]:
            nm = FAM_NAME[fam]
            m[f"{nm}_I_sat_A"] = S[fam]["m9"]["I_sat"]
            m[f"{nm}_R_read_at_xs_ohm"] = S[fam]["m9"]["R_read"]
            m[f"{nm}_x_s"] = S[fam]["m9"]["x_s"]
    if m:
        common.save_npz(fig / "panel_M9_read_resistance_vs_Isat.npz", **m)


def _write_fig_readmes():
    dyn = """# FIG-S2-DYN arrays (primary lineage, unit s2b)

Units: voltages in V on the tutorial axis v_m = V(OE) - V(AE) (positive = SET), states x dimensionless, rates in 1/s,
times in s.  A01 arithmetic (expm1, legacy_zero) throughout.

| file | array | axes / shape | units |
|---|---|---|---|
| panel_a_rate_map.npz | voltage_V (761, zero forced exact), state_x (401), rate_per_s (401 x 761, rows = states, analytic outward zeros imposed), in_fitted_band_voltage, subns_rapid_mask_voltage, local_time_0p1_over_maxf_s | v, x | V, -, 1/s, bool, s |
| panel_b_slices.npz | voltage_V; fv_x0p1, fv_x0p5, fv_x0p9 (= map rows 40, 200, 360) and abs_* ; masks | v | 1/s |
| panel_c_set_trajectories.npz | set_{0,1,2}_x (60001 states 0.1->0.9), set_{0,1,2}_t_s (clock t(x)), set_voltages_V = 0.45, 0.55, 0.7 | x | s |
| panel_d_reset_trajectories.npz | reset_{0,1,2}_x (60001 states 0.9->0.1), reset_{0,1,2}_t_s, reset_voltages_V = -0.8, -1.0, -1.2 | x | s |
| panel_e_set_arrival.npz | amplitude_V (81, 0.3-0.7), t_target_0p5_s, t_target_0p7_s, t_target_0p9_s (from x_i = 0.1), a_eff_V at a_eff_tau_s = 1e-3, 0.1, 10 s, in_fitted_band, subns_flight_mask_target0p9 | a | V, s |
| panel_f_reset_arrival.npz | amplitude_magnitude_V (81, 0.6-1.2), t_target_0p5_s, t_target_0p3_s, t_target_0p1_s (from 0.9), a_eff_magnitude_V, in_fitted_band, subns_flight_mask_target0p1 | |a| | V, s |
| panel_ef_M1_extended_arrival.npz | S2-N-M1: set_amplitude_V (161, 0.3-1.1), reset_amplitude_magnitude_V (141, 0.6-2.0), arrival times to the three targets, band and sub-ns masks, m1_tau_s = 1e-8, 1e-6, 1e-4 and the effective amplitudes | a | V, s |

Clocks: cumulative fixed tanh-sinh (level 3) per grid interval; arrival times: tanh-sinh on 64 panels (level doubling).
Masks: in-band = SET [0.6, 1.1] V or RESET [-1.2, -0.9] V; sub-ns = flight < 1 ns or 0.1/max_x|f| < 1 ns.
"""
    st = """# FIG-S2-SETTLE arrays (primary lineage, unit s2b)

U = 0.7 V, x_i = 0.1, delta_x = 1e-5, eps_f = delta_x/tau.  States dimensionless, rates 1/s, times s, R_s ohm,
V_g V, rho dimensionless (K = rho*3.75e-4 A/V^2), currents A, resistances ohm.

| file | array | axes / shape | units |
|---|---|---|---|
| panel_a_rate_profiles.npz | profile_x (linspace(0,1,4001)), resistor_profile_rate, transistor_profile_rate (end sample F(1) = 0 analytic), resistor_vm, transistor_vm, in_fitted_band_*, eps_f_nominal | x | 1/s, V |
| panel_b_window_increments.npz | window_fraction (101), {resistor,transistor}_qualified_window_change_over_delta_x (from x_s), _earlier_ (from x_s - 0.01), tau = 10 ms | s/tau | multiples of delta_x |
| panel_cde_control_sweeps.npz | resistance_control (61), gate_control (61), aspect_control (61); {family}_{j}_state, {family}_{j}_arrival_time_s, {family}_{j}_arrival_over_tau for j = 0,1,2 <-> tau = 1, 10, 100 ms (tau_s) | control | -, s, - |
| panel_f_observation_scan.npz | observation_scan (41 tau, geomspace(1e-3,0.1,41)), {resistor,transistor}_scan_state, _scan_arrival_time, _nominal_x_s, _nominal_t_s (tau = 10 ms) | tau | -, s |
| panel_M9_read_resistance_vs_Isat.npz | optional M9 panel: {gate,aspect}_I_sat_A, _R_read_at_xs_ohm (0.1/i_m(0.1, x_s)), _x_s for rows with x_s > x_i at tau = 10 ms | I_sat | A, ohm |

x_s: backward scan of F on the spec 5.3 grid + Chandrupatla; t_s: BDF with the event at x_s; windows: BDF on the
increment variable.  Same values as claims_values.json.
"""
    (common.FIG_DIR / "FIG-S2-DYN" / "README.md").write_text(dyn)
    (common.FIG_DIR / "FIG-S2-SETTLE" / "README.md").write_text(st)


def _write_validity(parts, sweep):
    runs = []
    for name, p in parts.items():
        for b in p.get("bands", []) or []:
            b = dict(b)
            b["part"] = name
            runs.append(b)
    for fam in "RGA":
        for c in sweep[fam]:
            runs.append(dict(common.band_record(f"swp_{fam}_{c['index']}", c["route_vm_min"], c["route_vm_max"],
                                                rows=["S2-R-SETSWP"], claims=["S2-S-07", "S2-S-10", "S2-S-11"],
                                                frac_in_band=c["route_fraction_of_x_in_band"],
                                                note="route x in [x_i, max x_s over tau]"), part=f"swp_{fam}"))
    out = dict(policy="DEC-VALIDITY-BANDS: every JART run logs whether the device voltage stays inside the fitted bands "
                      "(SET +0.6..+1.1 V, RESET -1.2..-0.9 V on the tutorial axis); outside = model extrapolation",
               n_runs=len(runs), n_inside=sum(1 for r in runs if r["inside_fitted_band"]),
               n_outside=sum(1 for r in runs if not r["inside_fitted_band"]), runs=runs)
    common.write_json(OUT_DIR / "validity_bands.json", out)


def _write_self_checks(parts, sweep):
    sc = {}
    traj = [parts.get(f"jdyn_traj_{j}") for j in range(6)]
    if all(traj):
        sc["flights_x_vs_N_coordinate_max_rel"] = max(r["max_rel_x_vs_N"] for r in traj)
        sc["flights_panels64_vs_128_rtol_div10_max_rel"] = max(r["max_rel_quad_refine"] for r in traj)
        sc["bdf_event_vs_quadrature_max_rel"] = max(r["max_rel_quad_vs_bdf"] for r in traj)
        sc["bdf_rtol_primary_vs_1e-11_max_rel"] = max(r["max_rel_bdf_vs_loose"] for r in traj)
        sc["dtdx_vs_quadrature_max_rel"] = max(r["max_rel_quad_vs_dtdx"] for r in traj)
        sc["clock60001_vs_direct_101_samples_max_rel"] = max(r["clock_101_samples_max_rel_vs_direct"] for r in traj)
        sc["clock60001_level3_vs_level2_max_rel_per_interval"] = max(r["clock_level_change_max_rel"] for r in traj)
        sc["bdf_rtol_fallbacks"] = {f"{r['v_m']:g}": r["bdf_rtol_failed"] for r in traj}
    if parts.get("jdyn_timing"):
        sc["timing_curves"] = parts["jdyn_timing"]["V03"]
    if parts.get("jdyn_amp"):
        sc["a_eff_panels64_vs_128_max_abs_V"] = parts["jdyn_amp"]["max_abs_change_panels128"]
        sc["a_eff_bdf_arrival_vs_tau_max_rel"] = parts["jdyn_amp"]["max_rel_bdf_arrival_vs_tau"]
    if parts.get("jdyn_misc"):
        m = parts["jdyn_misc"]
        sc["approach_to_one"] = dict(s_ode_vs_quad=m["I11"]["rel_ode_s_vs_quad"], s_ode_vs_s_ode_rtol_1e11=abs(
            m["I11"]["t_end_ode_s_variable"] - m["I11"]["t_end_ode_s_variable_loose"]) / m["I11"]["t_end_ode_s_variable"],
            x_ode_vs_quad=m["I11"]["rel_ode_x_vs_quad"], quad_routes=m["I11"]["rel_quad_routes"])
        sc["rate_peak_mp50"] = m["I14"]["mp50_dfdx_at_peak"]
    if parts.get("jdyn_map"):
        sc["factored_vs_difference_float64"] = parts["jdyn_map"]["V05_float"]
    if parts.get("meth_static"):
        ms = parts["meth_static"]
        sc["factored_vs_difference_mp50_identity"] = ms["V05_mp"]
        sc["kcl_residuals_routes"] = {k: v for k, v in ms["V06"]["routes"].items() if k != "dIdv_audit"}
        sc["analytic_dIdv_vs_mp50_diff_A02_1"] = ms["V06"]["routes"]["dIdv_audit"]["A02_1_mp_reference"]
    if parts.get("meth_traj"):
        sc["matched_trajectories_routes"] = parts["meth_traj"]["V07"]
    for n in ("resistor", "transistor"):
        p = parts.get(f"setnom_{n}")
        if p:
            sc[f"settling_{n}"] = dict(grid_4001_vs_8001_max_abs_dxs=p["refine_8001_max_abs_dxs"],
                                       max_kcl_residual_grid_A=p["max_kcl_residual_grid_A"],
                                       access_event_vs_dtdx_rel=abs(p["nominal"]["t_s_event"] - p["nominal"]["t_s_dtdx"]) / p["nominal"]["t_s_dtdx"],
                                       access_event_vs_quad_rel=abs(p["nominal"]["t_s_event"] - p["nominal"]["t_s_quad"]) / p["nominal"]["t_s_quad"],
                                       F_at_xs_over_eps_minus_1=p["nominal"]["F_at_xs_over_eps_minus_1"])
        w = parts.get(f"setnom_windows_{n}")
        if w:
            sc[f"window_{n}"] = dict(single_vs_101_segments_abs=abs(w["S05"]["increment_from_xs"] - w["S05"]["increment_from_xs_single_segment"]),
                                     rtol_1e12_vs_1e11_abs=abs(w["S05"]["increment_from_xs_single_segment"] - w["S05"].get("increment_from_xs_rtol_1em11", np.nan)))
    if all(len(sweep[f]) == 61 for f in "RGA"):
        allc = [c for f in "RGA" for c in sweep[f]]
        sc["sweep"] = dict(max_kcl_residual_grid_A=max(c["max_kcl_residual_grid_A"] for c in allc),
                           max_abs_x_s_change_4001_to_8001=max(c["refine_8001_max_abs_dxs"] for c in allc if "refine_8001_max_abs_dxs" in c),
                           n_refined=sum(1 for c in allc if "refine_8001_max_abs_dxs" in c),
                           event_rtol_fallbacks=sum(1 for c in allc if c["access"].get("event_rtol_failed")))
        for f in "RGA":
            if parts.get(f"swpchk_{f}"):
                sc[f"sweep_windows_rtol_change_{f}"] = parts[f"swpchk_{f}"]["max_abs_diff"]
    sc["opsolve_vs_gate_solver"] = "see tests.json (opsolve_vs_circuits_t1r) and kcl_residuals_routes.max_abs_dvm_vs_gate_solver_V"
    sc["scipy_tanhsinh_rejected"] = ("scipy.integrate.tanhsinh gave 0.1->0.9 at 0.7 V = 6.21453812863325e-07 s vs the own rule "
                                     "6.21453812863568e-07 s (levels 6-8 agree to 5e-15), and on a 1.33e-5-wide interval a "
                                     "4e-12 relative error vs a 30-digit mpmath tanh-sinh reference (own rule 4e-17); "
                                     "hence the own rule is used everywhere")
    tj = common.LOG_DIR / "tests.json"
    if tj.exists():
        t = common.read_json(tj)
        sc["unit_tests"] = dict(n_tests=t["n_tests"], n_failed=t["n_failed"], results=t["results"])
    common.write_json(OUT_DIR / "self_checks.json", sc)


def _write_metadata(parts):
    pkg = common.PKG_DIR
    own = sorted([p for p in pkg.rglob("*") if p.suffix in (".py", ".sh") and "__pycache__" not in p.parts])
    gate = ["jart.py", "mosfet.py", "jart_mpmath.py", "t1r_mpref.py", "circuits_t1r.py", "__init__.py"]
    man = {}
    for line in (ROOT / "MILESTONE_gates-v1.sha256").read_text().splitlines():
        h, _, path = line.partition("  ")
        man[path.strip()] = h
    gate_rec = {}
    for g in gate:
        rp = f"models/primary/partii_models/{g}"
        h = common.sha256_file(ROOT / rp)
        gate_rec[rp] = dict(sha256=h, manifest_sha256=man.get(rp), matches_manifest=(h == man.get(rp)))
    wall = {}
    for name, p in parts.items():
        w = p.get("wall_s") or p.get("wall_s_task")
        if w is None:
            continue
        row = ("S2-R-JDYN" if name.startswith("jdyn") else "S2-N-M1" if name == "m1" else
               "S2-R-SETNOM" if name.startswith("setnom") else "S2-R-SETSWP" if name.startswith(("swp_", "swpchk")) else
               "S2-R-METH" if name.startswith("meth") else "pilot")
        wall.setdefault(row, 0.0)
        wall[row] += float(w)
    pilot = parts.get("swp_pilot")
    meta = dict(unit="s2b", lineage="primary", generated=time.strftime("%Y-%m-%d %H:%M:%S"),
                own_code={str(p.relative_to(ROOT)): common.sha256_file(p) for p in own},
                gate_passed_imports=gate_rec, A01=common.a01_record(),
                method_families={
                    "S2-R-JDYN": dict(integrator="scipy BDF (stepper; dt/dx remainder events; s=-ln(1-x) near x=1)",
                                      quadrature="own tanh-sinh on panels (x, N, s coordinates)", root="Chandrupatla"),
                    "S2-N-M1": dict(integrator="scipy BDF (verification)", quadrature="own tanh-sinh", root="Chandrupatla"),
                    "S2-R-SETNOM": dict(integrator="scipy BDF (events, increments, dt/dx)", quadrature="own tanh-sinh (cross-check)",
                                        root="Chandrupatla; operating points Newton + analytic dI/dv + Chandrupatla"),
                    "S2-R-SETSWP": dict(integrator="scipy BDF", root="Chandrupatla; Newton + analytic dI/dv + Chandrupatla",
                                        quadrature="own tanh-sinh (cross-check)"),
                    "S2-N-M9": dict(other="OLS (numpy lstsq) and Theil-Sen on log-log; inputs from S2-R-SETSWP"),
                    "S2-R-METH": dict(integrator="scipy BDF", quadrature="own tanh-sinh", root="Chandrupatla, Newton",
                                      other="mpmath 50 digits (A01.2 identities, A02.1 derivative reference)")},
                families_not_used=["Radau", "LSODA", "DOP853", "QUADPACK", "Simpson", "Gauss-Legendre", "PCHIP", "bisection",
                                   "Brent", "TOMS748", "partii_models.t1r_transients", "partii_models.jart_transients",
                                   "partii_models.circuits (NODE route)", "scipy.integrate.tanhsinh (rejected, see self_checks)"],
                gate_solver_use="circuits_t1r.*_operating_point used only as a cross-check of the own operating-point solver",
                environment=common.environment(), wall_time_s_per_row=wall,
                pilot=dict(rows=pilot["rows"] if pilot else None, wall_s_per_circuit_mean=pilot.get("wall_s_per_circuit_mean") if pilot else None,
                           wall_s_per_row_mean=pilot.get("wall_s_per_row_mean") if pilot else None,
                           note="S2-R-SETSWP pilot (inventory 1.3): 6 hard circuits x 3 tau; full grid then run in 12 chunks of <= 16 circuits"),
                laptop_rules="every run through tools/slot.sh --wait 240 with a hard 290 s timeout (slotrun.sh); one slot at a time",
                parts={k: dict(wall_s=v.get("wall_s") or v.get("wall_s_task")) for k, v in parts.items()},
                provenance_notes=[
                    "The 12 sweep parts (swp_*), swpchk_* and swp_pilot were produced before the last edit of common.py, "
                    "which only added the julia line to environment(); no numerical path changed.",
                    "All other parts were rerun under the final code; the rerun reproduced the earlier parts bit for bit "
                    "(every float field except wall times), a determinism check.",
                    "The first bundled flights command (jdyn_flights) exceeded the 5-minute rule under slot contention, was "
                    "stopped and split into jdyn_traj:0..5, jdyn_amp, jdyn_timing, jdyn_misc; no output of it is used."])
    common.write_json(OUT_DIR / "metadata.json", meta)


if __name__ == "__main__":
    main()
