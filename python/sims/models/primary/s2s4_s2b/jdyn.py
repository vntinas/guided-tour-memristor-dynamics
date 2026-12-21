"""Rows S2-R-JDYN and S2-N-M1: isolated-device rate map, flights, trajectories, effective amplitudes.

Tasks (each writes parts/<task>.json and arrays):
* ``jdyn_map``     : signed rate map 761 x 401 (S2-I-01, -02, -03, -10), factored vs difference form (S2-V-05 float64),
                     guard statistics on the map grid (S2-V-08), band / sub-ns masks of the voltage axis (S2-N-M1).
* ``jdyn_traj:<j>`` (j = 0..5): one of the six trajectories: target times by tanh-sinh (x and N coordinates), BDF
                     crossing times, dt/dx clock, 60001-state clock (S2-I-04, -08; S2-V-04).
* ``jdyn_amp``     : effective amplitudes with BDF verification (S2-I-09).
* ``jdyn_timing``  : 2 x 3 x 81 timing curves (S2-V-02, -03; FIG-S2-DYN e, f).
* ``jdyn_misc``    : S2-I-05..07 at +0.7 V, approach to x = 1 (S2-I-11, S2-V-08 isolated run), peak rate (S2-I-14).
* ``m1``           : effective amplitudes at 10 ns, 1 us, 100 us, band-edge durations, extended timing curves and
                     masks (S2-N-M1).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import elementwise

from . import common, quad, odes
from .common import USE_EXPM1, OOR, X_I
from .opsolve import Circuit, ScalarFlow
from partii_models import jart

FIG_DYN = common.FIG_DIR / "FIG-S2-DYN"


def voltage_axis() -> np.ndarray:
    v = np.linspace(-1.2, 0.7, 761)
    j0 = int(np.argmin(np.abs(v)))
    v[j0] = 0.0
    return v


def map_axes():
    return voltage_axis(), np.linspace(0.0, 1.0, 401)


# =============================================================================================
# jdyn_map
# =============================================================================================
def task_map() -> dict:
    tm = common.Timer()
    v, x = map_axes()
    V2, X2 = np.meshgrid(v, x)                       # shape (401, 761): rows = states, columns = voltages
    log = jart.GuardLog()
    fmap = np.asarray(jart.f(V2, X2, oor=OOR, use_expm1=USE_EXPM1, log=log), dtype=float) + 0.0
    # raw rate without the analytic x = 1 SET zero of jart.f (dxdt_from_N at N(x) verbatim)
    fraw = np.asarray(jart.dxdt_from_N(V2, jart.N_of_x(X2), oor=OOR, use_expm1=USE_EXPM1), dtype=float) + 0.0
    # overridden map (the original's analytic outward boundary zeros, imposed explicitly here too)
    fov = fmap.copy()
    fov[-1, v > 0] = 0.0
    fov[0, v < 0] = 0.0
    j0 = int(np.nonzero(v == 0.0)[0][0])

    # ---- S2-I-01: exact zero at v = 0 in both forms -------------------------------------------------------------
    f0_diff = np.asarray(jart.f(0.0, x, oor=OOR, use_expm1=USE_EXPM1), dtype=float)
    f0_fact = np.asarray(jart.dNdt_factorized(0.0, jart.N_of_x(x), oor=OOR, use_expm1=USE_EXPM1), dtype=float)
    i01 = dict(n_states=int(x.size), n_nonzero_difference_form=int(np.count_nonzero(f0_diff)),
               n_nonzero_factored_form=int(np.count_nonzero(f0_fact)),
               max_abs_difference_form=float(np.max(np.abs(f0_diff))), max_abs_factored_form=float(np.max(np.abs(f0_fact))),
               map_column_v0_all_zero=bool(np.all(fmap[:, j0] == 0.0)), voltage_entry_forced_to_zero_index=j0,
               I_at_zero_bias_all_zero=bool(np.all(np.asarray(jart.i_m(0.0, x, use_expm1=USE_EXPM1)) == 0.0)),
               predicate_exact_zero=bool(np.count_nonzero(f0_diff) == 0 and np.count_nonzero(f0_fact) == 0))

    # ---- S2-I-02: interior sign structure and boundary zeros ------------------------------------------------------
    inner = fov[1:-1]
    pos, neg = v > 0, v < 0
    viol_pos = int(np.sum(~(inner[:, pos] > 0.0)))
    viol_neg = int(np.sum(~(inner[:, neg] < 0.0)))
    raw_top = np.abs(fraw[-1, pos])                       # raw f(v>0, x=1)
    raw_bot = np.abs(fraw[0, neg])                        # raw f(v<0, x=0)
    i02 = dict(n_interior_states=int(inner.shape[0]), n_pos_voltages=int(pos.sum()), n_neg_voltages=int(neg.sum()),
               n_violations_v_pos=viol_pos, n_violations_v_neg=viol_neg,
               min_interior_f_v_pos=float(inner[:, pos].min()), max_interior_f_v_neg=float(inner[:, neg].max()),
               min_abs_interior_f=float(np.min(np.abs(inner[:, pos | neg]))),
               boundary_zero_x1_vpos_after_override=bool(np.all(fov[-1, pos] == 0.0)),
               boundary_zero_x0_vneg_after_override=bool(np.all(fov[0, neg] == 0.0)),
               jart_f_already_zero_x1_vpos=bool(np.all(fmap[-1, pos] == 0.0)),
               jart_f_x0_vneg_exact_zero_without_override=bool(np.all(fmap[0, neg] == 0.0)),
               raw_max_abs_f_x1_vpos=float(raw_top.max()), raw_max_rel_to_row_399_x1_vpos=float(
                   np.max(raw_top / np.abs(fraw[-2, pos]))),
               raw_max_abs_f_x0_vneg=float(raw_bot.max()),
               N_at_x1=float(jart.N_of_x(1.0)), N_at_x0=float(jart.N_of_x(0.0)),
               predicate=bool(viol_pos == 0 and viol_neg == 0 and np.all(fov[-1, pos] == 0.0) and np.all(fov[0, neg] == 0.0)))

    # ---- S2-I-03 ----------------------------------------------------------------------------------------------------
    fa = float(jart.f(-1.0, 1.0, oor=OOR, use_expm1=USE_EXPM1))
    fb = float(jart.f(0.7, 0.0, oor=OOR, use_expm1=USE_EXPM1))
    fc = float(jart.f(-1.0, 1 - 1 / 600, oor=OOR, use_expm1=USE_EXPM1))
    fd = float(jart.f(0.7, 1 / 600, oor=OOR, use_expm1=USE_EXPM1))
    i03 = dict(f_vm_m1p0_x1=fa, f_vm_p0p7_x0=fb, f_vm_m1p0_x_1m1over600=fc, f_vm_p0p7_x_1over600=fd,
               predicate=bool(fa < 0.0 and fb > 0.0))

    # ---- S2-I-10: display range and slices -------------------------------------------------------------------------
    rows = {"0.1": 40, "0.5": 200, "0.9": 360}
    slices = {}
    for key, i in rows.items():
        direct = np.asarray(jart.f(v, float(key), oor=OOR, use_expm1=USE_EXPM1), dtype=float)
        nz = direct != 0.0
        slices[key] = dict(grid_index=i, grid_state=float(x[i]), grid_state_equals_literal=bool(x[i] == float(key)),
                           max_rel_diff_slice_vs_direct=float(np.max(np.abs(fov[i, nz] - direct[nz]) / np.abs(direct[nz]))),
                           min_nonzero_abs=float(np.min(np.abs(direct[nz]))), max_abs=float(np.max(np.abs(direct))))
    nzmap = fov[fov != 0.0]
    i10 = dict(max_abs_f_map=float(np.max(np.abs(nzmap))), min_nonzero_abs_f_map=float(np.min(np.abs(nzmap))),
               vmax=1e10, linthresh=1e-12, slice_display_range=[1e-15, 1e11], slices=slices,
               all_slice_values_in_display_range=bool(all(s["min_nonzero_abs"] >= 1e-15 and s["max_abs"] <= 1e11
                                                          for s in slices.values())),
               predicate_max_below_vmax=bool(np.max(np.abs(nzmap)) < 1e10))

    # ---- S2-V-05 (float64 part): factored vs difference form on the nonzero map points -----------------------------
    fact = np.asarray(jart.dNdt_factorized(-V2, jart.N_of_x(X2), oor=OOR, use_expm1=USE_EXPM1), dtype=float)
    diffN = np.asarray(jart.F_J(-V2, jart.N_of_x(X2), oor=OOR, use_expm1=USE_EXPM1), dtype=float)
    nzm = diffN != 0.0
    relfd = np.abs(fact[nzm] - diffN[nzm]) / np.abs(diffN[nzm])
    k = int(np.argmax(relfd))
    v05 = dict(n_nonzero_points=int(nzm.sum()), max_rel_diff=float(relfd.max()), median_rel_diff=float(np.median(relfd)),
               worst_point=dict(v_m=float(V2[nzm][k]), x=float(X2[nzm][k])),
               zero_pattern_identical=bool(np.array_equal(fact == 0.0, diffN == 0.0)))

    # ---- guards on the map grid (S2-V-08) and voltage-axis masks (S2-N-M1) ---------------------------------------
    ev = jart.evaluate(-V2, jart.N_of_x(X2), oor=OOR, use_expm1=USE_EXPM1)
    guard = dict(grid="v in linspace(-1.2,0.7,761) (zero forced) x x in linspace(0,1,401)",
                 max_abs_gamma=float(np.max(np.abs(ev.gamma))), T_min_K=float(ev.T.min()), T_max_K=float(ev.T.max()),
                 gamma_clip_threshold=0.9999, gamma_clip_inactive=bool(np.max(np.abs(ev.gamma)) < 0.9999),
                 T_floor_inactive=bool(ev.T.min() >= jart.T0), guardlog=log.as_dict())
    maxabs_v = np.max(np.abs(fov), axis=0)
    with np.errstate(divide="ignore"):
        local_time = np.where(maxabs_v > 0, 0.1 / maxabs_v, np.inf)
    mask_band = common.in_band_mask(v)
    mask_subns = local_time < 1e-9

    common.save_npz(common.ARR_DIR / "jdyn_map.npz", voltage=v, map_x=x, map_rate=fov, map_rate_raw=fraw,
                    map_rate_jartf=fmap, band_mask_voltage=mask_band, rapid_local_time_s=local_time,
                    subns_mask_voltage=mask_subns)
    common.save_npz(FIG_DYN / "panel_a_rate_map.npz", voltage_V=v, state_x=x, rate_per_s=fov,
                    in_fitted_band_voltage=mask_band, subns_rapid_mask_voltage=mask_subns, local_time_0p1_over_maxf_s=local_time)
    common.save_npz(FIG_DYN / "panel_b_slices.npz", voltage_V=v, fv_x0p1=fov[40], fv_x0p5=fov[200], fv_x0p9=fov[360],
                    abs_fv_x0p1=np.abs(fov[40]), abs_fv_x0p5=np.abs(fov[200]), abs_fv_x0p9=np.abs(fov[360]),
                    in_fitted_band_voltage=mask_band, subns_rapid_mask_voltage=mask_subns)
    bands = [common.band_record("jdyn_map_grid", v.min(), v.max(), rows=["S2-R-JDYN"],
                                claims=["S2-I-01", "S2-I-02", "S2-I-03", "S2-I-10"],
                                frac_in_band=float(mask_band.mean()),
                                note="isolated device on the 761-voltage axis; fraction = share of axis voltages in band")]
    out = dict(task="jdyn_map", wall_s=tm(), I01=i01, I02=i02, I03=i03, I10=i10, V05_float=v05, guard_map=guard,
               masks=dict(n_in_band=int(mask_band.sum()), n_subns=int(mask_subns.sum()),
                          subns_definition="0.1/max_x|f(v,x)| < 1 ns (rapid-motion screen, claims_section02.md 11)"),
               arrays=["arrays/jdyn_map.npz", "fig/FIG-S2-DYN/panel_a_rate_map.npz", "fig/FIG-S2-DYN/panel_b_slices.npz"],
               bands=bands)
    common.write_json(common.part_path("jdyn_map"), out)
    return out


# =============================================================================================
# helpers for flights
# =============================================================================================
SET_V = (0.45, 0.55, 0.7)
RESET_V = (-0.8, -1.0, -1.2)
SET_TARGETS = (0.5, 0.7, 0.9)
RESET_TARGETS = (0.5, 0.3, 0.1)


def flight(v, xa, xb, npan=64, rtol=common.QUAD_RTOL):
    return quad.flight_x(v, xa, xb, n_panels=npan, rtol=rtol)["value"]


def eff_amplitude(sign: int, xa: float, xb: float, taus, lo: float, hi: float, npan: int = 64) -> dict:
    """a_eff: root in a of log(t_f(sign*a; xa->xb)/tau) (Chandrupatla, vectorised over tau)."""
    taus = np.asarray(taus, dtype=float)

    def g(a, tau):
        return np.log(quad.flight_x(sign * a, xa, xb, n_panels=npan)["value"] / tau)

    glo, ghi = g(np.full(taus.shape, lo), taus), g(np.full(taus.shape, hi), taus)
    bracketed = (glo > 0) & (ghi < 0)
    res = np.full(taus.shape, np.nan)
    nit = None
    if bracketed.any():
        r = elementwise.find_root(g, (np.full(int(bracketed.sum()), lo), np.full(int(bracketed.sum()), hi)),
                                  args=(taus[bracketed],), tolerances=dict(xatol=1e-15, xrtol=0.0, fatol=0.0, frtol=0.0))
        res[bracketed] = r.x
        nit = np.asarray(r.nit).tolist()
    return dict(a=res, bracketed=bracketed, g_lo=glo, g_hi=ghi, nit=nit, domain=[lo, hi])


def bdf_crossings(v: float, x0: float, targets, rtol=common.ODE_RTOL) -> dict:
    fl = ScalarFlow(Circuit("iso", U=float(v)))
    r = odes.crossing_times(fl, x0, list(targets), rtol=rtol)
    r["stats"] = fl.stats.as_dict()
    return r


# =============================================================================================
# jdyn_traj_<j>: one of the six trajectories per command
# =============================================================================================
TRAJ = [("set", v, X_I, 0.9, SET_TARGETS) for v in SET_V] + [("reset", v, 0.9, 0.1, RESET_TARGETS) for v in RESET_V]
LOOSE_RTOL = 1e-11          # comparison run (family limit); the primary run uses the tightest rtol that BDF completes


def task_traj(j: int) -> dict:
    tm = common.Timer()
    kind, v, x0, xf, targets = TRAJ[j]
    tq = {f"{z:g}": float(flight(v, x0, z)) for z in targets}
    tq128 = {f"{z:g}": float(flight(v, x0, z, npan=128, rtol=common.QUAD_RTOL / 10)) for z in targets}
    tN = {f"{z:g}": float(quad.flight_N(v, x0, z)["value"]) for z in targets}
    bd = bdf_crossings(v, x0, targets)
    bd10 = bdf_crossings(v, x0, targets, rtol=LOOSE_RTOL)
    dtx = odes.dtdx(ScalarFlow(Circuit("iso", U=float(v))), x0, xf)
    tb = {f"{z:g}": float(t) for z, t in zip(targets, bd["times"])}
    tb10 = {f"{z:g}": float(t) for z, t in zip(targets, bd10["times"])}
    xgrid = np.linspace(x0, xf, 60001)
    ck = quad.clock_on_grid(v, xgrid)
    idx = np.unique(np.round(np.linspace(0, 60000, 103)[1:-1]).astype(int))
    direct = flight(np.full(idx.size, v), x0, xgrid[idx])
    relck = np.abs(ck["t"][idx] - direct) / direct
    key = f"{kind}_{SET_V.index(v) if kind == 'set' else RESET_V.index(v)}"
    common.save_npz(common.ARR_DIR / f"jdyn_traj_{key}.npz", x=xgrid, t=ck["t"], sample_index=idx,
                    sample_t_direct=direct)
    rec = dict(task=f"jdyn_traj_{j}", key=key, kind=kind, v_m=v, x_i=x0, x_f=xf, target_times_quad_x=tq,
               target_times_quad_x_refined=tq128, target_times_quad_N=tN, target_times_bdf=tb,
               target_times_bdf_loose=tb10, terminal_time_quad_x=tq[f"{xf:g}"], terminal_time_dtdx_bdf=dtx["t"],
               clock_endpoint=float(ck["t"][-1]), clock_level_change_max_rel=ck["max_rel_level_change"],
               clock_endpoint_rel_vs_quad=float(abs(ck["t"][-1] - tq[f"{xf:g}"]) / tq[f"{xf:g}"]),
               clock_101_samples_max_rel_vs_direct=float(relck.max()),
               max_rel_x_vs_N=max(abs(tq[k] - tN[k]) / tq[k] for k in tq),
               max_rel_quad_vs_bdf=max(abs(tq[k] - tb[k]) / tq[k] for k in tq),
               max_rel_quad_vs_dtdx=float(abs(tq[f"{xf:g}"] - dtx["t"]) / tq[f"{xf:g}"]),
               max_rel_quad_refine=max(abs(tq[k] - tq128[k]) / tq[k] for k in tq),
               max_rel_bdf_vs_loose=max(abs(tb[k] - tb10[k]) / tb[k] for k in tb),
               bdf_nsteps=bd["nsteps"], bdf_nfev=bd["nfev"], bdf_rtol_used=bd["rtol_used"],
               bdf_loose_rtol_used=bd10["rtol_used"], bdf_rtol_failed=bd["rtol_tried_failed"],
               bdf_loose_rtol_failed=bd10["rtol_tried_failed"],
               positive=bool(all(t > 0 for t in tq.values())),
               arrays=[f"arrays/jdyn_traj_{key}.npz"],
               bands=[common.band_record(f"traj_{kind}_{v:g}", v, v, rows=["S2-R-JDYN"],
                                         claims=["S2-I-04", "S2-I-05", "S2-I-08", "S2-V-04"])])
    rec["wall_s"] = tm()
    common.write_json(common.part_path(f"jdyn_traj_{j}"), rec)
    return rec


def write_traj_figs() -> list:
    """FIG-S2-DYN (c), (d) from the six trajectory arrays (called by assemble)."""
    out = []
    for kind, vols, panel in (("set", SET_V, "panel_c_set_trajectories"), ("reset", RESET_V, "panel_d_reset_trajectories")):
        arrs = {}
        for j in range(3):
            p = common.ARR_DIR / f"jdyn_traj_{kind}_{j}.npz"
            if p.exists():
                d = np.load(p)
                arrs[f"{kind}_{j}_t_s"] = d["t"]
                arrs[f"{kind}_{j}_x"] = d["x"]
        arrs[f"{kind}_voltages_V"] = np.array(vols)
        common.save_npz(FIG_DYN / f"{panel}.npz", **arrs)
        out.append(f"fig/FIG-S2-DYN/{panel}.npz")
    return out


# =============================================================================================
# jdyn_amp: S2-I-09 effective amplitudes
# =============================================================================================
def task_amp() -> dict:
    tm = common.Timer()
    taus = (1e-3, 0.1, 10.0)
    ea_set = eff_amplitude(+1, X_I, 0.9, taus, 0.3, 0.7)
    ea_res = eff_amplitude(-1, 0.9, 0.1, taus, 0.6, 1.2)
    ea_set128 = eff_amplitude(+1, X_I, 0.9, taus, 0.3, 0.7, npan=128)
    ea_res128 = eff_amplitude(-1, 0.9, 0.1, taus, 0.6, 1.2, npan=128)
    verify, bands = [], []
    for sign, ea, x0, xf in ((+1, ea_set, X_I, 0.9), (-1, ea_res, 0.9, 0.1)):
        for a, tau in zip(ea["a"], taus):
            bd = bdf_crossings(sign * a, x0, [xf])
            verify.append(dict(v_m=float(sign * a), tau=tau, bdf_arrival=float(bd["times"][0]), rtol_used=bd["rtol_used"],
                               rel_dev_from_tau=float(abs(bd["times"][0] - tau) / tau)))
            bands.append(common.band_record(f"a_eff_{'set' if sign > 0 else 'reset'}_tau{tau:g}", sign * a, sign * a,
                                            rows=["S2-R-JDYN"], claims=["S2-I-09"]))
    out = dict(task="jdyn_amp", taus_s=list(taus), set_a_eff_V=ea_set["a"].tolist(),
               reset_a_eff_magnitude_V=ea_res["a"].tolist(), set_domain=ea_set["domain"], reset_domain=ea_res["domain"],
               set_bracketed=ea_set["bracketed"].tolist(), reset_bracketed=ea_res["bracketed"].tolist(),
               set_a_eff_panels128=ea_set128["a"].tolist(), reset_a_eff_panels128=ea_res128["a"].tolist(),
               max_abs_change_panels128=float(max(np.max(np.abs(ea_set["a"] - ea_set128["a"])),
                                                  np.max(np.abs(ea_res["a"] - ea_res128["a"])))),
               chandrupatla_iterations=dict(set=ea_set["nit"], reset=ea_res["nit"]),
               bdf_verification=verify, max_rel_bdf_arrival_vs_tau=max(r["rel_dev_from_tau"] for r in verify),
               in_band_set=[bool(common.in_band_mask(a)) for a in ea_set["a"]],
               in_band_reset=[bool(common.in_band_mask(-a)) for a in ea_res["a"]], bands=bands)
    out["wall_s"] = tm()
    common.write_json(common.part_path("jdyn_amp"), out)
    return out


# =============================================================================================
# jdyn_timing: timing curves (S2-V-02, -03; FIG-S2-DYN e, f)
# =============================================================================================
def task_timing() -> dict:
    tm = common.Timer()
    amp = common.read_json(common.part_path("jdyn_amp")) if common.part_path("jdyn_amp").exists() else None
    aS = np.linspace(0.3, 0.7, 81)
    aR = np.linspace(0.6, 1.2, 81)
    vS = np.repeat(aS[None, :], 3, axis=0)
    vR = np.repeat(-aR[None, :], 3, axis=0)
    zS = np.array(SET_TARGETS)[:, None] * np.ones((1, 81))
    zR = np.array(RESET_TARGETS)[:, None] * np.ones((1, 81))
    tS = quad.flight_x(vS, X_I, zS)["value"]
    tR = quad.flight_x(vR, 0.9, zR)["value"]
    tSN = quad.flight_N(vS, X_I, zS, n_panels=256)["value"]
    tRN = quad.flight_N(vR, 0.9, zR, n_panels=256)["value"]
    tS2 = quad.flight_x(vS, X_I, zS, n_panels=128, rtol=common.QUAD_RTOL / 10)["value"]
    tR2 = quad.flight_x(vR, 0.9, zR, n_panels=128, rtol=common.QUAD_RTOL / 10)["value"]
    relN = float(max(np.max(np.abs(tS - tSN) / tS), np.max(np.abs(tR - tRN) / tR)))
    rel2 = float(max(np.max(np.abs(tS - tS2) / tS), np.max(np.abs(tR - tR2) / tR)))
    mono = bool(np.all(np.diff(tS, axis=1) < 0) and np.all(np.diff(tR, axis=1) < 0))
    common.save_npz(common.ARR_DIR / "jdyn_timing_curves.npz", set_timing_amplitude=aS, reset_timing_amplitude=aR,
                    set_timing=tS, reset_timing=tR, set_timing_N=tSN, reset_timing_N=tRN,
                    set_targets=np.array(SET_TARGETS), reset_targets=np.array(RESET_TARGETS))
    eaS = np.array(amp["set_a_eff_V"]) if amp else np.full(3, np.nan)
    eaR = np.array(amp["reset_a_eff_magnitude_V"]) if amp else np.full(3, np.nan)
    common.save_npz(FIG_DYN / "panel_e_set_arrival.npz", amplitude_V=aS, t_target_0p5_s=tS[0], t_target_0p7_s=tS[1],
                    t_target_0p9_s=tS[2], a_eff_V=eaS, a_eff_tau_s=np.array([1e-3, 0.1, 10.0]),
                    in_fitted_band=common.in_band_mask(aS), subns_flight_mask_target0p9=tS[2] < 1e-9)
    common.save_npz(FIG_DYN / "panel_f_reset_arrival.npz", amplitude_magnitude_V=aR, t_target_0p5_s=tR[0],
                    t_target_0p3_s=tR[1], t_target_0p1_s=tR[2], a_eff_magnitude_V=eaR,
                    a_eff_tau_s=np.array([1e-3, 0.1, 10.0]), in_fitted_band=common.in_band_mask(-aR),
                    subns_flight_mask_target0p1=tR[2] < 1e-9)
    out = dict(task="jdyn_timing",
               V02=dict(n_entries=int(tS.size + tR.size), set_amplitudes=[0.3, 0.7, 81], reset_magnitudes=[0.6, 1.2, 81],
                        set_targets=list(SET_TARGETS), reset_targets=list(RESET_TARGETS),
                        all_finite_positive=bool(np.all(tS > 0) and np.all(tR > 0)),
                        monotone_decreasing_in_amplitude=mono, min_time_s=float(min(tS.min(), tR.min())),
                        max_time_s=float(max(tS.max(), tR.max()))),
               V03=dict(n_entries=int(tS.size + tR.size), max_rel_x_vs_N_coordinate=relN,
                        max_rel_panels64_vs_128_rtol_div10=rel2, gate_rel=1e-8),
               arrays=["arrays/jdyn_timing_curves.npz", "fig/FIG-S2-DYN/panel_e_set_arrival.npz",
                       "fig/FIG-S2-DYN/panel_f_reset_arrival.npz"],
               bands=[common.band_record("timing_set_0.3_0.7", 0.3, 0.7, rows=["S2-R-METH"], claims=["S2-V-02", "S2-V-03"],
                                         frac_in_band=float(common.in_band_mask(aS).mean())),
                      common.band_record("timing_reset_0.6_1.2", -1.2, -0.6, rows=["S2-R-METH"],
                                         claims=["S2-V-02", "S2-V-03"],
                                         frac_in_band=float(common.in_band_mask(-aR).mean()))])
    out["wall_s"] = tm()
    common.write_json(common.part_path("jdyn_timing"), out)
    return out


# =============================================================================================
# jdyn_misc: S2-I-05..07 at +0.7 V, S2-I-11, S2-I-14
# =============================================================================================
def task_misc() -> dict:
    tm = common.Timer()
    out = dict(task="jdyn_misc")
    t19 = flight(0.7, 0.1, 0.9)
    t19N = quad.flight_N(0.7, 0.1, 0.9)["value"]
    t57 = flight(0.7, 0.5, 0.7)
    t57N = quad.flight_N(0.7, 0.5, 0.7)["value"]
    t57r = flight(0.7, 0.5, 0.7, npan=128, rtol=common.QUAD_RTOL / 10)
    t28 = flight(0.7, 0.2, 0.8)
    t35 = flight(0.7, 0.3, 0.5)
    t17 = flight(0.7, 0.1, 0.7)
    t15 = flight(0.7, 0.1, 0.5)
    out["I05"] = dict(t_f_quad_x=float(t19), t_f_quad_N=float(t19N))
    out["I06"] = dict(t_f_quad_x=float(t57), t_f_quad_N=float(t57N), t_f_quad_x_refined=float(t57r),
                      difference_of_flights_from_0p1=float(t17 - t15))
    out["I07"] = dict(t_0p2_0p8=float(t28), t_0p1_0p9=float(t19), ratio=float(t28 / t19), threshold=0.02,
                      predicate=bool(t28 / t19 < 0.02), t_0p3_0p5=float(t35))

    # ---- S2-I-11: approach to x = 1 ---------------------------------------------------------------------------------
    eps_list = (1e-2, 1e-4, 1e-6, 1e-8)
    t_tail = [float(quad.flight_s(0.7, 0.9, 1.0 - e)["value"]) for e in eps_list]
    t_tail_x = [float(flight(0.7, 0.9, 1.0 - e, npan=256)) for e in eps_list[:2]]
    x_term = common.X_TERM
    s_term = -math.log1p(-x_term)
    st_s = jart.GuardLog()

    def Fs(s):
        xx = -math.expm1(-s)
        return float(jart.f(0.7, xx, oor=OOR, use_expm1=USE_EXPM1, log=st_s)) / math.exp(-s)
    cs = odes.crossing_times(Fs, -math.log1p(-X_I), [s_term])
    cs10 = odes.crossing_times(Fs, -math.log1p(-X_I), [s_term], rtol=LOOSE_RTOL)
    flx = ScalarFlow(Circuit("iso", U=0.7))
    cx = odes.crossing_times(flx, X_I, [x_term], record_path=True)
    t_quad_total = float(t19 + quad.flight_s(0.7, 0.9, x_term)["value"])
    t_quad_s_total = float(quad.flight_s(0.7, X_I, x_term, n_panels=128)["value"])
    out["I11"] = dict(eps=list(eps_list), t_0p9_to_1meps_s_quad=t_tail, t_0p9_to_1meps_x_quad=t_tail_x,
                      monotone_increasing=bool(np.all(np.diff(t_tail) > 0)), increments=list(np.diff(t_tail)),
                      x_term=x_term, t_end_ode_s_variable=float(cs["times"][0]),
                      t_end_ode_s_variable_loose=float(cs10["times"][0]), rtol_used_s=cs["rtol_used"],
                      rtol_used_s_loose=cs10["rtol_used"], t_end_ode_x_variable=float(cx["times"][0]),
                      rtol_used_x=cx["rtol_used"], remainder_method_x=cx["remainder_methods"],
                      t_end_quad_x_plus_s=t_quad_total, t_end_quad_s_only=t_quad_s_total,
                      rel_ode_s_vs_quad=float(abs(cs["times"][0] - t_quad_total) / t_quad_total),
                      rel_ode_x_vs_quad=float(abs(cx["times"][0] - t_quad_total) / t_quad_total),
                      rel_quad_routes=float(abs(t_quad_s_total - t_quad_total) / t_quad_total),
                      ode_s_guard=st_s.as_dict())
    out["V08_isolated_run"] = dict(run="isolated +0.7 V, x' = f in x, BDF, terminal x = 0.99999999",
                                   n_rhs_trial_states_outside_0_1=flx.stats.n_x_outside_01,
                                   evaluated_state_range=[flx.stats.x_min_eval, flx.stats.x_max_eval],
                                   accepted_state_range=[float(np.min(cx["path_x"])), float(np.max(cx["path_x"]))],
                                   accepted_states_within_0_1=bool(np.min(cx["path_x"]) >= 0 and np.max(cx["path_x"]) <= 1),
                                   s_variable_run_terminal_time=float(cs["times"][0]),
                                   x_variable_run_terminal_time=float(cx["times"][0]),
                                   rel_x_vs_s_variable=float(abs(cx["times"][0] - cs["times"][0]) / cs["times"][0]),
                                   n_rhs_calls=flx.n_calls)

    # ---- S2-I-14: peak rate at +0.7 V -------------------------------------------------------------------------------
    xs = np.linspace(0.001, 0.999, 99801)
    fr = np.asarray(jart.f(0.7, xs, oor=OOR, use_expm1=USE_EXPM1))
    k = int(np.argmax(fr))
    h = 1e-6

    def dfd(xx):
        return (np.asarray(jart.f(0.7, xx + h, oor=OOR, use_expm1=USE_EXPM1))
                - np.asarray(jart.f(0.7, xx - h, oor=OOR, use_expm1=USE_EXPM1))) / (2 * h)
    r = elementwise.find_root(dfd, (xs[k - 1], xs[k + 1]), tolerances=dict(xatol=1e-13, xrtol=0, fatol=0, frtol=0))
    xpk = float(r.x)
    fpk = float(jart.f(0.7, xpk, oor=OOR, use_expm1=USE_EXPM1))
    mpd = _mp_dfdx(0.7, xpk)
    t_peak = 0.8 / fpk
    out["I14"] = dict(peak_state_x=xpk, peak_rate_per_s=fpk, grid_argmax_x=float(xs[k]), grid_max_rate=float(fr[k]),
                      t_crossing_at_peak_speed_s=t_peak, flight_0p1_0p9_s=float(t19), ratio=float(t19 / t_peak),
                      threshold=1e3, predicate=bool(t19 / t_peak > 1e3), mp50_dfdx_at_peak=mpd,
                      peak_locator="grid argmax (99801 states) + Chandrupatla root of a central-difference df/dx (h=1e-6)")
    out["bands"] = [common.band_record("iso_0.7_misc", 0.7, 0.7, rows=["S2-R-JDYN"],
                                       claims=["S2-I-05", "S2-I-06", "S2-I-07", "S2-I-11", "S2-I-14"])]
    out["wall_s"] = tm()
    common.write_json(common.part_path("jdyn_misc"), out)
    return out

def _mp_dfdx(vm: float, x0: float, dps: int = 50) -> dict:
    """50-digit d f/dx at (vm, x0) from jart_mpmath (rate peak check); f = dNdt/(N ln 2500), N = 0.008 e^{x ln 2500}."""
    import mpmath as mp
    from partii_models import jart_mpmath
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        lr = mp.log(mp.mpf(20) / mp.mpf("0.008"))

        def fx(xx):
            N = mp.mpf("0.008") * mp.exp(xx * lr)
            return jart_mpmath.evaluate_mp(-vm, N)["dNdt_raw"] / (N * lr)
        d1 = mp.diff(fx, mp.mpf(x0))
        d2 = mp.diff(fx, mp.mpf(x0), 2)
        f0 = fx(mp.mpf(x0))
        return dict(f=float(f0), dfdx=float(d1), d2fdx2=float(d2),
                    peak_offset_estimate=float(-d1 / d2), rel_rate_deficit_estimate=float(d1 ** 2 / (2 * abs(d2) * f0)))
    finally:
        mp.mp.dps = old


# =============================================================================================
# S2-N-M1
# =============================================================================================
def task_m1() -> dict:
    tm = common.Timer()
    out = dict(task="m1")
    taus = (1e-8, 1e-6, 1e-4)
    ea_set = eff_amplitude(+1, X_I, 0.9, taus, 0.3, 2.0)
    ea_res = eff_amplitude(-1, 0.9, 0.1, taus, 0.6, 2.0)
    ea_set2 = eff_amplitude(+1, X_I, 0.9, taus, 0.3, 2.0, npan=128)
    ea_res2 = eff_amplitude(-1, 0.9, 0.1, taus, 0.6, 2.0, npan=128)
    verify = []
    bands = []
    for sign, ea, x0, xf in ((+1, ea_set, X_I, 0.9), (-1, ea_res, 0.9, 0.1)):
        for a, tau in zip(ea["a"], taus):
            if not np.isfinite(a):
                continue
            bd = bdf_crossings(sign * a, x0, [xf])
            verify.append(dict(v_m=float(sign * a), tau=tau, bdf_arrival=float(bd["times"][0]),
                               rel_dev_from_tau=float(abs(bd["times"][0] - tau) / tau)))
            bands.append(common.band_record(f"m1_a_eff_{'set' if sign > 0 else 'reset'}_tau{tau:g}", sign * a, sign * a,
                                            rows=["S2-N-M1"], claims=["S2-N-M1"]))
    # band-edge and intermediate durations (flights 0.1->0.9 SET, 0.9->0.1 RESET)
    set_levels = (0.6, 0.7, 0.8, 1.0, 1.1)
    res_levels = (0.9, 1.0, 1.1, 1.2)
    dS = {f"{a:g}": float(flight(a, X_I, 0.9)) for a in set_levels}
    dR = {f"{a:g}": float(flight(-a, 0.9, 0.1)) for a in res_levels}
    dSN = {f"{a:g}": float(quad.flight_N(a, X_I, 0.9)["value"]) for a in set_levels}
    dRN = {f"{a:g}": float(quad.flight_N(-a, 0.9, 0.1)["value"]) for a in res_levels}
    # guard statistics at the highest amplitudes (extrapolation beyond the Section 2 grid)
    gl = jart.GuardLog()
    xx = np.linspace(0, 1, 401)
    for vv in (2.0, -2.0):
        jart.f(vv, xx, oor=OOR, use_expm1=USE_EXPM1, log=gl)
    # extended timing curves and masks
    aS = np.round(np.linspace(0.3, 1.1, 161), 12)
    aR = np.round(np.linspace(0.6, 2.0, 141), 12)
    tS = np.stack([quad.flight_x(aS, X_I, z)["value"] for z in SET_TARGETS])
    tR = np.stack([quad.flight_x(-aR, 0.9, z)["value"] for z in RESET_TARGETS])
    common.save_npz(FIG_DYN / "panel_ef_M1_extended_arrival.npz", set_amplitude_V=aS, set_t_target_0p5_s=tS[0],
                    set_t_target_0p7_s=tS[1], set_t_target_0p9_s=tS[2], set_in_fitted_band=common.in_band_mask(aS),
                    set_subns_flight_mask=tS < 1e-9, reset_amplitude_magnitude_V=aR, reset_t_target_0p5_s=tR[0],
                    reset_t_target_0p3_s=tR[1], reset_t_target_0p1_s=tR[2], reset_in_fitted_band=common.in_band_mask(-aR),
                    reset_subns_flight_mask=tR < 1e-9, m1_tau_s=np.array(taus), m1_set_a_eff_V=ea_set["a"],
                    m1_reset_a_eff_magnitude_V=ea_res["a"])
    common.save_npz(common.ARR_DIR / "m1_extended_timing.npz", set_amplitude=aS, reset_amplitude=aR, set_timing=tS,
                    reset_timing=tR)
    out["a_eff"] = dict(taus_s=list(taus), set_a_eff_V=ea_set["a"].tolist(), reset_a_eff_magnitude_V=ea_res["a"].tolist(),
                        set_domain=ea_set["domain"], reset_domain=ea_res["domain"],
                        set_bracketed=ea_set["bracketed"].tolist(), reset_bracketed=ea_res["bracketed"].tolist(),
                        set_a_eff_panels128=ea_set2["a"].tolist(), reset_a_eff_panels128=ea_res2["a"].tolist(),
                        bdf_verification=verify,
                        set_in_fitted_band=[bool(common.in_band_mask(a)) for a in ea_set["a"]],
                        reset_in_fitted_band=[bool(common.in_band_mask(-a)) for a in ea_res["a"]])
    out["band_edge_durations"] = dict(
        set_flight_0p1_to_0p9_s=dS, reset_flight_0p9_to_0p1_s=dR, set_flight_N_route=dSN, reset_flight_N_route=dRN,
        set_band_edges_V=[0.6, 1.1], reset_band_edges_magnitude_V=[0.9, 1.2],
        set_band_duration_range_s=[dS["1.1"], dS["0.6"]], reset_band_duration_range_s=[dR["1.2"], dR["0.9"]],
        set_band_requires_duration_at_most_s=dS["0.6"], reset_band_requires_duration_at_least_s=dR["1.2"],
        single_duration_inside_both_bands=bool(max(dS["1.1"], dR["1.2"]) <= min(dS["0.6"], dR["0.9"])))
    out["guard_at_2V"] = gl.as_dict()
    out["masks"] = dict(
        definition_band="|v_m| inside SET [0.6,1.1] V (v_m>0) or RESET [-1.2,-0.9] V (v_m<0), DEC-VOLT-CONV",
        definition_subns="flight time < 1 ns (timing curves) or 0.1/max_x|f| < 1 ns (rate-map voltage axis)",
        panels={"FIG-S2-DYN a,b": "fig/FIG-S2-DYN/panel_a_rate_map.npz, panel_b_slices.npz (in_fitted_band_voltage, subns_rapid_mask_voltage)",
                "FIG-S2-DYN e,f": "fig/FIG-S2-DYN/panel_e_set_arrival.npz, panel_f_reset_arrival.npz (in_fitted_band, subns_flight_mask)",
                "FIG-S2-DYN e,f extended (M1)": "fig/FIG-S2-DYN/panel_ef_M1_extended_arrival.npz",
                "FIG-S2-PHYS b (same 761-voltage axis)": "arrays/jdyn_map.npz band_mask_voltage, subns_mask_voltage",
                "FIG-S2-SETTLE a (v_m along x)": "fig/FIG-S2-SETTLE/panel_a_rate_profiles.npz (in_fitted_band_*)"})
    out["bands"] = bands
    out["wall_s"] = tm()
    out["arrays"] = ["fig/FIG-S2-DYN/panel_ef_M1_extended_arrival.npz", "arrays/m1_extended_timing.npz"]
    common.write_json(common.part_path("m1"), out)
    return out
