"""Rows S2-R-SETNOM, S2-R-SETSWP (and the data of S2-N-M9): operational settling of the loaded SET flows.

Definitions (claims_section02.md 5.3): eps_f = delta_x/tau_obs; x_s = inf{a in [x_i,1] : sup_{z in [a,1]} F(z) <= eps_f}
(last crossing from above; x_s = x_i if F <= eps_f everywhere); access time t_s = time from x_i to x_s; window
increment from x over tau: Delta with x(tau) = x + Delta.

Blind family (claims_section02.md 7.3 / claim method_blind): x_s by a backward scan of F from x = 1-1e-9 on the
spec 5.3 grid (4001 states; 8001 for the refinement check) and Chandrupatla refinement of F(x) = eps_f; access time by
ODE integration with the event at x = x_s (BDF stepper + dt/dx remainder, no interpolant, no Brent), cross-checked by
dt/dx = 1/F integrated by BDF from x_i to x_s and by tanh-sinh quadrature; window increments by BDF integration of
Delta' = F(x_start + Delta) with rtol 1e-12, atol 1e-17.  Operating points: opsolve (Newton with analytic dI/dv +
Chandrupatla).  Every JART evaluation uses use_expm1=True, oor='legacy_zero' (A01).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import elementwise

from . import common, odes, quad
from .common import X_I, DELTA_X, U_WRITE
from .opsolve import Circuit, OpStats, ScalarFlow, profile, solve_op
from partii_models import jart, mosfet

FIG = common.FIG_DIR / "FIG-S2-SETTLE"
TAIL_END = 1.0 - 1e-9


def clock_grid(points: int = 4001, x_i: float = X_I) -> np.ndarray:
    """Spec 5.3 grid: 3/4 of the intervals uniform on [x_i, 0.99], the rest geometric in the distance to 1."""
    interior_intervals = int(round((points - 1) * 0.75))
    interior = np.linspace(x_i, 0.99, interior_intervals + 1)
    tail = 1.0 - np.geomspace(0.01, 1e-9, points - interior_intervals)
    return np.concatenate([interior, tail[1:]])


def is_cutoff(c: Circuit) -> bool:
    return c.kind == "T" and c.vg <= c.vth


# ---------------------------------------------------------------------------------------------
# settling states
# ---------------------------------------------------------------------------------------------
def settling_states(c: Circuit, grid: np.ndarray, F: np.ndarray, eps_list, stats: OpStats | None = None) -> list:
    """x_s for each eps in eps_list from the profile F on grid (backward scan + Chandrupatla on F - eps)."""
    eps_arr = np.asarray(eps_list, dtype=float)
    res = [None] * eps_arr.size
    brackets = []
    for k, eps in enumerate(eps_arr):
        above = np.nonzero(F > eps)[0]
        if above.size == 0:
            res[k] = dict(eps=float(eps), x_s=X_I, qualified_at_start=True, j=None)
            continue
        j = int(above[-1])
        lo = float(grid[j])
        hi = float(grid[j + 1]) if j + 1 < grid.size else 1.0
        brackets.append((k, j, lo, hi, float(eps)))
    if brackets:
        ks = [b[0] for b in brackets]
        lo = np.array([b[2] for b in brackets])
        hi = np.array([b[3] for b in brackets])
        ee = np.array([b[4] for b in brackets])

        def g(x, e):
            return (profile(c, x, stats=stats)["F"] - np.reshape(e, -1)).reshape(np.shape(x))
        r = elementwise.find_root(g, (lo, hi), args=(ee,), tolerances=dict(xatol=1e-15, xrtol=0.0, fatol=0.0, frtol=0.0))
        xs = np.atleast_1d(r.x)
        nit = np.atleast_1d(r.nit)
        for i, k in enumerate(ks):
            res[k] = dict(eps=float(ee[i]), x_s=float(xs[i]), qualified_at_start=False, j=brackets[i][1],
                          bracket=[float(lo[i]), float(hi[i])], chandrupatla_nit=int(nit[i]))
    return res


def settling_checks(c: Circuit, rec: dict, stats: OpStats | None = None) -> dict:
    """Predicate numbers at x_s: F(x_s)/eps - 1, sup over 1001 tail samples / eps, F(x_s - 1e-4) / eps."""
    eps, xs = rec["eps"], rec["x_s"]
    tail = np.linspace(xs, TAIL_END, 1001)
    pt = profile(c, tail, stats=stats)
    out = dict(tail_sup_over_eps=float(np.max(pt["F"]) / eps), tail_n=1001,
               tail_ok=bool(np.max(pt["F"]) <= eps * (1 + 1e-7)))
    if not rec["qualified_at_start"]:
        p = profile(c, np.array([xs, xs - 1e-4]), stats=stats)
        out.update(F_at_xs_over_eps_minus_1=float(p["F"][0] / eps - 1.0), F_at_xs_minus_1e4_over_eps=float(p["F"][1] / eps),
                   vm_at_xs=float(p["vm"][0]), I_at_xs=float(p["I"][0]), d_at_xs=float(p["d"][0]))
    else:
        p = profile(c, np.array([xs]), stats=stats)
        out.update(F_at_xi_over_eps=float(p["F"][0] / eps), vm_at_xs=float(p["vm"][0]), I_at_xs=float(p["I"][0]),
                   d_at_xs=float(p["d"][0]))
    if c.kind == "T":
        out["region_at_xs"] = str(mosfet.region(c.vg, out["d_at_xs"], c.vth))
        out["saturated_at_xs"] = bool(out["d_at_xs"] >= c.vg - c.vth) if c.vg > c.vth else False
    return out


# ---------------------------------------------------------------------------------------------
# access times (three routes) and windows
# ---------------------------------------------------------------------------------------------
def access_times(c: Circuit, x_targets, do_dtdx: bool = True, do_quad: bool = True) -> dict:
    """t_s(x_s) for an increasing list of x_s (> x_i): BDF event route, dt/dx route, tanh-sinh route."""
    xt = [float(z) for z in x_targets]
    out = dict(targets=xt)
    if is_cutoff(c) or len(xt) == 0:
        out.update(t_event=[0.0] * len(xt), t_dtdx=[0.0] * len(xt), t_quad=[0.0] * len(xt))
        return out
    order = np.argsort(xt)
    xs_sorted = [xt[i] for i in order]
    fl = ScalarFlow(c)
    tm = common.Timer()
    cr = odes.crossing_times(fl, X_I, xs_sorted)
    t_ev = np.empty(len(xt))
    t_ev[order] = cr["times"]
    out.update(t_event=t_ev.tolist(), event_bdf_steps=cr["nsteps"], event_nfev=cr["nfev"], event_rtol_used=cr["rtol_used"],
               event_rtol_failed=cr["rtol_tried_failed"], event_remainder_methods=sorted(set(cr["remainder_methods"])),
               event_wall_s=tm(), event_flow_stats=fl.stats.as_dict())
    if do_dtdx:
        tm = common.Timer()
        fl2 = ScalarFlow(c)
        t_acc, x_prev, tl = 0.0, X_I, []
        for z in xs_sorted:
            r = odes.dtdx(fl2, x_prev, z, t0=t_acc)
            t_acc += r["t"]
            x_prev = z
            tl.append(t_acc)
        t_dx = np.empty(len(xt))
        t_dx[order] = tl
        out.update(t_dtdx=t_dx.tolist(), dtdx_wall_s=tm())
    if do_quad:
        tm = common.Timer()
        q = quad.loaded_clock(c, X_I, np.array(xt), n_panels=32)
        out.update(t_quad=np.atleast_1d(q["value"]).tolist(), quad_level=q["level"], quad_rel_change=q["rel_change"],
                   quad_wall_s=tm())
    return out


def window(c: Circuit, x_start: float, tau: float, fractions=None, rtol: float = common.ODE_RTOL) -> dict:
    fl = ScalarFlow(c)
    r = odes.increment(fl, x_start, tau, fractions=fractions, rtol=rtol)
    r["flow_stats"] = fl.stats.as_dict()
    return r


# ---------------------------------------------------------------------------------------------
# one circuit, several observation intervals (used by the nominal tasks and the sweeps)
# ---------------------------------------------------------------------------------------------
def settle_circuit(c: Circuit, taus, refine: bool = False, do_dtdx: bool = True, windows: bool = True) -> dict:
    tm = common.Timer()
    stats = OpStats()
    grid = clock_grid(4001)
    pr = profile(c, grid, stats=stats)
    F = pr["F"]
    eps_list = [DELTA_X / t for t in taus]
    recs = settling_states(c, grid, F, eps_list, stats=stats)
    for rec, tau in zip(recs, taus):
        rec["tau"] = float(tau)
        rec.update(settling_checks(c, rec, stats=stats))
    out = dict(circuit=c.as_dict(), label=c.label(), cutoff=is_cutoff(c), taus=list(taus), eps=eps_list,
               grid_points=int(grid.size), min_F_interior=float(np.min(F[:-1])) if not is_cutoff(c) else 0.0,
               F_all_zero=bool(np.all(F == 0.0)), max_kcl_residual_grid_A=float(np.max(np.abs(pr["R"]))))
    if refine:
        g2 = clock_grid(8001)
        p2 = profile(c, g2, stats=stats)
        r2 = settling_states(c, g2, p2["F"], eps_list, stats=stats)
        out["refine_8001_max_abs_dxs"] = float(max(abs(a["x_s"] - b["x_s"]) for a, b in zip(recs, r2)))
        out["refine_8001_x_s"] = [b["x_s"] for b in r2]
        out["min_F_interior_8001"] = float(np.min(p2["F"][:-1])) if not is_cutoff(c) else 0.0
    targets = [r["x_s"] for r in recs if not r["qualified_at_start"]]
    acc = access_times(c, targets, do_dtdx=do_dtdx)
    it = iter(range(len(targets)))
    for rec in recs:
        if rec["qualified_at_start"]:
            rec.update(t_s_event=0.0, t_s_dtdx=0.0, t_s_quad=0.0)
        else:
            i = next(it)
            rec["t_s_event"] = acc["t_event"][i]
            rec["t_s_dtdx"] = acc["t_dtdx"][i] if do_dtdx else None
            rec["t_s_quad"] = acc["t_quad"][i]
        rec["t_s_over_tau"] = rec["t_s_event"] / rec["tau"]
        if windows:
            w = window(c, rec["x_s"], rec["tau"])
            rec["window_increment"] = w["delta"]
            rec["window_over_delta_x"] = w["delta"] / DELTA_X
            rec["window_ok"] = bool(w["delta"] <= DELTA_X + 1e-9)
        rec["cutoff_equilibrium"] = is_cutoff(c)
    out["access"] = {k: v for k, v in acc.items() if k not in ("t_event", "t_dtdx", "t_quad")}
    out["rows"] = recs
    # validity: device voltage along the route [x_i, max x_s]
    xmax = max([r["x_s"] for r in recs] + [X_I])
    sel = (grid >= X_I) & (grid <= xmax)
    vm_route = pr["vm"][sel] if sel.any() else pr["vm"][:1]
    gsel = grid[sel] if sel.any() else grid[:1]
    inb = common.in_band_mask(vm_route)
    frac = float(np.trapezoid(inb.astype(float), gsel) / (gsel[-1] - gsel[0])) if gsel.size > 1 else float(inb[0])
    out["route_vm_min"] = float(vm_route.min())
    out["route_vm_max"] = float(vm_route.max())
    out["route_fraction_of_x_in_band"] = frac
    out["opstats"] = stats.as_dict()
    out["wall_s"] = tm()
    return out


# =============================================================================================
# nominal tasks
# =============================================================================================
NOMINAL = {"resistor": Circuit("R", Rs=common.RS_NOM), "transistor": Circuit("T", vg=common.VG_NOM)}
SCAN_TAUS = np.geomspace(1e-3, 0.1, 41)


def task_nominal(which: str) -> dict:
    if which == "profiles":
        return _nominal_profiles()
    if which in ("resistor", "transistor"):
        return _nominal_settle(which)
    if which == "windows_resistor" or which == "windows_transistor":
        return _nominal_windows(which.split("_")[1])
    raise SystemExit(f"unknown setnom part {which}")


def _nominal_profiles() -> dict:
    """Figure profiles, S2-A-01 grids, S2-A-02, S2-S-01, S2-S-02, S2-S-12, S2-S-13."""
    tm = common.Timer()
    out = dict(task="setnom_profiles")
    xf = np.linspace(0.0, 1.0, 4001)
    figs = {}
    for name, c in NOMINAL.items():
        st = OpStats()
        p = profile(c, xf, stats=st)
        figs[name] = p
        # S2-A-01: strict positivity on (x_i, 1-1e-9] on the 4001 / 8001 settling grids, sign chain
        a01 = {}
        for n in (4001, 8001):
            g = clock_grid(n)
            pg = profile(c, g[1:], stats=st)
            ev = jart.evaluate(-pg["vm"], jart.N_of_x(g[1:]), oor=common.OOR, use_expm1=common.USE_EXPM1)
            unwindowed = ev.dNdt_raw / ev.Flim
            a01[str(n)] = dict(min_F=float(pg["F"].min()), argmin_x=float(g[1:][np.argmin(pg["F"])]),
                               all_positive=bool(np.all(pg["F"] > 0)), E_ion_all_negative=bool(np.all(ev.E_ion < 0)),
                               gamma_all_negative=bool(np.all(ev.gamma < 0)), Flim_all_positive=bool(np.all(ev.Flim > 0)),
                               unwindowed_native_rate_all_positive=bool(np.all(unwindowed > 0)),
                               vm_all_positive=bool(np.all(pg["vm"] > 0)))
        out[f"A01_{name}"] = a01
        out[f"opstats_{name}"] = st.as_dict()
    common.save_npz(FIG / "panel_a_rate_profiles.npz", profile_x=xf, resistor_profile_rate=figs["resistor"]["F"],
                    transistor_profile_rate=figs["transistor"]["F"], resistor_vm=figs["resistor"]["vm"],
                    transistor_vm=figs["transistor"]["vm"],
                    in_fitted_band_resistor=common.in_band_mask(figs["resistor"]["vm"]),
                    in_fitted_band_transistor=common.in_band_mask(figs["transistor"]["vm"]),
                    end_sample_rate=np.array([figs["resistor"]["F"][-1], figs["transistor"]["F"][-1]]),
                    eps_f_nominal=np.array(DELTA_X / common.TAU_NOM))
    # S2-A-02: ideal selector in cutoff
    cc = Circuit("T", vg=0.22)
    g = clock_grid(4001)
    pc = profile(cc, g)
    out["A02"] = dict(vg=0.22, vth=common.VTH, vm_all_exact_zero=bool(np.all(pc["vm"] == 0.0)),
                      I_all_exact_zero=bool(np.all(pc["I"] == 0.0)), F_all_exact_zero=bool(np.all(pc["F"] == 0.0)),
                      d_all_equal_U=bool(np.all(pc["d"] == U_WRITE)), channel_current_at_d_U=float(
                          mosfet.channel_current(0.22, U_WRITE)), max_abs_residual_A=float(np.max(np.abs(pc["R"]))),
                      n_states=int(g.size))
    # S2-S-01, S2-S-02
    import mpmath as mp
    mp.mp.dps = 50
    rel_mp = mp.expm1(mp.mpf("1e-5") * mp.log(mp.mpf(2500)))
    rel_f64 = math.expm1(1e-5 * math.log(2500.0))
    out["S01"] = dict(eps_f_per_s={f"{t:g}": DELTA_X / t for t in common.TAUS}, delta_x=DELTA_X,
                      delta_x_percent_of_interval=DELTA_X * 100.0)
    out["S02"] = dict(rel_concentration_bound_mp50=mp.nstr(rel_mp, 30), rel_concentration_bound=float(rel_mp),
                      percent=float(rel_mp * 100), float64_expm1=rel_f64,
                      float64_vs_mp_rel=float(abs(mp.mpf(rel_f64) - rel_mp) / rel_mp))
    # S2-S-12: monotone mechanism statements
    x6 = np.linspace(0.0, 1.0, 601)[1:]
    Rs_sweep = np.geomspace(1e3, 5e4, 61)
    vR = np.stack([profile(Circuit("R", Rs=float(r)), x6)["vm"] for r in Rs_sweep])
    dR = np.diff(vR, axis=0)
    vG = np.stack([profile(Circuit("T", vg=g_), x6)["vm"] for g_ in (0.5, 0.6, 0.8)])
    dG = np.diff(vG, axis=0)
    Vg_sweep = np.linspace(0.22, 1.0, 61)
    vG61 = np.stack([profile(Circuit("T", vg=float(g_)), x6)["vm"] for g_ in Vg_sweep])
    dG61 = np.diff(vG61, axis=0)
    out["S12"] = dict(x_grid="linspace(0,1,601)[1:] (x in (0,1])", Rs_values="geomspace(1e3,5e4,61)",
                      vR_strictly_decreasing_in_Rs=bool(np.all(dR < 0)), max_dvR_between_adjacent_Rs=float(dR.max()),
                      vm_strictly_increasing_in_Vg_050_060_080=bool(np.all(dG > 0)),
                      min_dvm_between_Vg_family=float(dG.min()),
                      vm_nondecreasing_in_Vg_61=bool(np.all(dG61 >= 0)),
                      vm_strictly_increasing_in_Vg_61_above_cutoff=bool(np.all(dG61[1:] > 0)),
                      min_dvm_Vg61_above_cutoff=float(dG61[1:].min()))
    # S2-S-13: crossings of v_m = 0.6 V and v_m at x = 0.1
    s13 = {}
    for name, c in NOMINAL.items():
        def g13(x):
            return (profile(c, x)["vm"] - 0.6).reshape(np.shape(x))
        r = elementwise.find_root(g13, (0.1, 0.9), tolerances=dict(xatol=1e-14, xrtol=0, fatol=0, frtol=0))
        xg = np.linspace(0.2, 1.0, 801)
        vmg = profile(c, xg)["vm"]
        s13[name] = dict(x_cross_0p6V=float(r.x), vm_at_0p1=float(profile(c, np.array([0.1]))["vm"][0]),
                         vm_below_0p6_for_x_ge_0p2=bool(np.all(vmg < 0.6)), max_vm_x_ge_0p2=float(vmg.max()))
    out["S13"] = s13
    out["bands"] = [common.band_record(f"profile_{n}", figs[n]["vm"].min(), figs[n]["vm"].max(), rows=["S2-R-SETNOM"],
                                       claims=["S2-A-01", "S2-S-12", "S2-S-13"],
                                       frac_in_band=float(common.in_band_mask(figs[n]["vm"]).mean()),
                                       note="fraction = share of the 4001 profile states with v_m in band")
                    for n in NOMINAL]
    out["arrays"] = ["fig/FIG-S2-SETTLE/panel_a_rate_profiles.npz"]
    out["wall_s"] = tm()
    common.write_json(common.part_path("setnom_profiles"), out)
    return out


def _nominal_settle(name: str) -> dict:
    """x_s, t_s (3 routes), windows and checks for the nominal circuit at tau = 10 ms and the 41-tau scan."""
    tm = common.Timer()
    c = NOMINAL[name]
    taus = [common.TAU_NOM] + [float(t) for t in SCAN_TAUS]
    res = settle_circuit(c, taus, refine=True, do_dtdx=True, windows=True)
    res["task"] = f"setnom_{name}"
    res["nominal"] = res["rows"][0]
    res["scan"] = res["rows"][1:]
    del res["rows"]
    xs_scan = np.array([r["x_s"] for r in res["scan"]])
    ts_scan = np.array([r["t_s_event"] for r in res["scan"]])
    res["S08"] = dict(scan_states_strictly_increasing=bool(np.all(np.diff(xs_scan) > 0)),
                      min_t_s_over_tau=float(np.min(ts_scan / SCAN_TAUS)),
                      t_s_over_tau_ge_1000_everywhere=bool(np.all(ts_scan / SCAN_TAUS >= 1000)),
                      x_s_first_last=[float(xs_scan[0]), float(xs_scan[-1])],
                      t_s_first_last=[float(ts_scan[0]), float(ts_scan[-1])])
    common.save_npz(common.ARR_DIR / f"setnom_{name}_scan.npz", observation_scan=SCAN_TAUS, scan_state=xs_scan,
                    scan_arrival_time=ts_scan, scan_t_dtdx=np.array([r["t_s_dtdx"] for r in res["scan"]]),
                    scan_t_quad=np.array([r["t_s_quad"] for r in res["scan"]]),
                    scan_window_increment=np.array([r["window_increment"] for r in res["scan"]]))
    res["bands"] = [common.band_record(f"settle_{name}", res["route_vm_min"], res["route_vm_max"], rows=["S2-R-SETNOM"],
                                       claims=["S2-S-03", "S2-S-04", "S2-S-08"],
                                       frac_in_band=res["route_fraction_of_x_in_band"],
                                       note="route x in [x_i, max x_s]; fraction of the x-interval with v_m in band")]
    res["wall_s_task"] = tm()
    common.write_json(common.part_path(f"setnom_{name}"), res)
    return res


def _nominal_windows(name: str) -> dict:
    """S2-S-05 (101 fractions), S2-S-06 (x_c), S2-A-03 (>= 20 starts), S2-S-14 (100 windows)."""
    tm = common.Timer()
    c = NOMINAL[name]
    nom = common.read_json(common.part_path(f"setnom_{name}"))["nominal"]
    xs, tau = nom["x_s"], common.TAU_NOM
    out = dict(task=f"setnom_windows_{name}", x_s=xs, tau=tau)
    fr = np.linspace(0.0, 1.0, 101)
    wq = window(c, xs, tau, fractions=fr)["delta"]
    we = window(c, xs - 0.01, tau, fractions=fr)["delta"]
    wq_full = window(c, xs, tau)["delta"]
    wq_loose = window(c, xs, tau, rtol=1e-11)["delta"]
    out["S05"] = dict(increment_from_xs=float(wq[-1]), increment_from_xs_over_delta_x=float(wq[-1] / DELTA_X),
                      increment_from_xs_single_segment=float(wq_full),
                      increment_from_xs_rtol_1em11=float(wq_loose),
                      increment_from_xs_minus_0p01=float(we[-1]),
                      increment_from_xs_minus_0p01_over_delta_x=float(we[-1] / DELTA_X),
                      all_fractions_le_delta_x=bool(np.all(wq <= DELTA_X)), monotone_in_fraction=bool(np.all(np.diff(wq) > 0)),
                      earlier_full_window_gt_delta_x=bool(we[-1] > DELTA_X))
    common.save_npz(common.ARR_DIR / f"setnom_{name}_windows.npz", window_fraction=fr, qualified_window_change=wq,
                    earlier_window_change=we)
    # S2-S-06: x_c with window(x_c) = delta_x on [x_s - 1e-3, x_s]
    def gw(xv):
        shp = np.shape(xv)
        return np.array([window(c, float(z), tau)["delta"] - DELTA_X for z in np.reshape(xv, -1)]).reshape(shp)
    r = elementwise.find_root(gw, (np.array([xs - 1e-3]), np.array([xs])),
                              tolerances=dict(xatol=1e-13, xrtol=0, fatol=0, frtol=0))
    xc = float(np.atleast_1d(r.x)[0])
    w4 = window(c, xs - 1e-4, tau)["delta"]
    w3 = window(c, xs - 1e-3, tau)["delta"]
    out["S06"] = dict(x_c=xc, x_s_minus_x_c=float(xs - xc), in_interval_1e6_1e5=bool(1e-6 < xs - xc < 1e-5),
                      window_at_xs_over_delta_x=float(wq_full / DELTA_X), window_at_xs_minus_1e4_over_delta_x=float(w4 / DELTA_X),
                      window_at_xs_minus_1e3_over_delta_x=float(w3 / DELTA_X), chandrupatla_nit=int(np.atleast_1d(r.nit)[0]))
    # S2-A-03: >= 20 starts in [x_s, 1-1e-6]
    starts = 1.0 - (1.0 - xs) * (1e-6 / (1.0 - xs)) ** (np.arange(24) / 23.0)
    starts[0] = xs
    rows = []
    for z in starts:
        inc = window(c, float(z), tau)["delta"]
        zz = np.unique(np.concatenate([np.linspace(z, TAIL_END, 2001), 1.0 - np.geomspace(1.0 - z, 1e-9, 1001)]))
        zz = zz[zz >= z]
        sup = float(np.max(profile(c, zz)["F"]))
        rows.append(dict(x=float(z), increment=float(inc), bound_tau_sup=float(tau * sup),
                         slack_delta_x=float(DELTA_X - inc), slack_bound=float(tau * sup - inc)))
    neg = window(c, xs - 1e-3, tau)["delta"]
    out["A03"] = dict(n_starts=len(rows), min_slack_delta_x=float(min(r["slack_delta_x"] for r in rows)),
                      min_slack_bound=float(min(r["slack_bound"] for r in rows)),
                      min_rel_slack_bound=float(min(r["slack_bound"] / r["bound_tau_sup"] for r in rows)),
                      all_le_delta_x=bool(all(r["increment"] <= DELTA_X for r in rows)),
                      all_le_bound=bool(all(r["slack_bound"] >= -1e-12 for r in rows)),
                      negative_control_x_s_minus_1e3_over_delta_x=float(neg / DELTA_X), rows=rows)
    # S2-S-14: 100 consecutive windows from x_s
    x = xs
    incs = []
    for k in range(100):
        d = window(c, x, tau)["delta"]
        incs.append(d)
        x = x + d
    incs = np.array(incs)
    out["S14"] = dict(n_windows=100, min_increment=float(incs.min()), max_increment=float(incs.max()),
                      max_increment_over_delta_x=float(incs.max() / DELTA_X), sum_increments=float(incs.sum()),
                      all_positive=bool(np.all(incs > 0)), all_le_delta_x_slack=bool(np.all(incs <= DELTA_X * (1 + 1e-9))),
                      sum_over_50_min=float(incs.sum() / (50 * incs.min())),
                      predicate=bool(np.all(incs > 0) and np.all(incs <= DELTA_X * (1 + 1e-9))
                                     and incs.sum() > 50 * incs.min()),
                      monotone_decreasing_increments=bool(np.all(np.diff(incs) < 0)), x_after_1s=float(x))
    common.save_npz(common.ARR_DIR / f"setnom_{name}_100windows.npz", increments=incs)
    out["wall_s"] = tm()
    common.write_json(common.part_path(f"setnom_windows_{name}"), out)
    return out


# =============================================================================================
# sweeps (S2-R-SETSWP): 3 families x 61 controls x 3 tau = 549 rows, chunked
# =============================================================================================
def family_circuits(fam: str) -> list:
    if fam == "R":
        return [Circuit("R", Rs=float(r)) for r in np.geomspace(1e3, 5e4, 61)]
    if fam == "G":
        return [Circuit("T", vg=float(g)) for g in np.linspace(0.22, 1.0, 61)]
    if fam == "A":
        return [Circuit("T", vg=common.VG_NOM, K=float(common.K0 * rho)) for rho in np.geomspace(0.25, 4.0, 61)]
    raise ValueError(fam)


def family_controls(fam: str) -> np.ndarray:
    return {"R": np.geomspace(1e3, 5e4, 61), "G": np.linspace(0.22, 1.0, 61), "A": np.geomspace(0.25, 4.0, 61)}[fam]


CHUNK = 16


def task_sweep(fam: str, chunk: int) -> dict:
    tm = common.Timer()
    cs = family_circuits(fam)
    idx = list(range(chunk * CHUNK, min((chunk + 1) * CHUNK, len(cs))))
    rows = []
    for i in idx:
        r = settle_circuit(cs[i], list(common.TAUS), refine=(i % 6 == 0 or i == 60), do_dtdx=True, windows=True)
        r["family"] = fam
        r["index"] = i
        r["control"] = float(family_controls(fam)[i])
        # S2-N-M9 data: read resistance at x_s (+0.1 V) and I_sat
        for rec in r["rows"]:
            rec["R_read_at_xs_ohm"] = float(0.1 / float(jart.i_m(0.1, rec["x_s"], use_expm1=common.USE_EXPM1)))
        if cs[i].kind == "T":
            r["I_sat_A"] = float(mosfet.saturation_current(cs[i].vg, cs[i].K, cs[i].vth))
        rows.append(r)
    out = dict(task=f"swp_{fam}_{chunk:02d}", family=fam, chunk=chunk, indices=idx, circuits=rows,
               wall_s=tm(), wall_s_per_circuit=tm() / max(1, len(idx)))
    common.write_json(common.part_path(f"swp_{fam}_{chunk:02d}"), out)
    return out


PILOT = [("G", 0), ("G", 1), ("R", 60), ("R", 0), ("G", 60), ("A", 0)]


def task_sweep_pilot() -> dict:
    """Pilot of S2-R-SETSWP (inventory 1.3): a few hard rows, each step timed separately."""
    tm = common.Timer()
    rows = []
    for fam, i in PILOT:
        c = family_circuits(fam)[i]
        t0 = common.Timer()
        r = settle_circuit(c, list(common.TAUS), refine=True, do_dtdx=True, windows=True)
        rows.append(dict(family=fam, index=i, label=c.label(), wall_s=t0(),
                         event_wall_s=r["access"].get("event_wall_s"), dtdx_wall_s=r["access"].get("dtdx_wall_s"),
                         quad_wall_s=r["access"].get("quad_wall_s"), event_bdf_steps=r["access"].get("event_bdf_steps"),
                         x_s=[q["x_s"] for q in r["rows"]], t_s_event=[q["t_s_event"] for q in r["rows"]],
                         t_s_dtdx=[q["t_s_dtdx"] for q in r["rows"]], t_s_quad=[q["t_s_quad"] for q in r["rows"]],
                         window_over_delta_x=[q["window_over_delta_x"] for q in r["rows"]],
                         refine_8001_max_abs_dxs=r.get("refine_8001_max_abs_dxs")))
    out = dict(task="swp_pilot", rows=rows, wall_s=tm(),
               wall_s_per_circuit_mean=float(np.mean([r["wall_s"] for r in rows])),
               wall_s_per_row_mean=float(np.mean([r["wall_s"] for r in rows]) / 3.0))
    common.write_json(common.part_path("swp_pilot"), out)
    return out


def task_sweep_window_check(fam: str) -> dict:
    """S2-V-10 / S2-V-11 self-check: window increments of every sweep row re-integrated at rtol 1e-11 (vs 1e-12)."""
    tm = common.Timer()
    cs = family_circuits(fam)
    rows = []
    for chunk in range(4):
        p = common.part_path(f"swp_{fam}_{chunk:02d}")
        if not p.exists():
            raise RuntimeError(f"missing {p.name}")
        for circ in common.read_json(p)["circuits"]:
            c = cs[circ["index"]]
            for rec in circ["rows"]:
                w = window(c, rec["x_s"], rec["tau"], rtol=1e-11)
                rows.append(dict(index=circ["index"], tau=rec["tau"], inc=rec["window_increment"], inc_loose=w["delta"],
                                 abs_diff=abs(rec["window_increment"] - w["delta"])))
    out = dict(task=f"swpchk_{fam}", family=fam, n_rows=len(rows), max_abs_diff=float(max(r["abs_diff"] for r in rows)),
               rows=rows, wall_s=tm())
    common.write_json(common.part_path(f"swpchk_{fam}"), out)
    return out
