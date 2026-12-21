"""Row S2-R-METH: methods-appendix records computed by this lineage (static quantities and matched trajectories).

* ``meth:static`` : S2-V-01 grids, S2-V-05 factored vs difference form in 50-digit arithmetic (A01.2), S2-V-06 route
  KCL residuals (float64 and 50-digit at the float roots) and the analytic dI/dv audit with its 50-digit mp.diff
  reference (A02.1), S2-V-08 guard inactivity on the diagnostic grid, S2-V-09 settling setup, S2-V-12 read profiles,
  S2-V-14 the 15 blind electrical points.
* ``meth:traj``   : S2-V-07 matched trajectories (isolated 0.7 V to x = 1-1e-8, resistor 5 kOhm and 1T1R V_g = 0.6 V
  to 10 ms, gate family) by two routes (BDF time integration, and inversion of the tanh-sinh clock t(x) by
  Chandrupatla), S2-V-08 out-of-range trial-state counts of the loaded runs.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import elementwise

from . import common, odes, quad
from .common import USE_EXPM1, OOR, X_I
from .devderiv import dim_dv, mp_check
from .opsolve import Circuit, OpStats, ScalarFlow, profile
from .settle import clock_grid
from partii_models import jart, mosfet


def task(which: str) -> dict:
    if which == "static":
        return task_static()
    if which == "traj":
        return task_traj()
    raise SystemExit(which)


# =============================================================================================
def _mp_identity(V_list, N_list, dps=50) -> dict:
    """A01.2: factored (S14') vs difference (S14) state-rate forms at 50 digits, from evaluate_mp's gamma and T."""
    import mpmath as mp
    from partii_models import jart_mpmath
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        e, kb, pi = mp.mpf(jart.E_CHARGE), mp.mpf(jart.KB), mp.mpf(jart.PI)
        dWa, a, ny0 = mp.mpf(jart.DWA), mp.mpf(jart.A_HOP), mp.mpf(jart.NY0)
        lvar = mp.mpf(jart.LDET)
        worst_id, worst_fd, worst_ff = 0.0, 0.0, 0.0
        n = 0
        for V, N in zip(V_list, N_list):
            r = jart_mpmath.evaluate_mp(V, N)
            g, T = r["gamma"], r["T"]
            Nm = mp.mpf(N)
            cvo = (mp.mpf(jart.NPLUG) + Nm) / 2 * mp.mpf(1e26)
            Flim = (1 - (Nm / mp.mpf(jart.N_MAX)) ** 10) if V < 0 else (1 - (mp.mpf(jart.N_MIN) / Nm) ** 10)
            B = dWa * e * (mp.sqrt(1 - g ** 2) + g * mp.asin(g))
            fac = 2 * mp.exp(-B / (kb * T)) * mp.sinh(g * pi * dWa * e / (2 * kb * T))
            dN_fact = -(cvo * a * ny0 * fac * Flim) / (lvar * mp.mpf(1e-9) * mp.mpf(1e26))
            dN_diff = r["dNdt_raw"]
            if dN_diff == 0:
                continue
            n += 1
            worst_id = max(worst_id, float(abs(dN_fact - dN_diff) / abs(dN_diff)))
            f64_diff = float(jart.F_J(V, N, oor=OOR, use_expm1=USE_EXPM1))
            f64_fact = float(jart.dNdt_factorized(V, N, oor=OOR, use_expm1=USE_EXPM1))
            worst_fd = max(worst_fd, float(abs(mp.mpf(f64_diff) - dN_diff) / abs(dN_diff)))
            worst_ff = max(worst_ff, float(abs(mp.mpf(f64_fact) - dN_diff) / abs(dN_diff)))
        return dict(n_points=n, dps=dps, max_rel_identity_residual_mp=worst_id,
                    max_rel_float64_difference_form_vs_mp=worst_fd, max_rel_float64_factored_form_vs_mp=worst_ff,
                    note="mp transcription uses the float64 constants of jart.py as exact inputs (jart_mpmath); the "
                         "float64 forms are evaluated with the A01 arithmetic (literal and expm1 identical in mp)")
    finally:
        mp.mp.dps = old


def task_static() -> dict:
    tm = common.Timer()
    out = dict(task="meth_static")
    # ---- S2-V-01 ------------------------------------------------------------------------------------------------
    from .jdyn import map_axes
    v, x = map_axes()
    out["V01"] = dict(map_states=int(x.size), map_voltages=int(v.size), voltage_range=[float(v.min()), float(v.max())],
                      state_range=[float(x.min()), float(x.max())], exact_zero_voltage_present=bool(np.any(v == 0.0)),
                      zero_index=int(np.nonzero(v == 0.0)[0][0]), profile_states=2001,
                      voltage_step=float(np.diff(np.linspace(-1.2, 0.7, 761))[0]))
    # ---- S2-V-05 (50-digit identity on a subsample of the map; float64 max from jdyn_map) -----------------------------
    rng = np.random.default_rng(20261101)
    V2, X2 = np.meshgrid(v, x)
    nz = (V2 != 0.0) & ~((X2 == 1.0) & (V2 > 0)) & ~((X2 == 0.0) & (V2 < 0))
    pick = rng.choice(np.flatnonzero(nz.ravel()), size=300, replace=False)
    jm = common.read_json(common.part_path("jdyn_map")) if common.part_path("jdyn_map").exists() else None
    extra_V, extra_N = [], []
    if jm:
        w = jm["V05_float"]["worst_point"]
        extra_V.append(-w["v_m"])
        extra_N.append(float(jart.N_of_x(w["x"])))
    Vn = list(-V2.ravel()[pick]) + extra_V
    Nn = list(jart.N_of_x(X2.ravel()[pick])) + extra_N
    out["V05_mp"] = _mp_identity(Vn, Nn)
    out["V05_float"] = jm["V05_float"] if jm else None
    # ---- S2-V-06: routes on 601 states, KCL residuals -------------------------------------------------------------
    from partii_models import t1r_mpref, circuits_t1r
    x6 = np.linspace(0.0, 1.0, 601)
    routes = {"resistor_5k": Circuit("R", Rs=5000.0), "transistor_Vg0.6": Circuit("T", vg=0.6),
              "gate_Vg0.5": Circuit("T", vg=0.5), "gate_Vg0.6": Circuit("T", vg=0.6), "gate_Vg0.8": Circuit("T", vg=0.8)}
    v06 = {}
    arrs = {}
    worst = 0.0
    for name, c in routes.items():
        st = OpStats()
        p = profile(c, x6, stats=st)
        load = t1r_mpref.resistor_load_mp(c.Rs) if c.kind == "R" else t1r_mpref.t1r_load_mp(c.vg)
        sub = np.arange(0, 601, 20)
        r_mp = [abs(t1r_mpref.residual_at_float_root(c.U, float(x6[i]), load, float(p["d"][i]))) for i in sub]
        dv_gate = []
        for i in sub[::3]:
            g = (circuits_t1r.resistor_operating_point(c.U, c.Rs, float(x6[i]), use_expm1=USE_EXPM1, oor=OOR)
                 if c.kind == "R" else
                 circuits_t1r.t1r_operating_point(c.U, c.vg, float(x6[i]), use_expm1=USE_EXPM1, oor=OOR))
            dv_gate.append(abs(g.vm_V - p["vm"][i]))
        v06[name] = dict(max_abs_residual_float64_A=float(np.max(np.abs(p["R"]))),
                         max_abs_residual_mp50_at_float_root_A=float(max(r_mp)), n_mp_points=int(sub.size),
                         max_abs_dvm_vs_gate_solver_V=float(max(dv_gate)), n_gate_points=len(dv_gate),
                         newton_iterations=p["n_newton"], chandrupatla_points=p["n_chand"])
        worst = max(worst, float(np.max(np.abs(p["R"]))))
        arrs[f"{name}_voltage"] = p["vm"]
        arrs[f"{name}_current"] = p["I"]
        arrs[f"{name}_external_voltage"] = p["d"]
        arrs[f"{name}_rate"] = p["F"]
        arrs[f"{name}_residual"] = p["R"]
    common.save_npz(common.ARR_DIR / "meth_routes_601.npz", x=x6, **arrs)
    # analytic dI/dv audit on the diagnostic grid (and the extended voltage range), A02.1 reference
    vd = np.linspace(-1.0, 0.7, 251)
    xd = np.linspace(0.0, 1.0, 121)
    VV, XX = np.meshgrid(vd, xd)
    slope = dim_dv(VV, XX)
    k = np.unravel_index(np.argmin(slope), slope.shape)
    iv = np.asarray(jart.i_m(VV, XX, use_expm1=USE_EXPM1))
    fd = np.diff(iv, axis=1) / np.diff(vd)[None, :]
    ve = np.linspace(-1.2, 0.7, 761)
    VE, XE = np.meshgrid(ve, xd)
    slope_e = dim_dv(VE, XE)
    sub = rng.choice(VV.size, size=60, replace=False)
    Vc = list(-VV.ravel()[sub]) + [-float(VV[k])]
    Nc = list(jart.N_of_x(XX.ravel()[sub])) + [float(jart.N_of_x(XX[k]))]
    mpc = mp_check(Vc, Nc)
    v06["dIdv_audit"] = dict(grid="v_m in linspace(-1,0.7,251) x x in linspace(0,1,121)",
                             min_analytic_dIdv_S=float(slope.min()), argmin=dict(v_m=float(VV[k]), x=float(XX[k])),
                             all_positive=bool(np.all(slope > 0)), min_np_diff_dIdv_S=float(fd.min()),
                             extended_grid="v_m in linspace(-1.2,0.7,761) x 121 states (D-12)",
                             min_analytic_dIdv_extended_S=float(slope_e.min()),
                             all_positive_extended=bool(np.all(slope_e > 0)), A02_1_mp_reference=mpc)
    out["V06"] = dict(routes=v06, max_abs_residual_all_routes_A=worst, n_states=601, gate_A=2e-11)
    # ---- S2-V-08: guard inactivity on the diagnostic grid -----------------------------------------------------------
    ev = jart.evaluate(-VV, jart.N_of_x(XX), oor=OOR, use_expm1=USE_EXPM1)
    out["V08_guard_diagnostic_grid"] = dict(grid="v_m in linspace(-1,0.7,251) x x in linspace(0,1,121)",
                                            max_abs_gamma=float(np.max(np.abs(ev.gamma))), T_min_K=float(ev.T.min()),
                                            T_max_K=float(ev.T.max()), gamma_clip_inactive=bool(np.max(np.abs(ev.gamma)) < 0.9999),
                                            T_floor_inactive=bool(ev.T.min() >= jart.T0),
                                            policy="jart.py asserts both guards (raises) on every evaluation; none raised")
    # ---- S2-V-09: settling setup ----------------------------------------------------------------------------------
    g4, g8 = clock_grid(4001), clock_grid(8001)
    out["V09"] = dict(U=common.U_WRITE, x_i=X_I, delta_x=common.DELTA_X, taus=list(common.TAUS),
                      R_s=dict(kind="geomspace", lo=1e3, hi=5e4, n=61), V_g=dict(kind="linspace", lo=0.22, hi=1.0, n=61,
                                                                           first_is_exact_cutoff=bool(np.linspace(0.22, 1.0, 61)[0] == 0.22)),
                      rho=dict(kind="geomspace", lo=0.25, hi=4.0, n=61), K0=common.K0, V_th=common.VTH, V_g_aspect=0.6,
                      grid_4001=dict(n=int(g4.size), n_interior_uniform=3001, first=float(g4[0]), last=float(g4[-1]),
                                     uniform_end=0.99, monotone=bool(np.all(np.diff(g4) > 0))),
                      grid_8001=dict(n=int(g8.size), last=float(g8[-1]), monotone=bool(np.all(np.diff(g8) > 0))),
                      root_refinement="Chandrupatla on F - eps_f, xatol 1e-15",
                      cutoff_rule="V_g <= V_th: x_s = x_i, t_s = 0, window 0 (computed, exact zeros)")
    # ---- S2-V-12: read profiles -------------------------------------------------------------------------------------
    xr = np.linspace(0.0, 1.0, 2001)
    Rp = 0.1 / np.asarray(jart.i_m(0.1, xr, use_expm1=USE_EXPM1))
    Rm = -0.1 / np.asarray(jart.i_m(-0.1, xr, use_expm1=USE_EXPM1))
    common.save_npz(common.ARR_DIR / "meth_read_profiles.npz", read_x=xr, read_resistance_positive_ohm=Rp,
                    read_resistance_negative_ohm=Rm)
    out["V12"] = dict(n_states=2001, R_pos_x0_ohm=float(Rp[0]), R_pos_x1_ohm=float(Rp[-1]), R_neg_x0_ohm=float(Rm[0]),
                      R_neg_x1_ohm=float(Rm[-1]), ratio_pos_over_neg_x0=float(Rp[0] / Rm[0]),
                      ratio_pos_over_neg_x1=float(Rp[-1] / Rm[-1]), all_positive=bool(np.all(Rp > 0) and np.all(Rm > 0)),
                      definition="R_+ = 0.1/i_m(0.1,x); R_- = -0.1/i_m(-0.1,x)")
    # ---- S2-V-14: 15 blind electrical points ------------------------------------------------------------------------
    pts = []
    for kind, c in (("isolated", Circuit("iso", U=0.7)), ("resistor", Circuit("R", Rs=5000.0)),
                    ("1T1R", Circuit("T", vg=0.6))):
        p = profile(c, np.array([0.1, 0.3, 0.5, 0.7, 0.9]))
        for i, xx in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            pts.append(dict(circuit=kind, x=xx, v_m_V=float(p["vm"][i]), i_m_A=float(p["I"][i]), d_V=float(p["d"][i]),
                            kcl_residual_A=float(p["R"][i])))
    out["V14"] = dict(points=pts, isolated_current_uA={f"{q['x']:g}": q["i_m_A"] * 1e6 for q in pts if q["circuit"] == "isolated"})
    out["bands"] = [common.band_record("meth_diag_grid", -1.0, 0.7, rows=["S2-R-METH"], claims=["S2-V-06", "S2-V-08"],
                                       note="static conduction / guard grid (no kinetics claim)")]
    out["arrays"] = ["arrays/meth_routes_601.npz", "arrays/meth_read_profiles.npz"]
    out["wall_s"] = tm()
    common.write_json(common.part_path("meth_static"), out)
    return out


# =============================================================================================
def _invert_clock(xg, T, inv_g, t_samples):
    """x(t_j) from a cumulative clock T on grid xg: bracketing interval, then Chandrupatla on the local integral."""
    from .quad import ts_fixed
    ts = np.asarray(t_samples, dtype=float)
    k = np.clip(np.searchsorted(T, ts, side="right") - 1, 0, xg.size - 2)
    a, b, Ta = xg[k], xg[k + 1], T[k]

    def g(z, aa, Taa, tt):
        I, _ = ts_fixed(inv_g, aa.reshape(-1), z.reshape(-1), level=3)
        return (Taa.reshape(-1) + I - tt.reshape(-1)).reshape(np.shape(z))
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    r = elementwise.find_root(g, (lo, hi), args=(a, Ta, ts), tolerances=dict(xatol=1e-15, xrtol=0, fatol=0, frtol=0))
    return np.asarray(r.x)


def task_traj() -> dict:
    tm = common.Timer()
    out = dict(task="meth_traj")
    misc = common.read_json(common.part_path("jdyn_misc"))
    t_iso = misc["I11"]["t_end_ode_s_variable"]
    runs = {}
    arrs = {}
    # ---- isolated 0.7 V: route A = BDF in s = -ln(1-x) sampled by dense output; route B = clock inversion ---------
    t_s = np.concatenate([[0.0], np.geomspace(1e-10, t_iso, 450)])
    gl = jart.GuardLog()

    def Fs(s):
        xx = -math.expm1(-s)
        return float(jart.f(0.7, xx, oor=OOR, use_expm1=USE_EXPM1, log=gl)) / math.exp(-s)
    s0 = -math.log1p(-X_I)
    A = odes.trajectory(Fs, s0, t_iso, t_eval=t_s)
    xA = -np.expm1(-A["x"])
    A2 = odes.trajectory(Fs, s0, t_iso, t_eval=t_s, rtol=1e-11)
    xA2 = -np.expm1(-A2["x"])
    sg = np.linspace(s0, -math.log1p(-common.X_TERM), 20001)
    inv_s = lambda s: np.exp(-s) / np.abs(jart.f(0.7, -np.expm1(-s), oor=OOR, use_expm1=USE_EXPM1))  # noqa: E731
    from .quad import ts_fixed
    I, _ = ts_fixed(inv_s, sg[:-1], sg[1:], level=4)
    Ts = np.concatenate([[0.0], np.cumsum(I)])
    sB = _invert_clock(sg, Ts, inv_s, t_s[1:-1])
    xB = np.concatenate([[X_I], -np.expm1(-sB), [common.X_TERM]])
    runs["isolated"] = dict(t_end=t_iso, n_samples=int(t_s.size), max_abs_dx_routeA_vs_routeB=float(np.max(np.abs(xA - xB))),
                            max_abs_dx_routeA_rtol_vs_1e11=float(np.max(np.abs(xA - xA2))), rtol_used=A["rtol_used"],
                            x_end_routeA=float(xA[-1]), clock_end_vs_t_end_rel=float(abs(Ts[-1] - t_iso) / t_iso))
    arrs.update(isolated_t=t_s, isolated_state=xA, isolated_state_clock_inversion=xB)
    # ---- loaded circuits to 10 ms ------------------------------------------------------------------------------------
    t_l = np.concatenate([[0.0], np.geomspace(1e-10, common.T_END_LOADED, 450)])
    trial = {}
    for name, c in (("resistor", Circuit("R", Rs=5000.0)), ("transistor", Circuit("T", vg=0.6)),
                    ("gate_Vg0.5", Circuit("T", vg=0.5)), ("gate_Vg0.8", Circuit("T", vg=0.8))):
        fl = ScalarFlow(c)
        A = odes.trajectory(fl, X_I, common.T_END_LOADED, t_eval=t_l)
        A2 = odes.trajectory(ScalarFlow(c), X_I, common.T_END_LOADED, t_eval=t_l, rtol=1e-11)
        xe = float(A["x"][-1])
        xg = np.linspace(X_I, min(1.0 - 1e-9, xe + 0.02), 4001)
        ck = quad.loaded_clock_grid(c, xg, level=3)
        inv = lambda z, c=c: 1.0 / profile(c, z.reshape(-1))["F"].reshape(z.shape)  # noqa: E731
        xB = np.concatenate([[X_I], _invert_clock(xg, ck["t"], inv, t_l[1:])])
        runs[name] = dict(t_end=common.T_END_LOADED, n_samples=int(t_l.size), x_end_routeA=xe, x_end_routeB=float(xB[-1]),
                          max_abs_dx_routeA_vs_routeB=float(np.max(np.abs(A["x"] - xB))),
                          max_abs_dx_routeA_rtol_vs_1e11=float(np.max(np.abs(A["x"] - A2["x"]))), rtol_used=A["rtol_used"],
                          vm_range=[fl.stats.vm_min, fl.stats.vm_max], max_kcl_residual_A=fl.stats.max_abs_residual_A,
                          clock_level_change_max_rel=ck["max_rel_level_change"])
        trial[name] = dict(n_rhs_trial_states_outside_0_1=fl.stats.n_x_outside_01,
                           evaluated_state_range=[fl.stats.x_min_eval, fl.stats.x_max_eval],
                           accepted_states_within_0_1=bool(np.min(A["x"]) >= 0 and np.max(A["x"]) <= 1))
        arrs[f"{name}_t"] = t_l
        arrs[f"{name}_state"] = A["x"]
        arrs[f"{name}_state_clock_inversion"] = xB
        out.setdefault("bands", []).append(common.band_record(f"traj_{name}_10ms", fl.stats.vm_min, fl.stats.vm_max,
                                                              rows=["S2-R-METH"], claims=["S2-V-07"]))
    out["bands"].append(common.band_record("traj_isolated_0.7_to_xterm", 0.7, 0.7, rows=["S2-R-METH"], claims=["S2-V-07"]))
    common.save_npz(common.ARR_DIR / "meth_matched_trajectories.npz", **arrs)
    matched = ("isolated", "resistor", "transistor")
    out["V07"] = dict(runs=runs, max_abs_dx_between_routes_matched=float(max(runs[k]["max_abs_dx_routeA_vs_routeB"]
                                                                          for k in matched)),
                      max_abs_dx_rtol_change_matched=float(max(runs[k]["max_abs_dx_routeA_rtol_vs_1e11"] for k in matched)),
                      sample_times="t = [0] + geomspace(1e-10, t_end, 450)", gate_state_abs=1e-5)
    out["V08_loaded_runs"] = trial
    out["arrays"] = ["arrays/meth_matched_trajectories.npz"]
    out["wall_s"] = tm()
    common.write_json(common.part_path("meth_traj"), out)
    return out
