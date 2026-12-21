"""Static and extended-precision tasks of unit s3: declare, read (S3-R-READ), map_static (S3-R-MAP static parts),
mp_checks (A01.2 / A02.1).  Registered in ``common.TASKS``; run through ``python3 -B -m s2s4_s3.run_s3 <task>``."""
from __future__ import annotations

import json
import math
import time

import numpy as np
from scipy.optimize import minimize_scalar, ridder

from . import controllers, core, flows, mpref, validity
from .common import (ANCHORS, ARR, CK, TAU_W, exists, jsonable, load, now, save, task, x_band)
from partii_models import jart, mosfet

# ---------------------------------------------------------------------------------------------
# declarations (pre-registration) and noise floor
# ---------------------------------------------------------------------------------------------
@task
def t_declare(args):
    decl = dict(
        written=now(), unit="s3", lineage="primary",
        a01=core.arithmetic_record(),
        integrators=dict(Radau=flows.RADAU, DOP853=flows.DOP853, Radau_tol10=flows.RADAU_TOL10,
                         DOP853_tol10=flows.DOP853_TOL10,
                         note_tol10="scipy solve_ivp raises DOP853 rtol below 100*eps to 2.22e-14 (warning); the tol/10 "
                                    "DOP853 rerun therefore runs at rtol 2.22e-14 (recorded value)"),
        increment_variable="every segment integrates z = x - x_start from z = 0 (restart at every edge)",
        tiny_atol=dict(value=flows.TINY_ATOL, used_for=["S3-008 remainders (relative control on R1, R2)",
                                                        "S3-023 read segments of every controller cycle",
                                                        "S3-007 Richardson flow differences at the anchors",
                                                        "S3-014 RESET segment"]),
        route_values=dict(
            R_A="route (i) value = DOP853 (rtol 1e-13, atol 1e-15); Radau (rtol 1e-12, atol 1e-14) reported as "
                "|Radau - DOP853|; route (ii) = composite 16-node Gauss-Legendre time of flight + Ridders; claim value = "
                "mean(route i, route ii); |RK - GL| reported",
            R_B="claim value = variational eta(tau) integrated with DOP853; Radau variational at the 7 anchors; ratio "
                "g(Phi)/g(x) with Phi from route (i); Richardson-extrapolated central differences of the flow (h, 2h, "
                "4h, h = 1e-5) at the anchors",
            R_C="x*: dense 2001-point scan, bounded Brent (scipy minimize_scalar 'bounded') on -g, and Ridders root of "
                "g'(x) = 0 (implicit g'); claim value x* = Ridders root of g'; flatness tolerance sqrt(2 eps_g/|g''/g|); "
                "x_c: Ridders root of g(Phi(x))/g(x) - 1 on [0.08, 0.3] with Phi from route (i) DOP853",
            R_D="Newton on the KCL residual (analytic I_v, T_d) with bisection safeguard; band inverse by Ridders on "
                "[0.3, 0.4] (xtol 1e-15); h' implicit (claim value) and 5-point Richardson stencil (h = 1e-4)",
            R_E="time-domain replay, four solves per cycle (holds run), DOP853 declared tolerances = claim values; "
                "cross-checks: GL time-of-flight replay of every case, DOP853 tol/10 replay of every case, Radau replay "
                "of a subset chosen by the rule below",
            R_E_radau_subset_rule="Radau replays: the coarse case plus the principal case(s) whose DOP853 replay has the "
                                  "smallest margin_to_nearest_edge_A at the deciding (final) read; chosen after the "
                                  "DOP853 replay, before any Radau replay",
            R_F="route 1 = rate-scaled clock dz/dtheta = g/g(0.35), terminal event x = x_b, DOP853 rtol 1e-12 atol "
                "1e-14 (Radau same tolerances as cross-check); route 2 = adaptive composite 16-node Gauss-Legendre of "
                "1/g on [0.35, x_b] (1e-12); claim value t_b = mean(route 1 DOP853, route 2); N_out = floor(t_b/1e-6)+1 "
                "evaluated exactly (mpmath, float t_b exact, tau_d = 1e-6 decimal)",
            R_G="v_m(x) = U - d*(x) along each segment; fraction of |dx| in the SET band from the exact Lebesgue "
                "measure of {x: 0.6 <= v_m(x) <= 1.1} (band edges located by Ridders); T and gamma from jart.evaluate"),
        gl_rule=dict(nodes=flows.GL_N, refinement="panel count doubled from 1 until |Q_P - Q_P/2| <= 1e-12 |Q_P|",
                     ridders="fixed 2P panels inside Ridders (P converged at rel/10 on the final bracket), xtol 1e-15, "
                             "root re-checked with the adaptive rule"),
        kcl=dict(method="Newton on R(d) = I(U-d,x) - T(Vg,d), analytic I_v (core.native_current_partials) and T_d, "
                        "bisection safeguard, deterministic start at the lower bracket end",
                 stop="R == 0, Newton step <= max(2 ulp, 1e-18 V), |R| <= 1e-13|I|, or a noise stall below 1e-11 V; "
                      "best-|R| iterate returned", bound_A=core.KCL_BOUND_A, guard_A=core.KCL_GUARD_A),
        derivative_stencils=dict(f_v_step_V=core.HV_STENCIL, f_x_step=core.HX_STENCIL,
                                 rule="5-point central (f(-2h) - 8f(-h) + 8f(h) - f(2h))/(12h)"),
        vg_schedules="E3.10 formed exactly in hundredths of a volt: stepped min(50+(n-1), 60)/100, coarse "
                     "min(50+5(n-1), 80)/100, identical 0.60",
        tol10_plan=["151-state map: DOP853 tol/10 at the 7 anchors and every 10th grid state; GL at 1e-13 on all 151",
                    "clock: GL at 1e-13", "x_c: DOP853 tol/10", "controllers: DOP853 tol/10 replay of all 13 cases",
                    "exposures: scaled clock rtol 1e-13, GL 1e-13"],
        working_interval="[0.04, 0.65] (claims_section03.md Q-3 default)",
        verify_band_rule="inclusive: lower <= y <= upper success; y > upper overshoot; y < lower undershoot",
        not_used=["partii_models.t1r_transients (Radau/QUADPACK/LSODA gate driver)", "partii_models.circuits node routes",
                  "circuits_t1r.solve_series_node (Illinois/FD slope), except as a cross-check of the KCL root",
                  "PCHIP, QUADPACK quad, brentq endpoint roots, LSODA"],
        hidden_numbers_policy="no branch of the code is conditioned on a number printed in a redacted pass rule; fixed "
                              "counts come from this lineage's own calibration, pulse trains run to this lineage's own "
                              "first strictly-outside pulse plus two",
        amendment_1_of_declarations=dict(
            written=now(),
            reason="the laptop is shared with other units (3 slots); measured cost per 5-us Radau write ~10 s unloaded "
                   "and several times more under load, so the plan below is declared before any Radau map run and "
                   "before any controller replay",
            radau_map_subset="Radau endpoints on every 5th state of the 151-state grid (indices 0, 5, ..., 150; 31 "
                             "states) plus the 7 anchors (variational) and S3-001 / S3-002 / S3-011 / S3-013 / S3-014 "
                             "single runs; DOP853 and GL on all 151 states",
            shared_traces="controller cases that share a gate schedule and an initial state are evaluated as prefixes "
                          "of ONE deterministic trace per (schedule, x0): identical from 0.10 (80 writes, calibration), "
                          "0.06, 0.14; stepped from 0.10 (80 writes, calibration), 0.06, 0.14 (run until the fixed "
                          "count and both verify rules have decided); coarse from 0.10. Each rule is applied literally "
                          "to the trace (controllers.apply_rule); the GL-route replay runs every case separately with "
                          "controllers.run as an independent check of the prefix logic",
            omitted_read_sensitivity="S3-050 optional shift computed on the GL route (with and without reads) for the "
                                     "six fixed-count cases, and on DOP853 for id_0.10",
            budget="each command stops itself after S3_BUDGET_S = 200 s of wall time and resumes from per-item "
                   "checkpoints"),
        amendment_2_of_declarations=dict(
            written=now(),
            reason="first map_dop pass (items 0-21, discarded): the DOP853 variational system with rtol 1e-13 on eta "
                   "needed up to 198254 RHS calls for one state because g' (5-point stencil of f) carries ~1e-12 "
                   "relative noise of its individual terms, which cancel near the rate maximum",
            variational_atol=dict(z=flows.DOP853["atol"], eta=flows.VAR_ATOL_ETA,
                                  note="Radau variational uses atol (1e-14, 1e-10)"),
            remainder_atol=dict(w=flows.REM_ATOL[0], e=flows.REM_ATOL[1],
                                note="replaces the 1e-30 of the original declaration for S3-008 (not yet run)"),
            rerun="map_dop restarted from item 0 with these settings; read task re-run (S3-051 uses the variational)"),
        amendment_3_of_declarations=dict(
            written=now(),
            reason="second pass: at x0 = 0.148 DOP853 tried one trial step across the whole 5-us write; an intermediate "
                   "stage at x = -0.648 tripped the |gamma| guard (accepted states never left [0, 1])",
            max_step="duration/16 for every fixed-duration segment (writes, reads, holds, pulses), the variational "
                     "system and the remainders",
            out_of_domain_trial_stages="right-hand side returns NaN for a trial stage outside [0, 1] (solve_ivp rejects "
                                       "and shrinks the step); counted per run; in-domain guard activations still stop "
                                       "the run",
            rerun="every route (i) result recomputed from scratch under amendments 2 and 3 (map grid, all DOP853 traces, "
                  "read, map_static, pulse trains, Radau runs); GL-route results unchanged (no ODE)"),
        amendment_4_of_declarations=dict(
            written=now(),
            reason="third pass: the GL bracket pass at rel 1e-13 did not converge on [0.1568, 0.3555] with 4096 panels: "
                   "the panel-doubling differences plateau at the float64 noise of 1/g",
            rule="bracket growth tested at rel 1e-9; panel count from the adaptive rule at 1e-12 on the final bracket; "
                 "doubling accepted at |Q_P - Q_P/2| <= rel |Q| or at a noise stall (difference did not halve, P >= 8, "
                 "difference <= 1e-11 |Q|), flagged and counted (flows.GL_STATS)",
            rerun="every GL-route result recomputed (map grid, GL traces, GL separate runs, clock, exposures, tol/10)"),
        amendment_5_of_declarations=dict(
            written=now(),
            reason="fourth pass: the GL bracket doubling for the 25-us semigroup endpoint reached x ~ 0.7-0.8 where the "
                   "T >= T0 guard fires (series drop above the device voltage); no accepted state is affected",
            rule="time-of-flight bracket capped to [0, 0.65]; a root beyond the cap raises; every Gauss-Legendre integral "
                 "is split at the channel-region break d*(x) = V_g - V_th (the C1 kink of g, at x ~ 0.355 for the 0.7-V "
                 "write), located by a 65-point scan and Ridders (xtol 1e-15), each piece with the doubling rule; the "
                 "dense-output arrival times bracket each level with the interpolant's own values at the step times",
            rerun="map grid, GL traces, GL separate runs, map_misc and every later GL task recomputed under this rule"),
    )
    # RHS noise floor: KCL root band and the implied relative noise of g (start 'lo' versus 'mid' versus widened)
    rows = []
    for (U, Vg, x) in [(0.7, 0.6, 0.06), (0.7, 0.6, 0.2), (0.7, 0.6, 0.35), (0.7, 0.6, 0.5), (0.7, 0.5, 0.3),
                       (0.2, 0.6, 0.35), (0.1, 0.6, 0.5), (0.4, 0.6, 0.4)]:
        a = core.solve_kcl(U, Vg, x, start="lo")
        b = core.solve_kcl(U, Vg, x, start="mid")
        c = core.solve_kcl(U, Vg, x, lo=min(0, U) - 0.05, hi=max(0, U) + 0.05, start="mid")
        ds = [float(a.d), float(b.d), float(c.d)]
        gs = [float(core.rate(o.vm, o.x)) for o in (a, b, c)]
        exact = mpref.solve_kcl_mp(U, Vg, mpref.N_float_exact(x), float(a.d))
        rows.append(dict(U=U, Vg=Vg, x=x, d_lo=ds[0], d_mid=ds[1], d_widened=ds[2],
                         d_spread_V=max(ds) - min(ds), d_err_vs_mp50_V=[float(v - exact) for v in ds],
                         g_rel_spread=(max(gs) - min(gs)) / abs(gs[1]),
                         R_A=[float(o.R) for o in (a, b, c)]))
    noise = dict(rows=rows, max_d_spread_V=max(r["d_spread_V"] for r in rows),
                 max_g_rel_spread=max(r["g_rel_spread"] for r in rows),
                 max_abs_d_err_vs_mp50_V=max(max(abs(e) for e in r["d_err_vs_mp50_V"]) for r in rows))
    # preserve the 'written' stamps of blocks that already exist on disk (pre-registration record)
    if exists("declarations"):
        old = load("declarations")
        if "written" in old:
            decl["written"] = old["written"]
        for k, v in decl.items():
            if isinstance(v, dict) and "written" in v and isinstance(old.get(k), dict) and "written" in old[k]:
                v["written"] = old[k]["written"]
        if "written_provenance" in old:
            decl["written_provenance"] = old["written_provenance"]
    save("declarations", decl)
    save("noise_floor", noise)
    print(json.dumps(jsonable(noise), indent=1)[:2000])


# ---------------------------------------------------------------------------------------------
# S3-R-READ
# ---------------------------------------------------------------------------------------------
@task
def t_read(args):
    out = {}
    I_star, op = core.h(core.X_TARGET)
    I_star = float(I_star)
    eps = core.EPS_BAND
    lower, upper = (1 - eps) * I_star, (1 + eps) * I_star
    out.update(I_star_A=I_star, I_star_residual_A=float(op.R), I_star_d_V=float(op.d), lower_A=lower, upper_A=upper,
               I_star_mp50_A=mpref.h_mp_at(core.X_TARGET, float(op.d), core.U_READ, core.VG_READ))

    def inv(level, a=0.3, b=0.4):
        F = lambda x: float(core.h(x)[0]) - level
        fa, fb = F(a), F(b)
        assert fa < 0 < fb, (fa, fb)
        x = ridder(F, a, b, xtol=1e-15, rtol=flows.RIDDERS_RTOL, maxiter=200)
        return float(x), F(x)
    out["x_lo"], out["h_x_lo_minus_level_A"] = inv(lower)
    out["x_hi"], out["h_x_hi_minus_level_A"] = inv(upper)
    out["x_lo_narrow"], _ = inv(0.99 * I_star)
    out["x_hi_narrow"], _ = inv(1.01 * I_star)
    # 611-point scan
    xs = np.linspace(0.04, 0.65, 611)
    hv, hp, op = core.h_and_hprime(xs)
    a_ov = core.VG_READ - core.VTH - np.minimum(op.d, 0.0)
    w = np.abs(op.d)
    reg = mosfet.region(core.VG_READ, op.d)
    out["scan611"] = dict(d_min_V=float(op.d.min()), d_max_V=float(op.d.max()), overdrive_V=float(a_ov.min()),
                          triode_all=bool(np.all(reg == "triode")), w_minus_a_max_V=float(np.max(w - a_ov)),
                          h_min_step_A=float(np.min(np.diff(hv))), h_strictly_increasing=bool(np.all(np.diff(hv) > 0)),
                          hprime_min=float(hp.min()), hprime_max=float(hp.max()),
                          hprime_min_x=float(xs[np.argmin(hp)]), max_abs_R_A=float(np.max(np.abs(op.R))),
                          vm_min_V=float(op.vm.min()), vm_max_V=float(op.vm.max()))
    np.savez(ARR / "read_scan611.npz", x=xs, h_A=hv, hprime_A=hp, d_V=op.d, vm_V=op.vm, residual_A=op.R)
    # anchors: implicit vs Richardson (two steps) vs 50-digit reference
    anc = []
    for x in ANCHORS:
        hv1, hp1, op1 = core.h_and_hprime(x)
        fd1 = core.richardson5(lambda s: core.h(s)[0], x, 1e-4)
        fd2 = core.richardson5(lambda s: core.h(s)[0], x, 2e-4)
        ref = mpref.partials_mp(core.U_READ, core.VG_READ, x, float(op1.d))
        anc.append(dict(x=x, h_A=float(hv1), hprime_implicit=float(hp1), hprime_richardson_h1e4=fd1,
                        hprime_richardson_h2e4=fd2, hprime_mp50=float(ref["hprime"]),
                        rel_implicit_vs_richardson=abs(fd1 / float(hp1) - 1),
                        rel_implicit_vs_mp50=abs(float(hp1) / float(ref["hprime"]) - 1)))
    out["anchors"] = anc
    out["max_rel_implicit_vs_richardson"] = max(a["rel_implicit_vs_richardson"] for a in anc)
    out["max_rel_implicit_vs_mp50"] = max(a["rel_implicit_vs_mp50"] for a in anc)
    # S3-020 saturated read counter-example U_r = 0.7 V
    sat = []
    Isat = mosfet.saturation_current(0.6)
    for x in (0.3, 0.35, 0.4, 0.5, 0.6):
        hv2, hp2, op2 = core.h_and_hprime(x, U_r=0.7, Vg_r=0.6)
        fd = core.richardson5(lambda s: core.h(s, U_r=0.7, Vg_r=0.6)[0], x, 1e-4)
        sat.append(dict(x=x, d_V=float(op2.d), region=str(mosfet.region(0.6, float(op2.d))),
                        saturated=bool(float(op2.d) >= 0.38), h_A=float(hv2), h_minus_Isat_A=float(hv2) - Isat,
                        hprime_implicit=float(hp2), hprime_richardson=fd, Td_S=float(op2.Td)))
    out["s3_020"] = dict(Isat_A=Isat, K_times_038sq_A=core.K * 0.38 ** 2, rows=sat,
                         nominal_read_hprime_min=out["scan611"]["hprime_min"])
    # S3-051: h' on 45 points of [0.06, 0.5]; readout multiplier Psi' = h'(Phi) Phi'/h'(x)
    x45 = np.linspace(0.06, 0.5, 45)
    _, hp45, _ = core.h_and_hprime(x45)
    psi = []
    for x in (0.1, 0.2, 0.3):
        phi, eta, _ = flows.integrate_variational(core.U_WRITE, 0.6, x, TAU_W, integ="DOP853")
        hpx = float(core.h_and_hprime(x)[1])
        hpphi = float(core.h_and_hprime(phi)[1])
        Psi = hpphi * eta / hpx
        psi.append(dict(x=x, Phi=phi, Phi_prime=eta, hprime_x=hpx, hprime_Phi=hpphi, Psi_prime=Psi,
                        rel_diff_Psi_vs_Phi=Psi / eta - 1))
    out["s3_051"] = dict(hprime45_max=float(hp45.max()), hprime45_min=float(hp45.min()),
                         max_over_min=float(hp45.max() / hp45.min()), psi=psi)
    np.savez(ARR / "read_hprime45.npz", x=x45, hprime_A=hp45)
    out["validity"] = [validity.run_entry("read_scan611 (U_r 0.2 V, V_g 0.6 V, frozen states)", "static",
                                          out["scan611"]["vm_min_V"], out["scan611"]["vm_max_V"])]
    save("read", out)
    print(json.dumps(jsonable({k: v for k, v in out.items() if k not in ("anchors",)}), indent=1)[:3000])


# ---------------------------------------------------------------------------------------------
# S3-R-MAP static parts
# ---------------------------------------------------------------------------------------------
@task
def t_map_static(args):
    out = {}
    xs = np.linspace(0.04, 0.65, 2001)
    vgs = [v / 100 for v in range(50, 61)] + [0.65]
    pos = []
    arrs = {"x": xs}
    for vg in vgs:
        gv, op = core.g(core.U_WRITE, vg, xs)
        pos.append(dict(U=core.U_WRITE, Vg=vg, g_min=float(gv.min()), x_at_min=float(xs[np.argmin(gv)]),
                        g_at_065=float(gv[-1]), max_abs_R=float(np.max(np.abs(op.R))), vm_min=float(op.vm.min()),
                        vm_max=float(op.vm.max())))
        arrs[f"g_U0.7_Vg{vg:.2f}"] = gv
        arrs[f"vm_U0.7_Vg{vg:.2f}"] = op.vm
    gv, op = core.g(core.U_READ, core.VG_READ, xs)
    pos.append(dict(U=core.U_READ, Vg=core.VG_READ, g_min=float(gv.min()), x_at_min=float(xs[np.argmin(gv)]),
                    g_at_065=float(gv[-1]), max_abs_R=float(np.max(np.abs(op.R))), vm_min=float(op.vm.min()),
                    vm_max=float(op.vm.max())))
    arrs["g_U0.2_Vg0.60"] = gv
    arrs["vm_U0.2_Vg0.60"] = op.vm
    out["s3_009_g_positive"] = dict(n_points=2001, interval=[0.04, 0.65], rows=pos,
                                    global_min=min(r["g_min"] for r in pos))
    # S3-052 weak biases, 123-point grid
    x123 = np.linspace(0.04, 0.65, 123)
    weak = []
    for U in (0.1, 0.2, 0.3, 0.4):
        gv, op = core.g(U, 0.6, x123)
        weak.append(dict(U=U, Vg=0.6, g_min=float(gv.min()), x_at_min=float(x123[np.argmin(gv)]),
                         g_at_065=float(gv[-1]), g_at_004=float(gv[0]), vm_min=float(op.vm.min()),
                         vm_max=float(op.vm.max())))
        arrs[f"g123_U{U:.1f}"] = gv
    arrs["x123"] = x123
    out["s3_052"] = weak
    # S3-012: zero source
    x101 = np.linspace(0.0, 1.0, 101)
    zr = []
    for vg in (0.0, 0.3, 0.5, 0.6, 0.65, 0.8):
        gv, op = core.g(0.0, vg, x101)
        opw = core.solve_kcl(0.0, vg, x101, lo=-1e-3, hi=1e-3, start="lo")
        gw = core.rate(opw.vm, opw.x)
        zr.append(dict(Vg=vg, max_abs_g=float(np.max(np.abs(gv))), max_abs_d=float(np.max(np.abs(op.d))),
                       widened_bracket_max_abs_d_V=float(np.max(np.abs(opw.d))),
                       widened_bracket_max_abs_g=float(np.max(np.abs(gw)))))
    holds = []
    for integ in ("DOP853", "Radau"):
        for x0 in (0.06, 0.2, 0.35, 0.5, 0.65):
            for tau in (1e-6, 4e-6):
                r = flows.integrate_segment(0.0, 0.6, x0, tau, integ=integ)
                holds.append(dict(integ=integ, x0=x0, tau=tau, dx=r.x_end - x0, nfev=r.nfev))
    mpz = [dict(x=x, g_mp50=mpref.g_mp_at(0.0, 0.6, x, 0.0)) for x in (0.0, 0.06, 0.35, 0.65, 1.0)]
    out["s3_012"] = dict(rate_rows=zr, max_abs_g_U0=max(r["max_abs_g"] for r in zr),
                         max_abs_g_widened=max(r["widened_bracket_max_abs_g"] for r in zr),
                         max_abs_d_widened_V=max(r["widened_bracket_max_abs_d_V"] for r in zr),
                         holds=holds, max_abs_hold_dx=max(abs(h["dx"]) for h in holds), mp50_zero_rate=mpz)
    # S3-003: rate maximum
    gv, op = core.g(core.U_WRITE, 0.6, xs)
    i = int(np.argmax(gv))
    a, b = float(xs[i - 1]), float(xs[i + 1])
    res = minimize_scalar(lambda x: -float(core.g(core.U_WRITE, 0.6, x)[0]), bounds=(a, b), method="bounded",
                          options=dict(xatol=1e-12, maxiter=500))
    gp = lambda x: float(core.g_and_gprime(core.U_WRITE, 0.6, x)[1])
    gpa, gpb = gp(a), gp(b)
    x_root = float(ridder(gp, a, b, xtol=1e-15, rtol=flows.RIDDERS_RTOL, maxiter=200))
    g_root = float(core.g(core.U_WRITE, 0.6, x_root)[0])
    g2 = core.richardson5(lambda s: core.g_and_gprime(core.U_WRITE, 0.6, s)[1], x_root, 1e-4)
    noise = load("noise_floor")["max_g_rel_spread"] if exists("noise_floor") else 3e-13
    flat = math.sqrt(2 * noise / abs(g2 / g_root))
    sub = (xs >= 0.08) & (xs <= 0.4)
    out["s3_003"] = dict(scan_n=2001, scan_argmax_x=float(xs[i]), scan_max_g=float(gv[i]),
                         scan_argmax_in_08_04=bool(0.08 <= xs[i] <= 0.4),
                         scan_argmax_sub_08_04=float(xs[sub][np.argmax(gv[sub])]),
                         bracket=[a, b], gprime_at_bracket=[gpa, gpb],
                         x_star_brent=float(res.x), g_brent=float(-res.fun), brent_nfev=int(res.nfev),
                         x_star_gprime_root=x_root, g_x_star=g_root, gprime_at_root=gp(x_root),
                         g_second_derivative=g2, g2_over_g=g2 / g_root,
                         eps_g_used=noise, flatness_tolerance_x=flat,
                         brent_minus_root=float(res.x) - x_root,
                         g_brent_over_g_root_minus_1=float(-res.fun) / g_root - 1)
    np.savez(ARR / "rate_scans.npz", **arrs)
    out["validity"] = [validity.run_entry(f"rate scan U={r['U']} Vg={r['Vg']} (frozen states [0.04,0.65])", "static",
                                          r["vm_min"], r["vm_max"]) for r in pos]
    out["validity"] += [validity.run_entry(f"weak-bias rate scan U={r['U']} Vg=0.6", "static", r["vm_min"],
                                           r["vm_max"]) for r in weak]
    save("map_static", out)
    print(json.dumps(jsonable({k: out[k] for k in ("s3_003",)}), indent=1))
    print("g_min", out["s3_009_g_positive"]["global_min"], "U0 max", out["s3_012"]["max_abs_g_U0"])



# ---------------------------------------------------------------------------------------------
# A01.2 / A02.1 50-digit checks
# ---------------------------------------------------------------------------------------------
@task
def t_mp_checks(args):
    out = dict(gprime=[], hprime=[], kcl=[], y_vs_mp=[])
    for x in ANCHORS:
        gv, gp, op = core.g_and_gprime(core.U_WRITE, 0.6, x)
        ref = mpref.partials_mp(core.U_WRITE, 0.6, x, float(op.d))
        direct = mpref.composite_derivative_mp(core.U_WRITE, 0.6, x, float(op.d), "g")
        out["gprime"].append(dict(x=x, gprime=float(gp), gprime_mp50_implicit=float(ref["gprime"]),
                                  gprime_mp50_direct=float(direct),
                                  rel_vs_implicit=abs(float(gp) / float(ref["gprime"]) - 1),
                                  rel_implicit_vs_direct=float(abs(ref["gprime"] / direct - 1))))
        hv, hp, oph = core.h_and_hprime(x)
        refh = mpref.partials_mp(core.U_READ, core.VG_READ, x, float(oph.d))
        directh = mpref.composite_derivative_mp(core.U_READ, core.VG_READ, x, float(oph.d), "h")
        out["hprime"].append(dict(x=x, hprime=float(hp), hprime_mp50=float(refh["hprime"]),
                                  hprime_mp50_direct=float(directh),
                                  rel=abs(float(hp) / float(refh["hprime"]) - 1),
                                  rel_implicit_vs_direct=float(abs(refh["hprime"] / directh - 1))))
    pts = [(0.7, 0.6, 0.06), (0.7, 0.6, 0.2), (0.7, 0.5, 0.3), (0.7, 0.65, 0.4), (0.2, 0.6, 0.35), (0.2, 0.6, 0.6),
           (0.1, 0.6, 0.35), (0.4, 0.6, 0.5), (-0.7, 0.6, 0.5)]
    for (U, Vg, x) in pts:
        op = core.solve_kcl(U, Vg, x)
        out["kcl"].append(dict(U=U, Vg=Vg, x=x, R_float_A=float(op.R),
                               R_mp50_at_float_root_A=mpref.kcl_residual_at_float_root(U, Vg, x, float(op.d))))
    if exists("trace_stepped_0.10_DOP853"):
        recs = load("trace_stepped_0.10_DOP853")["records"]
        for r in recs[15:21]:
            ymp = mpref.h_mp_at(r["x_n"], r["d_read"], core.U_READ, core.VG_READ)
            out["y_vs_mp"].append(dict(n=r["n"], x_n=r["x_n"], y=r["y"], y_mp50=float(ymp), diff_A=r["y"] - float(ymp)))
    out["max_rel_gprime"] = max(r["rel_vs_implicit"] for r in out["gprime"])
    out["max_rel_hprime"] = max(r["rel"] for r in out["hprime"])
    out["max_abs_kcl_mp50_A"] = max(abs(r["R_mp50_at_float_root_A"]) for r in out["kcl"])
    save("mp_checks", out)
    print(json.dumps(jsonable({k: out[k] for k in ("max_rel_gprime", "max_rel_hprime", "max_abs_kcl_mp50_A")})))


