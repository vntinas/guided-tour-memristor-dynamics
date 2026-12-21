"""Assemble the deliverables of unit s3 (primary lineage) from the task checkpoints.

Writes into data/s2s4/s3/primary/: claims_values.json, metadata.json, validity_bands.json, self_checks.json,
arrays/*.npz, fig/FIG-S3-MAPS/*, fig/FIG-S3-PROG/*.  Raw quantities only: no PASS/FAIL against hidden values.

    tools/slot.sh --wait 240 -- python3 -B -m s2s4_s3.assemble
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

from . import core
from .common import (ANCHORS, ARR, CASES, CK, CLOCK_X, DATA, EXPO_U, GRID151, PRINCIPAL, RADAU_MAP_IDX, ROOT, TRACES,
                     exists, jsonable, load)
from .tasks_dyn import _trace_name, derive_cases

PKG = Path(__file__).resolve().parent
FIG = DATA / "fig"
ROWS = {
    "S3-R-MAP": ["S3-001", "S3-002", "S3-003", "S3-004", "S3-005", "S3-006", "S3-007", "S3-008", "S3-009", "S3-010",
                 "S3-011", "S3-012", "S3-013", "S3-014", "S3-024", "S3-052", "S3-063"],
    "S3-R-READ": ["S3-015", "S3-016", "S3-017", "S3-018", "S3-019", "S3-020", "S3-051"],
    "S3-R-CTRL": ["S3-022", "S3-023", "S3-025", "S3-026", "S3-027", "S3-028", "S3-029", "S3-030", "S3-031", "S3-032",
                  "S3-033", "S3-034", "S3-035", "S3-036", "S3-037", "S3-038", "S3-039", "S3-040", "S3-041", "S3-042",
                  "S3-050", "S3-061", "S3-062", "S3-F02"],
    "S3-R-EXPO": ["S3-044", "S3-045", "S3-046", "S3-047", "S3-048", "S3-064"],
    "S3-R-VALID": ["S3-049", "S3-P03"],
}
ROW_OF = {c: r for r, cs in ROWS.items() for c in cs}
TASK_ROW = {"read": "S3-R-READ", "map_static": "S3-R-MAP", "map_dop": "S3-R-MAP", "map_radau": "S3-R-MAP",
            "map_var_radau": "S3-R-MAP", "map_misc": "S3-R-MAP", "map_tol10": "S3-R-MAP", "misc_radau": "S3-R-MAP",
            "traces": "S3-R-CTRL", "ctrl_gl_separate": "S3-R-CTRL", "ctrl_noread": "S3-R-CTRL",
            "expo": "S3-R-EXPO", "expo_trains": "S3-R-EXPO", "valid": "S3-R-VALID", "declare": "shared",
            "mp_checks": "shared"}

M_ODE = dict(integrator="scipy DOP853 (rtol 1e-13, atol 1e-15) = claim value; scipy Radau (rtol 1e-12, atol 1e-14) "
                        "cross-check; restart at every edge, increment variable", root="Newton (analytic I_v, T_d) + "
             "bisection safeguard for the KCL; Ridders (xtol 1e-15) for the time-of-flight endpoint",
             quadrature="composite 16-node Gauss-Legendre, panel doubling to 1e-12", other="claim value = mean(route i "
             "DOP853, route ii GL)")
M_READ = dict(integrator="none (static) except S3-051 Phi, Phi' from the DOP853 variational system",
              root="Newton (analytic I_v, T_d) + bisection safeguard (KCL); Ridders on [0.3, 0.4] xtol 1e-15 (inverse)",
              quadrature="none", other="h' implicit formula (claim value); 5-point Richardson stencil h = 1e-4; 50-digit "
              "mpmath reference (A02.1)")
M_CTRL = dict(integrator="scipy DOP853 (rtol 1e-13, atol 1e-15; reads atol 1e-30) per segment, four solves per cycle, "
                         "holds run = claim values; cross-checks DOP853 tol/10, Radau subset, GL time-of-flight replay",
              root="Newton + bisection KCL; Ridders time of flight (GL replay only)",
              quadrature="Gauss-Legendre (GL replay only)", other="controller rules of claims03 3.3 literally, inclusive band")
M_EXPO = dict(integrator="scipy DOP853 rate-scaled clock dz/dtheta = g/g(0.35), terminal event x = x_b, rtol 1e-12 "
                         "atol 1e-14 (Radau cross-check)", root="event location (solve_ivp); x_b by Ridders (read row)",
              quadrature="adaptive composite 16-node Gauss-Legendre on [0.35, x_b], 1e-12",
              other="t_b = mean(DOP853 clock, GL); N_out = floor(t_b/1e-6)+1 in 60-digit mpmath")
M_VALID = dict(integrator="none (uses the DOP853 controller and map trajectories)", root="Ridders on v_m(x) - band edge",
               quadrature="none", other="Lebesgue measure of {x: v_m(x) in [0.6, 1.1] V} along each segment; T, gamma from "
                                    "jart.evaluate")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def merged(prefix: str) -> list:
    rows = []
    for f in sorted(CK.glob(f"{prefix}_*.json")):
        rows += json.loads(f.read_text())["rows"]
    return rows


def _merge_mons(ms: list) -> dict:
    """Merge Monitor.as_dict() records of several commands (the trace was resumed)."""
    ms = [m for m in ms if m.get("n_rhs_calls", 0) > 0] or ms[:1]
    g = [m["jart_guard"] for m in ms]
    return dict(n_rhs_calls=sum(m["n_rhs_calls"] for m in ms),
                max_abs_kcl_residual_A=max(m["max_abs_kcl_residual_A"] for m in ms),
                kcl_bound_met_at_every_call=all(m["kcl_bound_met_at_every_call"] for m in ms),
                vm_min_V=min(m["vm_min_V"] for m in ms), vm_max_V=max(m["vm_max_V"] for m in ms),
                jart_guard=dict(T_max_K=max(x["T_max_K"] for x in g), T_min_K=min(x["T_min_K"] for x in g),
                                gamma_abs_max=max(x["gamma_abs_max"] for x in g)))


PRODUCER = {"read": "read", "map_static": "map_static", "map_dop": "map_dop", "map_misc": "map_misc",
            "map_tol10": "map_tol10", "map_radau": "map_radau", "map_var_radau": "map_var_radau",
            "misc_radau": "misc_radau", "expo": "expo", "expo_trains": "expo_trains", "valid": "valid",
            "mp_checks": "mp_checks", "ctrl_gl_separate": "ctrl_gl_separate", "ctrl_noread": "ctrl_noread",
            "declarations": "declare", "noise_floor": "declare"}


def _provenance(wt: list) -> dict:
    """For every checkpoint used: file mtime and the last successful producing command (finished time, code hashes)."""
    import datetime as _d
    out = {}
    for f in sorted(CK.glob("*.json")):
        if f.name.endswith(".partial.json") or f.stem in ("walltimes", "unit_tests", "pilot_timings",
                                                          "radau_subset_selection"):
            continue
        task = PRODUCER.get(f.stem, "traces" if f.stem.startswith("trace_") else None)
        mt = _d.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")
        ent = [e for e in wt if e["task"] == task and e["status"] == "ok" and e["finished"] >= mt[:19]] if task else []
        e = min(ent, key=lambda e: e["finished"]) if ent else None
        out[f.name] = dict(mtime=mt, producing_task=task, command_finished=e["finished"] if e else None,
                           code_sha256_16=(e or {}).get("code_sha256"))
    out["_note"] = ("code_sha256_16 is recorded for every command run after hash stamping was added (2026-11-01 14:2x); "
                    "the checkpoints of chain2 run 1 (14:08-14:17: map_dop, traces GL and Radau, ctrl_gl_separate, "
                    "ctrl_noread, map_misc, map_tol10) were produced with flows.py, core.py, controllers.py identical to "
                    "the final revision; the only later edits are the Radau clock stop level in tasks_dyn.misc_radau "
                    "(misc_radau rerun after it), the declaration-stamp preservation in tasks_static.t_declare, the "
                    "hash stamping in run_s3, assemble.py and the tests. The 24 checkpoints recomputed with the final "
                    "code (14:25-14:36: read, map_static, all DOP853 and DOP853_tol10 traces, expo, expo_trains, "
                    "mp_checks, valid, map_var_radau, map_radau) are value-identical to their copies in "
                    "superseded_pre_final_code (wall times and monitor counters excluded)")
    return out


def _gl_stats() -> dict:
    """Sum of the per-command GL counters recorded in walltimes.json (amendments 4 and 5)."""
    wt = load("walltimes")
    out = dict(n_calls=0, n_stalled=0, n_split=0, max_stalled_rel_diff=0.0)
    for e in wt:
        g = e.get("gl_stats") or {}
        out["n_calls"] += g.get("n_calls", 0)
        out["n_stalled"] += g.get("n_stalled", 0)
        out["n_split"] += g.get("n_split", 0)
        out["max_stalled_rel_diff"] = max(out["max_stalled_rel_diff"], g.get("max_stalled_rel_diff", 0.0))
    out["note"] = ("counted over every command recorded since the GL counters were added (including superseded "
                   "passes); a stall accepts a doubling difference that stopped halving, <= 1e-11 relative")
    return out


def C(row, status, quantity, value, units, precision="float64", method=None, supporting=None, arrays=None, notes=""):
    return dict(row=row, status=status, quantity=quantity, value=value, units=units, precision=precision,
                method=method or {}, supporting=supporting or {}, arrays=arrays or [], notes=notes)


def not_computed(cid, reason, quantity=""):
    return C(ROW_OF[cid], "not_computed", quantity, None, "", method={}, notes=reason)


# ---------------------------------------------------------------------------------------------
def build():
    claims = {}
    selfc = {}
    vlog = []
    decl = load("declarations")
    noise = load("noise_floor")
    rd = load("read")
    ms = load("map_static")
    mm = load("map_misc")
    I_star, lower, upper = rd["I_star_A"], rd["lower_A"], rd["upper_A"]

    # ---------------- map grid ----------------
    g151 = sorted(load("map_dop")["rows"], key=lambda r: r["i"])
    assert len(g151) == 151 and [r["i"] for r in g151] == list(range(151))
    rad = {r["i"]: r for r in load("map_radau")["rows"]} if exists("map_radau") else {}
    mr = load("misc_radau") if exists("misc_radau") else {}
    x0 = np.array([r["x0"] for r in g151])
    phi_dop = np.array([r["phi_dop"] for r in g151])
    phi_gl = np.array([r["phi_gl"] for r in g151])
    phi_mean = 0.5 * (phi_dop + phi_gl)
    phi_rad = np.array([rad[i]["phi_radau"] if i in rad else np.nan for i in range(151)])
    eta = np.array([r["eta"] for r in g151])
    ratio = np.array([r["ratio"] for r in g151])
    z_dop = np.array([r["z_dop"] for r in g151])
    np.savez(ARR / "map151.npz", initial_states=x0, final_states_mean=phi_mean, final_states_dop853=phi_dop,
             final_states_gl=phi_gl, final_states_radau=phi_rad, increment_dop853=z_dop, map_derivative_variational=eta,
             map_derivative_ratio=ratio)
    n_rad = int(np.sum(np.isfinite(phi_rad)))
    max_dg = float(np.max(np.abs(phi_dop - phi_gl)))
    max_rd = float(np.nanmax(np.abs(phi_rad - phi_dop))) if n_rad else None
    rel_eta_ratio = np.abs(eta / ratio - 1)
    mons = [r["mon"] for r in g151]
    kcl_max_map = max(m["max_abs_kcl_residual_A"] for m in mons)

    # S3-001
    s1 = mm["s3_001"]
    r1 = mr.get("s3_001", {})
    claims["S3-001"] = C("S3-R-MAP", "computed", "Phi^tau(0.2), theta = (0.7 V, 0.6 V), tau = 5 us", s1["phi_mean"], "-",
                         method=M_ODE, supporting=dict(
                             phi_dop853=s1["phi_dop"], phi_gl=s1["phi_gl"], phi_radau=r1.get("phi_radau"),
                             dop853_minus_gl=s1["dop_minus_gl"],
                             radau_minus_dop853=(r1["phi_radau"] - s1["phi_dop"]) if r1 else None,
                             tof_identity_int_0p2_to_phi_ds_over_g_s=s1["tof_at_mean_s"],
                             tof_identity_rel_dev_from_5us=s1["tof_rel_dev"],
                             tof_identity_rel_dev_at_dop853_endpoint=s1["tof_at_dop_rel_dev"],
                             rounded_4_decimals=round(s1["phi_mean"], 4),
                             max_abs_kcl_residual_A=s1["mon"]["max_abs_kcl_residual_A"]))
    # S3-002
    s2 = mm["s3_002"]
    clk = np.load(ARR / "clock.npz")
    radclk = np.load(ARR / "clock_radau.npz")["clock_t_radau_s"] if (ARR / "clock_radau.npz").exists() else None
    claims["S3-002"] = C("S3-R-MAP", "computed",
                         "T(x_k) - T(0.2) = int_0.2^x_k ds/g at 140 arrival states linspace(0.2+1e-6, 0.38, 140)",
                         dict(array="arrays/clock.npz:clock_t_mean_s", first=s2["t_first_s"], last=s2["t_last_s"]), "s",
                         method=dict(M_ODE, other="claim value = mean(route i DOP853 dense output + Ridders on the "
                                                  "interpolant, route ii GL per level)"),
                         supporting=dict(max_rel_dop853_vs_gl=s2["max_rel_ode_vs_gl"],
                                         max_rel_gl_vs_gl_1e13=s2["max_rel_gl_vs_gl13"],
                                         max_rel_radau_vs_gl=(float(np.max(np.abs(radclk / clk["clock_t_gl_s"] - 1)))
                                                              if radclk is not None else None),
                                         t_at_x_0p38_event_s=s2["t_event_038_s"],
                                         interpolated_arrival_at_x_f_loglinear_s=s2["loglinear_interp_t_at_xf_s"],
                                         interpolated_arrival_rel_dev_from_5us=s2["loglinear_interp_rel_dev"],
                                         exact_tof_at_x_f_rel_dev_from_5us=s2["exact_tof_at_xf_rel_dev"],
                                         dop853_nfev=s2["ode_nfev"]),
                         arrays=["arrays/clock.npz", "arrays/clock_radau.npz", "fig/FIG-S3-MAPS/panel_a_clock.npz"],
                         notes="clock_x grid taken from claims03 5 FIG-S3-A (linspace(0.2+1e-6, 0.38, 140)).")
    # S3-003
    s3 = ms["s3_003"]
    claims["S3-003"] = C("S3-R-MAP", "computed", "x* = argmax g_theta(x), theta = (0.7 V, 0.6 V), on [0.04, 0.65]",
                         s3["x_star_gprime_root"], "-", method=dict(integrator="none", root="Ridders on implicit g'(x)=0",
                                                                     quadrature="none",
                                                                     other="2001-point scan + bounded Brent on -g"),
                         supporting=dict(g_x_star_per_s=s3["g_x_star"], x_star_bounded_brent=s3["x_star_brent"],
                                         brent_minus_root=s3["brent_minus_root"],
                                         scan_argmax_x=s3["scan_argmax_x"], scan_argmax_in_0p08_0p4=s3["scan_argmax_in_08_04"],
                                         g2_over_g=s3["g2_over_g"], eps_g_rhs_noise=s3["eps_g_used"],
                                         flatness_tolerance_x=s3["flatness_tolerance_x"],
                                         gprime_at_root=s3["gprime_at_root"]),
                         notes="The sub-item 'relative drop g(original x)/g(x*) - 1' needs the hidden original location and "
                               "is not computed. The flatness-limited resolution of x* is sqrt(2 eps_g/|g''/g|).")
    # S3-004 / S3-005 / S3-006
    s4 = mm["s3_004"]
    mt = load("map_tol10") if exists("map_tol10") else {}
    sign_pat = np.sign(eta - 1)
    below = x0 < s4["x_c"]
    pat_ok = bool(np.all(sign_pat[below] > 0) and np.all(sign_pat[~below] < 0))
    n_changes151 = int(np.sum(sign_pat[:-1] * sign_pat[1:] < 0))
    claims["S3-004"] = C("S3-R-MAP", "computed", "x_c with dPhi/dx(x_c) = 1, i.e. g(Phi(x_c)) = g(x_c), tau = 5 us",
                         s4["x_c"], "-", method=dict(M_ODE, root="Ridders on g(Phi(x))/g(x) - 1 (xtol 1e-14), Phi by "
                                                                 "DOP853"),
                         supporting=dict(bracket=s4["bracket"], F_at_bracket=s4["F_at_bracket"],
                                         bracket_widened=s4["bracket_widened"], x_c_gl_route=s4["x_c_gl_route"],
                                         x_c_dop853_minus_gl=s4["x_c_dop_minus_gl"], x_c_dop853_tol10=mt.get("x_c_tol10"),
                                         F_at_x_c=s4["F_at_x_c"], sign_scan_points=s4["sign_scan_n"],
                                         sign_changes_on_0p06_0p5=s4["sign_changes"],
                                         sign_changes_on_151_grid_variational=n_changes151,
                                         unique_crossing=bool(s4["sign_changes"] == 1 and n_changes151 == 1)),
                         arrays=["arrays/unit_sensitivity_scan201.npz"])
    s5 = mm["s3_005"]
    ok5 = bool(s5["margin_xstar_minus_xc"] > 0 and s5["margin_Phixc_minus_xstar"] > 0 and s5["g_increasing_on_xc_xstar"])
    claims["S3-005"] = C("S3-R-MAP", "computed", "ordering x_c < x* < Phi(x_c); g increasing on [x_c, x*]; "
                         "g(Phi(x_c)) = g(x_c)", dict(orderings_hold=ok5,
                                                       margins_ge_0p05=bool(min(s5["margin_xstar_minus_xc"],
                                                                                s5["margin_Phixc_minus_xstar"]) >= 0.05),
                                                       ratio_condition_le_1e9=bool(abs(s5["ratio_minus_1"]) <= 1e-9)),
                         "-", method=M_ODE, supporting=s5)
    claims["S3-006"] = C("S3-R-MAP", "computed", "sign(dPhi/dx - 1) on the 151-point grid: + for x < x_c, - for x > x_c",
                         dict(pattern_exact=pat_ok, n_positive=int(np.sum(sign_pat > 0)), n_negative=int(np.sum(sign_pat < 0)),
                              n_zero=int(np.sum(sign_pat == 0))), "-",
                         method=dict(M_ODE, other="variational eta (DOP853) decides the sign"),
                         supporting=dict(x_c=s4["x_c"], min_abs_eta_minus_1=float(np.min(np.abs(eta - 1))),
                                         eta_minus_1_at_x_0p5=float(eta[-1] - 1),
                                         max_rel_variational_vs_ratio_151=float(rel_eta_ratio.max()),
                                         sign_changes=n_changes151),
                         arrays=["arrays/map151.npz", "fig/FIG-S3-MAPS/panel_c_sensitivity.npz"])
    # S3-007
    anc = mm["s3_007_anchors"]
    vr = {r["x0"]: r for r in load("map_var_radau")["rows"]} if exists("map_var_radau") else {}
    for a in anc:
        a["eta_radau"] = vr[a["x"]]["eta"] if a["x"] in vr else None
        a["rel_radau_vs_dop853"] = (abs(a["eta_radau"] / a["eta"] - 1) if a["eta_radau"] is not None else None)
    claims["S3-007"] = C("S3-R-MAP", "computed", "dPhi/dx at the seven anchors and on the 151-point grid",
                         dict(anchors={str(a["x"]): a["eta"] for a in anc},
                              grid="arrays/map151.npz:map_derivative_variational"), "-",
                         method=dict(M_ODE, other="variational eta (DOP853) = claim value; ratio g(Phi)/g(x); Richardson "
                                                  "of central flow differences h = 1e-5, 2e-5, 4e-5 (atol 1e-30)"),
                         supporting=dict(max_rel_variational_vs_ratio_151=float(rel_eta_ratio.max()),
                                         max_rel_fd_vs_variational_anchors=max(a["rel_fd_vs_eta"] for a in anc),
                                         max_rel_variational_vs_ratio_anchors=max(a["rel_eta_vs_ratio"] for a in anc),
                                         max_rel_radau_vs_dop853_variational=max(
                                             [a["rel_radau_vs_dop853"] for a in anc if a["rel_radau_vs_dop853"] is not None],
                                             default=None), anchors=anc),
                         arrays=["arrays/map151.npz"])
    # S3-008
    s8 = mm["s3_008"]
    claims["S3-008"] = C("S3-R-MAP", "computed", "slopes of log|R1|, log|R2| versus log tau (three smallest tau), x0 = 0.2",
                         dict(slope_R1=s8["slope_R1_3smallest"], slope_R2=s8["slope_R2_3smallest"],
                              both_in_1p85_2p15=bool(1.85 <= s8["slope_R1_3smallest"] <= 2.15
                                                     and 1.85 <= s8["slope_R2_3smallest"] <= 2.15)), "-",
                         method=dict(integrator="DOP853 rtol 1e-13, atol 1e-30 on the integrated remainders w, e",
                                     root="Newton KCL", quadrature="none", other="g' implicit"),
                         supporting=s8)
    # S3-009
    s9 = ms["s3_009_g_positive"]
    claims["S3-009"] = C("S3-R-MAP", "computed", "min g on [0.04, 0.65] for (0.7 V, V_g in 0.50..0.60, 0.65) and the read; "
                         "local 5-us increments on the 151 grid", dict(min_g_all_pairs=s9["global_min"],
                                                                      all_g_gt_1e12=bool(s9["global_min"] > 1e-12),
                                                                      min_local_increment=float(z_dop.min()),
                                                                      all_increments_positive=bool(np.all(z_dop > 0))),
                         "1/s; -", method=dict(M_ODE, other="2001-point exact-rate scans; increments are the DOP853 "
                                                            "increment variable z(tau)"),
                         supporting=dict(rows=s9["rows"], increment_at_x_0p5=float(z_dop[-1]),
                                         increment_over_tau_g_at_0p5=float(z_dop[-1] / (5e-6 * g151[-1]["g_x"]))),
                         arrays=["arrays/rate_scans.npz", "arrays/map151.npz"])
    # S3-010
    s10 = mm["s3_010"]
    claims["S3-010"] = C("S3-R-MAP", "computed", "Phi strictly increasing on [0.06, 0.5] and dPhi/dx > 0",
                         dict(strictly_increasing_1001=s10["strictly_increasing"], eta_positive_151=bool(np.all(eta > 0))),
                         "-", method=M_ODE, supporting=dict(min_neighbour_step_1001=s10["min_neighbour_step"],
                                                            min_eta_151=float(eta.min()),
                                                            route_1001="GL time of flight"),
                         arrays=["arrays/map_1001_gl.npz"])
    # S3-011
    semi = mm["s3_011"]
    for s in semi:
        q = mr.get(f"s3_011_{s['x0']}")
        if q:
            s["five_radau"], s["one_radau"], s["five_minus_one_radau"] = q["five_radau"], q["one_radau"], q["five_minus_one"]
    claims["S3-011"] = C("S3-R-MAP", "computed", "|Phi after five 5-us pulses with 1-us holds - Phi^{25 us}| at x0 in "
                         "{0.1, 0.2, 0.3}", {str(s["x0"]): s["five_minus_one"] for s in semi}, "-", method=M_ODE,
                         supporting=dict(rows=semi))
    # S3-012
    s12 = ms["s3_012"]
    claims["S3-012"] = C("S3-R-MAP", "computed", "g at U = 0 (KCL solved, no shortcut on the rate) and hold-segment change",
                         dict(max_abs_g_U0=s12["max_abs_g_U0"], max_abs_hold_dx=s12["max_abs_hold_dx"],
                              g_le_1e12=bool(s12["max_abs_g_U0"] <= 1e-12),
                              hold_le_1e13=bool(s12["max_abs_hold_dx"] <= 1e-13)), "1/s; -",
                         method=dict(M_ODE, other="widened KCL bracket [-1e-3, 1e-3] V as the no-shortcut solve; 50-digit "
                                                  "zero-rate identity (A01.2)"),
                         supporting=dict(max_abs_g_widened_bracket=s12["max_abs_g_widened"],
                                         max_abs_d_widened_bracket_V=s12["max_abs_d_widened_V"],
                                         mp50_zero_rate=s12["mp50_zero_rate"], hold_runs=s12["holds"]))
    # S3-013
    s13 = mm["s3_013"]
    r13 = mr.get("s3_013_014", {})
    claims["S3-013"] = C("S3-R-MAP", "computed", "Phi(0.2): (0.7 V, 5 us) minus (0.35 V, 10 us), V_g = 0.6 V",
                         s13["difference"], "-", method=M_ODE,
                         supporting=dict(s13, phi_035V_10us_radau=r13.get("phi_035V_10us_radau"),
                                         abs_difference_gt_1e3=bool(abs(s13["difference"]) > 1e-3)))
    # S3-014
    s14 = mm["s3_014"]
    claims["S3-014"] = C("S3-R-MAP", "computed", "U = -0.7 V, V_g = 0.6 V, x0 = 0.5, 5 us: decrease and signed "
                         "time-of-flight identity", dict(state_decreases=s14["decreases"],
                                                         signed_tof_rel_dev_from_tau=s14["signed_tof_rel_dev"]), "-",
                         method=dict(M_ODE, integrator="DOP853 rtol 1e-13, atol 1e-30 (Radau cross-check)"),
                         supporting=dict(s14, z_radau=r13.get("s3_014_z_radau")),
                         notes="Optional in the recipe. Reverse MOSFET branch; device voltage is outside the fitted RESET "
                               "band (model extrapolation, validity log).")
    # S3-024
    cyc_inc = []
    for sched, xx0 in TRACES:
        if exists(_trace_name(sched, xx0, "DOP853")):
            for r in load(_trace_name(sched, xx0, "DOP853"))["records"]:
                cyc_inc.append(r["x_end"] - r["x_before"])
    claims["S3-024"] = C("S3-R-MAP", "computed", "g > 0 on [0.04, 0.65] for every write gate and the read; x_n > x_(n-1) in "
                         "every replayed cycle", dict(min_g=s9["global_min"], g_positive=bool(s9["global_min"] > 0),
                                                      min_cycle_increment=min(cyc_inc) if cyc_inc else None,
                                                      all_cycle_increments_positive=bool(cyc_inc and min(cyc_inc) > 0)),
                         "1/s; -", method=M_CTRL, supporting=dict(n_cycles=len(cyc_inc), working_interval=[0.04, 0.65]))
    # S3-052
    w = ms["s3_052"]
    claims["S3-052"] = C("S3-R-MAP", "computed", "min g_(U, 0.6 V) on the 123-point grid of [0.04, 0.65], U in 0.1..0.4 V",
                         {str(r["U"]): r["g_min"] for r in w}, "1/s", method=dict(M_ODE, other="exact-rate scan"),
                         supporting=dict(rows=w, all_gt_1e13=bool(min(r["g_min"] for r in w) > 1e-13)),
                         arrays=["arrays/rate_scans.npz"])
    # S3-063
    rdq = rd
    claims["S3-063"] = C("S3-R-MAP", "computed", "blind self-report: map two-route difference (151), sensitivity and "
                         "observability discrepancies", dict(max_map_dop853_vs_gl=max_dg, max_map_radau_vs_dop853=max_rd,
                                                             max_sensitivity_rel_fd_vs_variational=max(
                                                                 a["rel_fd_vs_eta"] for a in anc),
                                                             max_sensitivity_rel_variational_vs_ratio_151=float(
                                                                 rel_eta_ratio.max()),
                                                             max_observability_rel_implicit_vs_richardson=rdq[
                                                                 "max_rel_implicit_vs_richardson"]), "-",
                         method=M_ODE, supporting=dict(n_radau_states=n_rad, observability_rel_vs_mp50=rdq["max_rel_implicit_vs_mp50"]),
                         notes="Original-internal agreement is not reproducible; these are this lineage's own discrepancies.")

    # ---------------- read ----------------
    sc = rd["scan611"]
    claims["S3-015"] = C("S3-R-READ", "computed", "0 < d* < 0.2 V, triode (w < a = 0.38 V), h increasing and h' > 0 on "
                         "[0.04, 0.65] (611 points)", dict(d_in_0_0p2=bool(sc["d_min_V"] > 0 and sc["d_max_V"] < 0.2),
                                                           triode_all=sc["triode_all"],
                                                           h_strictly_increasing=sc["h_strictly_increasing"],
                                                           hprime_positive=bool(sc["hprime_min"] > 0)), "V; A",
                         method=M_READ, supporting=sc, arrays=["arrays/read_scan611.npz"])
    claims["S3-016"] = C("S3-R-READ", "computed", "I_* = h(0.35), U_r = 0.2 V, V_g,r = 0.6 V", I_star, "A", method=M_READ,
                         supporting=dict(I_star_mp50_A=rd["I_star_mp50_A"], residual_A=rd["I_star_residual_A"],
                                         d_V=rd["I_star_d_V"], I_star_uA=I_star * 1e6))
    claims["S3-017"] = C("S3-R-READ", "computed", "band edges 0.98 I_*, 1.02 I_*", [lower, upper], "A", method=M_READ,
                         supporting=dict(lower_uA=lower * 1e6, upper_uA=upper * 1e6, width_A=upper - lower))
    claims["S3-018"] = C("S3-R-READ", "computed", "x_lo = h^-1(0.98 I_*), x_hi = h^-1(1.02 I_*)", [rd["x_lo"], rd["x_hi"]],
                         "-", method=M_READ, supporting=dict(h_x_lo_minus_level_A=rd["h_x_lo_minus_level_A"],
                                                             h_x_hi_minus_level_A=rd["h_x_hi_minus_level_A"],
                                                             x_lo_narrow_0p99=rd["x_lo_narrow"],
                                                             x_hi_narrow_1p01=rd["x_hi_narrow"]))
    claims["S3-019"] = C("S3-R-READ", "computed", "max relative difference h' implicit vs 5-point Richardson at the seven "
                         "anchors", rd["max_rel_implicit_vs_richardson"], "-", method=M_READ,
                         supporting=dict(anchors=rd["anchors"], max_rel_implicit_vs_mp50=rd["max_rel_implicit_vs_mp50"]))
    s20 = rd["s3_020"]
    sat_ok = all((not r["saturated"]) or (abs(r["hprime_implicit"]) <= 1e-9 and abs(r["h_minus_Isat_A"]) <= 1e-12)
                 for r in s20["rows"])
    claims["S3-020"] = C("S3-R-READ", "computed", "h, h' at U_r = 0.7 V, V_g = 0.6 V (saturated read) and nominal h' > 0",
                         dict(saturated_implies_zero_slope_and_Isat=sat_ok,
                              nominal_read_hprime_positive=bool(s20["nominal_read_hprime_min"] > 0)), "A",
                         method=M_READ, supporting=s20)
    s51 = rd["s3_051"]
    claims["S3-051"] = C("S3-R-READ", "computed", "max/min of h' on 45 points of [0.06, 0.5]; Psi' vs Phi' at x = 0.1, "
                         "0.2, 0.3", dict(hprime_max_over_min=s51["max_over_min"],
                                          rel_Psi_minus_Phi={str(p["x"]): p["rel_diff_Psi_vs_Phi"] for p in s51["psi"]}),
                         "-", method=M_READ, supporting=s51, arrays=["arrays/read_hprime45.npz"])

    # ---------------- controllers ----------------
    cs_all = derive_cases("DOP853")
    calD = cs_all.pop("_calibration")
    cs = cs_all
    cal = {s: dict(load(_trace_name(s, 0.10, "DOP853")), **calD[s]) for s in ("identical", "stepped")}
    have10 = all(exists(_trace_name(sc, xx, "DOP853_tol10")) for sc, xx in TRACES)
    cs10 = derive_cases("DOP853_tol10") if have10 else {}
    cs10.pop("_calibration", None)
    haveGL = all(exists(_trace_name(sc, xx, "GL")) for sc, xx in TRACES)
    gl = derive_cases("GL") if haveGL else {}
    gl.pop("_calibration", None)
    gl_sep = load("ctrl_gl_separate") if exists("ctrl_gl_separate") else {}
    radau_traces = {f"{sc}:{xx:.2f}": load(_trace_name(sc, xx, "Radau")) for sc, xx in TRACES
                    if exists(_trace_name(sc, xx, "Radau"))}
    for c, res in cs.items():
        arr = {k: np.array([r[k] for r in res["records"]]) for k in
               ("n", "vg_write", "x_before", "x_after_write", "x_before_read", "z_read", "x_n", "x_end", "y",
                "margin_to_nearest_edge_A")}
        arr["decision"] = np.array([r["decision"] for r in res["records"]])
        np.savez(ARR / f"ctrl_{c}_DOP853.npz", **arr)
    for s in cal:
        recs = cal[s]["records"]
        np.savez(ARR / f"ctrl_calib80_{s}_DOP853.npz", n=np.array([r["n"] for r in recs]),
                 vg_write=np.array([r["vg_write"] for r in recs]), x_n=np.array([r["x_n"] for r in recs]),
                 y=np.array([r["y"] for r in recs]))
    all_recs = [(c, r) for c in CASES for r in cs[c]["records"]]
    yd = max(abs(r["y"] - r["y_cold_mid_start"]) for _, r in all_recs)
    rres = max(abs(r["read_residual_A"]) for _, r in all_recs)
    mpc = load("mp_checks") if exists("mp_checks") else {}
    claims["S3-022"] = C("S3-R-CTRL", "computed", "|y_n (end-of-read current, source on) - h(x_n) by an independent cold "
                         "KCL solve| over all replayed cycles", yd, "A", method=M_CTRL,
                         supporting=dict(n_cycles=len(all_recs), max_abs_read_kcl_residual_A=rres,
                                         y_vs_mp50=mpc.get("y_vs_mp")),
                         notes="y_n is T(V_g,r, d*) at the state reached at the end of the read segment (source still "
                               "0.2 V); h(x_n) re-solved from the bracket midpoint.")
    zr = np.array([r["z_read"] for _, r in all_recs])
    zp = np.array([r["z_read"] for c, r in all_recs if c in PRINCIPAL])
    imin = int(np.argmin(zr))
    claims["S3-023"] = C("S3-R-CTRL", "computed", "read-induced increments x_n - x_write_end (local integral) over all "
                         "reported cycles", [float(zr.min()), float(zr.max())], "-",
                         method=dict(M_CTRL, integrator="DOP853 rtol 1e-13, atol 1e-30 on the read increment"),
                         supporting=dict(n_cases=len(cs), n_cycles=int(zr.size), principal_min=float(zp.min()),
                                         principal_max=float(zp.max()), argmin_case=all_recs[imin][0],
                                         argmin_cycle=all_recs[imin][1]["n"],
                                         argmin_x_before_read=all_recs[imin][1]["x_before_read"]))
    for sched, cid in (("identical", "S3-025"), ("stepped", "S3-026")):
        cc = cal[sched]
        best = cc["three_smallest"][0]["abs_err_A"]
        second = cc["three_smallest"][1]["abs_err_A"]
        claims[cid] = C("S3-R-CTRL", "computed", f"N = argmin_n |y_n - I_*|, {sched} schedule from x0 = 0.10, n = 1..80",
                        cc["argmin_n"], "writes", method=M_CTRL,
                        supporting=dict(three_smallest=cc["three_smallest"], runner_up_over_best=cc["runner_up_over_best"],
                                        decision_margin_A=second - best,
                                        runner_up_ge_5x_best=bool(cc["runner_up_over_best"] >= 5)),
                        arrays=[f"arrays/ctrl_calib80_{sched}_DOP853.npz"])
    tab = {"S3-027": "id_0.06", "S3-028": "id_0.10", "S3-029": "id_0.14", "S3-030": "st_0.06", "S3-031": "st_0.10",
           "S3-032": "st_0.14", "S3-033": "wv_0.06", "S3-034": "wv_0.10", "S3-035": "wv_0.14"}
    for cid, c in tab.items():
        res = cs[c]
        claims[cid] = C("S3-R-CTRL", "computed", f"write count, status and 100 (y - I_*)/I_* at termination, case {c}",
                        dict(writes=res["n_writes"], status=res["status"], y_final_A=res["y_final_A"],
                             rel_error_percent=res["rel_error_percent"]), "writes; A; %", method=M_CTRL,
                        supporting=dict(rule=res["rule"], schedule=res["schedule"], x0=res["x0"],
                                        margin_to_nearest_edge_A=res["records"][-1]["margin_to_nearest_edge_A"],
                                        n_fixed_used=res.get("n_fixed_used"),
                                        tol10=dict(writes=cs10[c]["n_writes"], status=cs10[c]["status"],
                                                   y_final_A=cs10[c]["y_final_A"]) if c in cs10 else None,
                                        gl_route=dict(writes=gl[c]["n_writes"], status=gl[c]["status"],
                                                      y_final_A=gl[c]["y_final_A"]) if c in gl else None,
                                        gl_route_separate_run=gl_sep.get(c, {}).get("y_final_A")),
                        arrays=[f"arrays/ctrl_{c}_DOP853.npz"])
    nine = [cs[c] for c in tab.values()]
    outside = [c for c in tab.values() if cs[c]["status"] != "success"]
    claims["S3-036"] = C("S3-R-CTRL", "computed", "which of the nine table entries lie outside the inclusive 2 % band",
                         dict(outside=outside, n_outside=len(outside),
                              only_identical_0p06_undershoot=bool(outside == ["id_0.06"]
                                                                  and cs["id_0.06"]["status"] == "undershoot")), "-",
                         method=M_CTRL, supporting={c: dict(status=cs[c]["status"], y_final_A=cs[c]["y_final_A"],
                                                            dist_to_lower_A=cs[c]["y_final_A"] - lower,
                                                            dist_to_upper_A=upper - cs[c]["y_final_A"])
                                                    for c in tab.values()})
    vcounts = [cs[f"wv_{x}"]["n_writes"] for x in ("0.06", "0.10", "0.14")]
    claims["S3-037"] = C("S3-R-CTRL", "computed", "outcome pattern of the three rules",
                         dict(identical=[cs[f"id_{x}"]["status"] for x in ("0.06", "0.10", "0.14")],
                              stepped=[cs[f"st_{x}"]["status"] for x in ("0.06", "0.10", "0.14")],
                              verify=[cs[f"wv_{x}"]["status"] for x in ("0.06", "0.10", "0.14")],
                              verify_counts=vcounts, verify_counts_not_all_equal=bool(len(set(vcounts)) > 1),
                              verify_counts_below_80=bool(max(vcounts) < 80)), "-", method=M_CTRL)
    verr = [cs[f"wv_{x}"]["rel_error_percent"] for x in ("0.06", "0.10", "0.14")]
    nerr = dict(identical=cs["id_0.10"]["rel_error_percent"], stepped=cs["st_0.10"]["rel_error_percent"])
    claims["S3-038"] = C("S3-R-CTRL", "computed", "verify final errors (%) and nominal-state fixed-count errors (%)",
                         dict(verify_errors_percent=verr, nominal_fixed_errors_percent=nerr,
                              verify_all_in_minus2_minus1p5=bool(all(-2.0 <= e <= -1.5 for e in verr)),
                              nominal_all_abs_lt_0p05=bool(all(abs(e) < 0.05 for e in nerr.values()))), "%",
                         method=M_CTRL, notes="'near lower edge' = [-2, -1.5] %, 'center' = |error| < 0.05 % (declared by "
                                              "the claim recipe before running).")
    lo1, hi1 = 0.99 * I_star, 1.01 * I_star
    st1 = {x: dict(y_final_A=cs[f"st_{x}"]["y_final_A"], rel_percent=cs[f"st_{x}"]["rel_error_percent"],
                   class_eps_0p01=("success" if lo1 <= cs[f"st_{x}"]["y_final_A"] <= hi1 else
                                   ("undershoot" if cs[f"st_{x}"]["y_final_A"] < lo1 else "overshoot")))
           for x in ("0.06", "0.10", "0.14")}
    claims["S3-039"] = C("S3-R-CTRL", "computed", "stepped fixed-count results reclassified with eps = 0.01",
                         dict(rows=st1, x0_0p06_below=bool(st1["0.06"]["class_eps_0p01"] == "undershoot"),
                              others_inside=bool(st1["0.10"]["class_eps_0p01"] == "success"
                                                 and st1["0.14"]["class_eps_0p01"] == "success")), "A; %",
                         method=M_CTRL, supporting=dict(lower_0p99_A=lo1, upper_1p01_A=hi1))
    claims["S3-040"] = C("S3-R-CTRL", "computed", "write_verify counts with eps = 0.01 for x0 = 0.06, 0.10, 0.14",
                         [cs[f"nw_{x}"]["n_writes"] for x in ("0.06", "0.10", "0.14")], "writes", method=M_CTRL,
                         supporting={x: dict(status=cs[f"nw_{x}"]["status"], y_final_A=cs[f"nw_{x}"]["y_final_A"],
                                             rel_error_percent=cs[f"nw_{x}"]["rel_error_percent"])
                                     for x in ("0.06", "0.10", "0.14")})
    co = cs["coarse_0.10"]
    yc = [r["y"] for r in co["records"]]
    claims["S3-041"] = C("S3-R-CTRL", "computed", "coarse-gate verify from 0.10: y_3, y_4 and outcome",
                         dict(y3_A=yc[2] if len(yc) >= 3 else None, y4_A=yc[3] if len(yc) >= 4 else None,
                              status=co["status"], stop_write=co["n_writes"],
                              y3_below_lower=bool(len(yc) >= 3 and yc[2] < lower),
                              y4_above_upper=bool(len(yc) >= 4 and yc[3] > upper)), "A", method=M_CTRL,
                         supporting=dict(y_all_A=yc, gates_V=[r["vg_write"] for r in co["records"]], lower_A=lower,
                                         upper_A=upper))
    bw = upper - lower
    fine = {}
    for c in [k for k in tab.values()]:
        ys = [r["y"] for r in cs[c]["records"]]
        ent = next((i for i, y in enumerate(ys) if lower <= y <= upper), None)
        if ent is None or ent < 1:
            fine[c] = dict(first_in_band_write=None if ent is None else ent + 1)
            continue
        fine[c] = dict(first_in_band_write=ent + 1, entering_increment_A=ys[ent] - ys[ent - 1],
                       last_increment_before_entry_A=(ys[ent - 1] - ys[ent - 2]) if ent >= 2 else None,
                       largest_increment_A=max(np.diff(ys)) if len(ys) > 1 else None)
    ent_inc = [v["entering_increment_A"] for v in fine.values() if v.get("entering_increment_A") is not None]
    pre_inc = [v["last_increment_before_entry_A"] for v in fine.values() if v.get("last_increment_before_entry_A") is not None]
    cross = (yc[3] - yc[2]) if len(yc) >= 4 else None
    claims["S3-042"] = C("S3-R-CTRL", "computed", "per-write current increments versus the band width",
                         dict(band_width_A=bw, coarse_crossing_increment_A=cross,
                              fine_entering_increment_range_A=[min(ent_inc), max(ent_inc)] if ent_inc else None,
                              fine_pre_entry_increment_range_A=[min(pre_inc), max(pre_inc)] if pre_inc else None,
                              coarse_gt_10x_band=bool(cross is not None and cross > 10 * bw),
                              fine_entering_lt_0p2x_band=bool(ent_inc and max(ent_inc) < 0.2 * bw),
                              fine_pre_entry_lt_0p2x_band=bool(pre_inc and max(pre_inc) < 0.2 * bw)), "A",
                         method=M_CTRL, supporting=dict(per_case=fine,
                                                        largest_fine_increment_A=max(v.get("largest_increment_A") or 0
                                                                                     for v in fine.values())),
                         notes="Two readings of 'just before entry' are reported: the increment that enters the band and "
                               "the last increment before it.")
    nr = load("ctrl_noread") if exists("ctrl_noread") else {}
    shifts = {}
    for c in [k for k in CASES if CASES[k][0] == "fixed"]:
        if f"{c}_gl_read" in nr:
            shifts[c] = dict(gl=nr[f"{c}_gl_read"]["x_final"] - nr[f"{c}_gl_noread"]["x_final"])
    if "id_0.10_ode_noread" in nr:
        shifts.setdefault("id_0.10", {})["ode"] = cs["id_0.10"]["records"][-1]["x_n"] - nr["id_0.10_ode_noread"]["x_final"]
    mx_shift = max((abs(v) for d in shifts.values() for v in d.values()), default=None)
    claims["S3-050"] = C("S3-R-CTRL", "computed", "all rules share one cycle function with the read after every write; "
                         "final-state shift when the reads are omitted from the fixed-count runs",
                         dict(shared_cycle_function=True, reads_after_every_write_in_fixed_rules=True,
                              max_omitted_read_shift=mx_shift, shift_lt_1e9=bool(mx_shift is not None and mx_shift < 1e-9)),
                         "-", method=M_CTRL, supporting=dict(per_case=shifts),
                         notes="Structural part by construction: controllers.run calls controllers.cycle for every rule.")
    # S3-061 own discrepancies
    def cmp(a, b):
        n = min(len(a["records"]), len(b["records"]))
        return dict(max_abs_dx=max(abs(a["records"][i]["x_n"] - b["records"][i]["x_n"]) for i in range(n)),
                    max_abs_dy_A=max(abs(a["records"][i]["y"] - b["records"][i]["y"]) for i in range(n)),
                    same_count_and_status=bool(a["n_writes"] == b["n_writes"] and a["status"] == b["status"]))
    d10 = {c: cmp(cs[c], cs10[c]) for c in cs10}
    dgl = {c: cmp(cs[c], gl[c]) for c in CASES if c in gl}
    dR = {}
    for key, tr in radau_traces.items():
        sc, xx = key.split(":")
        trd = load(_trace_name(sc, float(xx), "DOP853"))
        n = len(tr["records"])
        dR[key] = dict(n_cycles=n, max_abs_dx=max(abs(tr["records"][i]["x_n"] - trd["records"][i]["x_n"]) for i in range(n)),
                       max_abs_dy_A=max(abs(tr["records"][i]["y"] - trd["records"][i]["y"]) for i in range(n)),
                       same_count_and_status=True)
    dsep = {c: dict(same_count_and_status=bool(gl_sep[c]["n_writes"] == gl[c]["n_writes"]
                                               and gl_sep[c]["status"] == gl[c]["status"]),
                    bit_identical_y=bool(gl_sep[c]["ys"] == [r["y"] for r in gl[c]["records"]]))
            for c in CASES if c in gl_sep and c in gl}
    def agg(d):
        if not d:
            return None
        return dict(max_abs_dx=max(v["max_abs_dx"] for v in d.values()),
                    max_abs_dy_A=max(v["max_abs_dy_A"] for v in d.values()),
                    all_counts_statuses_agree=all(v["same_count_and_status"] for v in d.values()), n_cases=len(d))
    claims["S3-061"] = C("S3-R-CTRL", "computed", "blind replay self-consistency over the 13 cases (DOP853 vs DOP853 tol/10, "
                         "vs GL time-of-flight replay, vs Radau subset)",
                         dict(vs_tol10=agg(d10), vs_gl=agg(dgl), vs_radau=agg(dR), n_cycles=len(all_recs),
                              gl_separate_runs_equal_prefix_derivation=(all(v["same_count_and_status"] and v["bit_identical_y"]
                                                                            for v in dsep.values()) if dsep else None)),
                         "-; A", method=M_CTRL, supporting=dict(per_case_tol10=d10, per_case_gl=dgl, per_trace_radau=dR,
                                                                gl_separate=dsep),
                         arrays=[f"arrays/ctrl_{c}_DOP853.npz" for c in CASES],
                         notes="The blind-vs-saved comparison of the claim needs the hidden saved arrays and is the judge's "
                               "step; the per-cycle arrays (n, V_g, x before/after write, after read, y_n, decision) are "
                               "written for it.")
    marg = min(r["margin_to_nearest_edge_A"] for c in PRINCIPAL for r in cs[c]["records"])
    loc = min(((c, r) for c in PRINCIPAL for r in cs[c]["records"]), key=lambda t: t[1]["margin_to_nearest_edge_A"])
    errb = max([v["max_abs_dy_A"] for d in (d10, dgl) for k, v in d.items() if k in PRINCIPAL]
               + [v["max_abs_dy_A"] for v in dR.values()] or [float("nan")])
    claims["S3-062"] = C("S3-R-CTRL", "computed", "min over the nine principal runs and all their reads of the distance to "
                         "the nearest band edge", marg, "A", method=M_CTRL,
                         supporting=dict(at_case=loc[0], at_write=loc[1]["n"], y_A=loc[1]["y"],
                                         blind_current_error_bound_A=errb, margin_over_error=marg / errb if errb else None))
    acc = lambda pre: sum(1 for x in ("0.06", "0.10", "0.14") if cs[f"{pre}_{x}"]["status"] == "success")
    claims["S3-F02"] = C("S3-R-CTRL", "computed", "counts printed in programming_protocols rows 1-3 (blind values)",
                         dict(identical=dict(writes=cs["id_0.10"]["n_writes"], accepted=acc("id"),
                                             below_band=[x for x in ("0.06", "0.10", "0.14")
                                                         if cs[f"id_{x}"]["status"] == "undershoot"]),
                              stepped=dict(writes=cs["st_0.10"]["n_writes"], accepted=acc("st")),
                              verify=dict(writes_by_x0={x: cs[f"wv_{x}"]["n_writes"] for x in ("0.06", "0.10", "0.14")},
                                          distinct_counts=sorted(set(vcounts)), accepted=acc("wv")),
                              coarse=dict(status=co["status"], stop_write=co["n_writes"])), "writes", method=M_CTRL)

    # ---------------- exposure ----------------
    ex = load("expo")
    tr = load("expo_trains") if exists("expo_trains") else {}
    rows = ex["rows"]
    np.savez(ARR / "exposure.npz", U_d=np.array([r["U_d"] for r in rows]), t_b_s=np.array([r["t_b_s"] for r in rows]),
             t_b_dop853_s=np.array([r["t_b_dop853_s"] for r in rows]), t_b_gl_s=np.array([r["t_b_gl_s"] for r in rows]),
             t_b_radau_s=np.array([r["t_b_radau_s"] for r in rows]), N_out=np.array([r["N_out"] for r in rows]),
             ratio_midpoints_V=np.array([q["midpoint_V"] for q in ex["ratios"]]),
             ratios=np.array([q["ratio"] for q in ex["ratios"]]))
    claims["S3-044"] = C("S3-R-EXPO", "computed", "t_b(U_d) from 0.35 to x_b = h^-1(1.02 I_*), V_g = 0.6 V",
                         {str(r["U_d"]): r["t_b_s"] for r in rows}, "s", method=M_EXPO,
                         supporting=dict(x_b=ex["x_b"], per_route=[{k: r[k] for k in (
                             "U_d", "t_b_dop853_s", "t_b_gl_s", "t_b_radau_s", "t_b_dop853_rtol1e13_s", "t_b_gl_1e13_s",
                             "rel_dop_vs_gl", "rel_radau_vs_gl", "g_variation", "gl_panels")} for r in rows]),
                         arrays=["arrays/exposure.npz"])
    r02 = [r for r in rows if abs(r["U_d"] - 0.2) < 1e-12][0]
    claims["S3-045"] = C("S3-R-EXPO", "computed", "t_b(0.2 V) and t_b/1e-6 s", dict(t_b_s=r02["t_b_s"],
                                                                                   t_b_over_1us=r02["t_b_over_tau_d"]),
                         "s; pulses", method=M_EXPO, supporting=dict(t_b_3sf=float(f"{r02['t_b_s']:.3g}"),
                                                                     pulses_3sf=float(f"{r02['t_b_over_tau_d']:.3g}")))
    claims["S3-046"] = C("S3-R-EXPO", "computed", "N_out = floor(t_b/1e-6) + 1 for the seven voltages",
                         {str(r["U_d"]): r["N_out"] for r in rows}, "pulses", precision="mp60 (floor of float64 t_b)",
                         method=M_EXPO, supporting=dict(per_route={str(r["U_d"]): dict(dop853=r["N_out_dop853"],
                                                                                      gl=r["N_out_gl"],
                                                                                      radau=r["N_out_radau"])
                                                               for r in rows}),
                         notes="The integer depends on t_b at its relative precision; per-route counts show the spread.")
    claims["S3-047"] = C("S3-R-EXPO", "computed", "six ratios t_b(U)/t_b(U + 0.05 V)",
                         {str(q["midpoint_V"]): q["ratio"] for q in ex["ratios"]}, "-", method=M_EXPO,
                         supporting=dict(rows=ex["ratios"], labels_1_decimal={str(q["midpoint_V"]): round(q["ratio"], 1)
                                                                              for q in ex["ratios"]}))
    if tr:
        claims["S3-048"] = C("S3-R-EXPO", "computed", "first n with h(x_n) > 1.02 I_* in explicit pulse trains",
                             {k: v["first_strictly_outside"] for k, v in tr.items()}, "pulses",
                             method=dict(integrator="DOP853 per pulse + explicit 1-ms zero-input gap solve after every pulse",
                                         root="Newton KCL", quadrature="none", other="h evaluated after each pulse"),
                             supporting={k: {kk: vv for kk, vv in v.items() if kk not in ("ys", "xs", "mons")}
                                         for k, v in tr.items()},
                             notes="Trains run to this lineage's own first strictly-outside pulse plus two.")
    else:
        claims["S3-048"] = not_computed("S3-048", "expo_trains checkpoint missing")
    claims["S3-064"] = C("S3-R-EXPO", "computed", "blind two-route disagreement of the exposure times (seven voltages)",
                         ex["max_rel_two_route"], "-", method=M_EXPO,
                         supporting=dict(max_rel_radau_vs_gl=ex["max_rel_radau_vs_gl"],
                                         per_voltage={str(r["U_d"]): r["rel_dop_vs_gl"] for r in rows}))

    # ---------------- validity ----------------
    va = load("valid")
    claims["S3-049"] = C("S3-R-VALID", "computed", "device voltage v_m on [0.35, x_b] for each exposure source",
                         dict(max_vm_all=max(r["validity"]["vm_max_V"] for r in rows),
                              all_max_vm_below_0p6=bool(all(r["validity"]["vm_max_V"] < 0.6 for r in rows)),
                              fraction_dx_in_set_band={str(r["U_d"]): r["validity"]["fraction_dx_in_set_band"] for r in rows}),
                         "V", method=M_VALID, supporting={str(r["U_d"]): {k: r["validity"][k] for k in (
                             "vm_min_V", "vm_max_V", "T_max_K", "gamma_abs_max")} for r in rows})
    claims["S3-P03"] = C("S3-R-VALID", "computed", "v_m range and fraction of |dx| with v_m in [0.6, 1.1] V for the 5-us "
                         "writes (by V_g) and the read; T_max, |gamma|_max",
                         dict(writes_by_vg={k: dict(vm_min=v["vm_min"], vm_max=v["vm_max"],
                                                    fraction_dx_in_set_band=v["fraction_dx_in_set_band"],
                                                    n_segments=v["n_segments"]) for k, v in va["writes"].items()},
                              writes_all=va["writes_all"], reads=va["reads"], map151=va.get("map151")), "V; -; K",
                         method=M_VALID, notes="Along the DOP853 replays of the 13 controller cases (writes at V_g "
                                               "0.50..0.65) and the 151-state map; informational.")

    # ---------------- figure arrays ----------------
    figdir_m = FIG / "FIG-S3-MAPS"
    figdir_p = FIG / "FIG-S3-PROG"
    figdir_m.mkdir(parents=True, exist_ok=True)
    figdir_p.mkdir(parents=True, exist_ok=True)
    x_f = s1["phi_mean"]
    np.savez(figdir_m / "panel_a_clock.npz", clock_x=CLOCK_X, clock_t_s=clk["clock_t_mean_s"], x_f=x_f,
             tau_budget_s=5e-6, x_m=s3["x_star_gprime_root"])
    np.savez(figdir_m / "panel_b_map.npz", initial_states=x0, final_states=phi_mean, example_x0=0.2, example_x_f=x_f,
             x_c=s4["x_c"], x_m=s3["x_star_gprime_root"])
    np.savez(figdir_m / "panel_c_sensitivity.npz", initial_states=x0, map_derivative=eta, x_c=s4["x_c"],
             x_m=s3["x_star_gprime_root"])
    opm = core.solve_kcl(core.U_WRITE, 0.6, x0)
    opf = core.solve_kcl(core.U_WRITE, 0.6, phi_mean)
    opc = core.solve_kcl(core.U_WRITE, 0.6, CLOCK_X)
    np.savez(figdir_m / "validity_marks.npz", initial_states=x0, vm_at_initial_V=opm.vm, vm_at_final_V=opf.vm,
             clock_x=CLOCK_X, vm_on_clock_x_V=opc.vm, set_band_V=np.array([0.6, 1.1]), reset_band_V=np.array([-1.2, -0.9]))
    (figdir_m / "README.md").write_text(_readme_maps())
    for pre, fname in (("id", "panel_a_identical"), ("st", "panel_b_stepped"), ("wv", "panel_c_verify")):
        dd = {}
        for x in ("0.06", "0.10", "0.14"):
            res = cs[f"{pre}_{x}"]
            dd[f"n_x0_{x}"] = np.array([r["n"] for r in res["records"]])
            dd[f"y_A_x0_{x}"] = np.array([r["y"] for r in res["records"]])
            dd[f"status_x0_{x}"] = np.array(res["status"])
        if pre == "wv":
            dd["n_coarse_x0_0.10"] = np.array([r["n"] for r in co["records"]])
            dd["y_A_coarse_x0_0.10"] = np.array(yc)
            dd["status_coarse"] = np.array(co["status"])
        dd.update(band_A=np.array([lower, upper]), target_A=I_star)
        np.savez(figdir_p / f"{fname}.npz", **dd)
    nn = np.arange(1, 29)
    np.savez(figdir_p / "row4_gate.npz", n=nn, vg_identical_V=np.array([core.vg_identical(int(k)) for k in nn]),
             vg_stepped_V=np.array([core.vg_stepped(int(k)) for k in nn]),
             n_coarse=np.array([r["n"] for r in co["records"]]), vg_coarse_V=np.array([r["vg_write"] for r in co["records"]]))
    np.savez(figdir_p / "panel_d_exposure.npz", U_d_V=np.array(EXPO_U), t_b_s=np.array([r["t_b_s"] for r in rows]),
             N_out=np.array([r["N_out"] for r in rows]), x_s=core.X_TARGET, x_b=ex["x_b"])
    np.savez(figdir_p / "bars_ratio.npz", midpoint_V=np.array([q["midpoint_V"] for q in ex["ratios"]]),
             ratio=np.array([q["ratio"] for q in ex["ratios"]]))
    np.savez(figdir_p / "validity_marks.npz",
             write_vg_V=np.array([float(k) for k in sorted(va["writes"])]),
             write_vm_min_V=np.array([va["writes"][k]["vm_min"] for k in sorted(va["writes"])]),
             write_vm_max_V=np.array([va["writes"][k]["vm_max"] for k in sorted(va["writes"])]),
             write_fraction_dx_in_set_band=np.array([va["writes"][k]["fraction_dx_in_set_band"] for k in sorted(va["writes"])]),
             read_vm_range_V=np.array([va["reads"]["vm_min"], va["reads"]["vm_max"]]),
             exposure_vm_max_V=np.array([r["validity"]["vm_max_V"] for r in rows]),
             exposure_vm_min_V=np.array([r["validity"]["vm_min_V"] for r in rows]),
             set_band_V=np.array([0.6, 1.1]), reset_band_V=np.array([-1.2, -0.9]))
    (figdir_p / "README.md").write_text(_readme_prog())

    # ---------------- validity log ----------------
    for name in ("read", "map_static", "map_misc", "expo"):
        vlog += load(name).get("validity", [])
    vlog += va["entries"]
    if tr:
        for k, v in tr.items():
            m = _merge_mons(v["mons"])
            vlog.append(dict(run=f"S3-048 pulse train {k}", kind="pulse train", vm_min_V=m["vm_min_V"],
                             vm_max_V=m["vm_max_V"],
                             inside_fitted_band=bool(0.6 <= m["vm_min_V"] and m["vm_max_V"] <= 1.1),
                             label="model extrapolation" if not (0.6 <= m["vm_min_V"] and m["vm_max_V"] <= 1.1) else
                             "inside fitted kinetic band", T_max_K=m["jart_guard"]["T_max_K"],
                             gamma_abs_max=m["jart_guard"]["gamma_abs_max"]))
    for c in CASES:
        for k in ("write", "read"):
            m = _merge_mons([mm[k] for mm in cs[c]["mons"]])
            vlog.append(dict(run=f"controller {c} {k} segments (RHS monitor)", kind="monitor", vm_min_V=m["vm_min_V"],
                             vm_max_V=m["vm_max_V"],
                             inside_fitted_band=bool(0.6 <= m["vm_min_V"] and m["vm_max_V"] <= 1.1),
                             label=("inside fitted kinetic band" if (0.6 <= m["vm_min_V"] and m["vm_max_V"] <= 1.1)
                                    else "model extrapolation"),
                             T_max_K=m["jart_guard"]["T_max_K"], gamma_abs_max=m["jart_guard"]["gamma_abs_max"],
                             max_abs_kcl_residual_A=m["max_abs_kcl_residual_A"]))
    vb = dict(schema="partii_sims/validity_bands/v1", decision="DEC-VALIDITY-BANDS", convention="DEC-VOLT-CONV tutorial "
              "axis v_m = V(OE) - V(AE)", set_band_V=[0.6, 1.1], reset_band_V=[-1.2, -0.9], entries=vlog,
              n_entries=len(vlog), n_inside=sum(1 for e in vlog if e.get("inside_fitted_band")),
              n_outside_labelled_extrapolation=sum(1 for e in vlog if not e.get("inside_fitted_band")),
              summary="Every Section 3 read, hold and exposure lies outside both fitted bands (model extrapolation). "
                      "The 0.7 V writes start inside the SET band at low x and leave it as x grows; the fraction of "
                      "|dx| inside the band is given per gate voltage (S3-P03).",
              writes_by_vg=va["writes"], reads=va["reads"])
    (DATA / "validity_bands.json").write_text(json.dumps(jsonable(vb), indent=1))

    # ---------------- self checks ----------------
    ut = load("unit_tests") if exists("unit_tests") else {}
    selfc = dict(
        rhs_noise_floor=noise,
        unit_tests=dict(n=len(ut), n_passed=sum(1 for v in ut.values() if v.get("passed")),
                        a02_1_partials=ut.get("A02.1_rate_partials_gprime_hprime_vs_mp50", {}).get("worst_rel"),
                        a02_1_native=ut.get("A02.1_native_partials_vs_mp50", {}).get("worst_rel")),
        mp50_checks=mpc,
        map151=dict(max_abs_dop853_vs_gl=max_dg, max_abs_radau_vs_dop853=max_rd, n_radau=n_rad,
                    max_rel_variational_vs_ratio=float(rel_eta_ratio.max()), max_abs_kcl_residual_A=kcl_max_map,
                    max_tof_check_rel=max(r["tof_check_rel"] for r in g151),
                    tol10=dict(max_abs_dop853_tol10_diff=mt.get("max_abs_dop_tol10_diff"),
                               max_abs_gl13_minus_gl=(float(np.max(np.abs(np.array(mt["gl13"])
                                                                            - phi_gl))) if mt else None),
                               x_c_tol10_minus_x_c=(mt["x_c_tol10"] - s4["x_c"]) if mt else None)),
        variational_anchors=anc,
        clock=dict(max_rel_dop853_vs_gl=s2["max_rel_ode_vs_gl"], max_rel_gl_vs_gl13=s2["max_rel_gl_vs_gl13"],
                   max_rel_radau_vs_gl=claims["S3-002"]["supporting"]["max_rel_radau_vs_gl"]),
        semigroup=semi, s3_001=claims["S3-001"]["supporting"],
        exposure=dict(max_rel_dop853_vs_gl=ex["max_rel_two_route"], max_rel_radau_vs_gl=ex["max_rel_radau_vs_gl"],
                      tol10=[dict(U_d=r["U_d"], rel_dop_vs_dop13=r["t_b_dop853_s"] / r["t_b_dop853_rtol1e13_s"] - 1,
                                  rel_gl_vs_gl13=r["t_b_gl_s"] / r["t_b_gl_1e13_s"] - 1) for r in rows]),
        controllers=dict(vs_tol10=agg(d10), vs_gl=agg(dgl), vs_radau=agg(dR),
                         max_abs_kcl_residual_A=max(mm[k]["max_abs_kcl_residual_A"] for c in CASES
                                                    for mm in cs[c]["mons"] for k in ("write", "read")),
                         kcl_bound_met_every_call=all(mm[k]["kcl_bound_met_at_every_call"] for c in CASES
                                                      for mm in cs[c]["mons"] for k in ("write", "read", "hold"))),
        read=dict(max_rel_implicit_vs_richardson=rd["max_rel_implicit_vs_richardson"],
                  max_rel_implicit_vs_mp50=rd["max_rel_implicit_vs_mp50"]),
        guards=dict(gamma_abs_max=max(m["jart_guard"]["gamma_abs_max"] for m in mons),
                    T_min_K=min(m["jart_guard"]["T_min_K"] for m in mons)),
        gl_noise_stalls_and_region_splits=_gl_stats(),
        rejected_trial_stages_outside_0_1=dict(
            map151=sum(m.get("n_trial_stages_outside_0_1", 0) for m in mons),
            traces_DOP853=sum(mm[k].get("n_trial_stages_outside_0_1", 0) for sc, xx in TRACES
                              for mm in load(_trace_name(sc, xx, "DOP853"))["mons"] for k in ("write", "read", "hold")),
            note="trial stages outside [0, 1] return NaN and are rejected by solve_ivp (amendment 3); accepted states "
                 "never leave [0, 1]"),
        gl_route_map151=dict(n_check_stalled=sum(1 for r in g151 if r.get("gl_check_stalled")),
                             note="stall flags of the 1e-12 re-check at each GL endpoint of the 151-state grid; the "
                                  "GL_STATS stalls are dominated by the 1e-13 tol/10 runs (map_tol10, clock gl13)"),
        tof_check_note=dict(max_tof_check_rel_151=max(r["tof_check_rel"] for r in g151),
                            at_state=g151[int(np.argmax([r["tof_check_rel"] for r in g151]))]["x0"],
                            explanation="the time-of-flight check integrates over [x0, Phi(x0)]; at x0 = 0.5 the "
                                        "increment is 1.5e-10, so the float64 rounding of Phi - x0 (1 ulp of 0.5 = "
                                        "1.1e-16) limits the relative check to ~1e-6 while the endpoint itself is "
                                        "accurate to ~1e-16 absolute; not a convergence failure"),
    )
    (DATA / "self_checks.json").write_text(json.dumps(jsonable(selfc), indent=1))

    # ---------------- claims_values ----------------
    for cid in ROW_OF:
        if cid not in claims:
            claims[cid] = not_computed(cid, "not assembled")
    cv = dict(unit="s3", lineage="primary", rows=ROWS, claims={k: claims[k] for r in ROWS.values() for k in r},
              new_rows={}, generated_by="models/primary/s2s4_s3/assemble.py",
              conventions=dict(state="x in [0,1], N = 0.008 exp(x ln 2500)", voltage="tutorial v_m = V(OE) - V(AE)",
                               currents="A", times="s", a01=dict(use_expm1=core.USE_EXPM1, oor=core.OOR)))
    (DATA / "claims_values.json").write_text(json.dumps(jsonable(cv), indent=1))

    # ---------------- metadata ----------------
    code = sorted([p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts])
    gate_files = ["__init__.py", "jart.py", "mosfet.py", "jart_mpmath.py", "t1r_mpref.py", "circuits_t1r.py"]
    manifest = {}
    for line in (ROOT / "MILESTONE_gates-v1.sha256").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            manifest[parts[1]] = parts[0]
    gp = {}
    for f in gate_files:
        rel = f"models/primary/partii_models/{f}"
        hsh = sha256(ROOT / rel)
        gp[rel] = dict(sha256=hsh, in_milestone_manifest=rel in manifest, matches_manifest=manifest.get(rel) == hsh,
                       use=("cross-check of the KCL root only (unit tests)" if f == "circuits_t1r.py" else "imported"))
    wt = load("walltimes")
    row_wall = {}
    for e in wt:
        r = TASK_ROW.get(e["task"], "other")
        row_wall[r] = row_wall.get(r, 0.0) + e["wall_s"]
    import mpmath
    import scipy
    meta = dict(
        unit="s3", lineage="primary", rows=list(ROWS), figures=["FIG-S3-MAPS", "FIG-S3-PROG"],
        code_files={str(p.relative_to(ROOT)): sha256(p) for p in code},
        gate_passed_imports=gp, milestone="gates-v1 (MILESTONE_gates-v1.sha256 d64fb4a6...)",
        a01=core.arithmetic_record(), declarations=decl,
        method_families={"S3-R-MAP": M_ODE, "S3-R-READ": M_READ, "S3-R-CTRL": M_CTRL, "S3-R-EXPO": M_EXPO,
                         "S3-R-VALID": M_VALID},
        environment=dict(python=platform.python_version(), executable=sys.executable, numpy=np.__version__,
                         scipy=scipy.__version__, mpmath=mpmath.__version__, platform=platform.platform(),
                         julia="not used by this (primary) lineage", threads="OMP/OPENBLAS/MKL/VECLIB = 1 via tools/slot.sh, nice 10"),
        wall_time_per_row_s=row_wall,
        wall_time_note="sums every recorded command, including the superseded passes (folders superseded_*) and the "
                       "retries of the shared-laptop slot limiter",
        task_walltimes=wt, checkpoint_provenance=_provenance(wt),
        pilot_timings=load("pilot_timings") if exists("pilot_timings") else None,
        information_barrier="read only specs/inventory.md, specs/redacted/*, model specs, decisions.md, tolerances, "
                            "amendments, MILESTONE_gates-v1.md and this lineage's gate code; no independent code, judge "
                            "folders, unredacted claims, PartII_work or logs/ build scripts were read",
    )
    (DATA / "metadata.json").write_text(json.dumps(jsonable(meta), indent=1))
    n_comp = sum(1 for v in cv["claims"].values() if v["status"] == "computed")
    print(f"claims: {len(cv['claims'])} total, {n_comp} computed")
    return cv


def _readme_maps() -> str:
    return """# FIG-S3-MAPS arrays (fig:s3_maps, pulse_maps), primary lineage

Written by `models/primary/s2s4_s3/assemble.py` from the unit-s3 checkpoints (DEC-FIG-REBUILD). Controls U = 0.7 V,
V_g = 0.6 V, tau = 5 us. State x is dimensionless; tutorial voltage convention v_m = V(OE) - V(AE) (DEC-VOLT-CONV).

| file | array | axis / meaning | units |
|---|---|---|---|
| panel_a_clock.npz | clock_x (140) | arrival state, linspace(0.2+1e-6, 0.38, 140) | - |
| | clock_t_s (140) | travel time from x = 0.2 (mean of DOP853 and Gauss-Legendre routes) | s |
| | x_f, tau_budget_s, x_m | Phi(0.2), 5e-6 s budget, loaded-rate maximum x* | -, s, - |
| panel_b_map.npz | initial_states (151) | linspace(0.06, 0.5, 151) | - |
| | final_states (151) | Phi(x) (mean of DOP853 and GL routes) | - |
| | example_x0, example_x_f, x_c, x_m | marker (0.2, x_f), unit-sensitivity state, rate maximum | - |
| panel_c_sensitivity.npz | initial_states, map_derivative (151) | dPhi/dx from the variational equation (DOP853) | - |
| | x_c, x_m | as above | - |
| validity_marks.npz | vm_at_initial_V, vm_at_final_V (151), vm_on_clock_x_V (140) | device voltage of the write at those states | V |
| | set_band_V, reset_band_V | fitted kinetic bands [0.6, 1.1], [-1.2, -0.9] | V |

All arrays are model outputs at float64; see ../../claims_values.json (S3-001..S3-007) and ../../self_checks.json.
"""


def _readme_prog() -> str:
    return """# FIG-S3-PROG arrays (fig:s3_programming, programming_protocols), primary lineage

Written by `models/primary/s2s4_s3/assemble.py` (DEC-FIG-REBUILD). Cycle: write 0.7 V / V_g,n / 5 us, hold 1 us, read
0.2 V / 0.6 V / 1 us, hold 4 us; y_n = end-of-read current. DOP853 replays (claim values).

| file | array | axis / meaning | units |
|---|---|---|---|
| panel_a_identical.npz | n_x0_<x0>, y_A_x0_<x0>, status_x0_<x0> | write count, read current, final status (identical gate 0.6 V, fixed count) | -, A, - |
| panel_b_stepped.npz | same keys | stepped gate min(0.50+(n-1)0.01, 0.60) V, fixed count | -, A, - |
| panel_c_verify.npz | same keys + n_coarse_x0_0.10, y_A_coarse_x0_0.10, status_coarse | write-and-verify (stepped) and coarse diagnostic | -, A, - |
| (each of a-c) | band_A, target_A | inclusive 2 % band [0.98 I_*, 1.02 I_*], I_* = h(0.35) | A |
| row4_gate.npz | n, vg_identical_V, vg_stepped_V, n_coarse, vg_coarse_V | gate schedules | -, V |
| panel_d_exposure.npz | U_d_V (7), t_b_s (7), N_out (7), x_s, x_b | active time to the band edge, pulse count floor(t_b/1us)+1 | V, s, - |
| bars_ratio.npz | midpoint_V (6), ratio (6) | t_b(U)/t_b(U+0.05 V) at U+0.025 V | V, - |
| validity_marks.npz | write_vg_V, write_vm_min_V, write_vm_max_V, write_fraction_dx_in_set_band | per gate voltage over all replayed writes | V, V, V, - |
| | read_vm_range_V, exposure_vm_min_V, exposure_vm_max_V, set_band_V, reset_band_V | device-voltage ranges of reads and exposures; bands | V |

Currents are in A (multiply by 1e6 for uA axes). See ../../claims_values.json (S3-016..S3-049).
"""


if __name__ == "__main__":
    build()
