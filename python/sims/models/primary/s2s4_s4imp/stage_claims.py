"""Stage E of unit s4imp: claims_values.json, validity_bands.json, self_checks.json and metadata.json.

Raw quantities only (no PASS/FAIL against hidden values).  Predicates are evaluated only with criteria visible in the
redacted claim records.  Run (from models/primary): python3 -B -m s2s4_s4imp.stage_claims
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from .common import (ARRAYS, CASES, DATA, FIG, LOGS, LOADS, PREP_LOADS, INPUTS, OFFSETS, R_SEL, V_P, V_Q, READ_V,
                     SET_BAND, RESET_BAND, T_MAX, T_PROVISIONAL, case_name, write_json, read_json, sha256_file,
                     gate_files, code_files, env_record, arith_record, ROOT, PRIMARY)

UNIT = "s4imp"
LINEAGE = "primary"
ROWS = {
    "S4-R-IMPMOD": ["S4-D01", "S4-D02", "S4-D03", "S4-D04", "S4-D05", "S4-D06", "S4-D07", "S4-D08", "S4I-002",
                    "S4I-003", "S4I-004", "S4I-061"],
    "S4-R-IMPENC": ["S4-E01", "S4-E02", "S4-E03", "S4-E04", "S4-E05", "S4-E06", "S4-E07", "S4-E08", "S4-E09", "S4-E10",
                    "S4-E11", "S4-M04", "S4-M14", "S4I-006", "S4I-007", "S4I-008", "S4I-009", "S4I-010", "S4I-011",
                    "S4I-067"],
    "S4-R-IMPWIN": ["S4-F01", "S4-F02", "S4-F03", "S4-F04", "S4-F05", "S4-F06", "S4-F07", "S4-F08", "S4-F09", "S4-F10",
                    "S4-F11", "S4-F12", "S4-F13", "S4-F14", "S4-F16", "S4-F17", "S4-F18", "S4-F20", "S4-M05", "S4-M06",
                    "S4-M07", "S4-M19", "S4I-012", "S4I-014", "S4I-015", "S4I-016", "S4I-017", "S4I-018", "S4I-019",
                    "S4I-020", "S4I-050", "S4I-051", "S4I-052", "S4I-053", "S4I-054", "S4I-055", "S4I-056", "S4I-057",
                    "S4I-058", "S4I-063"],
    "S4-R-IMPTAB": [f"S4-T{k}" for k in range(20, 32)] + [f"S4I-0{k}" for k in range(30, 42)],
    "S4-R-METH": ["S4-M01", "S4-M02", "S4-M11", "S4-M15", "S4-M17"],
    "S4-R-FIGCHK": ["S4-G01", "S4-G03", "S4-G04", "S4-G05", "S4-G06", "S4-G07"],
}

M_STATIC = dict(integrator="none", root="safeguarded Newton with analytic dI/dv, bisection safeguard on the physical "
                "bracket [0, max(V_P, V_Q)] (node); Ridders (scalar x-root of the nullcline)", quadrature="none",
                other="A01.1 expm1 ExpLin, A01.5 legacy_zero; 50-digit mpmath route (jart_mpmath) for A01.2 identities "
                      "and the A02.1 derivative reference")
M_IMPLY = dict(integrator="scipy solve_ivp DOP853 in s = ln t, first-order start at t0 = 1e-15 s, rtol 1e-12, atol "
                          "1e-15, dense output, event-located restart at x_Q = x_Q* (P-branch kink)",
               root="node: safeguarded Newton with analytic dI/dv inside every RHS; level crossings: the solver's own "
                    "event mechanism on its dense output",
               quadrature="cross-check: path parametrisation q = x_Q, dt/dq = 1/f_Q, dx_P/dq = f_P/f_Q (DOP853 in q, "
                          "rtol 1e-12, stopped exactly at each level)",
               other="reads: DOP853 on the read increment (rtol 1e-13, atol 1e-30), preimages by backward integration; "
                     "window boundaries also by direct-form bisection on fresh reads to 1e-9 relative; A01.1/A01.5")
M_READ = dict(integrator="scipy DOP853 on the read increment d = x - x0 of dx/dt = f(0.1 V, x), 1 us, rtol 1e-13, "
                         "atol 1e-30 (vectorised over independent reads)",
              root="none (preimages by backward integration of the read ODE)", quadrature="none",
              other="checked against scalar integrations and the Euler bound f(0.1, x) * 1 us")
M_LOGIC = dict(integrator="none", root="none", quadrature="none", other="definition / protocol as implemented")
M_TAB = dict(M_IMPLY)
M_TAB["other"] = M_IMPLY["other"] + "; prefix extrema: dense samples (accepted steps + 3000 log points) with " \
                                    "golden-section refinement in ln t; fixed-bin transits from the solver's level events"
CRS_REASON = "CRS side owned by unit s4crs"
JUDGE_PTR = ("dense solutions in cases_v2/<case>.pkl (traj.PiecewiseSol in s = ln t); stage_agg.prefix_metrics(name, "
             "t_op) and stage_agg.eval_at(name, tau) reproduce any table row or classification at another duration; "
             "every 28 kOhm case also carries post-read states/currents/codes on a 0.01 us grid over 100-250 us "
             "(cases_v2/<case>.npz fine_*).")


def _manifest_check():
    """Compare the imported gate-passed files with MILESTONE_gates-v1.sha256 (read-only check)."""
    man = {}
    for ln in (ROOT / "MILESTONE_gates-v1.sha256").read_text().splitlines():
        parts = ln.split()
        if len(parts) == 2:
            man[parts[1]] = parts[0]
    out = {}
    for p in gate_files() + [PRIMARY / "partii_models" / "circuits.py"]:
        rel = str(p.relative_to(ROOT))
        out[rel] = dict(sha256=sha256_file(p), manifest=man.get(rel), equal=man.get(rel) == sha256_file(p))
    return out


def us(t):
    return None if t is None else t * 1e6


def main():
    t0 = time.perf_counter()
    st = read_json(ARRAYS / "static.json")
    ag = read_json(ARRAYS / "agg.json")
    sc = read_json(ARRAYS / "selfcheck_traj.json") if (ARRAYS / "selfcheck_traj.json").exists() else None
    ex = read_json(ARRAYS / "extra_checks.json")
    C = {p.stem: read_json(p) for p in sorted(CASES.glob("*.json"))}
    G = ag["groups"]
    tau = ag["tau_sel_s"]
    lev = st["levels"]
    pre = lev["preimages"]
    ns = st["nominal_states_28k"]
    jr = st["j_r"]
    claims = {}
    row_of = {cid: r for r, ids in ROWS.items() for cid in ids}

    def put(cid, status, quantity, value, units, method, supporting=None, arrays=None, notes="", precision="float64"):
        claims[cid] = dict(row=row_of[cid], status=status, quantity=quantity, value=value, units=units,
                           precision=precision, method=method, supporting=supporting or {}, arrays=arrays or [],
                           notes=notes)

    nom28 = {pq: C[case_name(R_SEL, pq)] for pq in INPUTS}
    at = ag["at_tau_sel_28k"]
    req = sorted(set(case_name(R, pq) for R in LOADS for pq in INPUTS) |
                 set(case_name(R, pq, dp, dq) for R in PREP_LOADS for pq in INPUTS for dp in OFFSETS for dq in OFFSETS))
    A132 = ag["aggregates"]["required_132"]
    AALL = ag["aggregates"]["all_cases"]

    # ======================= S4-R-IMPMOD =======================
    put("S4-D01", "non_numeric", "IMPLY topology as implemented",
        "P (condition) OE at V_P = 1.5 V, Q (output) OE at V_Q = 2 V, AEs joined at node w, R_G from w to ground; "
        "v_P = V_P - w, v_Q = V_Q - w; I(v, x) is the current entering the OE (device law); KCL "
        "I(V_P - w, x_P) + I(V_Q - w, x_Q) = w / R_G", "-", M_STATIC,
        dict(residual_bit_identical_to_gate_circuits_node_residual="tests/test_s4imp.py "
             "test_residual_bit_identical_to_gate_residual", max_abs_kcl_all_trajectories_A=A132["max_abs_kcl_A"][1]))
    put("S4-D02", "computed", "initial node voltages w of the four inputs at 28 kOhm and KCL residual along trajectories",
        {pq: ns[pq]["w_V"] for pq in INPUTS}, "V", M_STATIC,
        dict(w_mp_V={pq: ns[pq]["w_mp_V"] for pq in INPUTS}, w_minus_mp_V={pq: ns[pq]["w_minus_mp_V"] for pq in INPUTS},
             g_at_root_A={pq: ns[pq]["g_A"] for pq in INPUTS},
             max_abs_kcl_residual_samples_132_A=A132["max_abs_kcl_A"],
             max_abs_kcl_residual_every_rhs_132_A=A132["max_abs_rhs_kcl_A"],
             max_abs_kcl_residual_all_324_A=AALL["max_abs_kcl_A"],
             unique_root=st["S4-D04"]["n_states_exactly_one_sign_change"] == st["S4-D04"]["n_states"]))
    put("S4-D03", "computed", "initial rates (f_P, f_Q) at the four initial states, 28 kOhm",
        {pq: [ns[pq]["fP_per_s"], ns[pq]["fQ_per_s"]] for pq in INPUTS}, "1/s", M_STATIC,
        dict(mp50={pq: [ns[pq]["fP_mp"], ns[pq]["fQ_mp"]] for pq in INPUTS},
             rel_vs_mp={pq: [ns[pq]["rel_fP_vs_mp"], ns[pq]["rel_fQ_vs_mp"]] for pq in INPUTS},
             states={pq: ns[pq]["x"] for pq in INPUTS}))
    d4 = st["S4-D04"]
    put("S4-D04", "computed", "exactly one sign change of g(w) on 4001 points of [0, 2] V and dg/dw < 0 at every state "
        "of the 201 x 201 grid (28 kOhm)", bool(d4["n_states_other"] == 0 and d4["max_dgdw_S"] < 0), "bool", M_STATIC,
        dict(d4, A02_1_dIdv_check=st["dIdv"]["A02_1_check"]),
        notes="dg/dw evaluated analytically (-I_v,P - I_v,Q - 1/R_G) at all 4001 x 40401 points; dI/dv checked "
              "against a 50-digit mpmath derivative (A02.1).")
    p51, p201 = st["phase_51"], st["phase_201"]
    put("S4-D05", "computed", "min v_Q, range of w and of v_P on the 51 x 51 phase grid and the 201 x 201 grid (28 kOhm)",
        dict(min_vQ_51_V=p51["vQ_min_V"], min_vQ_201_V=p201["vQ_min_V"], vP_range_51_V=[p51["vP_min_V"], p51["vP_max_V"]],
             vP_range_201_V=[p201["vP_min_V"], p201["vP_max_V"]], w_range_201_V=[p201["w_min_V"], p201["w_max_V"]],
             min_vQ_positive=bool(min(p51["vQ_min_V"], p201["vQ_min_V"]) > 0),
             vP_takes_both_signs=bool(p51["n_vP_pos"] > 0 and p51["n_vP_neg"] > 0)), "V", M_STATIC,
        dict(phase51=p51, phase201=p201), arrays=["arrays/static_arrays.npz"])
    nl = st["nullcline"]["28000"]
    put("S4-D06", "computed", "x_Q* solving I(0.5 V, x) = 1.5 V / 28 kOhm; v_P at x_Q = x_Q* for several x_P",
        nl["x_Q_star"], "-", M_STATIC,
        dict(x_Q_star_mp45=nl["x_Q_star_mp"], abs_diff_float64_vs_mp=nl["abs_diff_vs_mp"], residual_A=nl["residual_A"],
             independence_float64=nl["independence_float64"], independence_mp=nl["independence_mp"],
             other_loads={k: v["x_Q_star"] for k, v in st["nullcline"].items()}),
        notes="A01.2: the exact identity v_P = 0 at x_Q = x_Q* is judged in the 50-digit route (residual at w = V_P "
              "about 1e-49 A); the float64 node root gives |v_P| <= 2e-14 V (determinacy band of the float64 root).")
    put("S4-D07", "computed", "sign pattern of f_P split at x_Q* on the 51 x 51 grid and the 201 x 201 grid",
        bool(p51["fP_sign"]["n_violations_above"] + p51["fP_sign"]["n_violations_below"] +
             p201["fP_sign"]["n_violations_above"] + p201["fP_sign"]["n_violations_below"] == 0), "bool", M_STATIC,
        dict(grid51=p51["fP_sign"], grid201=p201["fP_sign"]),
        notes="skipped points (|f_P| < 1e-300) on the 201 grid are the x_P = 0 column under RESET (Flim = 0 exactly).")
    put("S4-D08", "non_numeric", "example parameters used", dict(V_P_V=V_P, V_Q_V=V_Q, R_G_ohm=R_SEL), "V, ohm", M_LOGIC,
        notes="D-01 resolution: 28 kOhm (configs/section04_imply_selection.json); load scan of section 6.")
    put("S4I-002", "computed", "unique node root for all states (201 x 201, sign change and strict decrease on 4001 points, "
        "Newton from both bracket ends) and dI/dv > 0 on 401 x 101 (v, x) points",
        bool(d4["n_states_other"] == 0 and d4["n_nonstrictly_decreasing_steps"] == 0 and
             st["dIdv"]["401x101"]["n_nonpositive"] == 0), "bool", M_STATIC,
        dict(n_states=d4["n_states"], n_one_sign_change=d4["n_states_exactly_one_sign_change"],
             n_nonstrict_steps=d4["n_nonstrictly_decreasing_steps"],
             newton_both_ends_max_abs_diff_V=d4["newton_both_ends_max_abs_diff_V"],
             min_dIdv_401x101=st["dIdv"]["401x101"], max_abs_kcl_residual_A=A132["max_abs_kcl_A"][1],
             four_nominal_nodes_V={pq: ns[pq]["w_V"] for pq in INPUTS}))
    put("S4I-003", "computed", "min v_Q on the 51 x 51 phase grid (linspace(0.025, 0.975, 51)) and on border states",
        min(p51["vQ_min_V"], st["phase_border"]["vQ_min_V"]), "V", M_STATIC,
        dict(min_vQ_phase51_V=p51["vQ_min_V"], at=p51["vQ_argmin"], min_vQ_border_V=st["phase_border"]["vQ_min_V"],
             n_border_states=st["phase_border"]["n_states"]))
    put("S4I-004", "computed", "q*(28 kOhm), independence of x_P, sign rule for x_Q = q* +- 0.05", nl["x_Q_star"], "-",
        M_STATIC, dict(x_Q_star_mp45=nl["x_Q_star_mp"], independence=nl["independence_float64"],
                       sign_rule=nl["sign_rule"]))
    d801 = st["dIdv"]["801x201"]
    put("S4I-061", "computed", "min dI/dv on the 801 x 201 (v, x) grid over [-2, 2] V x [0, 1]", d801["min_dIdv_S"], "S",
        M_STATIC, dict(d801, A02_1_check=st["dIdv"]["A02_1_check"], grid_401x81=st["dIdv"]["401x81"]),
        arrays=["arrays/static_arrays.npz"])

    # ======================= S4-R-IMPENC =======================
    put("S4-E01", "non_numeric", "required update Q_new = (not P) or Q", {"00": 1, "01": 1, "10": 0, "11": 1}, "-", M_LOGIC,
        notes="expected = int((not p) or q), used in the direct classification")
    put("S4-E02", "non_numeric", "preparation encoding and common pulse",
        dict(enc0=0.1, enc1=0.8, pulse="(V_P, V_Q) = (1.5, 2.0) V from t = 0 for all inputs"), "-", M_LOGIC)
    put("S4-E03", "computed", "post-read states and read currents of the four nominal inputs at this lineage's tau_sel "
        "(isolated read: 0.1 V on the OE, AE grounded, 1 us; P then Q)",
        {pq: dict(s_P=at[case_name(R_SEL, pq)]["s_P"], s_Q=at[case_name(R_SEL, pq)]["s_Q"],
                  I_P_A=at[case_name(R_SEL, pq)]["I_P_read_A"], I_Q_A=at[case_name(R_SEL, pq)]["I_Q_read_A"],
                  code=at[case_name(R_SEL, pq)]["code"]) for pq in INPUTS}, "-, A", M_READ,
        dict(tau_sel_s=tau, operation_end_states={pq: [at[case_name(R_SEL, pq)]["x_P"], at[case_name(R_SEL, pq)]["x_Q"]]
                                                  for pq in INPUTS},
             sequential_minus_independent_sQ={pq: at[case_name(R_SEL, pq)]["sequential_minus_independent_sQ"]
                                              for pq in INPUTS}),
        notes="computed at this lineage's tau_sel only (the frozen duration is hidden); a fine grid of post-read states "
              "and currents on 100-250 us at 0.01 us is stored for every 28 kOhm case (cases_v2/<case>.npz fine_*).",
        arrays=["cases_v2/R28000_00_zz.npz", "cases_v2/R28000_10_zz.npz"])
    put("S4-E04", "computed", "j_r(0.2), j_r(0.4) and monotonicity of j_r on 2001 points",
        dict(j_r_0p2_A=jr["j_r_0p2_A"], j_r_0p4_A=jr["j_r_0p4_A"]), "A", M_STATIC,
        dict(jr, j_r_0p2_uA=jr["j_r_0p2_A"] * 1e6, j_r_0p4_uA=jr["j_r_0p4_A"] * 1e6,
             strictly_increasing=jr["n_nonincreasing_steps"] == 0), arrays=["arrays/static_arrays.npz"])
    put("S4-E05", "computed", "number of (case, duration) cells where the current-form and state-form codes differ",
        A132["n_direct_vs_current_mismatch"], "count", M_READ,
        dict(n_cells_132=A132["n_scan_durations_total"], n_mismatch_all_324=AALL["n_direct_vs_current_mismatch"],
             n_cells_324=AALL["n_scan_durations_total"],
             current_form="output 0 iff I_Q <= j_r(0.2), 1 iff I_Q >= j_r(0.4); P bit by the same currents; drift by "
                          "I(0.1 V, x_P0 -+ 0.02)"))
    n3 = sum(int(np.count_nonzero(np.load(CASES / f"{n}.npz")["scan_code"] == 3)) for n in req)
    put("S4-E06", "non_numeric", "condition-device predicate", "s_P <= 0.2 (p = 0) or >= 0.4 (p = 1) and |s_P - x_P0| <= 0.02 "
        "(inclusive); code 3 otherwise", "-", M_LOGIC, dict(n_code3_cells_132_cases=n3))
    e00 = at[case_name(R_SEL, "00")]
    put("S4-E07", "computed", "input 00 at 28 kOhm at tau_sel: x_Q(tau), post-read s_Q, read current, code",
        dict(x_Q_tau=e00["x_Q"], s_Q=e00["s_Q"], I_Q_A=e00["I_Q_read_A"], code=e00["code"]), "-, A", M_IMPLY,
        dict(tau_sel_s=tau, margin_xQ_above_0p4=e00["s_Q"] - 0.4, margin_A=e00["margin_A"]),
        notes="at this lineage's tau_sel only (frozen duration hidden); " + JUDGE_PTR)
    z00 = np.load(CASES / "R28000_00_zz.npz")
    import pickle
    from . import traj as tj
    with open(CASES / "R28000_00_zz.pkl", "rb") as fh:
        s00 = pickle.load(fh)
    tl = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    t00 = nom28["00"]["events"]["xQ:Rinv0.4"][0]
    Xl = tj.states_at(s00, np.array(tl + [tau, t00]))
    put("S4-E08", "computed", "input 00, 28 kOhm: v_Q(0), f_Q(0) and x_Q at 1 ns, 10 ns, 100 ns, 1 us, 10 us, 100 us and "
        "at tau_sel", dict(vQ0_V=ns["00"]["vQ_V"], fQ0_per_s=ns["00"]["fQ_per_s"],
                           x_Q={f"{t:.0e}s": float(Xl[1, i]) for i, t in enumerate(tl)}, x_Q_tau_sel=float(Xl[1, 6])),
        "V, 1/s, -", M_IMPLY, dict(x_P={f"{t:.0e}s": float(Xl[0, i]) for i, t in enumerate(tl)},
                                   x_Q_at_t00=float(Xl[1, 7]), t00_s=t00, tau_sel_s=tau),
        notes="the last listed time of the claim is redacted; x_Q is given at this lineage's tau_sel and at t_00.")
    put("S4-E09", "computed", "input 10: v_Q(0), f_Q(0); ratio to input 00",
        dict(vQ0_V=ns["10"]["vQ_V"], fQ0_per_s=ns["10"]["fQ_per_s"], fQ0_00_per_s=ns["00"]["fQ_per_s"],
             ratio_00_over_10=ns["00"]["fQ_per_s"] / ns["10"]["fQ_per_s"]), "V, 1/s", M_STATIC,
        dict(ratio_gt_1e5=ns["00"]["fQ_per_s"] / ns["10"]["fQ_per_s"] > 1e5, mp=ns["10"]))
    c10 = nom28["10"]
    with open(CASES / "R28000_10_zz.pkl", "rb") as fh:
        s10 = pickle.load(fh)
    X10 = tj.states_at(s10, np.array([tau, T_MAX]))
    put("S4-E10", "computed", "input 10 to 1 ms: x_Q(tau_sel), x_Q(1 ms), time of x_Q = R^-1(0.2), time of x_Q = x_Q*",
        dict(x_Q_tau_sel=float(X10[1, 0]), x_Q_1ms=float(X10[1, 1]), t_Rinv0p2_s=c10["events"]["xQ:Rinv0.2"][0],
             t_xQstar_s=c10["events"]["xQ:xQstar"][0]), "-, s", M_IMPLY,
        dict(min_fQ_per_s=c10["monotonicity"]["min_fQ_per_s"], n_fQ_nonpositive=c10["monotonicity"]["n_fQ_nonpositive"],
             path_parametrised=c10["path_parametrised"]["comparison"] if c10["path_parametrised"] else None,
             x_Q_star=c10["x_Q_star"]))
    e11 = {}
    for pq in INPUTS:
        c = nom28[pq]
        e11[pq] = dict(vP0_event_s=c["events"].get("vP=0", []), xQstar_event_s=c["events"].get("xQ:xQstar", []),
                       IP_sign_change_sample_brackets_s=c["I_P_sign_change_brackets_s"],
                       IP_range_A=c["diagnostics"]["IP_range_A"],
                       max_abs_dxP=max(abs(c["condition_extrema"]["x_P_max"] - c["x0"][0]),
                                       abs(c["condition_extrema"]["x_P_min"] - c["x0"][0])))
        vzr = ag["vP_zero_crossings"].get(c["name"])
        e11[pq]["vP0_illinois_s"] = vzr["t_vP0_illinois_s"] if vzr else None
        e11[pq]["rel_illinois_vs_xQstar"] = vzr["rel_illinois_vs_xQstar"] if vzr else None
        if e11[pq]["vP0_event_s"] and e11[pq]["xQstar_event_s"]:
            e11[pq]["rel_diff_vP0_event_vs_xQstar"] = abs(e11[pq]["vP0_event_s"][0] - e11[pq]["xQstar_event_s"][0]) / \
                e11[pq]["xQstar_event_s"][0]
    put("S4-E11", "computed", "I_P zero-crossing times on [0, 1 ms] versus the x_Q* crossing times; extreme P currents; "
        "P state motion (28 kOhm nominal)", {pq: ([e11[pq]["vP0_illinois_s"]] if e11[pq]["vP0_illinois_s"] else [])
                                             for pq in INPUTS}, "s", M_IMPLY,
        dict(per_input=e11, all_cases_summary=ag["vP_zero_crossings_summary"]),
        notes="v_P = 0 (= I_P = 0) located three ways: the solver's node-derived event, an Illinois root of v_P(t) on "
              "the dense output, and sign changes of I_P on the samples; x_Q = x_Q* by the state-level event.  01 and "
              "11 have no crossing (x_Q > x_Q* throughout).")
    put("S4-M04", "non_numeric", "IMPLY waveform as implemented", "variable-duration common excitation (V_P, V_Q) from "
        "t = 0, 1 us zero-input hold (identity), isolated reads P then Q (AE grounded, +0.1 V on OE, 1 us, other device "
        "at zero bias)", "-", M_LOGIC)
    ra = st["read_advance"]
    put("S4-M14", "computed", "largest isolated-read state advance max_x |R(x) - x| on [0, 1] and over all visited states; "
        "direct vs inverse classification mismatches",
        dict(max_advance_grid=ra["refined_max_abs_advance"], at_x=ra["refined_at_x"],
             max_advance_visited_132=A132["max_read_advance"][1],
             n_direct_vs_inverse_mismatch_132=A132["n_direct_vs_inverse_mismatch"]), "-, count", M_READ,
        dict(ra, n_cells_132=A132["n_scan_durations_total"], n_direct_vs_inverse_mismatch_324=AALL[
            "n_direct_vs_inverse_mismatch"], visited_worst_case=A132["max_read_advance"][0]))
    seqd = max(abs(at[n]["sequential_minus_independent_sQ"]) for n in at)
    fz = max(abs(at[n]["f_zero_bias_Q"]) for n in at)
    put("S4I-006", "computed", "max |sequential - independent| post-read Q state (36 starts at tau_sel, 28 kOhm)", seqd, "-",
        M_READ, dict(max_abs_f_zero_bias_Q_per_s=fz, zero_input_exact=st["zero_input"]),
        notes="f(0, x) == 0.0 exactly, so the 1 us hold and the 1 us P read leave Q unchanged; the sequential and the "
              "independent read forms are identical bit for bit.")
    put("S4I-007", "computed", "j_r(0.2), j_r(0.4)", dict(j_r_0p2_A=jr["j_r_0p2_A"], j_r_0p4_A=jr["j_r_0p4_A"]), "A",
        M_STATIC, dict(mp=dict(j_r_0p2=jr["j_r_0p2_mp_A"], j_r_0p4=jr["j_r_0p4_mp_A"])))
    put("S4I-008", "computed", "post-read states, currents and output margins of the four nominal inputs at tau_sel "
        "(28 kOhm)", {pq: dict(s_P=at[case_name(R_SEL, pq)]["s_P"], s_Q=at[case_name(R_SEL, pq)]["s_Q"],
                               I_Q_A=at[case_name(R_SEL, pq)]["I_Q_read_A"], margin_A=at[case_name(R_SEL, pq)]["margin_A"],
                               code=at[case_name(R_SEL, pq)]["code"]) for pq in INPUTS}, "-, A", M_IMPLY,
        dict(tau_sel_s=tau, margin_00_relative_to_threshold=e00["margin_A"] / jr["j_r_0p4_A"]),
        notes="at this lineage's tau_sel only; " + JUDGE_PTR)
    put("S4I-009", "computed", "t = 0 operating points of inputs 00 and 10 (28 kOhm)",
        dict(vQ_00_V=ns["00"]["vQ_V"], vQ_10_V=ns["10"]["vQ_V"], fQ_00_per_s=ns["00"]["fQ_per_s"],
             fQ_10_per_s=ns["10"]["fQ_per_s"], ratio=ns["00"]["fQ_per_s"] / ns["10"]["fQ_per_s"]), "V, 1/s", M_STATIC,
        dict(visible_predicate=dict(vQ00_gt_0p9=ns["00"]["vQ_V"] > 0.9, vQ10_lt_0p6=ns["10"]["vQ_V"] < 0.6,
                                    ratio_gt_1e5=ns["00"]["fQ_per_s"] / ns["10"]["fQ_per_s"] > 1e5)))
    X00 = tj.states_at(s00, np.array([tau, T_MAX]))
    put("S4I-010", "computed", "x_Q at tau_sel and at 1 ms for inputs 10 and 00",
        dict(x_Q_10_tau=float(X10[1, 0]), x_Q_10_1ms=float(X10[1, 1]), x_Q_00_tau=float(X00[1, 0]),
             x_Q_00_1ms=float(X00[1, 1])), "-", M_IMPLY,
        dict(increase_10=float(X10[1, 1] - X10[1, 0]), visible_predicate_increase_gt_0p4=bool(X10[1, 1] - X10[1, 0] > 0.4)))
    put("S4I-011", "computed", "v_P sign-change times, max |i_P| and max |x_P(t) - x_P(0)| along the nominal paths",
        {pq: dict(t_vP0_s=e11[pq]["vP0_illinois_s"], max_abs_iP_A=max(abs(e11[pq]["IP_range_A"][0]),
                                                                  abs(e11[pq]["IP_range_A"][1])),
                  max_abs_dxP=e11[pq]["max_abs_dxP"]) for pq in INPUTS}, "s, A, -", M_IMPLY,
        dict(xQstar_crossing_s={pq: e11[pq]["xQstar_event_s"] for pq in INPUTS},
             visible_predicate={pq: dict(dxP_lt_1em9=e11[pq]["max_abs_dxP"] < 1e-9,
                                         max_iP_gt_1em5=max(abs(e11[pq]["IP_range_A"][0]),
                                                            abs(e11[pq]["IP_range_A"][1])) > 1e-5) for pq in INPUTS}))
    put("S4I-067", "computed", "max state advance in any 1-us 0.1-V read; direct vs inverse classification mismatches",
        dict(max_advance=max(ra["refined_max_abs_advance"], A132["max_read_advance"][1]),
             n_mismatch=A132["n_direct_vs_inverse_mismatch"]), "-, count", M_READ,
        dict(visible_predicate_advance_lt_1p3em13=max(ra["refined_max_abs_advance"], A132["max_read_advance"][1]) < 1.3e-13,
             n_cells=A132["n_scan_durations_total"]))

    # ======================= S4-R-IMPWIN =======================
    def mono(names):
        return dict(n_cases=len(names), min_fQ_per_s=min(C[n]["monotonicity"]["min_fQ_per_s"] for n in names),
                    n_fQ_nonpositive=sum(C[n]["monotonicity"]["n_fQ_nonpositive"] for n in names),
                    n_fP_sign_violations=sum(C[n]["monotonicity"]["n_fP_sign_violations"] for n in names),
                    n_fP_skipped_below_1em25=sum(C[n]["monotonicity"]["n_fP_skipped_below_1em25"] for n in names),
                    n_samples=sum(C[n]["monotonicity"]["n_samples"] for n in names))
    m132 = mono(req)
    put("S4-F01", "computed", "dx_Q/dt > 0 everywhere and sign(dx_P/dt) = sign(x_Q* - x_Q) wherever |dx_P/dt| > 1e-25 on "
        "all 132 trajectories", bool(m132["n_fQ_nonpositive"] == 0 and m132["n_fP_sign_violations"] == 0), "bool",
        M_IMPLY, dict(all_132=m132, all_324=mono(list(C)), nominal_28k_and_36=mono(ag["groups"]["R28000_preparation"]["cases"])))
    put("S4-F02", "non_numeric", "screens as implemented", "signed device voltages in [-1.2, 1.1] V and local 0.1-state "
        "time 0.1/max(|f_P|, |f_Q|) >= 1 ns over the operation prefix [0, tau] and the reads; equality passes; the first "
        "violation t* excludes every tau >= t*", "-", M_LOGIC,
        dict(max_read_rate_per_s=A132["max_read_rate_per_s"][1], read_voltage_V=READ_V))
    g28 = G["R28000_nominal"]
    w28 = g28["formal_intervals_s"][0] if g28["formal_intervals_s"] else None
    fQ_at = {}
    for pq, key in (("00", "xQ:Rinv0.4"), ("10", "xQ:Rinv0.2")):
        c = nom28[pq]
        te = c["events"][key][0]
        with open(CASES / f"{c['name']}.pkl", "rb") as fh:
            ss = pickle.load(fh)
        X = tj.states_at(ss, np.array([te]))
        E = tj.electrical_vec(R_SEL, X[0], X[1])
        fQ_at[pq] = float(E["fQ"][0])
    put("S4-F03", "computed", "nominal common complete-predicate interval at 28 kOhm [t_00, t_10] (formal, voltage, "
        "screened)", dict(formal_s=g28["formal_intervals_s"], voltage_s=g28["voltage_intervals_s"],
                          screened_s=g28["screened_intervals_s"], t00_us=us(w28[0]) if w28 else None,
                          t10_us=us(w28[1]) if w28 else None), "s", M_IMPLY,
        dict(formal_eq_voltage_eq_screened=bool(g28["formal_intervals_s"] == g28["voltage_intervals_s"] ==
                                                g28["screened_intervals_s"]),
             fQ_at_t00_per_s=fQ_at["00"], fQ_at_t10_per_s=fQ_at["10"],
             path_parametrised_00=nom28["00"]["path_parametrised"]["comparison"]["Rinv0.4"],
             path_parametrised_10=nom28["10"]["path_parametrised"]["comparison"]["Rinv0.2"],
             bisection_route_00=nom28["00"]["bisection_boundaries"], bisection_route_10=nom28["10"]["bisection_boundaries"],
             preimages=dict(R_inv_0p2=pre["q_lo"]["preimage"], R_inv_0p4=pre["q_hi"]["preimage"]),
             tol_div10=(sc["cases"]["R28000_00_zz"]["rtol_div10"]["events"] if sc else None)))
    put("S4-F04", "computed", "tau_sel = sqrt(t_00 t_10) and the four-input codes there", dict(
        tau_sel_s=tau, tau_sel_us=tau * 1e6, codes={pq: at[case_name(R_SEL, pq)]["code"] for pq in INPUTS}), "s", M_IMPLY,
        dict(selection=ag["selection_by_rule"]["28000"]),
        notes="evaluated at this lineage's tau_sel only; the frozen duration is hidden; " + JUDGE_PTR)
    exc_nom = {pq: nom28[pq]["condition_extrema"]["max_post_read_excursion"] for pq in INPUTS}
    put("S4-F05", "computed", "max post-read condition excursion |s_P - x_P0| over [0, 1 ms] (start, nullcline crossing, "
        "end, sampled extremes)", dict(nominal_28k=max(exc_nom.values()), all_132=A132["max_post_read_P_excursion"][1],
                                      prep_groups_26_27_28=max(C[n]["condition_extrema"]["max_post_read_excursion"]
                                                               for R in PREP_LOADS
                                                               for n in G[f"R{int(R)}_preparation"]["cases"])),
        "-", M_IMPLY, dict(per_nominal_28k=exc_nom, worst_case_132=A132["max_post_read_P_excursion"][0],
                           all_324=AALL["max_post_read_P_excursion"], allowance=0.02))
    put("S4-F06", "computed", "number of initial pairs of the preparation grid", len(G["R28000_preparation"]["cases"]),
        "count", M_LOGIC, dict(cases=G["R28000_preparation"]["cases"]))
    gp28 = G["R28000_preparation"]
    put("S4-F07", "computed", "36-start window at 28 kOhm: max t_00 (slowest 00 completion), min t_10 (earliest 10 "
        "departure), gap, emptiness", dict(slowest_00_completion_s=gp28["slowest_00_completion"]["t_s"],
                                           slowest_00_case=gp28["slowest_00_completion"]["case"],
                                           earliest_10_departure_s=gp28["earliest_10_departure"]["t_s"],
                                           earliest_10_case=gp28["earliest_10_departure"]["case"],
                                           gap_s=gp28["gap_slowest00_minus_earliest10_s"],
                                           common_window_empty=len(gp28["formal_intervals_s"]) == 0), "s", M_IMPLY,
        dict(t00_all_s=gp28["t00_all"], t10_all_s=gp28["t10_all"]))
    cnt = ag["at_tau_sel_28k_counts"]
    fails = {n: dict(code=e["code"], s_Q=e["s_Q"]) for n, e in at.items() if e["code"] != 0}
    put("S4-F08", "computed", "classification counts of the 36 starts at tau_sel (28 kOhm) and the failing starts",
        dict(counts=cnt, failing=fails), "count", M_IMPLY,
        dict(tau_sel_s=tau, all_codes={n: e["code"] for n, e in at.items()}, s_Q_all={n: e["s_Q"] for n, e in at.items()}),
        notes="at this lineage's tau_sel only; " + JUDGE_PTR)
    put("S4-F09", "non_numeric", "scope disclaimer", "36 discrete starts only; no statistical yield or continuous-region "
        "statement is computed", "-", M_LOGIC)
    scan = {}
    for R in LOADS:
        c00, c10_ = C[case_name(R, "00")], C[case_name(R, "10")]
        a = c00["events"].get("xQ:Rinv0.4", [])
        b = c10_["events"].get("xQ:Rinv0.2", [])
        g = G[f"R{int(R)}_nominal"]
        scan[str(int(R))] = dict(t00_s=a[0] if a else "none within 1 ms", t10_s=b[0] if b else "none within 1 ms",
                                 nominal_formal_window_s=g["formal_intervals_s"],
                                 width_s=(g["formal_intervals_s"][0][1] - g["formal_intervals_s"][0][0])
                                 if g["formal_intervals_s"] else None)
    put("S4-F10", "computed", "load scan: t_00, t_10, nominal formal window and width per load", scan, "s", M_IMPLY,
        dict(loads_with_nonempty_window=[R for R, v in scan.items() if v["nominal_formal_window_s"]]))
    gp26 = G["R26000_preparation"]
    loc26 = {n: C[n]["screens"]["local_time_t0_s"] for n in gp26["cases"] if C[n]["input"] == "00"}
    put("S4-F11", "computed", "26 kOhm 36-start group: formal (= voltage-admitted) interval, screened set, initial local "
        "times of the nine 00 starts", dict(formal_s=gp26["formal_intervals_s"], voltage_s=gp26["voltage_intervals_s"],
                                           screened_s=gp26["screened_intervals_s"],
                                           n_00_starts_excluded_at_t0=len([n for n in gp26["rate_excluded_at_t0"]
                                                                           if C[n]["input"] == "00"])), "s", M_IMPLY,
        dict(initial_local_time_s_00_starts=loc26,
             initial_max_abs_f_per_s={n: C[n]["screens"]["max_abs_f_t0_per_s"] for n in loc26},
             rate_excluded_cases=gp26["rate_excluded_cases"]))
    put("S4-F12", "computed", "28 kOhm: nominal screened interval non-empty and preparation interval empty",
        dict(nominal_screened_s=g28["screened_intervals_s"], preparation_formal_s=gp28["formal_intervals_s"],
             t00_max_s=gp28["slowest_00_completion"]["t_s"], t10_min_s=gp28["earliest_10_departure"]["t_s"]), "s",
        M_IMPLY, dict(nominal_nonempty=bool(g28["screened_intervals_s"]), prep_empty=not gp28["formal_intervals_s"]))
    f13 = {}
    for R in LOADS:
        gn = G[f"R{int(R)}_nominal"]
        gpx = G.get(f"R{int(R)}_preparation")
        f13[str(int(R))] = dict(nominal_screened_s=gn["screened_intervals_s"], nominal_formal_s=gn["formal_intervals_s"],
                                preparation_formal_s=gpx["formal_intervals_s"] if gpx else None,
                                preparation_screened_s=gpx["screened_intervals_s"] if gpx else None,
                                preparation_grid_in_paper=R in PREP_LOADS)
    allempty = all(not (v["preparation_screened_s"] if v["preparation_screened_s"] is not None else
                        v["nominal_screened_s"]) for v in f13.values())
    put("S4-F13", "computed", "screened common window of the 36-start test at each of the nine loads (direct runs at all "
        "nine loads; inclusion argument also recorded)", allempty, "bool", M_IMPLY,
        dict(per_load=f13, inclusion="36 starts contain the 4 nominal starts, so the 36-start screened window is a "
                                     "subset of the nominal screened window"),
        notes="optional strengthening done: the 36-start grid was integrated directly at all nine loads (192 extra "
              "trajectories, new_rows S4-F13-EXT).")
    f14 = {}
    for r in ag["table"]:
        if r["kind"] == "nominal":
            f14[str(int(r["R_ohm"]))] = dict(t_op_s=r["t_op_s"], basis=r["t_op_basis"],
                                             min_local_time_s=r["min_local_time_s"], max_vQ_V=r["max_vQ_V"],
                                             peak_T_K=r["peak_T_K"], min_fixed_bin_transit_s=r["min_fixed_bin_transit_s"])
    put("S4-F14", "computed", "per load at the trial duration: min local 0.1-state time over the 4 nominal cases, max v_Q, "
        "peak raw T, shortest fixed-bin transit; loads with a non-empty screened nominal interval",
        dict(per_load=f14, screened_nonempty_loads=[str(int(R)) for R in LOADS if G[f"R{int(R)}_nominal"]
                                                    ["screened_intervals_s"]]), "s, V, K", M_TAB,
        dict(t_op_by_load=ag["t_op_by_load"], interior_rate_maxima=ex["interior_rate_violations"]),
        notes="the minimum local time is the refined maximum of max|f| over [0, t_op], not assumed static at t = 0: "
              "for the 27 kOhm start R27000_00_pm the maximum is interior (see interior_rate_maxima); for the four "
              "nominal cases of every load it is attained at t = 0. " + JUDGE_PTR)
    fr = ag["fraction_in_band_28k"]
    put("S4-F16", "computed", "fraction of input-00 Q motion over [0, tau_sel] with v_Q in the fitted SET band [0.6, 1.1] V",
        dict(exact_path=fr["00"]["Q"]["exact_path_fraction"]["fraction"], sampled=fr["00"]["Q"]["sampled_fraction"]),
        "-", M_IMPLY, dict(fr["00"]["Q"], tau_sel_s=tau))
    put("S4-F17", "computed", "input-10 v_Q range over [0, tau_sel] (28 kOhm)",
        [fr["10"]["Q"]["v_min_V"], fr["10"]["Q"]["v_max_V"]], "V", M_IMPLY,
        dict(vQ0_static_V=ns["10"]["vQ_V"], below_0p6=fr["10"]["Q"]["v_max_V"] < 0.6, tau_sel_s=tau,
             vQ_at_tau_sel_V=at[case_name(R_SEL, "10")]["vQ_V"]))
    put("S4-F18", "computed", "scope facts: read voltage versus the lower SET band edge; share of input-00 Q motion below "
        "0.6 V", dict(read_voltage_V=READ_V, below_set_band=READ_V < SET_BAND[0],
                      fraction_below_0p6=1.0 - fr["00"]["Q"]["exact_path_fraction"]["fraction"]), "V, -", M_IMPLY)
    marg = {n: e["margin_A"] for n, e in at.items()}
    put("S4-F20", "computed", "output-current margins at tau_sel (positive = inside the required read band), 4 nominal + 36 "
        "starts", {n: m * 1e6 for n, m in marg.items()}, "uA", M_IMPLY,
        dict(sign_matches_code=all((m > 0) == (at[n]["code"] == 0) or at[n]["code"] == 3 for n, m in marg.items()),
             thresholds_A=[jr["j_r_0p2_A"], jr["j_r_0p4_A"]], tau_sel_s=tau),
        notes="at this lineage's tau_sel only; " + JUDGE_PTR, arrays=["fig/FIG-S4-WIN/panel_e.npz"])
    m05 = st["S4-M05"]
    put("S4-M05", "computed", "read preimages R^-1(0.2), R^-1(0.4), R^-1(0.08), R^-1(0.12) by backward integration",
        {k: v["preimage"] for k, v in m05.items()}, "-", M_READ, m05)
    put("S4-M06", "non_numeric", "complete window definition", "W_pq(x0) = {tau in [0, 1 ms]: code(tau) = 0}, D_0 = [0, 0.2], "
        "D_1 = [0.4, 1], A_p = D_p intersect [x_P0 - 0.02, x_P0 + 0.02], boundaries included", "-", M_LOGIC)
    nint = {n: C[n]["n_formal_intervals"] for n in req}
    put("S4-M07", "computed", "maximum number of connected success intervals per case and per group (132 cases)",
        dict(max_per_case=max(nint.values()),
             max_per_group=max(G[g]["n_formal_intervals"] for g in G if g.endswith("nominal") or
                               int(g.split("_")[0][1:]) in [int(r) for r in PREP_LOADS])), "count", M_IMPLY,
        dict(per_case=nint, per_group={g: G[g]["n_formal_intervals"] for g in G},
             n_scan_vs_interval_mismatch=A132["n_intervals_vs_scan_mismatch"]))
    put("S4-M19", "computed", "prefix limits (first voltage / local-rate violation) of the 28 kOhm nominal cases",
        {pq: nom28[pq]["screens"]["prefix_limit_s"] for pq in INPUTS}, "s (None = no violation within 1 ms)", M_IMPLY,
        dict(other_groups={g: dict(first_voltage_violation_s=G[g]["first_voltage_violation_s"],
                                   prefix_limit_s=G[g]["prefix_limit_s"], rate_excluded=G[g]["rate_excluded_cases"])
                           for g in G},
             rate_violation_times_later_than_t0={n: C[n]["screens"]["first_rate_violation_s"] for n in C
                                                 if C[n]["screens"]["first_rate_violation_s"] not in (None, 0.0)}))
    m72 = mono([case_name(R, pq) for R in LOADS for pq in INPUTS] + G["R28000_preparation"]["cases"])
    put("S4I-012", "computed", "x_Q nondecreasing and sign(f_P) = sign(q* - x_Q) on the nominal scan and the 28 kOhm "
        "preparation set", bool(m72["n_fQ_nonpositive"] == 0 and m72["n_fP_sign_violations"] == 0), "bool", M_IMPLY,
        dict(m72, max_excursion_beyond_01=A132["max_excursion_beyond_01"]))
    put("S4I-014", "computed", "nominal window at 28 kOhm with screens; no success region elsewhere in [0, 1 ms]",
        dict(formal_s=g28["formal_intervals_s"], screened_s=g28["screened_intervals_s"],
             n_intervals=g28["n_formal_intervals"]), "s", M_IMPLY,
        dict(scan_grid_success_cells_outside_interval=A132["n_intervals_vs_scan_mismatch"]))
    put("S4I-015", "computed", "28 kOhm 36-start: latest 00 completion, earliest 10 departure, gap, common window",
        dict(latest_00_s=gp28["slowest_00_completion"]["t_s"], earliest_10_s=gp28["earliest_10_departure"]["t_s"],
             gap_s=gp28["gap_slowest00_minus_earliest10_s"], common_window=gp28["formal_intervals_s"]), "s", M_IMPLY,
        dict(cases=dict(slowest=gp28["slowest_00_completion"]["case"], earliest=gp28["earliest_10_departure"]["case"])))
    put("S4I-016", "computed", "classification of the 36 starts at tau_sel (28 kOhm)", dict(counts=cnt, failing=fails),
        "count", M_IMPLY, dict(tau_sel_s=tau), notes="at this lineage's tau_sel only; " + JUDGE_PTR)
    put("S4I-017", "computed", "26 kOhm 36-start: common formal/voltage interval, screened interval, worst local "
        "one-tenth time", dict(formal_s=gp26["formal_intervals_s"], voltage_s=gp26["voltage_intervals_s"],
                               screened_s=gp26["screened_intervals_s"], worst_local_time_s=min(loc26.values())), "s",
        M_IMPLY, dict(worst_case=min(loc26, key=loc26.get)))
    put("S4I-018", "computed", "nominal screened windows empty at the eight loads other than 28 kOhm and 28 kOhm "
        "preparation window empty", bool(all(not G[f"R{int(R)}_nominal"]["screened_intervals_s"] for R in LOADS
                                             if R != R_SEL) and not gp28["formal_intervals_s"]), "bool", M_IMPLY,
        dict(nominal_screened={str(int(R)): G[f"R{int(R)}_nominal"]["screened_intervals_s"] for R in LOADS}))
    put("S4I-019", "computed", "fraction of input-00 x_Q motion with v_Q in [0.6, 1.1] V (exact path) and input-10 max v_Q "
        "over [0, tau_sel]", dict(fraction_00_exact=fr["00"]["Q"]["exact_path_fraction"]["fraction"],
                                  fraction_00_sampled=fr["00"]["Q"]["sampled_fraction"],
                                  max_vQ_10_V=fr["10"]["Q"]["v_max_V"]), "-, V", M_IMPLY,
        dict(visible_predicate_10_below_0p6=fr["10"]["Q"]["v_max_V"] < 0.6))
    put("S4I-020", "computed", "selected duration (geometric mean of the nominal window)", tau, "s", M_IMPLY,
        dict(tau_sel_us=tau * 1e6, window_s=w28))
    for k, R in zip(range(50, 59), LOADS):
        g = G[f"R{int(R)}_nominal"]
        put(f"S4I-0{k}", "computed", f"nominal complete formal and screened windows at R_G = {R / 1000:g} kOhm (1 ms horizon)",
            dict(formal_s=g["formal_intervals_s"], screened_s=g["screened_intervals_s"],
                 formal_us=[[a * 1e6, b * 1e6] for a, b in g["formal_intervals_s"]],
                 screened_us=[[a * 1e6, b * 1e6] for a, b in g["screened_intervals_s"]]), "s", M_IMPLY,
            dict(prefix_limit_s=g["prefix_limit_s"], rate_excluded=g["rate_excluded_cases"],
                 voltage_excluded=g["voltage_excluded_cases"], t00=g["t00_all"], t10=g["t10_all"]))
    put("S4I-063", "computed", "read-current margins (uA) of the 4 nominal and 36 prepared starts at tau_sel",
        {n: m * 1e6 for n, m in marg.items()}, "uA", M_IMPLY, dict(tau_sel_s=tau), notes="at this lineage's tau_sel only; " + JUDGE_PTR)

    # ======================= S4-R-IMPTAB =======================
    tab = {r["group"]: r for r in ag["table"]}
    order = ["R25000_nominal", "R26000_nominal", "R26000_preparation", "R26500_nominal", "R27000_nominal",
             "R27000_preparation", "R27500_nominal", "R28000_nominal", "R28000_preparation", "R29000_nominal",
             "R30000_nominal", "R35000_nominal"]
    for k, gname in zip(range(20, 32), order):
        r = tab[gname]
        val = dict(cases=r["cases"], t_op_us=r["t_op_s"] * 1e6, max_vQ_V=r["max_vQ_V"], peak_T_K=r["peak_T_K"],
                   min_local_ns=r["min_local_time_s"] * 1e9,
                   min_fixed_bin_ns=(None if r["min_fixed_bin_transit_s"] is None else r["min_fixed_bin_transit_s"] * 1e9))
        sup = dict(r, t_op_rule=ag["t_op_by_load"][str(int(r["R_ohm"]))])
        nt = ("t_op from the IMPLY_selection rule on this lineage's windows (D-03 basis "
              f"{r['t_op_basis']}); fixed-bin: first passage between adjacent levels on the Q branch, a level on which "
              "the start sits counts as reached at t = 0 (min_fixed_bin_transit_strict_s excludes those bins); P never "
              "crosses two levels (moves < 1e-9).  " + JUDGE_PTR)
        put(f"S4-T{k}", "computed", f"appendix-table row {gname}: cases, t_op, max v_Q, peak raw T, min local time, min "
            "fixed-bin transit", val, "us, V, K, ns", M_TAB, sup, notes=nt, arrays=["fig/TAB-S4-IMPLY/table.csv"])
        put(f"S4I-0{k + 10}", "computed", f"selected-prefix diagnostics of group {gname}", val, "us, V, K, ns", M_TAB, sup,
            notes=nt, arrays=["fig/TAB-S4-IMPLY/table.csv"])

    # ======================= S4-R-METH (IMPLY side) =======================
    m01 = st["S4-M01_imply"]
    put("S4-M01", "computed", "IMPLY side: node accuracy on 1e4 random states per load (|g| and Newton vs 200-step "
        "bisection)", dict(max_abs_g_A=max(v["max_abs_g_A"] for v in m01.values()),
                           max_abs_newton_minus_bisect_V=max(v["max_abs_newton_minus_bisect200_V"] for v in m01.values()),
                           n_states_above_1em13_V=sum(v["n_above_1em13_V"] for v in m01.values()),
                           n_states=sum(v["n_states"] for v in m01.values())), "A, V, count", M_STATIC,
        dict(per_load=m01, not_computed_parts=dict(CRS=CRS_REASON)),
        notes="IMPLY source configurations (V_P, V_Q) = (1.5, 2) V at the nine loads; differences above 1e-13 V lie in "
              "the float64 determinacy band of the root: against the 50-digit root the Newton and the bisection results "
              "deviate by comparable amounts (worst_vs_mp). CRS configurations: " + CRS_REASON + ".")
    m02 = st["S4-M02_imply"]
    put("S4-M02", "computed", "IMPLY side: bracket sign test g(0) >= 0 >= g(max(V_P, V_Q)) on the 201 x 201 grid",
        bool(all(v["n_fail_lower"] == 0 and v["n_fail_upper"] == 0 for v in m02.values())), "bool", M_STATIC,
        dict(per_load=m02, not_computed_parts=dict(CRS=CRS_REASON)), notes="CRS bracket [0, U]: " + CRS_REASON + ".")
    put("S4-M11", "computed", "IMPLY side: max |gamma|, min raw T, state excursion beyond [0, 1] along all IMPLY "
        "trajectories", dict(max_abs_gamma=max(A132["max_abs_gamma"][1], A132["max_abs_gamma_rhs"][1]),
                             min_raw_T_K=min(A132["min_raw_T_K"][1], A132["min_raw_T_rhs_K"][1]),
                             max_excursion_beyond_01=A132["max_excursion_beyond_01"][1],
                             n_states_in_legacy_zero_region=A132["n_states_in_legacy_zero_region"]), "-, K", M_IMPLY,
        dict(required_132=dict(max_abs_gamma=A132["max_abs_gamma"], max_abs_gamma_rhs=A132["max_abs_gamma_rhs"],
                               min_raw_T=A132["min_raw_T_K"], min_raw_T_rhs=A132["min_raw_T_rhs_K"],
                               max_raw_T=A132["max_raw_T_K"]),
             all_324=dict(max_abs_gamma=AALL["max_abs_gamma"], min_raw_T=AALL["min_raw_T_K"],
                          max_excursion=AALL["max_excursion_beyond_01"]),
             guards="jart asserts |gamma| < 0.9999 and T >= T0 on every rate evaluation (no clip, no floor)",
             not_computed_parts=dict(CRS=CRS_REASON)),
        notes="no state is clipped anywhere (the code has no clipping); CRS writes and interrogations: " + CRS_REASON + ".")
    pbm = ag["power_balance_mp_at_tau_sel"]
    put("S4-M15", "computed", "IMPLY side: KCL residual, source-to-device power balance (including w^2/R_G), passivity",
        dict(max_abs_kcl_A=A132["max_abs_kcl_A"][1], max_abs_power_balance_W=A132["max_abs_power_balance_W"][1],
             min_vI_trajectories_W=A132["min_vI_W"][1], min_vI_box_W=st["passivity_box"]["min_vI_W"],
             zero_input_exact=st["zero_input"]["exact_zero"]), "A, W", M_STATIC,
        dict(power_balance_mp_at_tau_sel=pbm, passivity_box=st["passivity_box"],
             all_324=dict(max_abs_kcl=AALL["max_abs_kcl_A"], max_abs_power_balance=AALL["max_abs_power_balance_W"]),
             not_computed_parts=dict(CRS=CRS_REASON + " (U i_cell balance and exchange identity)")),
        notes="A01.2: the balance is an exact identity given KCL; in the 50-digit route at the exact root it is ~1e-51 W; "
              "float64 values are reported as computed.")
    put("S4-M17", "computed", "IMPLY side scope facts: extreme IMPLY device voltages versus the fitted bands; read voltage",
        dict(imply_vmax_V=A132["vmax_V"][1], imply_vmin_V=A132["vmin_V"][1], read_voltage_V=READ_V,
             read_below_set_band=READ_V < SET_BAND[0], set_band_V=list(SET_BAND), reset_band_V=list(RESET_BAND)), "V",
        M_STATIC, dict(worst_cases=dict(vmax=A132["vmax_V"][0], vmin=A132["vmin_V"][0]),
                       not_computed_parts=dict(CRS=CRS_REASON + " (strong-write branch voltages)")),
        notes="the strong-write voltages of the claim are CRS quantities: " + CRS_REASON + ".")

    # ======================= S4-R-FIGCHK =======================
    put("S4-G01", "computed", "phase-plane cells (51 x 51, 28 kOhm) with a device voltage outside [-1.2, 1.1] V; max v_Q",
        dict(n_cells_upper_voltage=p51["n_cells_upper_voltage_mask"], n_vQ_gt_1p1=p51["n_cells_vQ_gt_1p1"],
             n_vP_gt_1p1=p51["n_cells_vP_gt_1p1"], n_v_lt_m1p2=p51["n_cells_v_lt_m1p2"], max_vQ_V=p51["vQ_max_V"]),
        "count, V", M_STATIC, dict(n_cells_rapid_mask=p51["n_cells_rapid_mask"], argmax_vQ=p51["vQ_argmax"]),
        arrays=["fig/FIG-S4-IMPLY/panel_a.npz"])
    put("S4-G03", "computed", "panels (c), (f): post-read Q current and P state change versus duration on the 943 grid "
        "(separate experiments)", dict(n_durations=943, IQ_at_tau_sel_A={pq: at[case_name(R_SEL, pq)]["I_Q_read_A"]
                                                                          for pq in INPUTS},
                                       P_change_at_tau_sel={pq: at[case_name(R_SEL, pq)]["drift_P"] for pq in INPUTS}),
        "A, -", M_IMPLY, dict(codes_nominal_28k_counts={pq: {str(k): int(np.count_nonzero(
            np.load(CASES / f"{case_name(R_SEL, pq)}.npz")["scan_code"] == k)) for k in range(4)} for pq in INPUTS}),
        arrays=["fig/FIG-S4-IMPLY/panel_c.npz", "fig/FIG-S4-IMPLY/panel_f.npz"])
    put("S4-G04", "computed", "operating-window figure contents: (a) 4 x 943 codes, (b) interval rows, (c) 9 x 943 load "
        "map, (d) load diagnostics, (e) margins, (f) 9 x 4 matrix", dict(
            load_map_counts=ag["load_map_counts"], matrix_counts=cnt,
            grid_vs_exact_disagreements=ag["S4-G04_grid_vs_exact"]), "count", M_IMPLY,
        arrays=[f"fig/FIG-S4-WIN/panel_{p}.npz" for p in "abcdef"],
        notes="the 943 grid is plotting-only; the exact windows come from the event roots.")
    rx28 = gp28["rate_excluded_cases"]
    put("S4-G05", "computed", "starts excluded by the local-rate screen at 28 kOhm (initial max|f| > 1e8 /s) and first "
        "later violations", dict(excluded=rx28, excluded_at_t0=gp28["rate_excluded_at_t0"],
                                 initial_max_abs_f_per_s={n: C[n]["screens"]["max_abs_f_t0_per_s"] for n in rx28}),
        "-", M_STATIC, dict(all_36_initial_max_abs_f={n: C[n]["screens"]["max_abs_f_t0_per_s"] for n in gp28["cases"]},
                            coincide_with_ambiguous=sorted(rx28) == sorted([n for n, e in at.items() if e["code"] == 2])))
    put("S4-G06", "non_numeric", "disclaimer", "exclusions are model screens", "-", M_LOGIC)
    put("S4-G07", "non_numeric", "current-reference convention", "I(v, x) enters the OE; i_P, i_Q into the OEs of P and Q; "
        "v_P = V_P - w, v_Q = V_Q - w", "-", M_LOGIC)

    missing = [cid for ids in ROWS.values() for cid in ids if cid not in claims]
    assert not missing, missing
    ext = {f"R{int(R)}_preparation": dict(formal_s=G[f"R{int(R)}_preparation"]["formal_intervals_s"],
                                          screened_s=G[f"R{int(R)}_preparation"]["screened_intervals_s"])
           for R in LOADS if R not in PREP_LOADS}
    new_rows = {"S4-F13-EXT": dict(description="36-start grids integrated directly at the six loads without a "
                                               "preparation grid in the paper (25, 26.5, 27.5, 29, 30, 35 kOhm), 192 "
                                               "trajectories (S4-F13 optional strengthening, D-05/Q-05)",
                                   result=ext, cases_dir="cases_v2")}
    out = dict(unit=UNIT, lineage=LINEAGE, rows=ROWS, claims=claims, new_rows=new_rows,
               counts=dict(n_claims=len(claims), n_computed=sum(c["status"] == "computed" for c in claims.values()),
                           n_non_numeric=sum(c["status"] == "non_numeric" for c in claims.values()),
                           n_not_computed=sum(c["status"] == "not_computed" for c in claims.values())))
    write_json(DATA / "claims_values.json", out)

    # ======================= validity bands =======================
    vb = dict(rule="DEC-VALIDITY-BANDS: fitted kinetic bands (tutorial convention) SET [0.6, 1.1] V, RESET "
                   "[-1.2, -0.9] V; a run outside them is model extrapolation",
              reads=dict(voltage_V=READ_V, inside_band=False, note="0.1 V reads lie below the SET band: extrapolation"),
              cases={})
    n_out = 0
    for n, c in C.items():
        b = c["validity_bands"]
        vb["cases"][n] = dict(P=b["P"], Q=b["Q"], required=n in req)
        n_out += int(not (b["P"]["inside_fitted_band"] and b["Q"]["inside_fitted_band"]))
    vb["summary"] = dict(n_runs=len(C), n_runs_outside_band=n_out,
                         n_required_runs=len(req), fraction_in_band_28k=ag["fraction_in_band_28k"],
                         static_grids="phase grids and (v, x) grids span voltages outside the bands by construction")
    write_json(DATA / "validity_bands.json", vb)

    # ======================= self checks =======================
    sck = dict(
        trajectory_convergence=(sc["summary"] if sc else None), trajectory_convergence_cases=(sc["cases"] if sc else None),
        rtol_1e11_issue="first pass at rtol 1e-11 (FEAS-1 setting) put the x_Q* crossing of R35000_00_mz 3.4e-7 "
                        "relative off the path-parametrised value; at rtol 1e-12 and 1e-13 both routes agree to 3e-11; "
                        "production uses rtol 1e-12 (cases_pre_restart/ keeps the first-pass summaries)",
        path_parametrised_vs_events=ag["path_vs_event"], bisection_vs_event_boundaries=ag["bisection_vs_event_boundaries"],
        node=dict(S4_M01=st["S4-M01_imply"], newton_both_ends=d4["newton_both_ends_max_abs_diff_V"]),
        derivative_A02_1=st["dIdv"]["A02_1_check"], jacobian_dgdw_A02_1=ex["A02_1_dgdw"],
        interior_rate_violations=ex["interior_rate_violations"], read_map=st["read_advance"], preimages=st["S4-M05"],
        identities=dict(zero_input=st["zero_input"], nullcline_independence_mp=nl["independence_mp"],
                        power_balance_mp=pbm, passivity_box=st["passivity_box"]),
        grid_vs_exact_windows=ag["S4-G04_grid_vs_exact"],
        scan_vs_intervals_mismatch=A132["n_intervals_vs_scan_mismatch"],
        direct_vs_inverse_mismatch=A132["n_direct_vs_inverse_mismatch"],
        selection_27k_rule_vs_printed=ag["t_op_by_load"]["27000"])
    write_json(DATA / "self_checks.json", sck)

    # ======================= metadata =======================
    files = code_files()
    md = dict(unit=UNIT, lineage=LINEAGE, date="2026-11-01",
              code_files={str(p.relative_to(ROOT)): sha256_file(p) for p in files},
              gate_passed_files_imported={str(p.relative_to(ROOT)): sha256_file(p) for p in gate_files()},
              gate_files_used_in_tests_only={"models/primary/partii_models/circuits.py":
                                             sha256_file(PRIMARY / "partii_models" / "circuits.py")},
              A01=dict(use_expm1=True, oor="legacy_zero", record=arith_record()),
              method_families={"S4-R-IMPMOD": M_STATIC, "S4-R-IMPENC": M_IMPLY, "S4-R-IMPWIN": M_IMPLY,
                               "S4-R-IMPTAB": M_TAB, "S4-R-METH": M_STATIC, "S4-R-FIGCHK": M_IMPLY,
                               "reads": M_READ},
              forbidden_families_not_used="Radau, LSODA, RK45, brentq, TOMS748, vector bisection (original); the "
                                          "gate-passed circuits.solve_node / CircuitODE / integrate_segment / "
                                          "read_increment / imply_path_parametrised are not called",
              environment=env_record(),
              wall_time_s=dict(static_stage=st["wall_s"], cases_integration_132=A132["integration_wall_s"],
                               cases_total_132=A132["case_wall_s"], cases_total_324=AALL["case_wall_s"],
                               aggregation=ag["wall_s"], selfcheck=(sc["wall_s"] if sc else None),
                               per_row=dict(**{"S4-R-IMPMOD": st["wall_s"],
                                               "S4-R-IMPENC+S4-R-IMPWIN (shared trajectories and reads)": A132["case_wall_s"],
                                               "S4-R-IMPTAB+S4-R-FIGCHK (aggregation)": ag["wall_s"]})),
              pilot=read_json(LOGS / "pilot.json") if (LOGS / "pilot.json").exists() else None,
              cost=dict(nfev_rhs_132=A132["nfev_rhs_total"], nfev_rhs_324=AALL["nfev_rhs_total"],
                        n_reads_132=2 * A132["n_scan_durations_total"],
                        n_reads_324=2 * AALL["n_scan_durations_total"]),
              superseded_dirs=dict(cases="1 diagnostic case (R35000_00_mz, 3 files) from the restart test at rtol "
                                         "1e-11 (not used)",
                                   cases_pre_restart="first pass, rtol 1e-11, no restart (json summaries only, not used)",
                                   arrays_agg_pre_restart="arrays/agg_pre_restart.json (not used)"),
              outputs=dict(claims="claims_values.json", validity="validity_bands.json", selfchecks="self_checks.json",
                           judge_reuse=JUDGE_PTR,
                           footprint="cases_v2 is about 147 MB (OneDrive-synced), dominated by the regenerable dense "
                                     "solutions (*.pkl) and sample arrays (*.npz)"),
              tests=dict(file="models/primary/s2s4_s4imp/tests/test_s4imp.py",
                         log="logs/s2s4/s4imp_primary/tests.log",
                         result=[ln for ln in (LOGS / "tests.log").read_text().splitlines() if "passed" in ln][-1:]
                         if (LOGS / "tests.log").exists() else None),
              gate_manifest_check=_manifest_check())
    write_json(DATA / "metadata.json", md)
    print("claims", out["counts"], "wall", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    sys.exit(main())
