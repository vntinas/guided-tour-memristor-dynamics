#!/usr/bin/env python3
"""Markdown tables for reports/s6/wave1_primary.md, generated from the wave-1 JSON outputs only
(no hand transcription of numbers).  Prints to stdout."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402

D = L.ROOT / "data" / "s6"


def g(x, f="{:.6g}"):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        return f.format(x)
    return str(x)


def t_r00():
    s = json.load(open(D / "R00a" / "primary" / "e600_summary.json"))
    print("| Cell, form | Label | Horizon (periods) | Period over W (s) | node V max / min (V) | T max / min, last cycle (K) | ln abs(mu2), QR (mu_ref) | abs(QR − closed form) | QR rtol 1e-10 vs 1e-11 | FD mu2 | C1-C6 | C4: 2H, rtol 1e-11, rtol 1e-7 (rel) | C6 elec / therm | Wall / CPU, whole task (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in ("F11_formB", "F11_formA", "F11-V1_formB", "F11-V1_formA"):
        r = s["runs"][k]
        print(f"| {k.replace('_form', ', ')} | {r['label']} | {g(r['periods_in_horizon'], '{:.1f}')} | {g(r['period_W_s'], '{:.10e}')} | "
              f"{g(r['node_V_max_V'], '{:.7f}')} / {g(r['node_V_min_V'], '{:.7f}')} | {g(r['T_max_K_last_cycle'], '{:.4f}')} / {g(r['T_min_K_last_cycle'], '{:.4f}')} | "
              f"{g(r['mu2']['ln_abs_mu2_qr_mu_ref'], '{:.9f}')} | {g(r['mu2']['abs_ln_diff'], '{:.1e}')} | {g(r['mu2']['qr_ladder_abs_diff_rtol1e-10_vs_1e-11'], '{:.1e}')} | "
              f"{g(r['mu2']['fd_return_map'], '{:.1e}')} | {'all pass' if all(r['C_tests'].values()) else r['C_tests']} | "
              f"{g(r['C4']['rel_2H'], '{:.1e}')}, {g(r['C4']['rel_rtol1e-11'], '{:.1e}')}, {g(r['C4']['rel_rtol1e-7'], '{:.1e}')} | "
              f"{g(r['C6']['electrical'], '{:.1e}')} / {g(r['C6']['thermal'], '{:.1e}')} | {g(r['wall_s_total'], '{:.0f}')} / {g(r['cpu_s_total'], '{:.0f}')} |")
    print()
    print("| Cell, form | T_min over W (K) | T_max over W (K) | fraction of each period with T > 2000 K (mean; min-max over W) | phase interval of T > 2000 K (first period) | fraction with T > TC (mean) | v > 1.5 V or v < 0 intervals | max abs(v) core (V) | max abs(i) (A) | FIT-SAMPLED exit |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in ("F11_formB", "F11_formA", "F11-V1_formB", "F11-V1_formA"):
        e = s["runs"][k]["exit_report"]
        ph = e["phase_T_gt_2000K_first_period"]
        print(f"| {k.replace('_form', ', ')} | {g(e['T_min_K'], '{:.4f}')} | {g(e['T_max_K'], '{:.4f}')} | {g(e['frac_T_gt_2000K_mean'], '{:.6f}')}; "
              f"{g(e['frac_T_gt_2000K_min_max'][0], '{:.6f}')}-{g(e['frac_T_gt_2000K_min_max'][1], '{:.6f}')} | "
              f"{'[' + ', '.join(f'{a:.6f}-{b:.6f}' for a, b in ph) + ']' if ph else 'none'} | {g(e['frac_T_gt_TC_mean'], '{:.6f}')} | "
              f"{e['n_v_gt_1.5V_intervals']} / {e['n_v_lt_0_intervals']} | {g(e['max_abs_v_core_V'], '{:.9f}')} | {g(e['max_abs_i_A'], '{:.9e}')} | {g(e['fit_sampled_exit_any'])} |")
    print()
    for k, v in s["comparisons"].items():
        print(f"- {k}: " + ", ".join(f"{kk} {g(vv, '{:.4g}')}" for kk, vv in v.items()))
    print()


def t_r01():
    r = json.load(open(D / "R01" / "primary" / "r01_results.json"))
    a = r["acceptance"]
    c = r["cases"]["kB=8.62e-5"]
    print("| Point | T (K) | I (A) | R1 (Ω) | R2 (Ω) | L (H) | Ccr (F) | fc (Hz) | max rel dev vs Table II (T: abs K) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in ("Qalpha", "Qbeta", "Qgamma", "Qgamma_I0.34mA"):
        x = c[n]
        dev = "alongside (not judged)"
        if n in a:
            dev = f"{max(v['rel_dev'] for k, v in a[n].items() if 'rel_dev' in v):.4f} (T {a[n]['T_K']['abs_dev_K']:.3f} K)"
        print(f"| {n} | {x['T_K']:.6f} | {x['I_A']:.6e} | {x['R1_ohm']:.6g} | {x['R2_ohm']:.6g} | {x['L_H']:.6e} | {x['Ccr_F']:.6e} | {g(x['fc_Hz'], '{:.6e}')} | {dev} |")
    print()
    print(f"- Ccr at Qgamma (V = 0.8 V) {a['Ccr_Qgamma']['value']:.6e} F vs 1.27e-13: rel {a['Ccr_Qgamma']['rel_dev']:.4f} (3 %: {g(a['Ccr_Qgamma']['pass_3pct'])}); "
          f"fc {a['fc_Qgamma']['value']:.6e} Hz vs 1.27e9: rel {a['fc_Qgamma']['rel_dev']:.4f} (1 %: {g(a['fc_Qgamma']['pass_1pct'])}).")
    print(f"- kB = 8.617e-5 moves Qgamma's T by {a['kB_variant_Qgamma_dT_K']['value']:.4f} K (< 1 K: {g(a['kB_variant_Qgamma_dT_K']['pass_lt_1K'])}).")
    print(f"- testvec G10 rows: {sum(t['pass'] for t in a['testvec_G10']['rows'])}/{a['testvec_G10']['n']} pass. All E6.01 acceptance items: {g(a['all_pass'])}.")
    iv = r["identity_iv_from_G2"]
    print(f"- Identity (iv) from G2 (primary): pass {g(iv['pass'])}, max rel {iv['all'].get('max_rel_mp', iv['all'])}.")
    print()


def t_r02():
    r = json.load(open(D / "R02" / "primary" / "r02_results.json"))
    for f in ("A", "B"):
        fo = r["forms"][f]
        print(f"- Form {f}, AC core N_T knees: " + "; ".join(f"{k['kind']} at T = {k['T_K']:.6f} K, v = {k['v_core_V']:.9f} V, i = {k['i_A']:.6e} A" for k in fo["knees_AC_core"]))
        print(f"  - pieces (AC): " + "; ".join(f"{b}: " + ", ".join(f"[{p['T_from_K']:.2f}, {p['T_to_K']:.2f}] K {p['label']}" for p in v["AC"]) for b, v in fo["pieces"].items()))
        print(f"  - V2 M* knees (overlay): " + "; ".join(f"{k['kind']} at {k['T_K']:.4f} K, v_m = {k['v_node_V']:.6f} V" for k in fo["knees_V2_Mstar"]))
    e = r["formA_escaping_segment_AC"]
    print(f"- Form A escaping segment (AC, core): N_T(TC+) = {e['N_T_TCplus_V']:.15f} V, N_T(TC-) = {e['N_T_TCminus_V']:.15f} V; sign changes of dT/dt|met and dT/dt|ins on T = TC differ by {e['abs_dev_plus_V']:.1e} and {e['abs_dev_minus_V']:.1e} V (1e-12 V: {g(e['pass_1e-12_V'])}).")
    print(f"- Vin* (N_v(TC) = N_T(TC+)) = {e['Vin_star_V']:.13f} V; upper threshold (N_v(TC) = N_T(TC-)) = {e['Vin_upper_V']:.13f} V (R_s = 1300 Ω).")
    it = r["NT_Nv_intersections_vs_E603"]
    mx = max(p["abs_dT_K"] for row in it["rows"] for p in row["pairs"])
    print(f"- N_T = N_v intersections vs E6.03 equilibria, Vin in {{1.0..1.5}} V, Forms A, B: {sum(x['pass_1e-9K'] for x in it['rows'])}/{len(it['rows'])} pass (max abs dT {mx:.1e} K; 1e-9 K).")
    print(f"- Identities (i), (iii) reported from G2: pass {g(r['identities_from_G2']['i']['pass'])}, {g(r['identities_from_G2']['iii']['pass'])}.")
    print()


def t_r03():
    r = json.load(open(D / "R03" / "primary" / "r03_results.json"))
    c = r["acceptance_c_analytic_vs_fd_J"]
    fails = c["failures"]
    print(f"- Grid points: {r['n_grid_points']}; AC equilibria {r['n_equilibria_AC']}, V2 equilibria {r['n_equilibria_V2']} (over forms, R_L, Vin).")
    worst_ref = max(max(f['refined_step_max_rel'].values()) for f in fails) if fails else None
    Ts = sorted(set(round(f['T_K'], 3) for f in fails))
    print(f"- (c) analytic J vs central-difference J (step 1e-6 rel): {c['n_pass']}/{c['n']} (equilibrium, C) pairs within 1e-6 rel; the {len(fails)} misses are all Form B "
          f"equilibria in the 0.1 K band (T* in {Ts[0] if Ts else '–'}-{Ts[-1] if Ts else '–'} K), max rel {c['max_rel']:.1e}; with steps 1e-7 / 1e-8 rel the worst is {g(worst_ref, '{:.1e}')} (FD truncation, h^2 scaling).")
    for x in r["acceptance_f_L6_L7"]:
        print(f"  - (f) Vin = {x['Vin_V']} V: L6 roots reproduced to {x['max_abs_dT_K']:.1e} K ({g(x['pass_L6_1e-5K'])}); L7 V2 stable counts 100 pF/1 pF {tuple(x['V2_stable_100pF_1pF'])} vs probe {tuple(x['L7_stable_100pF_1pF'])} ({g(x['pass_L7_V2_counts'])}); AC counts {tuple(x['AC_stable_100pF_1pF'])}.")
    ab = r["formA_vs_formB_AC"]
    print(f"- Form A vs Form B (AC), matched equilibria: {ab['n_class_disagreements_matched']} class disagreements at the five pilot C; Form B-only equilibria: {len(ab['formB_only'])} (" +
          ", ".join(f"R_L {x['RL_ohm']:.0f} Vin {x['Vin_V']} T {x['T_B_only_K']:.3f} K {x['class_B']}" for x in ab["formB_only"]) + ").")
    pse = [p for p in r["pseudo_equilibria_formA"] if p["on_escaping_segment_pseudo_saddle"]]
    print(f"- Form A pseudo-saddles (v_ps on the escaping segment): " + ", ".join(f"R_L {p['RL_ohm']:.0f} Vin {p['Vin_V']}" for p in pse) + ".")
    print()


def t_r04():
    r = json.load(open(D / "R04" / "primary" / "r04_results.json"))
    a = r["acceptance"]
    print(f"- (a) P2 roots vs eig(J): {a['a_P2_roots_eq_eigJ_1e-9']['n_pass']}/{a['a_P2_roots_eq_eigJ_1e-9']['n']} within 1e-9 rel (max {a['a_P2_roots_eq_eigJ_1e-9']['max_rel']:.1e}).")
    b = a["b_minReZ_closed_vs_grid_1e-9_equilibria"]
    print(f"- (b) closed-form min Re Z_P1 vs 4001-point log w grid at the equilibria: {b['n_pass']}/{b['n']} within 1e-9 rel (max {b['max_rel']:.1e}).")
    print(f"- (c) P1 class closed form vs grid: equilibria {g(a['c_class_closed_vs_grid_equilibria'])}; DC curve {g(a['c_class_closed_vs_grid_dc_curve'])}.")
    for k, v in r["dc_curve"].items():
        print(f"  - {k}: " + "; ".join(f"[{s['T_from_K']:.2f}, {s['T_to_K']:.2f}] K {s['class']}" for s in v["class_segments"]) +
              f" (grid vs closed max rel {g(v['max_rel_dev_minReZ'], '{:.1e}')}, {v['n_rel_dev_gt_1e-9']} points > 1e-9)")
    p3 = D / "R04" / "primary" / "r04_three_properties.json"
    if p3.exists():
        t = json.load(open(p3))["table"]
        print()
        print("| Vin (V) | Form | T* (K) | P1 class (AC core port) | stable at 1 pF | stable at 100 pF | E6.06 label IC1 | E6.06 label IC3 |")
        print("|---|---|---|---|---|---|---|---|")
        for x in t:
            o = x["oscillation_label_E606"]
            print(f"| {x['Vin_V']} | {x['form']} | {x['T_K']:.6f} | {x['P1_class']} | {g(x['stable_1pF'])} | {g(x['stable_100pF'])} | {o.get('IC1')} | {o.get('IC3')} |")
    print()


def short(lbl):
    if lbl is None:
        return "–"
    if lbl.startswith("equilibrium"):
        return "eq " + lbl.split("=")[1].rstrip(")").replace(" K", "")
    return lbl


def t_r05():
    s = json.load(open(D / "R05" / "primary" / "e605_summary.json"))
    print("| Run | Vin (V) | Re λ predicted (1/s) | fitted rate (1/s) | rel dev | |ΔVin| = 1e-3 (5 %) | horizon (s) | E_T events | T max (K) | final abs dv (V) | late p2p v (V) | wall / CPU (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(s["runs"], key=lambda r: float(r["Vin_V"])):
        o = r["outcome"]
        acc = ("pass" if r["pass_5pct"] else "FAIL") if r["acceptance_applies"] else "n/a"
        print(f"| {r['run_id']} | {r['Vin_V']} | {r['Re_lambda_per_s']:.6e} | {r['rate_fit_per_s']:.6e} | {r['rel_dev']:.2e} | {acc} | {r['horizon_s']:.2e} | "
              f"{o['n_ET_up']} | {o['T_max_K']:.3f} | {o['final_abs_dV_V']:.2e} | {o['late_p2p_V']:.2e} | {r['wall_s']:.0f} / {r['cpu_s']:.0f} |")
    print()
    for h, v in s["l1"].items():
        c, hc = v["comparison"], v["hopf_conditions"]
        print(f"- {h}: l1 (scaled coords, <q,q> = 1) symbolic/mp50 {c['l1_sym_scaled']:.10g}, FD float64 (h = 5e-4) {c['l1_fd_scaled_h5e-4']:.10g}, rel dev {c['rel_dev']:.1e} "
              f"(sign and 10 %: {g(c['pass_10pct'])}; FD step-halving change {c['fd_step_halving_rel_change']:.1e}); l1 in SI coords {v['l1_SI']:.6e}; "
              f"{v['l1_sign']}; kappa_v = {v['kappa_v_V_per_sqrtV'][0]:.6g} V/sqrt(V) (scaled) = {v['kappa_v_V_per_sqrtV'][1]:.6g} (SI); "
              f"|tr J|/sqrt(det J) = {hc['abs_tr_over_sqrt_det_mp']:.1e} (< 1e-9: {g(hc['pass_1e-9'])}), det J > 0: {g(hc['det_positive'])}, "
              f"dRe λ/dVin = {hc['dRe_lambda_dVin_per_sV_SI']:.10e} 1/(s V), f_H = {hc['f_H_Hz']:.10e} Hz.")
    print(f"- Acceptance: rates at |ΔVin| = 1e-3 V {g(s['acceptance_rates_at_1e-3'])}; l1 two methods {g(s['acceptance_l1_two_methods'])}.")
    print()


def t_r06():
    s = json.load(open(D / "R06" / "primary" / "r06_summary.json"))
    by = {(r["Vin_V"], r["IC"], r["form"]): r for r in s["rows"]}
    from r06_e606 import VIN_LIST
    print("| Vin (V) | IC1 A | IC1 B | IC3 A | IC3 B | period IC1 A (s) | period IC1 B (s) | ln abs(mu2) IC1 A | ln abs(mu2) IC1 B | T max IC1 A (K) | frac T>2000 K IC1 A | max abs(i) IC1 A (A) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in VIN_LIST:
        a1, b1, a3, b3 = (by[(v, ic, f)] for ic, f in (("IC1", "A"), ("IC1", "B"), ("IC3", "A"), ("IC3", "B")))
        print(f"| {v} | {short(a1.get('label'))} | {short(b1.get('label'))} | {short(a3.get('label'))} | {short(b3.get('label'))} | "
              f"{g(a1.get('period_W_s'), '{:.9e}')} | {g(b1.get('period_W_s'), '{:.9e}')} | {g(a1.get('ln_abs_mu2_qr'), '{:.6f}')} | {g(b1.get('ln_abs_mu2_qr'), '{:.6f}')} | "
              f"{g(a1.get('T_max_K'), '{:.3f}')} | {g(a1.get('frac_T_gt_2000K_mean'), '{:.6f}')} | {g(a1.get('max_abs_i_A'), '{:.6e}')} |")
    print()
    t1 = s["T1_relevant_summary"]
    print(f"- Form A vs Form B label disagreements: {t1['label_disagreements_A_vs_B_total']} in total, {len(t1['label_disagreements_outside_5mV_exclusion'])} outside the 5 mV exclusion.")
    print(f"- ln test (eps = 1e-3, A vs B, same code): {len(t1['ln_test_failures'])} failures: " +
          "; ".join(f"Vin {x['Vin_V']} {x['IC']}: {x['ln_test']}" for x in t1["ln_test_failures"]))
    print(f"- Periods A vs B beyond 1e-3 rel: {len(t1['period_failures_1e-3'])}. Exceptions (possible T2): {len(t1['exceptions'])}. Undecided: {t1['undecided']}.")
    ab = [x for x in s["formA_vs_formB"] if x.get("abs_dln_mu2") is not None]
    if ab:
        mx = max(ab, key=lambda x: x["abs_dln_mu2"])
        print(f"- Largest |Δ ln abs(mu2)| A vs B: {mx['abs_dln_mu2']:.3e} at Vin {mx['Vin_V']} {mx['IC']}; largest period rel diff: "
              f"{max(x.get('period_rel_diff', 0) for x in s['formA_vs_formB']):.3e}.")
    print()
    c = s["cost"]
    print(f"- Cost: {c['n_ok']} runs ok; summed task wall {c['sum_task_wall_s']:.0f} s, summed task CPU {c['sum_task_cpu_s']:.0f} s; with 2 processes ≈ {c['wall_with_2_processes_estimate_s']/60:.1f} min (laptop rule 15 min: {g(c['laptop_rule_15min_2proc'])}).")
    for k, v in c["by_label_class"].items():
        print(f"  - {k}: n = {v['n']}, mean CPU {v['mean_cpu_s']:.1f} s, max {v['max_cpu_s']:.1f} s, sum {v['sum_cpu_s']:.0f} s")
    pj = c["projection_full_grid"]
    print(f"- Projection: {pj['n_runs_full_grid']} runs, ≈ {pj['cpu_h_full_grid_estimate']:.1f} CPU-h ({pj['cpu_s_RL1k_IC1_IC3']/3600:.2f} CPU-h for R_L = 1 kΩ with IC1 and IC3); ideal wall on 128 vCPU {pj['wall_h_on_128_vCPU_ideal']*60:.0f} min. {pj['method']}")
    for inv in c["pool_invocations"]:
        print(f"  - pool invocation {inv['date']}: {inv['n_tasks']} tasks, wall {inv['pool_wall_s_this_invocation']:.0f} s with {inv['pool_workers']} workers")
    print()


def main():
    which = sys.argv[1:] or ["r00", "r01"]
    for w in which:
        globals()[f"t_{w}"]()


if __name__ == "__main__":
    main()
