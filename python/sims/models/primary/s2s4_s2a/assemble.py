"""Assemble the unit s2a primary outputs from the partial files:
claims_values.json, metadata.json, validity_bands.json, self_checks.json and the fig/<FIG id>/README.md files.
"""
from __future__ import annotations

import time
from pathlib import Path

from . import common

ROWS = {
    "S2-R-MOD": [f"S2-MOD-{k:02d}" for k in range(1, 19)] + ["S2-GEN-01"],
    "S2-R-JPHYS": [f"S2-J-{k:02d}" for k in range(1, 13)],
    "S2-R-LOAD": [f"S2-L-{k:02d}" for k in range(1, 13)],
    "S2-R-COMP": [f"S2-T-{k:02d}" for k in range(1, 11)],
}
PARTIALS = ["claims_S2-R-MOD.json", "claims_S2-R-MOD_gen.json", "claims_S2-R-JPHYS.json",
            "claims_S2-R-LOAD_static.json", "claims_S2-R-LOAD_traj.json", "claims_S2-R-COMP.json"]
FAMILIES_ORIGINAL = ["Radau", "LSODA", "DOP853", "QUADPACK", "cumulative Simpson", "Gauss-Legendre 256/512", "PCHIP",
                     "vectorised bisection", "Brent", "TOMS748", "ngspice JART_TUD library"]
METHODS = {
    "S2-R-MOD": dict(integrator="own variable-order BDF for the index-1 DAE (S2-GEN-01); reference reduced ODE by scipy BDF",
                     root="Newton with analytic di/dv + Chandrupatla safeguard (consistent DAE initial value); "
                          "Chandrupatla on 50-digit derivatives (peaks)",
                     quadrature="tanh-sinh (own float64) in x and in N; mpmath.quad tanh-sinh at 30 digits (reference)",
                     other="golden section; 50-digit mpmath references (A01.2); direct evaluation of the gate-passed law"),
    "S2-R-JPHYS": dict(integrator="none (static)", root="Chandrupatla (crossover, ratio extrema, peak refinement on "
                                                         "50-digit derivatives)",
                       quadrature="none", other="golden section; 50-digit mpmath references"),
    "S2-R-LOAD": dict(integrator="scipy solve_ivp BDF (variable order), dense output, rtol 1e-12/atol 1e-14 and tol/10; "
                                 "isolated flight in u = -ln(1-x); reversed variable dt/dx = 1/f by BDF",
                      root="Newton in v_m with analytic di_m/dv_m (deriv.py) + Chandrupatla safeguard; Chandrupatla on "
                           "the dense output for crossings (no solve_ivp events, which use Brent)",
                      quadrature="tanh-sinh (own float64, cumulative sub-intervals; isolated in s = -ln(1-x)); "
                                 "mpmath.quad tanh-sinh 30 digits for the isolated clock",
                      other="50-digit KCL residual and exact root (t1r_mpref, reference only)"),
    "S2-R-COMP": dict(integrator="scipy solve_ivp BDF (variable order), dense output, rtol 1e-12/atol 1e-14 and tol/10; "
                                 "reversed variable dt/dx by BDF",
                      root="Newton in v_m with analytic di_m/dv_m + analytic channel slope T_d, Chandrupatla safeguard; "
                           "Chandrupatla in x for the saturation onset",
                      quadrature="tanh-sinh (own float64) clock + Newton end-state correction",
                      other="gate-passed MOSFET law vs 50-digit closed form and the GATE-MOS ngspice vector column"),
}
FIG_README = {
    "FIG-S2-PHYS": """# FIG-S2-PHYS arrays (fig:s2_jart_physics), unit s2a primary lineage

A01 arithmetic (use_expm1=True, oor='legacy_zero'). Native law from partii_models/jart.py; x = ln(N/N_-)/ln 2500.

| file | arrays | axes / units |
|---|---|---|
| panel_a_read_resistance.npz | x (2001), R_read_plus_0p1V_ohm, R_read_minus_0p1V_ohm, polarity_ratio | x in [0,1]; ohm; ratio R(+0.1)/R(-0.1) |
| panel_a_inset_concentration.npz | x (2001), N_m3 | m^-3 (N = N_- 2500^x) |
| panel_b_iv.npz | voltage_V (761, zero forced exact), states (5: 0,0.25,0.5,0.75,1), current_A (5x761), current_A_literal | V; A (plot in mA) |
| panel_c_field.npz | x (2001), absE_set_0p7V_Vpm, absE_reset_m1p0V_Vpm, peak_x_set, peak_x_reset | V/m (plot in MV/m); E = abs(gamma) pi W_a/(z a) |
| panel_d_temperature.npz | x (2001), T_set_0p7V_K, T_reset_m1p0V_K, T0_K | K (algebraic, quasi-static) |
| panel_e_rate.npz | x_interior (1999), abs_rate_set_0p7V_per_s, abs_rate_reset_m1p0V_per_s, peak_set [x, rate], peak_reset [x, rate] | 1/s |

Validity: +0.7 V is inside the SET band, -1.0 V inside the RESET band; +-0.1 V read is outside the kinetic bands (conduction only).
""",
    "FIG-S2-LOAD": """# FIG-S2-LOAD arrays (fig:s2_loaded_routes), unit s2a primary lineage

U = 0.7 V, R_s = 5 kOhm, 1T1R V_g = 0.6 V (K = 3.75e-4 A/V^2, V_th = 0.22 V), x_i = 0.1. A01 arithmetic.

| file | arrays | axes / units |
|---|---|---|
| panel_abc_routes.npz | x (601), vm_{isolated,resistor,1t1r}_V, i_{...}_A, rate_{...}_per_s, I_sat_1t1r_A | x; V; A (plot in uA); 1/s (rate at x=1 is the analytic 0) |
| panel_def_traces.npz | {isolated,resistor,transistor}_{t,state,trace_voltage,trace_current} (451 each), event_t_0p3 (3), event_order | t in s (t = [0] + geomspace(1e-10, t_end, 450); t_end = 10 ms loaded, terminal time at x = 1-1e-8 isolated); V; A |

Trajectories: scipy BDF (rtol 1e-12, atol 1e-14) with dense output (isolated in u = -ln(1-x)); operating point re-solved at each sampled state (Newton with analytic slope, Chandrupatla safeguard).
Validity: loaded routes leave the SET band at x ~ 0.124 (resistor) and 0.152 (1T1R); see ../../validity_bands.json.
""",
    "FIG-S2-COMP": """# FIG-S2-COMP arrays (fig:s2_compliance), unit s2a primary lineage

1T1R, U = 0.7 V, V_g in {0.5, 0.6, 0.8} V, K = 3.75e-4 A/V^2, V_th = 0.22 V. A01 arithmetic.

| file | arrays | axes / units |
|---|---|---|
| panel_abc_routes.npz | x (601), i_Vg{0.5,0.6,0.8}_A, vm_Vg..._V, rate_Vg..._per_s, I_sat_levels_A (3), Vg_values, onset_grid_index (-1 = none) | x; A (plot in uA); V; 1/s |
| panel_d_trajectories.npz | t_Vg..._s (451), x_Vg... (451), end_states (3), Vg_values | s; - |
| panel_e_regions.npz | x (601), saturated_Vg... (bool, U - v_m >= V_g - V_th, non-strict), region_Vg... (mosfet.region labels) | - |

Onset rule: first 601-grid index with U - v_m >= V_g - V_th; the continuous crossing x* is in ../../claims_values.json (S2-T-08).
""",
}


def main():
    T0 = time.perf_counter()
    parts = {}
    for p in PARTIALS:
        f = common.PARTIAL / p
        parts[p] = common.read_json(f) if f.exists() else None
    claims, self_checks, bands, walls = {}, {}, {}, {}
    for p, d in parts.items():
        if d is None:
            continue
        for cid, rec in d["claims"].items():
            claims[cid] = rec
        self_checks[p.replace("claims_", "").replace(".json", "")] = d.get("self_checks", {})
        bands.setdefault(d["row"], []).extend(d.get("validity_bands", []))
        walls.setdefault(d["row"], {})[p] = d.get("wall_s")
    missing = []
    for row, ids in ROWS.items():
        for cid in ids:
            if cid not in claims:
                missing.append(cid)
                claims[cid] = common.claim(row, status="not_computed", quantity="", value=None,
                                           notes="partial output missing (step not run)")
    ordered = {cid: claims[cid] for row in ROWS for cid in ROWS[row]}
    extra = sorted(set(claims) - set(ordered))
    cv = dict(unit="s2a", lineage="primary", rows=ROWS, claims=ordered, new_rows={})
    common.write_json(common.DATA / "claims_values.json", cv)

    # metadata
    code = sorted(common.PKG_DIR.glob("*.py")) + sorted((common.PKG_DIR / "tests").glob("*.py"))
    code_sha = {str(p.relative_to(common.ROOT)): common.sha256_file(p) for p in code}
    code_sha.update({str(p.relative_to(common.ROOT)): common.sha256_file(p) for p in sorted(common.LOGS.glob("chain_*.sh"))})
    man = {}
    for line in (common.ROOT / "MILESTONE_gates-v1.sha256").read_text().splitlines():
        h, _, path = line.partition("  ")
        man[path.strip()] = h
    gate_sha = {}
    for g in common.GATE_FILES_IMPORTED:
        rel = f"models/primary/{g}"
        h = common.sha256_file(common.ROOT / rel)
        gate_sha[rel] = dict(sha256=h, milestone_sha256=man.get(rel), matches_milestone=(h == man.get(rel)))
    pilot = common.PARTIAL / "pilot.json"
    tests = common.LOGS / "unit_tests.json"
    meta = dict(
        unit="s2a", lineage="primary", rows=list(ROWS), created=time.strftime("%Y-%m-%d %H:%M:%S"),
        authorization="Phase 3 blind re-verification of Sections 2-4 (decisions.md S2S4-MODE)",
        code_files_written_sha256=code_sha, gate_passed_files_imported=gate_sha,
        reference_only_imports=["partii_models/jart_mpmath.py (50-digit transcription)",
                                "partii_models/t1r_mpref.py (50-digit KCL residual / exact root)"],
        a01=common.a01_record(),
        a01_note=("every JART evaluation passes use_expm1=True and oor='legacy_zero' explicitly; the literal ExpLin form "
                  "(use_expm1=False) is evaluated next to it for every current/rate array as a labelled diagnostic"),
        a02_1="every reported derivative (di/dv, di/dx, peak and extremum derivatives) checked against 50-digit mp.diff",
        method_families_per_row=METHODS, original_families_not_used=FAMILIES_ORIGINAL,
        method_family_notes=["scipy solve_ivp(events=...) not used (event location calls Brent); crossings by Chandrupatla "
                             "on the BDF dense output",
                             "scipy minimize_scalar not used (Brent); golden section + Chandrupatla on 50-digit derivatives",
                             "gate-passed solvers not reused: circuits_t1r.solve_series_node (central-difference slope, "
                             "T1R-O6), mosfet.solve_operating_point (Brent), t1r_transients (Radau/QUADPACK/LSODA)",
                             "scipy BDF is the NDF-type variable-order BDF named in the row cell"],
        environment=common.environment(), wall_time_s_per_row=walls,
        pilot=common.read_json(pilot) if pilot.exists() else None,
        unit_tests=common.read_json(tests) if tests.exists() else None,
        unit_tests_note=("tests/test_s2a.py last run in chain_final.sh (12/12 pass); after that run only run_gen.py, "
                         "run_traj.py (notes text) and assemble.py changed, none of which is a tested module"),
        missing_claims=missing, extra_claims_in_partials=extra,
        partials_used=[p for p, d in parts.items() if d is not None],
        spec_issues=SPEC_ISSUES, assemble_wall_s=time.perf_counter() - T0)
    common.write_json(common.DATA / "metadata.json", meta)
    common.write_json(common.DATA / "validity_bands.json",
                      dict(decision="DEC-VALIDITY-BANDS", set_band_vm_V=[0.6, 1.1], reset_band_vm_V=[-1.2, -0.9],
                           convention="tutorial v_m = V(OE) - V(AE) (DEC-VOLT-CONV)",
                           rule="a run is inside the fitted bands only if every sampled device voltage lies in one band; "
                                "otherwise the claim rests on model extrapolation",
                           runs_by_row=bands))
    common.write_json(common.DATA / "self_checks.json",
                      dict(unit="s2a", lineage="primary", checks=self_checks,
                           unit_tests=meta["unit_tests"], a01=meta["a01"]))
    for fid, txt in FIG_README.items():
        d = common.FIG / fid
        d.mkdir(parents=True, exist_ok=True)
        (d / "README.md").write_text(txt)
    print("assembled", len(ordered), "claims; missing", missing)


SPEC_ISSUES = [
    "A01.1 vs Tier F: the binding expm1 ExpLin form moves SET rates by up to ~1.1e-9 relative versus the literal form "
    "(measured: 1.12e-9 on the 761x401 map, 1.09e-9 on the mechanism grid, 0.9-1.1e-9 on the loaded routes), i.e. at "
    "the Tier F current/rate level 1e-9; the literal-form twins are stored next to every rate array and in supporting.",
    "S2-MOD-04 predicate text prints '2500^0.1 = 2.1886...'; 2500^0.1 = 2.18672... (constancy predicate unaffected).",
    "Redaction leak: specs/model_jart.md section 6 prints max|gamma| = 0.160635 and T <= 1687.4920 K on the Section 2 "
    "grid (the [REDACTED] quantities of S2-MOD-18); this lineage computed them independently.",
    "Redaction leak: the Tier P string of S2-T-08 in the redacted claims file prints the onset states ('0.22 / 0.35').",
    "S2-T-01: the original 78-point DC list (checks/validate_mosfet_spice.py) is behind the barrier; the 156-row "
    "GATE-MOS vector file restricted to the six claim gate voltages was used instead.",
    "S2-GEN-01: no SUNDIALS IDA in the Python environment; a new variable-order BDF DAE integrator (dae_bdf.py) is used.",
]


if __name__ == "__main__":
    main()
