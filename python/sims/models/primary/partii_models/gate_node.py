"""GATE-NODE runner for the primary (Python) lineage: inventory.md 2.4 (model_jart.md + claims_section04.md 3).

Amendment A01 (``verify/amendments/A01_arithmetic_and_declarations.md``, binding) is applied throughout:

* A01.1: every circuit-level evaluation (node residual, currents, rates, transients) uses the expm1 form of (C1),
  ``p2*expm1(u) + (L - p3)``, passed explicitly at every call (``arith=C.A01_CIRCUIT``, which passes
  ``use_expm1=True`` to every :mod:`jart` call).  The literal form is computed only as a labelled diagnostic.
* A01.2: the within-code exact identity TV-N2.symmetry (EQ-CRS-6, all four quantities ``i_cell``, ``w``, ``f_A``,
  ``f_B``) is evaluated in the extended-precision route (50-digit mpmath, :func:`circuits.crs_exchange_residuals_mp`)
  and that result is binding.  The float64 route is computed and reported with its measured determinacy band.
  Between-code quantities (TV-N1.w, TV-N2.xQstar, TV-N2.jr, RT-*) are float64 under A01.1.
* A01.3: the one finite difference of this gate, the node slope dg/dw (a sign check of EQ-CRS-5 / EQ-IMP-4), is a
  central difference with ``h = 1e-4 V``.  The float64 determinacy bands are measured on the ulp lattice, not estimated
  from derivatives.
* A01.4: the temperature grid concerns GATE-HYB only; not applicable here.
* A01.5: every rate uses the legacy zero out-of-range rule (``oor="legacy_zero"``) in addition to (S6).

Vector sets (no external vector file exists for this gate; both codes generate the declared grid, inventory.md 2.4):

* TV-N1  CRS node ``w`` for ``U in {-2, -1.2, -0.1, 0, 0.1, 1.2, 2} V`` and IMPLY node for the nine ``R_G`` of the load
  scan at ``(V_P, V_Q) = (1.5, 2.0) V``, each on ``(x_1, x_2) in {0, 0.1, 0.5, 0.8, 1}^2``.
  Gate: ``w`` abs <= 1e-12 V (primary vs verifier) and ``|g(w)| <= 1e-15 A`` (R1_node, T1_static).
* TV-N2  exchange symmetry EQ-CRS-6 on the CRS grid (rel <= 1e-12); ``x_Q*(R_G)`` for the nine loads (EQ-IMP-5) and
  ``j_r(0.2)``, ``j_r(0.4)`` (EQ-RD-2) (rel <= 1e-9, T1).

Reference transients (primary vs verifier, inventory.md 2.4):

* RT-N1  IMPLY 28 kOhm, input 00 from (0.1, 0.1): time at which ``x_Q`` reaches the read preimage ``R^-1(0.4)``
  (rel 1e-6, T5_event_time).
* RT-N2  CRS +2 V from (0.1, 0.8): time of ``x_A = 0.5`` (rising) and of ``x_B = 0.4`` (falling); end state at 100 us
  (event times rel 1e-6, T5; rails abs 1e-9, T3).

Outputs under ``data/gates/node/primary/``: ``tvn1_vectors.csv``, ``tvn1_summary.json``, ``tvn2_exchange.csv``,
``tvn2_nullcline.csv``, ``tvn2_jr.csv``, ``tvn2_summary.json``, ``rt_n1.json``, ``rt_n2.json``,
``rt_n2_crosscheck.json``, ``selfcheck.json`` and ``metadata.json``.  ``--only tv|rtn1|rtn2|rtn2x|all`` runs a subset;
on the laptop run the four parts separately in that order (each invocation stays below 5 min; ``all`` does not, and
``rtn2x`` reads ``rt_n2.json``).  The selfcheck and metadata are rebuilt from every part file present, and each part
file carries the code hashes it was produced with, so a stale part is detected.

Primary method family (DEC-METHOD-FAMILY; claims_section04.md 6 "Primary integrator"): node by scipy brentq, ODEs by
scipy Radau (implicit Runge-Kutta Radau IIA), RT-N1 in ``s = ln t`` and RT-N2 in ``s = ln t`` through the femtosecond
SET of A followed by physical time through the late RESET edge of B.  Cross-checks inside this code: DOP853 in ``ln t``
(FEAS-1 route), BDF in ``ln t`` (FEAS-2 route), the path-parametrised IM-IMPLY route, and 50-digit roots.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import mpmath
import numpy as np
import scipy
from scipy.integrate import solve_ivp

from . import circuits as C
from . import jart

#: Production arithmetic (A01.1 + A01.5) and the literal diagnostic; passed explicitly at every call below.
ARITH = C.A01_CIRCUIT
DIAG = C.LITERAL_DIAG

# ---------------------------------------------------------------------------------------------
# Gate tolerances (inventory.md 2.4; claims_section04.md 9), as frozen in verify/node_tolerances.json.  They are
# checked against the frozen file at every run (:func:`frozen_tolerances`) and never relaxed.
# ---------------------------------------------------------------------------------------------
TOL_W_ABS_V = 1e-12          # TV-N1.w, primary vs verifier (R1_node, T1_static)
TOL_G_ABS_A = 1e-15          # TV-N1.g, |g(w)| <= (R1_node acceptance)
TOL_SYM_REL = 1e-12          # TV-N2.symmetry (T1, "bitwise-reproducible quantities")
TOL_STATIC_REL = 1e-9        # TV-N2.xQstar, TV-N2.jr (T1_static)
TOL_EVENT_REL = 1e-6         # RT-N1.event, RT-N2.events (T5_event_time)
TOL_RAIL_ABS = 1e-9          # RT-N2.rails (T3_endpoint_rail)
#: Recipe values used by internal checks (claims_section04.md 8 R4_read_map; S4-D06), not frozen gate checks.
TOL_ROUNDTRIP_ABS = 1e-15    # R4_read_map: R(R^-1(y)) = y
TOL_V_NULLCLINE_ABS = 1e-12  # S4-D06: v_P(x_Q*, x_P) = 0

FROZEN_CHECKS = {"TV-N1.w": ("abs", TOL_W_ABS_V), "TV-N1.g": ("less_than_abs", TOL_G_ABS_A),
                 "TV-N2.symmetry": ("rel", TOL_SYM_REL), "TV-N2.xQstar": ("rel", TOL_STATIC_REL),
                 "TV-N2.jr": ("rel", TOL_STATIC_REL), "RT-N1.event": ("rel", TOL_EVENT_REL),
                 "RT-N2.events": ("rel", TOL_EVENT_REL), "RT-N2.rails": ("abs", TOL_RAIL_ABS)}

# ---------------------------------------------------------------------------------------------
# Declared grids and protocols (inventory.md 2.4; claims_section04.md 4, 6)
# ---------------------------------------------------------------------------------------------
X_GRID = (0.0, 0.1, 0.5, 0.8, 1.0)
U_GRID = (-2.0, -1.2, -0.1, 0.0, 0.1, 1.2, 2.0)
R_G_GRID = (25000.0, 26000.0, 26500.0, 27000.0, 27500.0, 28000.0, 29000.0, 30000.0, 35000.0)
V_P, V_Q = 1.5, 2.0
GRID_ORDER = ("CRS rows: for U in U_GRID, for x_1 in X_GRID, for x_2 in X_GRID (x_1 = x_A, x_2 = x_B); then IMPLY rows: "
              "for R_G in R_G_GRID, for x_1 in X_GRID, for x_2 in X_GRID (x_1 = x_P, x_2 = x_Q). case_id = 0-based row index.")

RT_N1 = dict(R_G=28000.0, x0=(0.1, 0.1), t0=1e-15, t_end=1e-3, rtol=1e-11, atol=1e-14)
RT_N2 = dict(U=2.0, x0=(0.1, 0.8), t0=1e-18, t_split=1e-9, t_end=1e-4, rtol=1e-11, atol=1e-15)
READ_PRE = dict(method="Radau", rtol=1e-12, atol=1e-30)
NODE_SOLVER_NAME = ("scipy.optimize.brentq on the physical bracket after the bracket sign test, then refinement of the "
                    "iterate to adjacent float64 voltages with a sign change of g (doubling ulp search + float64 "
                    "bisection); the endpoint with the smaller |g| is returned (circuits.solve_node)")

PART_FILES = {"tv": ("tvn1_summary.json", "tvn2_summary.json"), "rtn1": ("rt_n1.json",), "rtn2": ("rt_n2.json",),
              "rtn2x": ("rt_n2_crosscheck.json",)}


# ---------------------------------------------------------------------------------------------
# I/O helpers (same conventions as gate_jart)
# ---------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt(x) -> str:
    """Round-trip text: ``repr`` for floats; 'nan', 'inf', 'True'/'False' spelled out."""
    if isinstance(x, (bool, np.bool_)):
        return "True" if x else "False"
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return repr(x)
    return str(x)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def rel(a: float, b: float) -> float:
    """``|a - b| / |b|``; ``|a|`` when ``b == 0`` (an exact zero must be reproduced as zero)."""
    return abs(a) if b == 0.0 else abs(a - b) / abs(b)


def sym_rel(a: float, b: float) -> float:
    """Symmetric relative difference ``|a - b| / max(|a|, |b|)``, 0 when both are exactly 0."""
    m = max(abs(a), abs(b))
    return 0.0 if m == 0.0 else abs(a - b) / m


def code_files(here: Path) -> dict:
    """Every code file this gate imports or documents (sha256 recorded in every part and in metadata.json)."""
    return {
        "partii_models/__init__.py": here / "__init__.py",
        "partii_models/circuits.py": here / "circuits.py",
        "partii_models/gate_node.py": here / "gate_node.py",
        "partii_models/jart.py": here / "jart.py",
        "partii_models/jart_mpmath.py": here / "jart_mpmath.py",
        "run_gate.py": here.parent / "run_gate.py",
        "tests/test_node.py": here.parent / "tests" / "test_node.py",
    }


def code_hashes() -> dict:
    here = Path(__file__).resolve().parent
    return {k: sha256_file(p) for k, p in code_files(here).items() if p.exists()}


def frozen_tolerances(root: Path) -> dict:
    """Read ``verify/node_tolerances.json`` and assert that every constant above equals its frozen value."""
    path = root / "verify" / "node_tolerances.json"
    d = json.loads(path.read_text())
    found = {}
    for block in d["vector_sets"] + d["reference_transients"]:
        for c in block["checks"]:
            val = c.get("abs", c.get("rel"))
            found[c["check_id"]] = (c["formula"], val, bool(c["binding"]), c["comparison"])
    for cid, (formula, val) in FROZEN_CHECKS.items():
        if cid not in found or found[cid][0] != formula or found[cid][1] != val:
            raise RuntimeError(f"tolerance constant of {cid} ({formula}, {val}) differs from the frozen file: "
                               f"{found.get(cid)}")
    if set(found) != set(FROZEN_CHECKS):
        raise RuntimeError(f"frozen file has checks {sorted(found)}, this driver knows {sorted(FROZEN_CHECKS)}")
    return dict(file="verify/node_tolerances.json", sha256=sha256_file(path), status=d["status"],
                checks={k: dict(formula=v[0], value=v[1], binding=v[2], comparison=v[3]) for k, v in found.items()},
                constants_match_frozen_file=True)


# =============================================================================================
# TV-N1: node vectors (R1_node; EQ-CRS-2, EQ-IMP-2)
# =============================================================================================
TVN1_KEYS = ["case_id", "circuit", "V_1_V", "V_2_V", "R_load_ohm", "x_1", "x_2"]
TVN1_COMPUTED = ["w_V", "g_at_w_A", "bracket_lo_V", "bracket_hi_V", "g_lo_A", "g_hi_A", "bracket_sign_ok",
                 "n_sign_changes_2001", "brentq_iterations", "v_1_V", "v_2_V", "I_1_A", "I_2_A", "I_load_A",
                 "i_cell_A", "f_1_per_s", "f_2_per_s", "dg_dw_fd_S", "w_mp50_V", "abs_w_minus_mp50_V",
                 "g_mp50_at_w_A", "det_band_halfwidth_V", "det_band_n_sign_changes", "det_band_window_V",
                 "w_inside_det_band", "w_literal_diag_V", "abs_w_literal_diag_minus_mp50_V",
                 "pass_g_le_1e-15A", "pass_unique_root", "w_within_1e-12V_of_mp50"]


def tvn1_cases() -> list[tuple]:
    """(circuit, Network, x_1, x_2) in the declared order :data:`GRID_ORDER`."""
    cases = []
    for U in U_GRID:
        for a in X_GRID:
            for b in X_GRID:
                cases.append(("CRS", C.crs(U), a, b))
    for R in R_G_GRID:
        for a in X_GRID:
            for b in X_GRID:
                cases.append(("IMPLY", C.imply(V_P, V_Q, R), a, b))
    return cases


def run_tv_n1(log: jart.GuardLog) -> tuple[list[str], list[list], dict]:
    t0 = time.perf_counter()
    rows, recs = [], []
    h = C.FD_STEP_V
    for k, (circ, net, a, b) in enumerate(tvn1_cases()):
        x = (a, b)
        e = C.electrical(net, x, arith=ARITH, log=log)
        s = e.node
        nsc = C.node_sign_changes(net, x, 2001, arith=ARITH)
        lo, hi = net.bracket
        if lo == hi:
            dgdw = float("nan")
        else:                                                   # A01.3 central difference, h = 1e-4 V
            dgdw = (C.node_residual(net, x, e.w + h, arith=ARITH) - C.node_residual(net, x, e.w - h, arith=ARITH)) / (2 * h)
        w_mp = float(C.solve_node_mp(net, x))
        g_mp = float(C.node_residual_mp(net, x, s.w))
        band = C.node_determinacy_band(net, x, w_mp, arith=ARITH)
        w_lit = C.solve_node(net, x, arith=DIAG).w
        i_cell = e.I[0] if circ == "CRS" else e.I[0] + e.I[1]   # CRS: EQ-CRS-3; IMPLY: total current into the node
        pass_g = abs(s.g) <= TOL_G_ABS_A
        pass_u = (nsc == 1) if lo != hi else (s.w == 0.0 and s.g == 0.0)
        dmp = abs(s.w - w_mp)
        in_band = dmp <= band["halfwidth_V"] + float(np.spacing(abs(w_mp)))
        row = [k, circ, net.sources[0], net.sources[1], net.R_load_ohm, a, b,
               s.w, s.g, lo, hi, s.g_lo, s.g_hi, s.bracket_sign_ok, nsc, s.n_iter, e.v[0], e.v[1], e.I[0], e.I[1],
               e.I_load, i_cell, e.f[0], e.f[1], dgdw, w_mp, dmp, g_mp, band["halfwidth_V"], band["n_sign_changes"],
               band["window_halfwidth_V"], in_band, w_lit, abs(w_lit - w_mp), pass_g, pass_u, dmp <= TOL_W_ABS_V]
        rows.append(row)
        recs.append(dict(zip(TVN1_KEYS + TVN1_COMPUTED, row), _band_window_ok=band["window_ok"]))
    wall = time.perf_counter() - t0

    def mx(key, circ=None):
        vals = [abs(r[key]) for r in recs if (circ is None or r["circuit"] == circ) and not
                (isinstance(r[key], float) and math.isnan(r[key]))]
        return max(vals)

    worst_mp = sorted(recs, key=lambda r: -r["abs_w_minus_mp50_V"])[:10]
    dgdw_vals = [r["dg_dw_fd_S"] for r in recs if not math.isnan(r["dg_dw_fd_S"])]
    summary = dict(
        set="TV-N1", n_rows=len(rows), n_crs=sum(r["circuit"] == "CRS" for r in recs),
        n_imply=sum(r["circuit"] == "IMPLY" for r in recs), grid_order=GRID_ORDER,
        x_grid=X_GRID, U_grid_V=U_GRID, R_G_grid_ohm=R_G_GRID, V_P_V=V_P, V_Q_V=V_Q,
        arithmetic=dict(production=ARITH.metadata(), columns=(
            "w_V, g_at_w_A, v_*, I_*, i_cell_A, f_* and the uniqueness scan use the production arithmetic (A01.1 expm1 "
            "form, A01.5 legacy_zero); w_mp50_V and g_mp50_at_w_A are the 50-digit route; w_literal_diag_V is the "
            "literal (C1) form, diagnostic only")),
        node_solver=dict(method=NODE_SOLVER_NAME, xtol_V=C.NODE_XTOL_V, rtol=C.NODE_RTOL, maxiter=C.NODE_MAXITER,
                         degenerate_bracket="U = 0: w = 0 exactly (EQ-CRS-7)",
                         slope_fd=f"dg/dw by central difference, h = {C.FD_STEP_V} V (A01.3); sign check only"),
        max_abs_g_A=mx("g_at_w_A"), max_abs_g_crs_A=mx("g_at_w_A", "CRS"), max_abs_g_imply_A=mx("g_at_w_A", "IMPLY"),
        all_bracket_sign_ok=all(r["bracket_sign_ok"] for r in recs),
        all_unique_root=all(r["pass_unique_root"] for r in recs),
        max_dg_dw_fd_S=max(dgdw_vals), dg_dw_negative_everywhere=bool(max(dgdw_vals) < 0.0),
        reference_root_mp50=dict(
            note=("50-digit root of the same residual (jart_mpmath; float64 constants and float64 N(x) as exact inputs). "
                  "In real arithmetic exp(u)-1 = expm1(u), so it is the exact root of the production (expm1) and of the "
                  "literal float64 form. Not an independent model."),
            max_abs_w_minus_mp50_V=mx("abs_w_minus_mp50_V"),
            n_rows_above_1e_minus_12V=sum(not r["w_within_1e-12V_of_mp50"] for r in recs),
            max_abs_g_mp50_at_production_root_A=mx("g_mp50_at_w_A"),
            n_rows_exact_residual_above_1e_minus_15A=sum(abs(r["g_mp50_at_w_A"]) > TOL_G_ABS_A for r in recs),
            worst_rows=[{k: r[k] for k in ("case_id", "circuit", "V_1_V", "R_load_ohm", "x_1", "x_2", "w_V", "w_mp50_V",
                                            "abs_w_minus_mp50_V", "det_band_halfwidth_V", "dg_dw_fd_S")}
                        for r in worst_mp]),
        determinacy_band=dict(
            definition=("sign changes of the production float64 g on the lattice w_mp50 + k ulp(w_mp50) (adaptive |k|); "
                        "half-width = largest distance from w_mp50 of an endpoint of a sign-changing adjacent pair"),
            max_halfwidth_V=mx("det_band_halfwidth_V"), max_n_sign_changes=max(r["det_band_n_sign_changes"] for r in recs),
            all_windows_adequate=all(r["_band_window_ok"] for r in recs),
            all_production_roots_inside_band=all(r["w_inside_det_band"] for r in recs),
            n_rows_halfwidth_above_5e_minus_13V=sum(r["det_band_halfwidth_V"] > 5e-13 for r in recs)),
        literal_diagnostic=dict(
            note="literal (C1) exp(u)-1 root (A01.1 diagnostic; not used for any gate quantity)",
            max_abs_w_literal_minus_mp50_V=mx("abs_w_literal_diag_minus_mp50_V"),
            n_rows_above_1e_minus_12V=sum(r["abs_w_literal_diag_minus_mp50_V"] > TOL_W_ABS_V for r in recs)),
        pass_g=all(r["pass_g_le_1e-15A"] for r in recs),
        tolerances=dict(w_abs_V_primary_vs_verifier=TOL_W_ABS_V, g_abs_A=TOL_G_ABS_A),
        wall_time_s=wall,
    )
    summary["pass_self"] = bool(summary["pass_g"] and summary["all_bracket_sign_ok"] and summary["all_unique_root"])
    return TVN1_KEYS + TVN1_COMPUTED, rows, summary


# =============================================================================================
# TV-N2: exchange symmetry (EQ-CRS-6), nullcline x_Q* (EQ-IMP-5), reference currents (EQ-RD-2)
# =============================================================================================
def _candidate_deviation(net: C.Network, x: tuple, w_mp: float, i_mp: float, f1_mp: float, f2_mp: float) -> dict:
    """Measured float64 determinacy of one CRS state: over every candidate float64 root of the production residual
    (:func:`circuits.node_determinacy_band`), the largest deviation of ``w`` [V] and the relative deviations of
    ``i_cell`` and of the two rates (production float64, evaluated exactly as in :func:`circuits.electrical`) from the
    extended-precision values.  Returns the deviations, the number of candidates and whether the TV-N1 production
    root is one of the candidates."""
    band = C.node_determinacy_band(net, x, w_mp, arith=ARITH)
    V1, V2 = net.sources
    xa = np.asarray(x, dtype=float)
    dev = dict(w=0.0, i_cell=0.0, f1=0.0, f2=0.0)
    for wc in band["candidates_V"]:
        v = np.array([V1 - wc, V2 - wc])
        I = C.port_current(v, xa, arith=ARITH)
        f = C.port_rate(v, xa, arith=ARITH)
        dev["w"] = max(dev["w"], abs(wc - w_mp))
        dev["i_cell"] = max(dev["i_cell"], rel(float(I[0]), i_mp))
        dev["f1"] = max(dev["f1"], rel(float(f[0]), f1_mp))
        dev["f2"] = max(dev["f2"], rel(float(f[1]), f2_mp))
    return dict(dev=dev, n_candidates=len(band["candidates_V"]), candidates=band["candidates_V"])


def _over(r: float, b: float) -> float:
    return 0.0 if r == 0.0 else (math.inf if b == 0.0 else r / b)


def run_tv_n2(tvn1_rows: list[list], log: jart.GuardLog) -> dict:
    t0 = time.perf_counter()
    H = TVN1_KEYS + TVN1_COMPUTED
    recs = [dict(zip(H, r)) for r in tvn1_rows if r[1] == "CRS"]
    by_key = {(r["V_1_V"], r["x_1"], r["x_2"]): r for r in recs}

    # ---- exchange symmetry EQ-CRS-6 ----------------------------------------------------------------------------
    ex_header = ["case_id", "U_V", "x_A", "x_B", "case_id_exchanged",
                 # binding: extended-precision route (A01.2)
                 "mp50_w_V", "mp50_w_exchanged_V", "mp50_i_cell_A", "mp50_f_A_per_s", "mp50_f_B_per_s",
                 "mp50_rel_i_cell", "mp50_rel_w_shifted", "mp50_abs_w_shifted_V", "mp50_rel_fA", "mp50_rel_fB",
                 "mp50_max_rel", "pass_mp50_rel_le_1e-12",
                 # reported: float64 production route (A01.1) from the TV-N1 roots, with its determinacy band
                 "w_V", "w_exchanged_V", "i_cell_A", "i_cell_exchanged_A", "f_A_per_s", "f_B_per_s",
                 "f_A_exchanged_per_s", "f_B_exchanged_per_s", "f64_rel_i_cell", "f64_rel_w_shifted",
                 "f64_abs_w_shifted_V", "f64_rel_fA", "f64_rel_fB", "f64_max_rel", "f64_max_rel_le_1e-12",
                 "f64_band_w_pair_V", "f64_band_rel_w", "f64_band_rel_i_cell", "f64_band_rel_rates",
                 "f64_residual_over_band", "f64_n_candidate_roots_pair", "f64_production_roots_are_candidates",
                 # diagnostic: literal (C1) float64
                 "literal_rel_i_cell", "literal_rel_w_shifted", "literal_rel_fA", "literal_rel_fB"]
    ex_rows = []
    mp_max = dict(rel_i_cell=0.0, rel_w=0.0, rel_fA=0.0, rel_fB=0.0)
    f64_max = dict(rel_i_cell=0.0, rel_w=0.0, rel_fA=0.0, rel_fB=0.0)
    lit_max = dict(rel_i_cell=0.0, rel_w=0.0, rel_fA=0.0, rel_fB=0.0)
    for r in recs:
        U, a, b = r["V_1_V"], r["x_1"], r["x_2"]
        p = by_key[(-U if U != 0.0 else 0.0, b, a)]
        # binding (A01.2): two independent 50-digit roots and the four quantities at them
        m = C.crs_exchange_residuals_mp(U, a, b, arith=ARITH)
        m_max = max(m["rel_i_cell"], m["rel_w"], m["rel_fA"], m["rel_fB"])
        for kk in mp_max:
            mp_max[kk] = max(mp_max[kk], m[kk])
        # reported: float64 production values of the two TV-N1 rows
        ri = sym_rel(p["i_cell_A"], -r["i_cell_A"])
        rw = sym_rel(p["w_V"], r["w_V"] - U)
        aw = abs(p["w_V"] - (r["w_V"] - U))
        rA = sym_rel(p["f_1_per_s"], r["f_2_per_s"])
        rB = sym_rel(p["f_2_per_s"], r["f_1_per_s"])
        f_max = max(ri, rw, rA, rB)
        for kk, vv in zip(f64_max, (ri, rw, rA, rB)):
            f64_max[kk] = max(f64_max[kk], vv)
        # measured determinacy band of the float64 residuals: every candidate float64 root of each partner, the
        # production quantities at it, and their deviation from the extended-precision values (mp values of p from the
        # exchanged solve).  Pair band of each component = deviation at r + deviation at p (+ 4 eps rounding slack).
        dr = _candidate_deviation(C.crs(U), (a, b), m["w"], m["i_cell"], m["fA"], m["fB"])
        dp = _candidate_deviation(C.crs(-U), (b, a), m["w_exchanged"], m["i_cell_exchanged"], m["fA_exchanged"],
                                  m["fB_exchanged"])
        roots_are_candidates = (r["w_V"] in dr["candidates"]) and (p["w_V"] in dp["candidates"])
        bw = dr["dev"]["w"] + dp["dev"]["w"]
        den_w = max(abs(p["w_V"]), abs(r["w_V"] - U))
        b_w = (bw / den_w if den_w > 0 else 0.0) + 4 * C.EPS
        b_i = dr["dev"]["i_cell"] + dp["dev"]["i_cell"] + 4 * C.EPS
        b_fA = dp["dev"]["f1"] + dr["dev"]["f2"] + 4 * C.EPS          # f_A(p) vs f_B(r)
        b_fB = dp["dev"]["f2"] + dr["dev"]["f1"] + 4 * C.EPS          # f_B(p) vs f_A(r)
        b_f = max(b_fA, b_fB)
        over = max(_over(ri, b_i), _over(rw, b_w), _over(rA, b_fA), _over(rB, b_fB))
        # diagnostic: literal arithmetic (two literal float64 solves)
        lt = C.crs_exchange_residuals(U, a, b, arith=DIAG)
        for kk in lit_max:
            lit_max[kk] = max(lit_max[kk], lt[kk])
        ex_rows.append([r["case_id"], U, a, b, p["case_id"],
                        m["w"], m["w_exchanged"], m["i_cell"], m["fA"], m["fB"], m["rel_i_cell"], m["rel_w"], m["abs_w"],
                        m["rel_fA"], m["rel_fB"], m_max, m_max <= TOL_SYM_REL,
                        r["w_V"], p["w_V"], r["i_cell_A"], p["i_cell_A"], r["f_1_per_s"], r["f_2_per_s"],
                        p["f_1_per_s"], p["f_2_per_s"], ri, rw, aw, rA, rB, f_max, f_max <= TOL_SYM_REL,
                        bw, b_w, b_i, b_f, over, dr["n_candidates"] + dp["n_candidates"], roots_are_candidates,
                        lt["rel_i_cell"], lt["rel_w"], lt["rel_fA"], lt["rel_fB"]])
    E = {h: i for i, h in enumerate(ex_header)}
    n_fail_mp = sum(not row[E["pass_mp50_rel_le_1e-12"]] for row in ex_rows)
    n_f64_above = sum(not row[E["f64_max_rel_le_1e-12"]] for row in ex_rows)
    worst_f64 = sorted(ex_rows, key=lambda r: -r[E["f64_max_rel"]])[:8]
    worst_mp = sorted(ex_rows, key=lambda r: -r[E["mp50_max_rel"]])[:3]

    # ---- nullcline x_Q*(R_G) (EQ-IMP-5) and its independence from x_P (S4-D06, S4-D07) --------------------------
    nc_header = ["R_G_ohm", "x_Q_star", "residual_A", "x_Q_star_mp50", "abs_x_minus_mp50", "rel_x_minus_mp50",
                 "max_abs_vP_at_xQstar_over_xP_V", "sign_fP_above_ok", "sign_fP_below_ok", "pass",
                 "S4-D06_vP_within_1e-12V"]
    nc_rows, nc_recs = [], []
    for R in R_G_GRID:
        n = C.imply_nullcline(V_P, V_Q, R, arith=ARITH)
        xs = n["x_Q_star"]
        xs_mp = float(C.imply_nullcline_mp(V_P, V_Q, R))
        net = C.imply(V_P, V_Q, R)
        vps, above_ok, below_ok = [], True, True
        for xp in X_GRID:
            e = C.electrical(net, (xp, xs), arith=ARITH, log=log)
            vps.append(abs(e.v[0]))
            # sign pattern (S4-D07): x_Q > x_Q* -> v_P < 0 and f_P <= 0; x_Q < x_Q* -> v_P > 0 and f_P >= 0
            ea = C.electrical(net, (xp, xs + 1e-6), arith=ARITH, log=log)
            eb = C.electrical(net, (xp, xs - 1e-6), arith=ARITH, log=log)
            above_ok &= (ea.v[0] < 0.0) and (ea.f[0] <= 0.0)
            below_ok &= (eb.v[0] > 0.0) and (eb.f[0] >= 0.0)
        # within-code item: x_Q* to rel 1e-9 of the 50-digit root and the exact S4-D07 sign split (TV-N2.xQstar itself
        # is primary vs verifier).  The S4-D06 recipe value |v_P| <= 1e-12 V is reported separately (claim-level).
        ok = (abs(xs - xs_mp) <= TOL_STATIC_REL * abs(xs_mp)) and above_ok and below_ok
        row = [R, xs, n["residual_A"], xs_mp, abs(xs - xs_mp), rel(xs, xs_mp), max(vps), above_ok, below_ok, ok,
               max(vps) <= TOL_V_NULLCLINE_ABS]
        nc_rows.append(row)
        nc_recs.append(dict(zip(nc_header, row)))

    # ---- reference currents j_r(0.2), j_r(0.4) (EQ-RD-2) and monotonicity of j_r ---------------------------------
    jr_header = ["x", "j_r_A", "j_r_mp50_A", "rel_vs_mp50", "pass"]
    jr_rows = []
    for xq in (0.2, 0.4):
        v = float(C.j_r(xq, arith=ARITH))
        vm = float(C.j_r_mp(xq))
        jr_rows.append([xq, v, vm, rel(v, vm), rel(v, vm) <= TOL_STATIC_REL])
    jr_grid = np.asarray(C.j_r(np.linspace(0.0, 1.0, 2001), arith=ARITH))
    jr_monotone = bool(np.all(np.diff(jr_grid) > 0.0))

    wall = time.perf_counter() - t0
    return dict(
        set="TV-N2",
        arithmetic=dict(production=ARITH.metadata(), diagnostic=DIAG.metadata(),
                        extended_precision=dict(module="partii_models/jart_mpmath.py via circuits.*_mp",
                                                mpmath=mpmath.__version__, dps=int(mpmath.mp.dps),
                                                root_solver="mpmath.findroot anderson on the physical bracket",
                                                root_tol=f"1e-{C.MP_ROOT_TOL_DIGITS}")),
        exchange_symmetry=dict(
            equation="EQ-CRS-6: i_cell(-U,x_B,x_A) = -i_cell(U,x_A,x_B); w(-U,x_B,x_A) = w(U,x_A,x_B) - U; "
                     "(f_A,f_B)(-U,x_B,x_A) = (f_B,f_A)(U,x_A,x_B)",
            binding_route=("A01.2: extended precision. For every ordered CRS row (U, x_A, x_B) and its partner "
                           "(-U, x_B, x_A): two independent 50-digit node roots, then i_cell, w and the rate pair at "
                           "those roots in 50 digits (rates with the same (S6), legacy_zero and x = 1 analytic-zero "
                           "masks as the float64 law). Residual |a-b|/max(|a|,|b|) in mpmath, 0 if both are exactly 0."),
            n_rows=len(ex_rows), n_pairs_unordered=len({tuple(sorted((row[0], row[4]))) for row in ex_rows}),
            tolerance_rel=TOL_SYM_REL,
            binding=dict(max_rel=max(row[E["mp50_max_rel"]] for row in ex_rows), max_rel_by_component=mp_max,
                         n_fail=n_fail_mp, pass_=n_fail_mp == 0,
                         worst=[dict(zip(ex_header[:17], w[:17])) for w in worst_mp]),
            float64_reported=dict(
                route=("A01.1 production float64 (expm1, legacy_zero), from the TV-N1 roots; not binding for this identity "
                       "(A01.2)"),
                max_rel=max(row[E["f64_max_rel"]] for row in ex_rows), max_rel_by_component=f64_max,
                n_rows_above_1e_minus_12=n_f64_above,
                determinacy_band=dict(
                    definition=("measured, not estimated: for each partner state, every candidate float64 root of the "
                                "production residual (sign-change endpoints on the ulp lattice around the 50-digit root, "
                                "plus their float64 neighbours as a one-ulp margin); at each candidate the "
                                "production w, i_cell, f_A, f_B; band of a component = largest deviation from the 50-digit "
                                "value at r + the same at p, + 4 eps. f64_residual_over_band <= 1 means the float64 "
                                "residual is fully explained by the float64 indeterminacy of the root and of the law"),
                    all_production_roots_are_candidates=all(row[E["f64_production_roots_are_candidates"]]
                                                            for row in ex_rows),
                    max_band_w_pair_V=max(row[E["f64_band_w_pair_V"]] for row in ex_rows),
                    max_band_rel_w=max(row[E["f64_band_rel_w"]] for row in ex_rows),
                    max_band_rel_i_cell=max(row[E["f64_band_rel_i_cell"]] for row in ex_rows),
                    max_band_rel_rates=max(row[E["f64_band_rel_rates"]] for row in ex_rows),
                    max_residual_over_band=max(row[E["f64_residual_over_band"]] for row in ex_rows),
                    n_rows_residual_above_band=sum(row[E["f64_residual_over_band"]] > 1.0 for row in ex_rows)),
                worst=[{h: w[E[h]] for h in ("case_id", "U_V", "x_A", "x_B", "f64_rel_i_cell", "f64_rel_w_shifted",
                                             "f64_rel_fA", "f64_rel_fB", "f64_band_rel_rates", "f64_residual_over_band")}
                       for w in worst_f64]),
            literal_diagnostic=dict(route="literal (C1) exp(u)-1 float64, two literal node solves per row (diagnostic)",
                                    max_rel_by_component=lit_max,
                                    n_rows_above_1e_minus_12=sum(max(row[-4:]) > TOL_SYM_REL for row in ex_rows)),
            pass_=n_fail_mp == 0, header=ex_header, rows=ex_rows),
        nullcline=dict(equation="EQ-IMP-5: I(V_Q - V_P, x_Q*) = V_P/R_G", V_P_V=V_P, V_Q_V=V_Q,
                       method="brentq on x in [0,1] (xtol 1e-17, rtol 4 eps) + |h| polish; 50-digit Anderson-Bjoerck root",
                       rows=nc_recs, header=nc_header, csv_rows=nc_rows, tolerance_rel=TOL_STATIC_REL,
                       pass_rule="x_Q* within rel 1e-9 of the 50-digit root and the S4-D07 sign split at x_Q* +- 1e-6",
                       independence_check="full IMPLY node at x_Q = x_Q* for x_P in X_GRID: |v_P| <= 1e-12 V (S4-D06 recipe)",
                       independence_max_abs_vP_V=max(r[6] for r in nc_rows),
                       independence_within_1e_minus_12V=all(r[-1] for r in nc_rows),
                       independence_note="claim-level quantity (S4-D06), reported; not a GATE-NODE check",
                       pass_=all(r[9] for r in nc_rows)),
        reference_currents=dict(equation="EQ-RD-2: j_r(x) = I(0.1 V, x)", rows=[dict(zip(jr_header, r)) for r in jr_rows],
                                header=jr_header, csv_rows=jr_rows, monotone_on_2001_points=jr_monotone,
                                tolerance_rel=TOL_STATIC_REL,
                                pass_=all(r[-1] for r in jr_rows) and jr_monotone),
        wall_time_s=wall,
    )


# =============================================================================================
# Reference transients
# =============================================================================================
def _segment_summary(seg: C.SegmentResult) -> dict:
    return dict(method=seg.method, time_variable=("s = ln t" if seg.timevar == "log" else "t"), rtol=seg.rtol,
                atol=seg.atol, t_start_s=seg.t_start_s, t_end_s=seg.t_end_s,
                first_order_start_t0_s=seg.first_order_start_t0_s, status=seg.status, message=seg.message,
                n_accepted_steps=int(len(seg.t) - 1), nfev_solver=seg.nfev_solver, nfev_rhs_incl_jacobian=seg.nfev_rhs,
                njev=seg.njev, nlu=seg.nlu, event_times_s=seg.event_times_s, event_states=seg.event_states,
                x_end=[float(seg.y[0, -1]), float(seg.y[1, -1])], t_last_s=float(seg.t[-1]),
                wall_time_s=seg.wall_time_s)


def _first(lst):
    return lst[0] if lst else None


def rt_n1_route(ev_level: float, x_star: float, *, method: str, rtol: float, atol: float, t0: float,
                with_diag: bool = False) -> dict:
    """One integration of RT-N1 (EQ-IMP-3 at 28 kOhm from (0.1, 0.1)) in ``s = ln t``; events at ``x_Q = x_Q*``,
    ``x_Q = R^-1(0.4)`` and the terminal ``x_Q = 0.4``."""
    net = C.imply(V_P, V_Q, RT_N1["R_G"])
    ode = C.CircuitODE(net, arith=ARITH)
    evs = [C.StateEvent("x_Q=x_Q*", 1, x_star, +1.0), C.StateEvent("x_Q=R^-1(0.4)", 1, ev_level, +1.0),
           C.StateEvent("x_Q=0.4", 1, 0.4, +1.0, terminal=True)]
    seg = C.integrate_segment(ode, RT_N1["x0"], 0.0, RT_N1["t_end"], timevar="log", method=method, rtol=rtol,
                              atol=atol, events=evs, first_order_t0=t0)
    out = _segment_summary(seg)
    out.update(**ode.counters(),
               t_event_preimage_s=_first(seg.event_times_s["x_Q=R^-1(0.4)"]),
               t_event_0p4_s=_first(seg.event_times_s["x_Q=0.4"]),
               t_event_nullcline_s=_first(seg.event_times_s["x_Q=x_Q*"]),
               n_crossings={k: len(v) for k, v in seg.event_times_s.items()})
    st = seg.event_states["x_Q=R^-1(0.4)"]
    out["state_at_preimage_event"] = st[0] if st else None
    if with_diag:
        out["trajectory_diagnostics"] = C.trajectory_diagnostics(net, seg.t, seg.y, arith=ARITH)
    return out


def _strip_pre(pre: dict) -> dict:
    return dict(target=pre["target"], preimage=pre["preimage"], shift=pre["shift"],
                forward_increment=pre["forward_increment"], roundtrip_error=pre["roundtrip_error"],
                method=pre["backward"]["method"], rtol=pre["backward"]["rtol"], atol=pre["backward"]["atol"],
                nfev_backward=pre["backward"]["nfev"], nfev_forward=pre["forward"]["nfev"])


def run_rt_n1() -> dict:
    t_all = time.perf_counter()
    # read preimage R^-1(0.4) (R4_read_map): backward integration of the read ODE, verified by the forward map
    pre = C.read_preimage(0.4, arith=ARITH, **READ_PRE)
    pre_div10 = C.read_preimage(0.4, arith=ARITH, method="Radau", rtol=READ_PRE["rtol"] / 10, atol=READ_PRE["atol"] / 10)
    pre_dop = C.read_preimage(0.4, arith=ARITH, method="DOP853", rtol=READ_PRE["rtol"], atol=READ_PRE["atol"])
    level = pre["preimage"]
    nc = C.imply_nullcline(V_P, V_Q, RT_N1["R_G"], arith=ARITH)
    x_star = nc["x_Q_star"]

    p = RT_N1
    primary = rt_n1_route(level, x_star, method="Radau", rtol=p["rtol"], atol=p["atol"], t0=p["t0"], with_diag=True)
    div10 = rt_n1_route(level, x_star, method="Radau", rtol=p["rtol"] / 10, atol=p["atol"] / 10, t0=p["t0"])
    t0_div10 = rt_n1_route(level, x_star, method="Radau", rtol=p["rtol"], atol=p["atol"], t0=p["t0"] / 10)
    dop = rt_n1_route(level, x_star, method="DOP853", rtol=p["rtol"], atol=p["atol"], t0=p["t0"])
    # Path-parametrised IM-IMPLY route.  In q = x_Q the x_P equation is stiff (P relaxes fast relative to Q's progress):
    # explicit DOP853 needs ~9e4 RHS evaluations (90 s) at rtol 1e-12 (orientation probe), so the route is integrated
    # with LSODA and checked with the implicit Radau.
    net = C.imply(V_P, V_Q, p["R_G"])
    path = C.imply_path_parametrised(net, p["x0"], 0.4, arith=ARITH, method="LSODA", rtol=1e-12,
                                     atol_t=1e-30, atol_x=1e-17, q_marks=(x_star, level))
    path_div10 = C.imply_path_parametrised(net, p["x0"], 0.4, arith=ARITH, method="LSODA", rtol=1e-13,
                                           atol_t=1e-31, atol_x=1e-18, q_marks=(x_star, level))
    path_radau = C.imply_path_parametrised(net, p["x0"], 0.4, arith=ARITH, method="Radau", rtol=1e-11,
                                           atol_t=1e-30, atol_x=1e-17, q_marks=(x_star, level))

    t_pre = primary["t_event_preimage_s"]
    t_path = path["t_at_marks_s"][repr(float(level))]
    checks = dict(
        tol_div10_change_rel=rel(div10["t_event_preimage_s"], t_pre),
        t0_div10_change_rel=rel(t0_div10["t_event_preimage_s"], t_pre),
        dop853_vs_radau_rel=rel(dop["t_event_preimage_s"], t_pre),
        path_parametrised_vs_radau_rel=rel(t_path, t_pre),
        path_parametrised_div10_change_rel=rel(path_div10["t_at_marks_s"][repr(float(level))], t_path),
        path_parametrised_radau_vs_radau_rel=rel(path_radau["t_at_marks_s"][repr(float(level))], t_pre),
        t_0p4_vs_t_preimage_rel=rel(primary["t_event_0p4_s"], t_pre),
        nullcline_time_path_vs_radau_rel=rel(path["t_at_marks_s"][repr(float(x_star))], primary["t_event_nullcline_s"]),
        preimage_roundtrip_abs=abs(pre["roundtrip_error"]),
        preimage_radau_div10_change_abs=abs(pre_div10["preimage"] - level),
        preimage_dop853_vs_radau_abs=abs(pre_dop["preimage"] - level),
        each_event_once=all(v == 1 for v in primary["n_crossings"].values()),
        legacy_zero_region_hits_all_routes=sum(d["n_rhs_with_state_in_legacy_zero_region"]
                                               for d in (primary, div10, t0_div10, dop, path, path_div10, path_radau)),
    )
    internal = dict(
        tol_div10_change_within_1e_minus_6=checks["tol_div10_change_rel"] <= TOL_EVENT_REL,
        cross_checks_within_1e_minus_6=max(checks["dop853_vs_radau_rel"], checks["path_parametrised_vs_radau_rel"],
                                           checks["path_parametrised_radau_vs_radau_rel"],
                                           checks["t0_div10_change_rel"]) <= TOL_EVENT_REL,
        preimage_roundtrip_le_1e_minus_15=checks["preimage_roundtrip_abs"] <= TOL_ROUNDTRIP_ABS,
        each_event_once=checks["each_event_once"],
        kcl_residual_le_1e_minus_15=(primary["trajectory_diagnostics"]["max_abs_kcl_residual_A"] <= TOL_G_ABS_A
                                     and primary["max_abs_kcl_residual_rhs_A"] <= TOL_G_ABS_A),
    )
    diag = primary["trajectory_diagnostics"]
    return dict(
        id="RT-N1", description="IMPLY, R_G = 28 kOhm, (V_P, V_Q) = (1.5, 2.0) V, input 00 from (x_P, x_Q) = (0.1, 0.1): "
                                "time at which x_Q reaches the read preimage R^-1(0.4)",
        equations="EQ-IMP-1..3 with the node of EQ-IMP-2 (R1_node); read preimage EQ-RD-1 / R4_read_map",
        arithmetic=ARITH.metadata(),
        gate_quantities=dict(t_xQ_reaches_preimage_s=t_pre, state_at_event=primary["state_at_preimage_event"],
                             read_preimage_R_inv_0p4=level, read_preimage_shift=pre["shift"],
                             t_xQ_reaches_0p4_s=primary["t_event_0p4_s"],
                             t_xQ_crosses_nullcline_s=primary["t_event_nullcline_s"], x_Q_star=x_star),
        solver=dict(name="scipy.integrate.solve_ivp Radau (Radau IIA order 5)", time_variable="s = ln t",
                    first_order_start_t0_s=p["t0"], rtol=p["rtol"], atol=p["atol"],
                    events="solve_ivp event location (R3_events) on x_Q - level, direction +1",
                    node="brentq (R1_node), see TV-N1", read_preimage=READ_PRE),
        reruns=dict(tolerance_div10=dict(rtol=p["rtol"] / 10, atol=p["atol"] / 10,
                                         change_rel=checks["tol_div10_change_rel"]),
                    t0_div10=dict(t0=p["t0"] / 10, change_rel=checks["t0_div10_change_rel"]),
                    read_preimage_tolerance_div10=dict(rtol=READ_PRE["rtol"] / 10, atol=READ_PRE["atol"] / 10,
                                                       change_abs=checks["preimage_radau_div10_change_abs"]),
                    path_parametrised_tolerance_div10=dict(rtol=1e-13, change_rel=checks["path_parametrised_div10_change_rel"])),
        primary=primary, rerun_tolerance_div10=div10, rerun_t0_div10=t0_div10,
        cross_check_dop853_log_time=dop, cross_check_path_parametrised=path,
        cross_check_path_parametrised_div10=path_div10, cross_check_path_parametrised_radau=path_radau,
        read_preimage=dict(primary_radau=_strip_pre(pre), radau_tol_div10=_strip_pre(pre_div10),
                           dop853=_strip_pre(pre_dop)),
        checks=checks, internal_pass=internal,
        validity_bands=diag["devices"], guards=primary["guards"], guards_asserted="|gamma| < 0.9999 and T >= T0 on every "
        "rate evaluation (jart.check_guards raises otherwise)",
        tolerances=dict(event_time_rel_primary_vs_verifier=TOL_EVENT_REL, preimage_roundtrip_abs=TOL_ROUNDTRIP_ABS),
        pass_=all(internal.values()), wall_time_s=time.perf_counter() - t_all,
    )


CRS_EVENTS = (C.StateEvent("x_A=0.5", 0, 0.5, +1.0), C.StateEvent("x_B=0.4", 1, 0.4, -1.0))


def rt_n2_split(*, rtol: float, atol: float, t0: float, with_diag: bool = False) -> dict:
    """RT-N2 primary route (R8_crs_edge): phase 1 in ``s = ln t`` from the first-order start at ``t0`` to ``t_split``
    (the femtosecond SET of A), phase 2 in physical time from ``t_split`` to 100 us (the late RESET edge of B).
    Both events are watched in both phases; each must fire exactly once in total."""
    p = RT_N2
    net = C.crs(p["U"])
    ode = C.CircuitODE(net, arith=ARITH)
    s1 = C.integrate_segment(ode, p["x0"], 0.0, p["t_split"], timevar="log", method="Radau", rtol=rtol, atol=atol,
                             events=CRS_EVENTS, first_order_t0=t0)
    if s1.status != 0:
        raise RuntimeError(f"RT-N2 phase 1 failed: {s1.message}")
    s2 = C.integrate_segment(ode, s1.y[:, -1], p["t_split"], p["t_end"], timevar="linear", method="Radau", rtol=rtol,
                             atol=atol, events=CRS_EVENTS)
    if s2.status != 0:
        raise RuntimeError(f"RT-N2 phase 2 failed: {s2.message}")
    times = {ev.name: s1.event_times_s[ev.name] + s2.event_times_s[ev.name] for ev in CRS_EVENTS}
    states = {ev.name: s1.event_states[ev.name] + s2.event_states[ev.name] for ev in CRS_EVENTS}
    out = dict(phase1=_segment_summary(s1), phase2=_segment_summary(s2), event_times_s=times, event_states=states,
               n_crossings={k: len(v) for k, v in times.items()},
               t_xA_0p5_s=_first(times["x_A=0.5"]), t_xB_0p4_s=_first(times["x_B=0.4"]),
               x_end=[float(s2.y[0, -1]), float(s2.y[1, -1])], state_at_split=[float(v) for v in s1.y[:, -1]],
               wall_time_s=s1.wall_time_s + s2.wall_time_s, **ode.counters())
    if with_diag:
        t = np.concatenate([s1.t, s2.t[1:]])
        y = np.concatenate([s1.y, s2.y[:, 1:]], axis=1)
        out["trajectory_diagnostics"] = C.trajectory_diagnostics(net, t, y, arith=ARITH)
        d = out["trajectory_diagnostics"]
        out["signs_U_positive"] = dict(  # EQ-CRS-5: for U > 0, 0 < w < U, v_A > 0, v_B < 0 along the path
            w_min_V=d["w_min_V"], w_max_V=d["w_max_V"],
            v_A_min_V=d["devices"][0]["v_m_min_V"], v_B_max_V=d["devices"][1]["v_m_max_V"],
            ok=bool(0.0 < d["w_min_V"] and d["w_max_V"] < p["U"] and d["devices"][0]["v_m_min_V"] > 0.0
                    and d["devices"][1]["v_m_max_V"] < 0.0))
    return out


def rt_n2_single(method: str, *, rtol: float, atol: float, t0: float) -> dict:
    """Cross-check: one segment in ``s = ln t`` from ``t0`` to 100 us (FEAS-2 formulation)."""
    p = RT_N2
    ode = C.CircuitODE(C.crs(p["U"]), arith=ARITH)
    seg = C.integrate_segment(ode, p["x0"], 0.0, p["t_end"], timevar="log", method=method, rtol=rtol, atol=atol,
                              events=CRS_EVENTS, first_order_t0=t0)
    out = _segment_summary(seg)
    out.update(t_xA_0p5_s=_first(seg.event_times_s["x_A=0.5"]), t_xB_0p4_s=_first(seg.event_times_s["x_B=0.4"]),
               **ode.counters())
    return out


def rt_n2_path_xA(rtol: float = 1e-12, method: str = "LSODA") -> dict:
    """Cross-check of ``t(x_A = 0.5)``: path parametrisation with ``q = x_A`` (rising), ``dt/dq = 1/f_A``,
    ``dx_B/dq = f_B/f_A``, the CRS analogue of the IM-IMPLY quadrature.  LSODA, because explicit DOP853 needs 3.3e4 RHS
    evaluations (45 s) at rtol 1e-12 in this formulation (orientation probe)."""
    ode = C.CircuitODE(C.crs(RT_N2["U"]), arith=ARITH)

    def fun(q, z):
        fA, fB = ode.rates((q, z[1]))
        if not fA > 0.0:
            raise RuntimeError("f_A <= 0: x_A is not strictly increasing")
        return [1.0 / fA, fB / fA]

    w0 = time.perf_counter()
    sol = solve_ivp(fun, (RT_N2["x0"][0], 0.5), [0.0, RT_N2["x0"][1]], method=method, rtol=rtol,
                    atol=[1e-32, 1e-17])
    if sol.status != 0:
        raise RuntimeError(f"path-parametrised x_A route failed: {sol.message}")
    return dict(route="q = x_A, dt/dq = 1/f_A, dx_B/dq = f_B/f_A", method=method, rtol=rtol, atol=[1e-32, 1e-17],
                t_xA_0p5_s=float(sol.y[0, -1]), x_B_at_event=float(sol.y[1, -1]), status=int(sol.status),
                wall_time_s=time.perf_counter() - w0, **ode.counters())


def run_rt_n2() -> dict:
    t_all = time.perf_counter()
    p = RT_N2
    primary = rt_n2_split(rtol=p["rtol"], atol=p["atol"], t0=p["t0"], with_diag=True)
    div10 = rt_n2_split(rtol=p["rtol"] / 10, atol=p["atol"] / 10, t0=p["t0"])
    # t0 sensitivity: only phase 1 is affected by the start; rerun the whole split route with t0/10
    t0_div10 = rt_n2_split(rtol=p["rtol"], atol=p["atol"], t0=p["t0"] / 10)
    # the cross-check routes (Radau single ln-t segment, BDF FEAS-2 route, path parametrisation in x_A) run as the
    # separate part ``rtn2x`` (run_rt_n2x) so that each invocation stays below the 5-minute laptop limit

    tA, tB = primary["t_xA_0p5_s"], primary["t_xB_0p4_s"]
    xA_end, xB_end = primary["x_end"]
    checks = dict(
        tol_div10_change_rel=dict(t_xA_0p5=rel(div10["t_xA_0p5_s"], tA), t_xB_0p4=rel(div10["t_xB_0p4_s"], tB),
                                  x_A_end_abs=abs(div10["x_end"][0] - xA_end), x_B_end_abs=abs(div10["x_end"][1] - xB_end)),
        t0_div10_change_rel=dict(t_xA_0p5=rel(t0_div10["t_xA_0p5_s"], tA), t_xB_0p4=rel(t0_div10["t_xB_0p4_s"], tB)),
        each_event_once=all(v == 1 for v in primary["n_crossings"].values()),
        x_A_event_in_phase1_x_B_event_in_phase2=(len(primary["phase1"]["event_times_s"]["x_A=0.5"]) == 1
                                                 and len(primary["phase2"]["event_times_s"]["x_B=0.4"]) == 1),
        rail_x_A_abs=abs(xA_end - 1.0), rail_x_B_abs=abs(xB_end),
        legacy_zero_region_hits_all_routes=sum(d["n_rhs_with_state_in_legacy_zero_region"]
                                               for d in (primary, div10, t0_div10)),
    )
    internal = dict(
        each_event_once=checks["each_event_once"] and checks["x_A_event_in_phase1_x_B_event_in_phase2"],
        rails_within_1e_minus_9=checks["rail_x_A_abs"] <= TOL_RAIL_ABS and checks["rail_x_B_abs"] <= TOL_RAIL_ABS,
        tol_div10_change_within_1e_minus_6=max(checks["tol_div10_change_rel"]["t_xA_0p5"],
                                               checks["tol_div10_change_rel"]["t_xB_0p4"]) <= TOL_EVENT_REL,
        tol_div10_end_state_within_1e_minus_9=max(checks["tol_div10_change_rel"]["x_A_end_abs"],
                                                  checks["tol_div10_change_rel"]["x_B_end_abs"]) <= TOL_RAIL_ABS,
        t0_div10_change_within_1e_minus_6=max(checks["t0_div10_change_rel"]["t_xA_0p5"],
                                              checks["t0_div10_change_rel"]["t_xB_0p4"]) <= TOL_EVENT_REL,
        signs_U_positive=primary["signs_U_positive"]["ok"],
        kcl_residual_le_1e_minus_15=(primary["trajectory_diagnostics"]["max_abs_kcl_residual_A"] <= TOL_G_ABS_A
                                     and primary["max_abs_kcl_residual_rhs_A"] <= TOL_G_ABS_A),
    )
    return dict(
        id="RT-N2", description="CRS, U = +2 V on OE_A, from (x_A, x_B) = (0.1, 0.8): time of x_A = 0.5 (rising) and of "
                                "x_B = 0.4 (falling); end state at 100 us",
        equations="EQ-CRS-1..5 with the node of EQ-CRS-2 (R1_node); R8_crs_edge",
        arithmetic=ARITH.metadata(),
        gate_quantities=dict(t_xA_0p5_s=tA, t_xB_0p4_s=tB, x_end_100us=primary["x_end"],
                             state_at_xA_event=_first(primary["event_states"]["x_A=0.5"]),
                             state_at_xB_event=_first(primary["event_states"]["x_B=0.4"])),
        solver=dict(name="scipy.integrate.solve_ivp Radau (Radau IIA order 5)",
                    time_variable=f"phase 1: s = ln t from the first-order start at t0 = {p['t0']} s to "
                                  f"t_split = {p['t_split']} s; phase 2: physical time t from t_split to {p['t_end']} s",
                    rtol=p["rtol"], atol=p["atol"], events="solve_ivp event location (R3_events), x_A rising, x_B falling",
                    split_note=("t_split = 1 ns is a numerical choice (A's SET is over by ~0.1 ps, B's edge is at ~14 us); "
                                "in ln t the late B edge (tens of ps at ~14 us) is a step of ~1e-6 in s, which is why "
                                "phase 2 uses physical time"),
                    node="brentq (R1_node), see TV-N1"),
        reruns=dict(tolerance_div10=dict(rtol=p["rtol"] / 10, atol=p["atol"] / 10, change=checks["tol_div10_change_rel"]),
                    t0_div10=dict(t0=p["t0"] / 10, change_rel=checks["t0_div10_change_rel"])),
        primary=primary, rerun_tolerance_div10=div10, rerun_t0_div10=t0_div10,
        cross_checks="see rt_n2_crosscheck.json (part rtn2x)",
        checks=checks, internal_pass=internal,
        validity_bands=primary["trajectory_diagnostics"]["devices"], guards=primary["guards"],
        guards_asserted="|gamma| < 0.9999 and T >= T0 on every rate evaluation (jart.check_guards raises otherwise)",
        tolerances=dict(event_time_rel_primary_vs_verifier=TOL_EVENT_REL, rail_abs=TOL_RAIL_ABS),
        pass_=all(internal.values()), wall_time_s=time.perf_counter() - t_all,
    )


def run_rt_n2x(out_dir: Path) -> dict:
    """RT-N2 cross-check routes, compared with the primary result stored in ``rt_n2.json`` (part ``rtn2``)."""
    t_all = time.perf_counter()
    p = RT_N2
    rt2 = json.loads((out_dir / "rt_n2.json").read_text())
    if rt2.get("produced_with", {}).get("code_sha256") != code_hashes():
        raise RuntimeError("rt_n2.json was produced by a different code version: rerun part rtn2 first")
    prim = rt2["gate_quantities"]
    tA, tB = prim["t_xA_0p5_s"], prim["t_xB_0p4_s"]
    radau_log = rt_n2_single("Radau", rtol=p["rtol"], atol=p["atol"], t0=p["t0"])
    bdf = rt_n2_single("BDF", rtol=1e-10, atol=1e-14, t0=p["t0"])
    path_A = rt_n2_path_xA(1e-12)
    path_A10 = rt_n2_path_xA(1e-13)
    checks = dict(
        path_xA_div10_change_rel=rel(path_A10["t_xA_0p5_s"], path_A["t_xA_0p5_s"]),
        radau_single_log_segment_vs_split_rel=dict(t_xA_0p5=rel(radau_log["t_xA_0p5_s"], tA),
                                                   t_xB_0p4=rel(radau_log["t_xB_0p4_s"], tB),
                                                   x_end_abs=[abs(a - b) for a, b in zip(radau_log["x_end"],
                                                                                         prim["x_end_100us"])]),
        bdf_log_rtol1e_minus_10_vs_split_rel=dict(
            t_xA_0p5=rel(bdf["t_xA_0p5_s"], tA) if bdf["t_xA_0p5_s"] is not None else None,
            t_xB_0p4=rel(bdf["t_xB_0p4_s"], tB) if bdf["t_xB_0p4_s"] is not None else None),
        path_xA_vs_split_rel=rel(path_A["t_xA_0p5_s"], tA),
        legacy_zero_region_hits_all_routes=sum(d["n_rhs_with_state_in_legacy_zero_region"]
                                               for d in (radau_log, bdf, path_A, path_A10)),
    )
    internal = dict(
        radau_single_segment_within_1e_minus_6=max(checks["radau_single_log_segment_vs_split_rel"]["t_xA_0p5"],
                                                   checks["radau_single_log_segment_vs_split_rel"]["t_xB_0p4"]) <= TOL_EVENT_REL,
        path_xA_within_1e_minus_6=checks["path_xA_vs_split_rel"] <= TOL_EVENT_REL,
    )
    return dict(
        id="RT-N2 cross-checks", arithmetic=ARITH.metadata(), primary_gate_quantities=prim,
        cross_check_radau_single_log_segment=radau_log, cross_check_bdf_log_time_FEAS2_route=bdf,
        cross_check_path_parametrised_xA=path_A, cross_check_path_parametrised_xA_div10=path_A10,
        checks=checks, internal_pass=internal,
        note=("BDF at the FEAS-2 settings (rtol 1e-10, atol 1e-14) is reported for information only: in this formulation "
              "the scipy BDF is less accurate at that tolerance and stops at the steep B edge for rtol <= 1e-11 "
              "(orientation probe), so it is not part of the pass rule."),
        pass_=all(internal.values()), wall_time_s=time.perf_counter() - t_all)


# =============================================================================================
# driver
# =============================================================================================
def _parse_only(argv: list[str]) -> str:
    only = "all"
    for k, a in enumerate(argv):
        if a == "--only" and k + 1 < len(argv):
            only = argv[k + 1]
        elif a.startswith("--only="):
            only = a.split("=", 1)[1]
    if only not in ("all", "tv", "rtn1", "rtn2", "rtn2x"):
        raise ValueError("--only must be one of all, tv, rtn1, rtn2, rtn2x")
    return only


def _stamp(obj: dict, argv: list[str]) -> dict:
    obj["produced_with"] = dict(command_line=list(argv), code_sha256=code_hashes(),
                                arithmetic=dict(use_expm1=ARITH.use_expm1, oor=ARITH.oor))
    return obj


def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    root = Path(root).resolve()
    out_dir = Path(out_dir).resolve()
    if root not in out_dir.parents:
        raise ValueError(f"output directory {out_dir} must be inside {root}")
    out_dir.mkdir(parents=True, exist_ok=True)
    only = _parse_only(argv)
    frozen_tolerances(root)                       # refuse to run if a constant drifted from the frozen file
    t_all = time.perf_counter()

    if only in ("all", "tv"):
        log = jart.GuardLog()
        h1, r1, s1 = run_tv_n1(log)
        write_csv(out_dir / "tvn1_vectors.csv", h1, r1)
        s2 = run_tv_n2(r1, log)
        ex = s2["exchange_symmetry"]
        write_csv(out_dir / "tvn2_exchange.csv", ex.pop("header"), ex.pop("rows"))
        nc = s2["nullcline"]
        write_csv(out_dir / "tvn2_nullcline.csv", nc.pop("header"), nc.pop("csv_rows"))
        jr = s2["reference_currents"]
        write_csv(out_dir / "tvn2_jr.csv", jr.pop("header"), jr.pop("csv_rows"))
        s1["guards"] = log.as_dict()
        s2["guards_tv_n1_and_n2"] = log.as_dict()
        s1["vectors_self_check"] = ("No acceptance vector file exists for GATE-NODE (inventory.md 2.4: both codes generate "
                                    "the declared grid). Internal checks only: |g| <= 1e-15 A, bracket sign test, "
                                    "uniqueness scan, 50-digit root of the same residual, float64 determinacy band.")
        write_json(out_dir / "tvn1_summary.json", _stamp(s1, argv))
        write_json(out_dir / "tvn2_summary.json", _stamp(s2, argv))
    if only in ("all", "rtn1"):
        write_json(out_dir / "rt_n1.json", _stamp(run_rt_n1(), argv))
    if only in ("all", "rtn2"):
        write_json(out_dir / "rt_n2.json", _stamp(run_rt_n2(), argv))
    if only in ("all", "rtn2x"):
        write_json(out_dir / "rt_n2_crosscheck.json", _stamp(run_rt_n2x(out_dir), argv))

    return _assemble(root, out_dir, date, argv, only, time.perf_counter() - t_all)


def _jart_provenance(root: Path, current: dict) -> dict:
    """GATE-JART hash of jart.py, the current hash, and the A01 API regression evidence (bit-identical defaults)."""
    out = dict(jart_py_sha256_now=current.get("partii_models/jart.py"))
    jm = root / "data" / "gates" / "jart" / "primary" / "metadata.json"
    out["jart_py_sha256_GATE_JART_primary"] = (json.loads(jm.read_text()).get("code_sha256", {})
                                               .get("partii_models/jart.py") if jm.exists() else None)
    out["jart_py_unchanged_since_GATE_JART"] = out["jart_py_sha256_GATE_JART_primary"] == out["jart_py_sha256_now"]
    reg = root / "data" / "gates" / "jart" / "primary_A01" / "regression.json"
    if reg.exists():
        d = json.loads(reg.read_text())
        jh = d.get("code_hashes", {}).get("files", {}).get("partii_models/jart.py", {})
        out["A01_api_regression"] = dict(
            file="data/gates/jart/primary_A01/regression.json", sha256=sha256_file(reg), verdict=d.get("verdict"),
            jart_py_judged=jh.get("judged"), jart_py_regressed=jh.get("now"),
            regression_covers_current_jart_py=(jh.get("now") == out["jart_py_sha256_now"]),
            note=("jart.py changed after GATE-JART only by the A01 switches (use_expm1, oor='legacy_zero'); with default "
                  "arguments every GATE-JART output is bit-identical (verdict above). GATE-NODE passes the A01 values "
                  "explicitly, not the defaults."))
    else:
        out["A01_api_regression"] = None
    return out


def _assemble(root: Path, out_dir: Path, date: str, argv: list[str], only: str, wall: float) -> dict:
    """Rebuild selfcheck.json and metadata.json from the part files present in ``out_dir``."""
    current = code_hashes()
    frozen = frozen_tolerances(root)
    parts = {}
    for part, files in PART_FILES.items():
        for fn in files:
            p = out_dir / fn
            if p.exists():
                parts[fn] = json.loads(p.read_text())

    def stale(d):
        return d.get("produced_with", {}).get("code_sha256") != current

    sets, binding, proxies = {}, {}, {}
    if "tvn1_summary.json" in parts:
        d = parts["tvn1_summary.json"]
        sets["TV-N1"] = dict(**{"pass": bool(d["pass_self"]) and not stale(d)}, n_rows=d["n_rows"],
                             wall_time_s=d["wall_time_s"], max_abs_g_A=d["max_abs_g_A"],
                             max_abs_w_minus_mp50_V=d["reference_root_mp50"]["max_abs_w_minus_mp50_V"],
                             max_det_band_halfwidth_V=d["determinacy_band"]["max_halfwidth_V"], stale=stale(d))
        binding["TV-N1.g"] = dict(comparison="within_code", formula="less_than_abs (<=)", tolerance_A=TOL_G_ABS_A,
                                  value_max_abs_g_A=d["max_abs_g_A"], bracket_sign_test_all=d["all_bracket_sign_ok"],
                                  n_rows=d["n_rows"],
                                  pass_=bool(d["pass_g"] and d["all_bracket_sign_ok"]) and not stale(d))
        proxies["TV-N1.w"] = dict(
            comparison="primary_vs_independent (not evaluable inside one code)", tolerance_V=TOL_W_ABS_V,
            within_code_proxy=dict(max_abs_w_minus_mp50_V=d["reference_root_mp50"]["max_abs_w_minus_mp50_V"],
                                   n_rows_above_1e_minus_12V=d["reference_root_mp50"]["n_rows_above_1e_minus_12V"],
                                   max_det_band_halfwidth_V=d["determinacy_band"]["max_halfwidth_V"],
                                   note=("if both codes return a root inside its float64 determinacy band of the same exact "
                                         "root, their difference is at most the sum of the two half-widths")))
    if "tvn2_summary.json" in parts:
        d = parts["tvn2_summary.json"]
        es = d["exchange_symmetry"]
        ok = es["pass_"] and d["nullcline"]["pass_"] and d["reference_currents"]["pass_"]
        sets["TV-N2"] = dict(**{"pass": bool(ok) and not stale(d)}, n_rows=es["n_rows"] + 9 + 2,
                             wall_time_s=d["wall_time_s"], exchange_max_rel_mp50=es["binding"]["max_rel"],
                             exchange_max_rel_float64_reported=es["float64_reported"]["max_rel"],
                             exchange_pass=es["pass_"], nullcline_pass=d["nullcline"]["pass_"],
                             j_r_pass=d["reference_currents"]["pass_"], stale=stale(d))
        binding["TV-N2.symmetry"] = dict(
            comparison="within_code", formula="rel", tolerance_rel=TOL_SYM_REL,
            route="extended precision (Amendment A01.2, binding); all four quantities of EQ-CRS-6",
            value_max_rel=es["binding"]["max_rel"], by_component=es["binding"]["max_rel_by_component"],
            n_rows=es["n_rows"], n_fail=es["binding"]["n_fail"],
            float64_reported=dict(max_rel=es["float64_reported"]["max_rel"],
                                  n_rows_above_1e_minus_12=es["float64_reported"]["n_rows_above_1e_minus_12"],
                                  max_residual_over_band=es["float64_reported"]["determinacy_band"]["max_residual_over_band"]),
            pass_=bool(es["pass_"]) and not stale(d))
        proxies["TV-N2.xQstar"] = dict(comparison="primary_vs_independent", tolerance_rel=TOL_STATIC_REL,
                                       within_code_proxy_max_rel_vs_mp50=max(r["rel_x_minus_mp50"] for r in d["nullcline"]["rows"]))
        proxies["TV-N2.jr"] = dict(comparison="primary_vs_independent", tolerance_rel=TOL_STATIC_REL,
                                   within_code_proxy_max_rel_vs_mp50=max(r["rel_vs_mp50"] for r in d["reference_currents"]["rows"]))
    for fn, key in (("rt_n1.json", "RT-N1"), ("rt_n2.json", "RT-N2")):
        if fn in parts:
            d = parts[fn]
            sets[key] = dict(**{"pass": bool(d["pass_"]) and not stale(d)}, wall_time_s=d["wall_time_s"],
                             gate_quantities=d["gate_quantities"], internal_pass=d["internal_pass"],
                             reruns=d["reruns"], stale=stale(d))
    if "rt_n1.json" in parts:
        c = parts["rt_n1.json"]["checks"]
        proxies["RT-N1.event"] = dict(comparison="primary_vs_independent", tolerance_rel=TOL_EVENT_REL,
                                      within_code_proxy=dict(tol_div10_change_rel=c["tol_div10_change_rel"],
                                                             t0_div10_change_rel=c["t0_div10_change_rel"],
                                                             dop853_vs_radau_rel=c["dop853_vs_radau_rel"],
                                                             path_parametrised_vs_radau_rel=c["path_parametrised_vs_radau_rel"]))
    if "rt_n2.json" in parts:
        c = parts["rt_n2.json"]["checks"]
        proxies["RT-N2.events"] = dict(comparison="primary_vs_independent", tolerance_rel=TOL_EVENT_REL,
                                       within_code_proxy=dict(tol_div10_change_rel=c["tol_div10_change_rel"],
                                                              t0_div10_change_rel=c["t0_div10_change_rel"]))
        proxies["RT-N2.rails"] = dict(comparison="primary_vs_independent", tolerance_abs=TOL_RAIL_ABS,
                                      within_code_proxy=dict(rail_x_A_abs=c["rail_x_A_abs"], rail_x_B_abs=c["rail_x_B_abs"]))
    if "rt_n2_crosscheck.json" in parts:
        d = parts["rt_n2_crosscheck.json"]
        sets["RT-N2-crosscheck"] = dict(**{"pass": bool(d["pass_"]) and not stale(d)}, wall_time_s=d["wall_time_s"],
                                        checks=d["checks"], internal_pass=d["internal_pass"], stale=stale(d))
        proxies.setdefault("RT-N2.events", {})["cross_routes"] = d["checks"]
    expected = ("TV-N1", "TV-N2", "RT-N1", "RT-N2", "RT-N2-crosscheck")
    missing = [k for k in expected if k not in sets]
    present_pass = all(s["pass"] for s in sets.values())        # every part present passes and none is stale
    overall = (not missing) and present_pass                     # complete gate self-check
    write_json(out_dir / "selfcheck.json", dict(
        overall_pass=overall, complete=not missing, all_present_parts_pass=present_pass, sets=sets, missing=missing,
        frozen_tolerances=dict(file=frozen["file"], sha256=frozen["sha256"]),
        binding_within_code_checks=binding,
        primary_vs_independent_checks_reported_with_within_code_proxies=proxies,
        note=("Self-check of the PRIMARY implementation only, under Amendment A01 (A01.1 expm1 arithmetic and A01.5 "
              "legacy_zero in every circuit evaluation; A01.2 extended precision for TV-N2.symmetry). The two within-code "
              "frozen checks (TV-N1.g, TV-N2.symmetry) are evaluated here against the frozen tolerances. The six "
              "primary_vs_independent checks need the verifier's outputs, which this lineage does not read; their "
              "within-code proxies are reported, not judged. Set pass flags also include internal consistency "
              "(tolerance/10 reruns, cross-routes, rails, uniqueness).")))
    meta = dict(
        gate="GATE-NODE (inventory.md 2.4)", lineage="primary (Python)", date=date,
        amendment=dict(file="verify/amendments/A01_arithmetic_and_declarations.md", applied=dict(
            A01_1="expm1 form of (C1) in every circuit-level evaluation, passed explicitly (arith=A01_CIRCUIT -> "
                  "use_expm1=True at every jart call); literal form only in *_literal_diag columns",
            A01_2="TV-N2.symmetry evaluated in 50-digit mpmath (all four quantities) and binding; float64 reported with "
                  "its measured determinacy band",
            A01_3=(f"central finite difference with h = {C.FD_STEP_V} V for the node slope dg/dw (sign check of "
                   "EQ-CRS-5 / EQ-IMP-4), the only finite difference of this gate; determinacy bands are measured on "
                   "the ulp lattice"),
            A01_4="not applicable (GATE-HYB temperature grid)",
            A01_5="oor='legacy_zero' on every rate evaluation (with (S6)); RHS evaluations with a state in the legacy "
                  "zero region are counted in every transient")),
        arithmetic=dict(production=ARITH.metadata(), diagnostic_literal=DIAG.metadata(),
                        extended_precision=dict(module="partii_models/jart_mpmath.py (50 digits) via circuits.*_mp",
                                                mpmath=mpmath.__version__, dps=int(mpmath.mp.dps),
                                                constants="float64 constants and float64 N(x) as exact inputs")),
        jart=_jart_provenance(root, current),
        command_line_this_invocation=list(argv), only=only,
        part_command_lines={fn: d.get("produced_with", {}).get("command_line") for fn, d in parts.items()},
        part_code_hashes_match_current={fn: not stale(d) for fn, d in parts.items()},
        part_arithmetic={fn: d.get("produced_with", {}).get("arithmetic") for fn, d in parts.items()},
        python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
        mpmath=mpmath.__version__,
        thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "JULIA_NUM_THREADS")},
        code_sha256=current,
        input_sha256={p: sha256_file(root / p) for p in
                      ("specs/model_jart.md", "specs/inventory.md", "specs/decisions.md",
                       "specs/redacted/claims_section04.md", "verify/node_tolerances.json",
                       "verify/amendments/A01_arithmetic_and_declarations.md")},
        frozen_tolerances=frozen,
        solvers=dict(
            node=dict(name=NODE_SOLVER_NAME, xtol_V=C.NODE_XTOL_V, rtol=C.NODE_RTOL, maxiter=C.NODE_MAXITER),
            node_extended=dict(name="mpmath.findroot anderson", tol=f"1e-{C.MP_ROOT_TOL_DIGITS}", dps=int(mpmath.mp.dps)),
            nullcline=dict(name="scipy.optimize.brentq on x in [0,1] + |h| polish", xtol=1e-17, rtol=4 * C.EPS),
            read_preimage=dict(name="solve_ivp backward/forward on the increment", **READ_PRE,
                               tolerance_div10=dict(rtol=READ_PRE["rtol"] / 10, atol=READ_PRE["atol"] / 10),
                               cross_check="DOP853 at the same tolerances"),
            RT_N1=dict(name="solve_ivp Radau in s = ln t", rtol=RT_N1["rtol"], atol=RT_N1["atol"], t0_s=RT_N1["t0"],
                       tolerance_div10=dict(rtol=RT_N1["rtol"] / 10, atol=RT_N1["atol"] / 10), t0_div10=RT_N1["t0"] / 10,
                       cross_checks=["DOP853 in ln t (same tolerances)",
                                     "path-parametrised LSODA rtol 1e-12 (and rtol 1e-13 rerun)",
                                     "path-parametrised Radau rtol 1e-11"]),
            RT_N2=dict(name="solve_ivp Radau: ln t to t_split, then physical t", rtol=RT_N2["rtol"], atol=RT_N2["atol"],
                       t0_s=RT_N2["t0"], t_split_s=RT_N2["t_split"],
                       tolerance_div10=dict(rtol=RT_N2["rtol"] / 10, atol=RT_N2["atol"] / 10), t0_div10=RT_N2["t0"] / 10,
                       cross_checks=["single-segment Radau in ln t (same tolerances)",
                                     "BDF in ln t at FEAS-2 settings rtol 1e-10 / atol 1e-14 (information)",
                                     "path-parametrised LSODA in x_A rtol 1e-12 (and rtol 1e-13 rerun)"])),
        tolerance_div10_reruns={k: sets[k]["reruns"] for k in ("RT-N1", "RT-N2") if k in sets},
        tolerances=dict(w_abs_V=TOL_W_ABS_V, g_abs_A=TOL_G_ABS_A, symmetry_rel=TOL_SYM_REL, static_rel=TOL_STATIC_REL,
                        event_rel=TOL_EVENT_REL, rail_abs=TOL_RAIL_ABS),
        constants=dict(e=jart.E_CHARGE, kb=jart.KB, T0=jart.T0, N_min=jart.N_MIN, N_max=jart.N_MAX,
                       gamma_guard=jart.GAMMA_GUARD, read_V=C.READ_V, read_duration_s=C.READ_DURATION_S),
        outputs=sorted({q.name for q in out_dir.iterdir()} | {"metadata.json", "selfcheck.json"}),
        overall_pass=overall, complete=not missing, missing_parts=missing, all_present_parts_pass=present_pass,
        wall_time_this_invocation_s=wall)
    write_json(out_dir / "metadata.json", meta)
    result = dict(sets)
    # Exit status of run_gate.py (judge hygiene note H-P1): fail on a failing or stale part, not on a part that has not
    # been run yet in a partial (--only) invocation.  selfcheck.json / metadata.json carry the complete-gate flag.
    result.update(overall_pass=present_pass, gate_complete=not missing, missing_parts=missing,
                  summary_keys=list(sets), out_dir=str(out_dir))
    return result
