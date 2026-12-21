"""GATE-JART runner for the primary (Python) lineage: inventory.md 2.1.

Produces, under ``data/gates/jart/primary/``:

* ``tvj1_vectors.csv``        computed values for every row of ``specs/testvec_jart.csv`` (key columns + computed columns),
* ``tvj1_selfcheck.csv/json`` per-row and per-column comparison with the acceptance values (gate tolerances),
* ``tvj2_boundary_vectors.csv`` boundary-rule vectors (declared by the inventory) under the primary out-of-range rule,
* ``tvj3_guard_scan.json`` + ``tvj3_scan_per_V.csv`` guard scan over V_native x N,
* ``rt_j1.json``, ``rt_j2.json``, ``rt_j3.json`` isolated reference transients,
* ``selfcheck.json`` (all pass/fail flags) and ``metadata.json`` (hashes, versions, command line).

The comparison with the acceptance CSV is a self-check: it is evaluated after the vectors are computed, and nothing in
the model code depends on the reference values.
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

import numpy as np
import scipy

from . import jart, jart_transients as jt

# ---------------------------------------------------------------------------------------------
# Gate tolerances (inventory.md 2.1; model_jart.md 8) -- copied, never relaxed.
# ---------------------------------------------------------------------------------------------
TOL_I = 1e-12            # |dI|/|I|
TOL_DNDT = 1e-9          # |d(dN/dt)|/|dN/dt|
TOL_AUX = 1e-12          # auxiliary columns, relative
TOL_WRAP = 1e-9          # Part II wrappers i_m, dx/dt, relative
TOL_X_ABS = 1e-12        # x_partII (absolute; not listed in the gate, declared here)
TOL_QUAD = 1e-8          # RT-J1/J2 quadrature, primary vs verifier
TOL_COORD = 1e-9         # RT-J1/J2 coordinate invariance within one code
TOL_EVENT = 2e-6         # RT-J1/J2 ODE event times, primary vs verifier
TOL_ADVANCE = 1e-6       # RT-J3 state advance, primary vs verifier

#: column -> (attribute of jart.JartEval or derived key, tolerance)
CHECKED_COLUMNS = {
    "I_native_A": ("I", TOL_I),
    "dNd_dt_1e26_per_m3_per_s": ("dNdt", TOL_DNDT),
    "i_m_partII_A": ("i_m", TOL_WRAP),
    "dx_dt_partII_per_s": ("dx_dt", TOL_WRAP),
    "Rseries_ohm": ("Rseries", TOL_AUX),
    "Vseries_V": ("Vseries", TOL_AUX),
    "Rdisc_ohm": ("Rdisc", TOL_AUX),
    "Vdisc_V": ("Vdisc", TOL_AUX),
    "E_ion_V_per_m": ("E_ion", TOL_AUX),
    "gamma": ("gamma", TOL_AUX),
    "T_K": ("T", TOL_AUX),
    "Flim": ("Flim", TOL_AUX),
    "cvo_per_m3": ("cvo", TOL_AUX),
    "I_ion_A": ("I_ion", TOL_AUX),
    "dWamin_eV": ("dWmin_eV", TOL_AUX),
    "dWamax_eV": ("dWmax_eV", TOL_AUX),
}
KEY_COLUMNS = ["case_id", "set", "branch", "V_native_V", "Nd_1e26_per_m3", "rvar_m", "lvar_nm", "Ndiscmin", "Ndiscmax"]
COMPUTED_COLUMNS = ["I_native_A", "dNd_dt_1e26_per_m3_per_s", "x_partII", "v_m_partII_V", "i_m_partII_A",
                    "dx_dt_partII_per_s", "Rseries_ohm", "Vseries_V", "Rdisc_ohm", "Vdisc_V", "E_ion_V_per_m", "gamma",
                    "T_K", "Flim", "cvo_per_m3", "I_ion_A", "dWamin_eV", "dWamax_eV", "calib_window"]
EXTRA_COLUMNS = ["early_exit", "dx_dt_xroute_wrapper_f_per_s", "required"]


# ---------------------------------------------------------------------------------------------
# small I/O helpers
# ---------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fmt(x) -> str:
    """Round-trip text: ``repr`` for floats, 'nan'/'inf' spelled like the acceptance CSV."""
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


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def rel_or_zero_err(mine: float, ref: float) -> float:
    """Relative error |mine-ref|/|ref|; for ref == 0 the absolute value |mine| (an exact zero must be reproduced as 0)."""
    if ref == 0.0:
        return abs(mine)
    return abs(mine - ref) / abs(ref)


# ---------------------------------------------------------------------------------------------
# TV-J1
# ---------------------------------------------------------------------------------------------
def compute_row(r: dict) -> dict:
    """All computed columns for one row of the test-vector CSV (inputs are used verbatim, N is never recomputed from x)."""
    prm = jart.JartParams(rvar=float(r["rvar_m"]), lvar=float(r["lvar_nm"]),
                          Ndiscmin=float(r["Ndiscmin"]), Ndiscmax=float(r["Ndiscmax"]))
    V = float(r["V_native_V"])
    N = float(r["Nd_1e26_per_m3"])
    ev = jart.evaluate(V, N, prm)                      # asserts |gamma| < 0.9999 and T >= T0
    v_m = -V
    x = float(jart.x_of_N(N))
    out = dict(
        I=float(ev.I), dNdt=float(ev.dNdt), x=x, v_m=v_m, i_m=-float(ev.I),
        dx_dt=float(ev.dNdt) / (N * jart.LN_RANGE),    # (P3) at the verbatim N
        Rseries=float(ev.Rseries), Vseries=float(ev.Vseries), Rdisc=float(ev.Rdisc), Vdisc=float(ev.Vdisc),
        E_ion=float(ev.E_ion), gamma=float(ev.gamma), T=float(ev.T), Flim=float(ev.Flim), cvo=float(ev.cvo),
        I_ion=float(ev.I_ion), dWmin_eV=float(ev.dWmin_eV), dWmax_eV=float(ev.dWmax_eV),
        calib=jart.calib_window(V), early_exit=bool(ev.early_exit),
        dx_dt_xroute=float(jart.f(v_m, x, prm)),
    )
    return out


def run_tv_j1(rows: list[dict]):
    t0 = time.perf_counter()
    vec_rows, computed = [], []
    for r in rows:
        c = compute_row(r)
        computed.append(c)
        required = r["set"] in ("nominal", "nominal_x1_float")
        vec_rows.append([r[k] for k in KEY_COLUMNS] + [
            c["I"], c["dNdt"], c["x"], c["v_m"], c["i_m"], c["dx_dt"], c["Rseries"], c["Vseries"], c["Rdisc"],
            c["Vdisc"], c["E_ion"], c["gamma"], c["T"], c["Flim"], c["cvo"], c["I_ion"], c["dWmin_eV"],
            c["dWmax_eV"], c["calib"], c["early_exit"], c["dx_dt_xroute"], required])
    vec_header = KEY_COLUMNS + COMPUTED_COLUMNS + EXTRA_COLUMNS
    wall_compute = time.perf_counter() - t0

    # ---- self-check against the acceptance values --------------------------------------------
    key_to_ref = {"i_m_partII_A": "i_m_partII_A", "dx_dt_partII_per_s": "dx_dt_partII_per_s"}
    sc_header = ["case_id", "set", "required"] + [f"err_{c}" for c in CHECKED_COLUMNS] + [
        "err_x_partII_abs", "err_v_m_partII_abs", "calib_window_equal", "row_pass", "dx_dt_xroute_rel_diff"]
    sc_rows = []
    stats = {c: {"tol": tol, "required": dict(n=0, max_err=0.0, at=None, n_fail=0),
                 "optional": dict(n=0, max_err=0.0, at=None, n_fail=0)} for c, (_, tol) in CHECKED_COLUMNS.items()}
    n_zero_ref = {c: 0 for c in CHECKED_COLUMNS}
    n_zero_ok = {c: 0 for c in CHECKED_COLUMNS}
    extra = dict(x_abs=dict(max_err=0.0, at=None, n_fail=0), v_m_abs=dict(max_err=0.0, at=None, n_fail=0),
                 calib_mismatch=[], xroute_max_rel_diff=0.0, xroute_at=None, xroute_excluded_x_ge_1=0)
    bit_exact = {c: 0 for c in CHECKED_COLUMNS}
    n_pass_req = n_req = n_pass_opt = n_opt = 0
    for r, c, vr in zip(rows, computed, vec_rows):
        required = r["set"] in ("nominal", "nominal_x1_float")
        grp = "required" if required else "optional"
        errs, ok = [], True
        for col, (key, tol) in CHECKED_COLUMNS.items():
            ref = float(r[col])
            mine = c[key]
            e = rel_or_zero_err(mine, ref)
            errs.append(e)
            s = stats[col][grp]
            s["n"] += 1
            if ref == 0.0:
                n_zero_ref[col] += 1
                n_zero_ok[col] += int(mine == 0.0)
            if mine == ref:
                bit_exact[col] += 1
            if e > s["max_err"]:
                s["max_err"], s["at"] = e, r["case_id"]
            if not (e <= tol):
                s["n_fail"] += 1
                ok = False
        ex = abs(c["x"] - float(r["x_partII"]))
        ev_ = abs(c["v_m"] - float(r["v_m_partII_V"]))
        cal_ok = (c["calib"] == r["calib_window"])
        if ex > extra["x_abs"]["max_err"]:
            extra["x_abs"].update(max_err=ex, at=r["case_id"])
        if ev_ > extra["v_m_abs"]["max_err"]:
            extra["v_m_abs"].update(max_err=ev_, at=r["case_id"])
        if ex > TOL_X_ABS:
            extra["x_abs"]["n_fail"] += 1
            ok = False
        if ev_ != 0.0:
            extra["v_m_abs"]["n_fail"] += 1
            ok = False
        if not cal_ok:
            extra["calib_mismatch"].append(r["case_id"])
            ok = False
        # informational: the x-route wrapper f(v_m, x(N)) versus the verbatim-N value (rows with x >= 1 excluded)
        if c["x"] >= 1.0:
            extra["xroute_excluded_x_ge_1"] += 1
            xr = float("nan")
        else:
            xr = rel_or_zero_err(c["dx_dt_xroute"], c["dx_dt"])
            if xr > extra["xroute_max_rel_diff"]:
                extra["xroute_max_rel_diff"], extra["xroute_at"] = xr, r["case_id"]
        sc_rows.append([r["case_id"], r["set"], required] + errs + [ex, ev_, cal_ok, ok, xr])
        if required:
            n_req += 1
            n_pass_req += int(ok)
        else:
            n_opt += 1
            n_pass_opt += int(ok)
    summary = dict(
        gate="TV-J1", spec="specs/testvec_jart.csv", n_rows=len(rows), n_required=n_req, n_optional=n_opt,
        required_rows_pass=n_pass_req, optional_rows_pass=n_pass_opt,
        pass_required=(n_pass_req == n_req), pass_optional=(n_pass_opt == n_opt),
        tolerances=dict(I_rel=TOL_I, dNdt_rel=TOL_DNDT, aux_rel=TOL_AUX, wrappers_rel=TOL_WRAP, x_abs=TOL_X_ABS,
                        exact_zeros="reference 0 / -0.0 must be reproduced as |value| = 0",
                        v_m="must equal -V exactly"),
        per_column=stats, exact_zero_rows={c: dict(reference_zero=n_zero_ref[c], reproduced_as_zero=n_zero_ok[c])
                                           for c in CHECKED_COLUMNS},
        bit_identical_rows={c: bit_exact[c] for c in CHECKED_COLUMNS},
        x_partII=extra["x_abs"], v_m_partII=extra["v_m_abs"], calib_window_mismatches=extra["calib_mismatch"],
        x_route_wrapper_vs_verbatim_N=dict(max_rel_diff=extra["xroute_max_rel_diff"], at=extra["xroute_at"],
                                           rows_excluded_x_ge_1=extra["xroute_excluded_x_ge_1"],
                                           note="informational: f(v_m, x(N)) with the analytic zero at x=1 versus (P3) at the verbatim N"),
        wall_time_s=wall_compute)
    return (vec_header, vec_rows), (sc_header, sc_rows), summary


def float64_rounding_report(rows: list[dict]) -> dict:
    """Quantify the rounding noise of the float64 values themselves with 50-digit arithmetic (informational).

    The acceptance CSV was produced in float64.  Evaluating the same formulas exactly (``jart_mpmath``) shows how far the
    float64 value is from the exact one, and how far an expm1-based ExpLin term would move I from the float64 value.
    """
    import mpmath as mp
    from . import jart_mpmath as jm
    worst = {k: [0.0, None] for k in ("I", "gamma", "T", "I_ion", "dNdt_raw")}
    expm1_vs_literal = [0.0, None]
    expm1_vs_exact = [0.0, None]
    ref_vs_exact = {"I": [0.0, None], "dNdt": [0.0, None]}
    n = 0
    for r in rows:
        if r["set"] == "nominal_x1_float":
            continue   # F_lim = 2.2e-15 is a pure float64 artefact (spec 7); the exact value differs by 25 %
        prm = jart.JartParams(rvar=float(r["rvar_m"]), lvar=float(r["lvar_nm"]),
                              Ndiscmin=float(r["Ndiscmin"]), Ndiscmax=float(r["Ndiscmax"]))
        V, N = float(r["V_native_V"]), float(r["Nd_1e26_per_m3"])
        ev = jart.evaluate(V, N, prm)
        m = jm.evaluate_mp(V, N, prm)
        n += 1
        for k, a in (("I", "I"), ("gamma", "gamma"), ("T", "T"), ("I_ion", "I_ion"), ("dNdt_raw", "dNdt_raw")):
            mine = float(getattr(ev, a))
            err = abs(mine) if m[k] == 0 else float(abs((mp.mpf(mine) - m[k]) / m[k]))
            if err > worst[k][0]:
                worst[k] = [err, r["case_id"]]
        if m["I"] != 0:
            Iex = float(jart._current(np.array([V]), np.array([N]), prm, use_expm1=True)[0])
            e1 = abs(Iex - float(ev.I)) / abs(float(ev.I))
            e2 = float(abs((mp.mpf(Iex) - m["I"]) / m["I"]))
            if e1 > expm1_vs_literal[0]:
                expm1_vs_literal = [e1, r["case_id"]]
            if e2 > expm1_vs_exact[0]:
                expm1_vs_exact = [e2, r["case_id"]]
            ref_I = float(r["I_native_A"])
            e3 = float(abs((mp.mpf(ref_I) - m["I"]) / m["I"]))
            if e3 > ref_vs_exact["I"][0]:
                ref_vs_exact["I"] = [e3, r["case_id"]]
        if m["dNdt_raw"] != 0:
            ref_d = float(r["dNd_dt_1e26_per_m3_per_s"])
            if float(r["Flim"]) != 0.0:
                e4 = float(abs((mp.mpf(ref_d) - m["dNdt_raw"]) / m["dNdt_raw"]))
                if e4 > ref_vs_exact["dNdt"][0]:
                    ref_vs_exact["dNdt"] = [e4, r["case_id"]]
    return dict(
        n_rows=n, excluded="the 4 nominal_x1_float rows",
        note=("relative distance between a float64 value and the exact (50-digit) value of the same formula; the acceptance "
              "tolerances 1e-12 (I) and 1e-9 (dN/dt) are therefore met only by evaluating the formulas in the written "
              "order, not by a more accurate evaluation"),
        float64_implementation_vs_exact={k: dict(max_rel=v[0], at_case=v[1]) for k, v in worst.items()},
        acceptance_csv_vs_exact={k: dict(max_rel=v[0], at_case=v[1]) for k, v in ref_vs_exact.items()},
        expm1_form_vs_literal_I=dict(max_rel=expm1_vs_literal[0], at_case=expm1_vs_literal[1], tolerance=TOL_I),
        expm1_form_vs_exact_I=dict(max_rel=expm1_vs_exact[0], at_case=expm1_vs_exact[1]))


# ---------------------------------------------------------------------------------------------
# TV-J2: boundary-rule vectors (declared by the inventory)
# ---------------------------------------------------------------------------------------------
TVJ2_N = [("0.008(1-2e-4)", 0.008 * (1.0 - 2e-4)), ("0.008(1-1e-5)", 0.008 * (1.0 - 1e-5)), ("0.008", 0.008),
          ("20", 20.0), ("20(1+1e-5)", 20.0 * (1.0 + 1e-5)), ("20(1+2e-4)", 20.0 * (1.0 + 2e-4))]
TVJ2_V = [-1.0, -0.1, 0.0, 0.1, 1.0]


def run_tv_j2():
    t0 = time.perf_counter()
    header = (["case_id", "N_label", "V_native_V", "Nd_1e26_per_m3", "rvar_m", "lvar_nm", "Ndiscmin", "Ndiscmax",
               "I_native_A", "dNd_dt_1e26_per_m3_per_s", "x_partII", "v_m_partII_V", "i_m_partII_A",
               "dx_dt_partII_per_s", "Flim", "early_exit", "rule_applied", "value_unclipped_dNd_dt",
               "in_S1_nan_region", "in_S14_zero_region", "dNd_dt_oor_s1_nan", "dNd_dt_oor_legacy_1e-4",
               "dNd_dt_factorized_S14prime"])
    rows, checks, bad = [], [], []
    case = 0
    for label, N in TVJ2_N:
        for V in TVJ2_V:
            ev = jart.evaluate(V, N)                                     # primary rule: (S6) only
            ev_s1 = jart.evaluate(V, N, oor="s1_nan")
            ev_lg = jart.evaluate(V, N, oor="legacy_1e-4")
            reg = jart.oor_regions(N)
            fac = jart.dNdt_factorized(V, N)
            early, flim = bool(ev.early_exit), float(ev.Flim)
            if V == 0.0:
                rule = "V0_exact_zero"
            elif early:
                rule = "S6_early_exit_zero"
            elif flim == 0.0:
                rule = "Flim_exact_zero"
            else:
                rule = "unclipped_formula"
            d = float(ev.dNdt)
            expect_zero = (V == 0.0) or early or (flim == 0.0)
            zero_ok = (d == 0.0) if expect_zero else (d != 0.0 and math.isfinite(d))
            sign_ok = True if expect_zero else ((d > 0.0) if V < 0 else (d < 0.0))
            fac_ok = True if expect_zero else (abs(fac - d) / abs(d) <= 1e-9)
            checks.append(zero_ok and sign_ok and fac_ok)
            if not (zero_ok and sign_ok and fac_ok):
                bad.append(case)
            N_ = float(ev.N)
            rows.append([f"J2-{case:02d}", label, V, N_, jart.RDET, jart.LDET, jart.N_MIN, jart.N_MAX,
                         float(ev.I), d, float(jart.x_of_N(N_)), -V, -float(ev.I), d / (N_ * jart.LN_RANGE), flim,
                         early, rule, float(ev.dNdt_raw), bool(reg["in_S1_nan_region"]), bool(reg["in_S14_zero_region"]),
                         float(ev_s1.dNdt), float(ev_lg.dNdt), fac])
            case += 1
    summary = dict(
        gate="TV-J2", n_rows=len(rows), pass_self_consistency=all(checks), failed_cases=bad,
        primary_rule=("DEC-JART-OOR read as: (S6) directional early exit = exact 0 (model physics, spec 3.3 and 7); inward "
                      "motion beyond a bound is evaluated with the unclipped formula; no S1 NaN mask, no 1e-4 zeroing, no "
                      "gamma clip, no T floor (guards asserted); N <= 0 raises"),
        alternative_rules_in_csv=["dNd_dt_oor_s1_nan (S1: NaN outside [N-(1-1e-8), N+(1+1e-8)])",
                                  "dNd_dt_oor_legacy_1e-4 (zero outside [N-(1-1e-4), N+(1+1e-4)], (S6) inside)",
                                  "value_unclipped_dNd_dt (formula (S15) before any bound handling)"],
        self_consistency_checks=("zeros exactly where V = 0, (S6) fires or F_lim = 0; elsewhere finite, non-zero, sign "
                                 "opposite to V, and equal to the factorised form (S14') within 1e-9 relative"),
        reference="none in this lineage: compared against the verifier's TV-J2 by the orchestrator",
        wall_time_s=time.perf_counter() - t0)
    return (header, rows), summary


# ---------------------------------------------------------------------------------------------
# TV-J3: guard scan
# ---------------------------------------------------------------------------------------------
#: (name, Vmin, Vmax, anchors printed in model_jart.md 8: max|gamma|, T_min, T_max) -- anchors are 6-7 digit roundings.
SCANS = [("full_-2_2", -2.0, 2.0, (0.426374, 293.0000, 11120.7292)),
         ("native_-0.7_1.2", -0.7, 1.2, (0.160635, 293.0000, 1687.4920)),
         ("SET_-1.1_-0.6", -1.1, -0.6, (0.251039, 355.5987, 3696.5748)),
         ("RESET_0.9_1.2", 0.9, 1.2, (0.046164, 344.2648, 1382.7742))]


def run_tv_j3():
    t0 = time.perf_counter()
    V_all = np.arange(-200, 201) / 100.0                     # -2.00 ... 2.00, step 0.01 (decimal-exact to rounding)
    N_all = np.geomspace(0.008, 20.0, 401)                   # 401 log-spaced points, end points exact
    grid_hash = hashlib.sha256(V_all.tobytes() + N_all.tobytes()).hexdigest()
    results = {}
    per_V = None
    all_pass = True
    for name, v0, v1, (a_g, a_t0, a_t1) in SCANS:
        sel = (V_all >= v0 - 1e-12) & (V_all <= v1 + 1e-12)
        Vg = V_all[sel]
        VV, NN = np.meshgrid(Vg, N_all, indexing="ij")
        ev = jart.evaluate(VV, NN, check=False)               # guards asserted explicitly below, results recorded first
        gam = np.abs(ev.gamma)
        finite = bool(np.all(np.isfinite(ev.gamma)) and np.all(np.isfinite(ev.T)))
        gmax = float(np.nanmax(gam))
        Tmin, Tmax = float(np.nanmin(ev.T)), float(np.nanmax(ev.T))
        iv = ev.I * VV
        n_pass_viol = int(np.sum(iv < 0.0))
        guards_ok = finite and gmax < jart.GAMMA_GUARD and Tmin >= jart.T0
        ig = np.unravel_index(np.nanargmax(gam), gam.shape)
        iT = np.unravel_index(np.nanargmax(ev.T), ev.T.shape)
        anchors_ok = (abs(gmax - a_g) <= 1.01e-6 and abs(Tmin - a_t0) <= 1.01e-4 and abs(Tmax - a_t1) <= 1.01e-4)
        results[name] = dict(
            V_native_range_V=[v0, v1], n_V=int(Vg.size), n_N=int(N_all.size), n_points=int(VV.size),
            max_abs_gamma=gmax, at_V=float(Vg[ig[0]]), at_N=float(N_all[ig[1]]),
            T_min_K=Tmin, T_max_K=Tmax, T_max_at_V=float(Vg[iT[0]]), T_max_at_N=float(N_all[iT[1]]),
            rows_with_I_times_V_negative=n_pass_viol, all_finite=finite,
            guards_inactive_gamma_lt_0p9999=bool(gmax < jart.GAMMA_GUARD), guards_inactive_T_ge_T0=bool(Tmin >= jart.T0),
            anchors_in_model_jart_md_8=dict(max_abs_gamma=a_g, T_min_K=a_t0, T_max_K=a_t1, matched_to_printed_digits=anchors_ok))
        all_pass &= guards_ok and n_pass_viol == 0 and anchors_ok
        if name == "full_-2_2":
            per_V = [[float(Vg[i]), float(gam[i].max()), float(N_all[gam[i].argmax()]), float(ev.T[i].min()),
                      float(ev.T[i].max()), float(N_all[ev.T[i].argmax()]), int(np.sum(iv[i] < 0.0))]
                     for i in range(Vg.size)]
    summary = dict(gate="TV-J3", grid=dict(V="np.arange(-200, 201)/100 [V]", N="np.geomspace(0.008, 20, 401) [1e26 m^-3]",
                                           sha256_of_V_then_N_float64_bytes=grid_hash),
                   scans=results, gate_quantities="max|gamma| and the T range of 'full_-2_2'; guards asserted inactive",
                   wall_time_s=time.perf_counter() - t0)
    summary["pass"] = bool(all_pass)
    return summary, per_V


# ---------------------------------------------------------------------------------------------
# Reference transients
# ---------------------------------------------------------------------------------------------
def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b != 0.0 else abs(a)


def _refine_path(path: list[float]) -> list[float]:
    """Insert the midpoint between consecutive path points (quadrature split check)."""
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        out += [0.5 * (a + b), b]
    return out


def run_rt_flight(rt_id: str, description: str, v_m: float, x0: float, x_events: list[float],
                  gate_event_set: list[float]) -> dict:
    """RT-J1 / RT-J2: flight time by two quadratures and ODE event times (inventory.md 2.1)."""
    t_wall0 = time.perf_counter()
    path = [x0] + list(x_events)
    log = jart.GuardLog()
    EPS, EPS10 = 1e-12, 1e-13
    qx = jt.flight_time_x(v_m, path, epsrel=EPS, log=log)
    qn = jt.flight_time_N(v_m, path, epsrel=EPS, log=log)
    qx10 = jt.flight_time_x(v_m, path, epsrel=EPS10, log=log)
    qn10 = jt.flight_time_N(v_m, path, epsrel=EPS10, log=log)
    qx_fine = jt.flight_time_x(v_m, _refine_path(path), epsrel=EPS, log=log)
    t_quad = qx["t_total_s"]
    t_end = 1.5 * t_quad                                         # only bounds the ODE interval; the run stops at the terminal event

    ode = {}
    for tag, method, rtol, atol in (("radau_primary", "Radau", 1e-8, 1e-11), ("radau_tol_div10", "Radau", 1e-9, 1e-12),
                                    ("lsoda_crosscheck", "LSODA", 1e-8, 1e-11),
                                    ("lsoda_crosscheck_tol_div10", "LSODA", 1e-9, 1e-12)):
        ode[tag] = jt.ode_event_times(v_m, x0, x_events, t_end=t_end, method=method, rtol=rtol, atol=atol, log=log)

    keys = [repr(float(x)) for x in x_events]
    t_x = dict(zip(keys, qx["t_cumulative_s"]))
    t_n = dict(zip(keys, qn["t_cumulative_s"]))
    ode_vs_quad = {tag: {k: (_rel(o["event_times_s"][k], t_x[k]) if o["event_times_s"][k] is not None else None)
                         for k in keys} for tag, o in ode.items()}
    change_div10 = {
        "radau": {k: _rel(ode["radau_tol_div10"]["event_times_s"][k], ode["radau_primary"]["event_times_s"][k]) for k in keys},
        "lsoda": {k: _rel(ode["lsoda_crosscheck_tol_div10"]["event_times_s"][k],
                          ode["lsoda_crosscheck"]["event_times_s"][k]) for k in keys}}
    coord_total = _rel(qn["t_total_s"], qx["t_total_s"])
    coord_cum = {k: _rel(t_n[k], t_x[k]) for k in keys}
    max_ode_vs_quad = max(v for v in ode_vs_quad["radau_primary"].values() if v is not None)
    # the full event set of the gate; the initial state counts as an event at t = 0
    gate_events = {}
    for xe in gate_event_set:
        k = repr(float(xe))
        if k in ode["radau_primary"]["event_times_s"]:
            gate_events[k] = ode["radau_primary"]["event_times_s"][k]
        elif abs(xe - x0) < 1e-15:
            gate_events[k] = 0.0
        else:
            gate_events[k] = None
    checks = dict(
        coordinate_invariance_total_rel_le_1e9=bool(coord_total <= TOL_COORD),
        coordinate_invariance_all_events_rel_le_1e9=bool(max(coord_cum.values()) <= TOL_COORD),
        radau_vs_quadrature_rel_le_2e6=bool(max_ode_vs_quad <= TOL_EVENT),
        radau_div10_change_rel_le_2e6=bool(max(change_div10["radau"].values()) <= TOL_EVENT),
        quadrature_rerun_div10_change_rel_le_1e9=bool(max(_rel(qx10["t_total_s"], qx["t_total_s"]),
                                                          _rel(qn10["t_total_s"], qn["t_total_s"])) <= TOL_COORD),
        quadrature_split_check_rel_le_1e9=bool(_rel(qx_fine["t_total_s"], qx["t_total_s"]) <= TOL_COORD),
        terminal_event_reached=bool(ode["radau_primary"]["reached_terminal_event"]),
        no_quad_warnings=bool(qx["quad_warnings"] + qn["quad_warnings"] == 0))
    res = dict(
        id=rt_id, description=description, model="JART explicit fit, model_jart.md (P1)-(P3), Part II axes",
        v_m_V=v_m, v_native_V=-v_m, x0=x0, x_events=list(map(float, x_events)),
        gate_event_set_x=list(map(float, gate_event_set)),
        gate_event_times_s=gate_events,
        gate_event_note=("event times are Radau (rtol 1e-8, atol 1e-11) crossings; an event at the initial state is t = 0; "
                         "the end state of the run is the last x_events entry"),
        gate_quantities=dict(
            flight_time_quadrature_x_s=qx["t_total_s"], flight_time_concentration_integral_s=qn["t_total_s"],
            coordinate_invariance_rel=coord_total, event_times_ode_radau_s=ode["radau_primary"]["event_times_s"],
            event_times_quadrature_x_s=t_x, event_times_quadrature_N_s=t_n,
            end_state_x=ode["radau_primary"]["x_last"], end_time_s=ode["radau_primary"]["t_last_s"]),
        quadrature=dict(solver="scipy.integrate.quad (QUADPACK qags), epsabs=0", x_route=qx, concentration_route=qn,
                        rerun_tolerance_div10=dict(epsrel=EPS10, x_route=qx10, concentration_route=qn10,
                                                   change_rel_x=_rel(qx10["t_total_s"], qx["t_total_s"]),
                                                   change_rel_N=_rel(qn10["t_total_s"], qn["t_total_s"])),
                        split_check=dict(path=_refine_path(path), t_total_s=qx_fine["t_total_s"],
                                         rel_change_vs_primary=_rel(qx_fine["t_total_s"], qx["t_total_s"])),
                        coordinate_invariance_cumulative_rel=coord_cum),
        ode=ode, ode_vs_quadrature_rel=ode_vs_quad, ode_rerun_tolerance_div10_change_rel=change_div10,
        max_radau_vs_quadrature_rel=max_ode_vs_quad,
        tolerances_inventory=dict(quadrature_primary_vs_verifier_rel=TOL_QUAD, coordinate_invariance_rel=TOL_COORD,
                                  event_times_primary_vs_verifier_rel=TOL_EVENT),
        self_checks=checks, validity_bands=jart.band_status(v_m, v_m), guards=log.as_dict(),
        guards_asserted=dict(gamma_abs_lt=jart.GAMMA_GUARD, T_ge_T0=True, violations=0))
    res["pass"] = bool(all(checks.values()))
    res["wall_time_s"] = time.perf_counter() - t_wall0
    return res


def run_rt_j3() -> dict:
    """RT-J3: isolated weak read, v_m = +0.1 V for 1 us from x in {0.1, 0.38, 0.8}: state advance."""
    t_wall0 = time.perf_counter()
    vm, dt = 0.1, 1e-6
    log = jart.GuardLog()
    cases, checks = [], []
    for x0 in (0.1, 0.38, 0.8):
        f0 = jart.f(vm, x0, log=log)
        h = 1e-4
        fx = (jart.f(vm, x0 + h, log=log) - jart.f(vm, x0 - h, log=log)) / (2 * h)   # df/dx, central difference
        first = f0 * dt
        second = 0.5 * f0 * fx * dt ** 2
        prim = jt.ode_advance(vm, x0, dt, method="Radau", rtol=1e-8, atol=1e-30, log=log)
        div10 = jt.ode_advance(vm, x0, dt, method="Radau", rtol=1e-9, atol=1e-31, log=log)
        lsoda = jt.ode_advance(vm, x0, dt, method="LSODA", rtol=1e-8, atol=1e-30, log=log)
        # naive integration of x itself with the Part II tolerances (to show why the increment is integrated)
        from scipy.integrate import solve_ivp
        naive = solve_ivp(lambda t, y: [jart.f(vm, y[0], log=log)], (0.0, dt), [x0], method="Radau", rtol=1e-8, atol=1e-11)
        naive_adv = float(naive.y[0, -1] - x0)
        c = dict(
            x0=x0, rate_f_at_x0_per_s=f0, df_dx_central_per_s=fx,
            advance_first_order_f_dt=first, advance_second_order_term=second, advance_series_first_plus_second=first + second,
            advance_ode_radau_increment_form=prim["advance"], ode_radau_primary=prim, ode_radau_tol_div10=div10,
            ode_lsoda_crosscheck_increment_form=lsoda,
            change_div10_rel=_rel(div10["advance"], prim["advance"]),
            ode_vs_series_rel=_rel(prim["advance"], first + second),
            lsoda_vs_radau_rel=_rel(lsoda["advance"], prim["advance"]),
            end_state_x=x0 + prim["advance"],
            naive_x_form_advance=naive_adv, naive_x_form_vs_increment_form_rel=_rel(naive_adv, prim["advance"]))
        cases.append(c)
        checks += [c["ode_vs_series_rel"] <= TOL_ADVANCE, c["change_div10_rel"] <= TOL_ADVANCE,
                   prim["status"] == 0, div10["status"] == 0]
    res = dict(
        id="RT-J3", description="isolated weak read, v_m = +0.1 V for 1 us (state advance x(1 us) - x0), Part II axes",
        v_m_V=vm, v_native_V=-vm, duration_s=dt, cases=cases,
        gate_quantities={repr(c["x0"]): c["advance_ode_radau_increment_form"] for c in cases},
        solver_note=("Radau on the increment d = x - x0 (dd/dt = f(v_m, x0 + d), d(0) = 0) with atol 1e-30 so that the "
                     "advance (1e-14..1e-16 in x) keeps relative accuracy; integrating x itself cannot resolve it"),
        tolerances_inventory=dict(advance_primary_vs_verifier_rel=TOL_ADVANCE),
        self_checks=dict(all_ode_vs_series_and_div10_within_1e6=bool(all(checks))),
        validity_bands=jart.band_status(vm, vm), guards=log.as_dict(),
        guards_asserted=dict(gamma_abs_lt=jart.GAMMA_GUARD, T_ge_T0=True, violations=0))
    res["pass"] = bool(all(checks))
    res["wall_time_s"] = time.perf_counter() - t_wall0
    return res


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------
def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    root = Path(root).resolve()
    out_dir = Path(out_dir).resolve()
    if root not in out_dir.parents and out_dir != root:
        raise ValueError(f"output directory {out_dir} must be inside {root}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    spec_csv = root / "specs" / "testvec_jart.csv"
    rows = read_csv(spec_csv)

    (vh, vrows), (sh, srows), tv1 = run_tv_j1(rows)
    write_csv(out_dir / "tvj1_vectors.csv", vh, vrows)
    write_csv(out_dir / "tvj1_selfcheck.csv", sh, srows)
    tv1["float64_rounding_vs_exact_arithmetic"] = float64_rounding_report(rows)
    write_json(out_dir / "tvj1_selfcheck.json", tv1)

    (h2, r2), tv2 = run_tv_j2()
    write_csv(out_dir / "tvj2_boundary_vectors.csv", h2, r2)
    write_json(out_dir / "tvj2_summary.json", tv2)

    tv3, per_V = run_tv_j3()
    write_json(out_dir / "tvj3_guard_scan.json", tv3)
    write_csv(out_dir / "tvj3_scan_per_V.csv",
              ["V_native_V", "max_abs_gamma_over_N", "N_at_max_gamma", "T_min_K_over_N", "T_max_K_over_N", "N_at_T_max",
               "n_I_times_V_negative"], per_V)

    rt1 = run_rt_flight("RT-J1", "isolated SET, v_m = +0.7 V, x from 0.1 to 0.9", 0.7, 0.1, [0.2, 0.3, 0.5, 0.8, 0.9],
                        [0.2, 0.3, 0.5, 0.8, 0.9])
    write_json(out_dir / "rt_j1.json", rt1)
    rt2 = run_rt_flight("RT-J2", "isolated RESET, v_m = -1.0 V, x from 0.9 to 0.1", -1.0, 0.9, [0.8, 0.5, 0.3, 0.2, 0.1],
                        [0.2, 0.3, 0.5, 0.8, 0.9, 0.1])
    write_json(out_dir / "rt_j2.json", rt2)
    rt3 = run_rt_j3()
    write_json(out_dir / "rt_j3.json", rt3)

    summaries = {
        "TV-J1": dict(**{"pass": tv1["pass_required"]}, pass_optional_variability_rows=tv1["pass_optional"],
                      n_rows=tv1["n_rows"], wall_time_s=tv1["wall_time_s"]),
        "TV-J2": dict(**{"pass": tv2["pass_self_consistency"]}, n_rows=tv2["n_rows"], wall_time_s=tv2["wall_time_s"],
                      note="self-consistency only; cross-code comparison is the orchestrator's"),
        "TV-J3": dict(**{"pass": tv3["pass"]}, n_rows=sum(s["n_points"] for s in tv3["scans"].values()),
                      wall_time_s=tv3["wall_time_s"]),
        "RT-J1": dict(**{"pass": rt1["pass"]}, wall_time_s=rt1["wall_time_s"]),
        "RT-J2": dict(**{"pass": rt2["pass"]}, wall_time_s=rt2["wall_time_s"]),
        "RT-J3": dict(**{"pass": rt3["pass"]}, wall_time_s=rt3["wall_time_s"]),
    }
    overall = all(v["pass"] for v in summaries.values())
    result = dict(summaries)
    result.update(overall_pass=overall, summary_keys=list(summaries), out_dir=str(out_dir),
                  total_wall_time_s=time.perf_counter() - t_all)
    write_json(out_dir / "selfcheck.json", dict(
        overall_pass=overall, sets=summaries,
        note=("self-check of the PRIMARY implementation. TV-J1 compares with specs/testvec_jart.csv; TV-J2/TV-J3/RT-* have no "
              "external reference in this lineage (gate passes only after the cross-code comparison)."),
        total_wall_time_s=result["total_wall_time_s"]))

    # ---- metadata ---------------------------------------------------------------------------
    here = Path(__file__).resolve().parent
    code_files = {
        "partii_models/jart.py": here / "jart.py",
        "partii_models/jart_transients.py": here / "jart_transients.py",
        "partii_models/jart_mpmath.py": here / "jart_mpmath.py",
        "partii_models/gate_jart.py": here / "gate_jart.py",
        "run_gate.py": here.parent / "run_gate.py",
        "tests/test_jart.py": here.parent / "tests" / "test_jart.py",
    }
    meta = dict(
        gate="GATE-JART (inventory.md 2.1)", lineage="primary (Python)", date=date,
        command_line=list(argv), python=sys.version, platform=platform.platform(),
        numpy=np.__version__, scipy=scipy.__version__, mpmath=_mp_version(),
        thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "JULIA_NUM_THREADS")},
        code_sha256={k: sha256_file(p) for k, p in code_files.items() if p.exists()},
        input_sha256={"specs/testvec_jart.csv": sha256_file(spec_csv),
                      "specs/model_jart.md": sha256_file(root / "specs" / "model_jart.md"),
                      "specs/decisions.md": sha256_file(root / "specs" / "decisions.md")},
        constants=dict(e=jart.E_CHARGE, kb=jart.KB, T0=jart.T0, Ndmin_fit=jart.NDMIN_FIT, N_min=jart.N_MIN,
                       N_max=jart.N_MAX, ln_range=jart.LN_RANGE, gamma_guard=jart.GAMMA_GUARD),
        outputs=sorted({p.name for p in out_dir.iterdir()} | {"metadata.json"}),
        overall_pass=overall, total_wall_time_s=result["total_wall_time_s"])
    write_json(out_dir / "metadata.json", meta)
    return result


def _mp_version() -> str:
    try:
        import mpmath
        return mpmath.__version__
    except Exception:  # pragma: no cover
        return "unavailable"
