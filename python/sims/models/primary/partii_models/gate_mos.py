"""GATE-MOS runner for the primary (Python) MOSFET implementation.

Implements the evaluation of inventory.md section 2.2 (GATE-MOS):

* TV-M1  ``specs/testvec_mosfet.csv``            (156 rows, 20 core): channel law
* TV-M2  ``specs/testvec_mosfet_op_linear.csv``  (54 rows): 1T1R KCL, linear memristor
* reference transients: none (the channel law is stateless; transients belong to
  GATE-1T1R), recorded explicitly in ``reference_transients.json``.

Outputs (``data/gates/mos/primary/``): ``tv_m1.csv``, ``tv_m2.csv``,
``tv_m2_tolerance_rerun.json``, ``reference_transients.json``, ``selfcheck.json``,
``metadata.json``.

The JART guards of the other gates (|gamma| < 0.9999, T >= T0, fitted voltage
bands) do not apply here: there is no JART model and no transient in this gate.
The MOSFET-specific guards (finite inputs, K > 0, sign(T) = sign(d), bracketed
root, current-balance residual <= 2e-12 A) are asserted inside ``mosfet.py``.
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

from . import mosfet as mos

#: Acceptance tolerances of inventory.md 2.2 / model_mosfet.md 8.3 (never relaxed).
TOLERANCES = {
    "TV-M1": {
        "T_vs_T_spec_abs_A": 1e-15,
        "T_exact_zero_where_T_spec_is_zero": True,
        "T_vs_T_ngspice_abs_A": 1e-12,
        "T_vs_T_ngspice_rel": 1e-9,
        "T_rel_applies_for_abs_T_ge_A": 1e-9,
        "dTdd_vs_dTdd_spec_abs_S": 1e-12,
        "central_difference_h_V": 1e-4,
        "central_difference_vs_own_slope_abs_S": 1e-9,
        "central_difference_excluded_when": "|d - b| <= h  (stencil [d-h, d+h] reaches the d=b kink), b = Vg - Vth",
    },
    "TV-M2": {
        "d_abs_V": 1e-12,
        "I_abs_A": 1e-15,
    },
}

SOLVER_SETTINGS = {
    "name": "scipy.optimize.brentq",
    "xtol_V": 1e-14,
    "rtol": 4.0 * float(np.finfo(float).eps),   # scipy's minimum allowed value
    "rerun_xtol_V": 1e-15,                       # primary tolerance divided by 10
    "rerun_rtol": 4.0 * float(np.finfo(float).eps),
    "rerun_rtol_note": "rtol is already at scipy's floor (4*eps) and cannot be divided by 10",
    "bisection_halvings": 200,
    "residual_guard_A": mos.RESIDUAL_TOL_A,
}

K = mos.K_NOMINAL
VTH = mos.VTH_NOMINAL


# --------------------------------------------------------------------------
# utilities
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _f(x: str):
    """Parse a CSV float; empty cell -> None (17-digit reprs round-trip exactly)."""
    return float(x) if x != "" else None


def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, (int, str)):
        return str(x)
    return repr(float(x))


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(v) for v in r])


def _summ(values: list[tuple[str, float]]) -> dict:
    """worst value and its row id from ``[(id, value), ...]``."""
    if not values:
        return {"n": 0, "worst": None, "worst_id": None}
    ident, worst = max(values, key=lambda t: t[1])
    return {"n": len(values), "worst": worst, "worst_id": ident}


# --------------------------------------------------------------------------
# TV-M1
# --------------------------------------------------------------------------
def run_tv_m1(rows: list[dict]) -> tuple[list[str], list[list], dict]:
    tol = TOLERANCES["TV-M1"]
    h = tol["central_difference_h_V"]
    header = ["id", "core", "vg_V", "d_V",
              # computed by the primary implementation
              "b_V", "a_V", "w_V", "region_impl", "T_impl_A", "T_reduced_impl_A",
              "dTdd_impl_S", "cd_slope_impl_S", "cd_excluded",
              # comparison columns (cmp_*) against the testvec reference columns
              "cmp_absdiff_T_vs_T_spec_A", "cmp_cutoff_exact_zero",
              "cmp_absdiff_T_vs_T_ngspice_A", "cmp_reldiff_T_vs_T_ngspice",
              "cmp_absdiff_dTdd_vs_spec_S", "cmp_absdiff_cd_vs_own_slope_S",
              "cmp_absdiff_dTdd_vs_ngspice_fd_S", "cmp_region_match",
              "cmp_absdiff_T_reduced_vs_T_A"]
    out: list[list] = []
    acc = {k: [] for k in ("T_spec", "T_ng_abs", "T_ng_rel", "dTdd_spec", "cd", "dTdd_ng_fd", "reduced")}
    n_zero_checked = n_zero_fail = n_region_mismatch = 0
    region_mismatch_ids: list[str] = []
    cd_excluded_ids: list[str] = []
    for r in rows:
        vg, d = float(r["vg_V"]), float(r["d_V"])
        T = mos.channel_current(vg, d, K, VTH)
        Ts = mos.channel_current_scalar(vg, d, K, VTH)
        assert T == Ts, f"scalar/array mismatch id {r['id']}"
        Tred = mos.channel_current_reduced(vg, d, K, VTH)
        slope = mos.channel_slope(vg, d, K, VTH)
        reg = mos.region(vg, d, VTH)
        b = vg - VTH
        a = vg - VTH - min(d, 0.0)
        w = abs(d)
        excluded = abs(d - b) <= h
        cd = (mos.channel_current(vg, d + h, K, VTH) - mos.channel_current(vg, d - h, K, VTH)) / (2.0 * h)
        ident = r["id"]
        T_spec, T_ng = float(r["T_spec_A"]), float(r["T_ngspice_A"])
        dT_spec = float(r["dTdd_spec_S"])
        dT_ng_fd = _f(r["dTdd_ngspice_fd_S"])
        e_spec = abs(T - T_spec)
        e_ng = abs(T - T_ng)
        rel_ng = abs(T - T_ng) / abs(T_ng) if abs(T_ng) >= tol["T_rel_applies_for_abs_T_ge_A"] else None
        e_sl = abs(slope - dT_spec)
        e_cd = None if excluded else abs(cd - slope)
        e_ng_fd = None if dT_ng_fd is None else abs(slope - dT_ng_fd)
        zero_ok = None
        if T_spec == 0.0:
            n_zero_checked += 1
            zero_ok = (T == 0.0)
            n_zero_fail += (not zero_ok)
        reg_ok = (reg == r["region"])
        if not reg_ok:
            n_region_mismatch += 1
            region_mismatch_ids.append(ident)
        e_red = abs(Tred - T)
        if excluded:
            cd_excluded_ids.append(ident)
        acc["T_spec"].append((ident, e_spec))
        acc["T_ng_abs"].append((ident, e_ng))
        if rel_ng is not None:
            acc["T_ng_rel"].append((ident, rel_ng))
        acc["dTdd_spec"].append((ident, e_sl))
        if e_cd is not None:
            acc["cd"].append((ident, e_cd))
        if e_ng_fd is not None:
            acc["dTdd_ng_fd"].append((ident, e_ng_fd))
        acc["reduced"].append((ident, e_red))
        out.append([ident, r["core"], r["vg_V"], r["d_V"],
                    b, a, w, reg, T, Tred, slope, cd, excluded,
                    e_spec, zero_ok, e_ng, rel_ng, e_sl, e_cd, e_ng_fd, reg_ok, e_red])
    summary = {
        "n_rows": len(rows),
        "n_core_rows": sum(1 for r in rows if r["core"] == "1"),
        "T_vs_T_spec": dict(_summ(acc["T_spec"]), tol=tol["T_vs_T_spec_abs_A"],
                            n_fail=sum(v > tol["T_vs_T_spec_abs_A"] for _, v in acc["T_spec"])),
        "T_exact_zero_in_cutoff": {"n": n_zero_checked, "n_fail": n_zero_fail},
        "T_vs_T_ngspice_abs": dict(_summ(acc["T_ng_abs"]), tol=tol["T_vs_T_ngspice_abs_A"],
                                   n_fail=sum(v > tol["T_vs_T_ngspice_abs_A"] for _, v in acc["T_ng_abs"])),
        "T_vs_T_ngspice_rel_for_abs_T_ge_1nA": dict(_summ(acc["T_ng_rel"]), tol=tol["T_vs_T_ngspice_rel"],
                                                    n_fail=sum(v > tol["T_vs_T_ngspice_rel"] for _, v in acc["T_ng_rel"])),
        "dTdd_vs_dTdd_spec": dict(_summ(acc["dTdd_spec"]), tol=tol["dTdd_vs_dTdd_spec_abs_S"],
                                  n_fail=sum(v > tol["dTdd_vs_dTdd_spec_abs_S"] for _, v in acc["dTdd_spec"])),
        "central_difference_vs_own_slope": dict(
            _summ(acc["cd"]), tol=tol["central_difference_vs_own_slope_abs_S"],
            n_fail=sum(v > tol["central_difference_vs_own_slope_abs_S"] for _, v in acc["cd"]),
            n_excluded=len(cd_excluded_ids), excluded_ids=cd_excluded_ids,
            rule=tol["central_difference_excluded_when"]),
        "dTdd_vs_ngspice_fd_informational": dict(_summ(acc["dTdd_ng_fd"])),
        "T_reduced_vs_T_informational": _summ(acc["reduced"]),
        "region_label_mismatches_informational": {"n": n_region_mismatch, "ids": region_mismatch_ids},
    }
    summary["pass"] = (summary["T_vs_T_spec"]["n_fail"] == 0 and n_zero_fail == 0
                       and summary["T_vs_T_ngspice_abs"]["n_fail"] == 0
                       and summary["T_vs_T_ngspice_rel_for_abs_T_ge_1nA"]["n_fail"] == 0
                       and summary["dTdd_vs_dTdd_spec"]["n_fail"] == 0
                       and summary["central_difference_vs_own_slope"]["n_fail"] == 0)
    return header, out, summary


# --------------------------------------------------------------------------
# TV-M2
# --------------------------------------------------------------------------
def solve_rows_m2(rows: list[dict], xtol: float, rtol: float) -> list[dict]:
    """Solve every TV-M2 row with Brent at the given tolerances."""
    res = []
    for r in rows:
        U, Rm, vg = float(r["U_V"]), float(r["Rm_ohm"]), float(r["vg_V"])
        op = mos.solve_operating_point(U, vg, mos.linear_memristor(Rm), K, VTH,
                                       xtol=xtol, rtol=rtol)
        res.append({"row": r, "op": op, "U": U, "Rm": Rm, "vg": vg})
    return res


def run_tv_m2(rows: list[dict]) -> tuple[list[str], list[list], dict, dict]:
    tol = TOLERANCES["TV-M2"]
    t0 = time.perf_counter()
    base = solve_rows_m2(rows, SOLVER_SETTINGS["xtol_V"], SOLVER_SETTINGS["rtol"])
    wall_base = time.perf_counter() - t0
    t0 = time.perf_counter()
    rerun = solve_rows_m2(rows, SOLVER_SETTINGS["rerun_xtol_V"], SOLVER_SETTINGS["rerun_rtol"])
    wall_rerun = time.perf_counter() - t0
    header = ["id", "U_V", "Rm_ohm", "vg_V",
              "d_impl_V", "vm_impl_V", "I_impl_A", "T_at_d_impl_A", "residual_impl_A",
              "region_impl", "brent_iterations", "d_bisect200_impl_V", "d_closed_form_impl_V",
              "cmp_absdiff_d_vs_d_bisect_V", "cmp_absdiff_I_vs_current_A",
              "cmp_absdiff_d_vs_d_ngspice_V", "cmp_region_match",
              "cmp_absdiff_d_vs_own_bisect_V", "cmp_absdiff_d_vs_own_closed_form_V"]
    out: list[list] = []
    acc = {k: [] for k in ("d", "I", "d_ng", "bis", "cf", "I_ng")}
    region_mismatch_ids: list[str] = []
    for item in base:
        r, op = item["row"], item["op"]
        U, Rm, vg = item["U"], item["Rm"], item["vg"]
        bis = mos.solve_operating_point_bisection(U, vg, mos.linear_memristor(Rm), K, VTH,
                                                  n_halvings=SOLVER_SETTINGS["bisection_halvings"])
        cf = mos.linear_surrogate_closed_form(U, Rm, vg, K, VTH)
        ident = r["id"]
        e_d = abs(op.d_V - float(r["d_bisect_V"]))
        e_I = abs(op.I_A - float(r["current_A"]))
        d_ng = _f(r["d_ngspice_V"])
        e_dng = None if d_ng is None else abs(op.d_V - d_ng)
        reg_ok = (op.region == r["region"])
        if not reg_ok:
            region_mismatch_ids.append(ident)
        e_bis = abs(op.d_V - bis.d_V)
        e_cf = abs(op.d_V - cf)
        acc["d"].append((ident, e_d))
        acc["I"].append((ident, e_I))
        if e_dng is not None:
            acc["d_ng"].append((ident, e_dng))
        acc["bis"].append((ident, e_bis))
        acc["cf"].append((ident, e_cf))
        out.append([ident, r["U_V"], r["Rm_ohm"], r["vg_V"],
                    op.d_V, op.vm_V, op.I_A, op.T_A, op.residual_A, op.region, op.n_iter,
                    bis.d_V, cf, e_d, e_I, e_dng, reg_ok, e_bis, e_cf])
    dd = [abs(a["op"].d_V - b["op"].d_V) for a, b in zip(base, rerun)]
    dI = [abs(a["op"].I_A - b["op"].I_A) for a, b in zip(base, rerun)]
    summary = {
        "n_rows": len(rows),
        "d_vs_d_bisect_ref": dict(_summ(acc["d"]), tol=tol["d_abs_V"],
                                  n_fail=sum(v > tol["d_abs_V"] for _, v in acc["d"])),
        "I_vs_current_ref": dict(_summ(acc["I"]), tol=tol["I_abs_A"],
                                 n_fail=sum(v > tol["I_abs_A"] for _, v in acc["I"])),
        "d_vs_d_ngspice_informational": _summ(acc["d_ng"]),
        "brent_vs_own_bisection200_informational": _summ(acc["bis"]),
        "brent_vs_own_closed_form_informational": _summ(acc["cf"]),
        "max_abs_residual_A": max(abs(it["op"].residual_A) for it in base),
        "region_label_mismatches_informational": {"n": len(region_mismatch_ids), "ids": region_mismatch_ids},
        "wall_time_s": wall_base,
    }
    summary["pass"] = (summary["d_vs_d_bisect_ref"]["n_fail"] == 0
                       and summary["I_vs_current_ref"]["n_fail"] == 0)
    rerun_json = {
        "gate": "GATE-MOS", "set": "TV-M2", "solver": SOLVER_SETTINGS["name"],
        "primary": {"xtol_V": SOLVER_SETTINGS["xtol_V"], "rtol": SOLVER_SETTINGS["rtol"],
                    "wall_time_s": wall_base},
        "rerun_tolerances_divided_by_10": {"xtol_V": SOLVER_SETTINGS["rerun_xtol_V"],
                                           "rtol": SOLVER_SETTINGS["rerun_rtol"],
                                           "rtol_note": SOLVER_SETTINGS["rerun_rtol_note"],
                                           "wall_time_s": wall_rerun},
        "n_rows": len(rows),
        "max_abs_change_d_V": max(dd), "row_of_max_change_d": rows[int(np.argmax(dd))]["id"],
        "max_abs_change_I_A": max(dI), "row_of_max_change_I": rows[int(np.argmax(dI))]["id"],
        "n_rows_with_changed_d": int(sum(1 for v in dd if v != 0.0)),
        "change_within_acceptance_tolerance": bool(max(dd) <= tol["d_abs_V"] and max(dI) <= tol["I_abs_A"]),
        "note": "The T(Vg,d) channel law has no numerical tolerance parameters; only the TV-M2 root finder does.",
    }
    return header, out, summary, rerun_json


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    """Run GATE-MOS (primary) and write all outputs below ``out_dir``."""
    root, out_dir = root.resolve(), out_dir.resolve()
    if root not in out_dir.parents and out_dir != root:
        raise RuntimeError(f"refusing to write outside {root}: {out_dir}")
    specs = root / "specs"
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = {
        "model_mosfet.md": specs / "model_mosfet.md",
        "testvec_mosfet.csv": specs / "testvec_mosfet.csv",
        "testvec_mosfet_op_linear.csv": specs / "testvec_mosfet_op_linear.csv",
        "decisions.md": specs / "decisions.md",
    }
    rows1 = read_csv(inputs["testvec_mosfet.csv"])
    rows2 = read_csv(inputs["testvec_mosfet_op_linear.csv"])

    t0 = time.perf_counter()
    h1, out1, s1 = run_tv_m1(rows1)
    s1["wall_time_s"] = time.perf_counter() - t0
    write_csv(out_dir / "tv_m1.csv", h1, out1)

    h2, out2, s2, rerun = run_tv_m2(rows2)
    write_csv(out_dir / "tv_m2.csv", h2, out2)
    (out_dir / "tv_m2_tolerance_rerun.json").write_text(json.dumps(rerun, indent=2) + "\n")

    transients = {
        "gate": "GATE-MOS",
        "reference_transients": [],
        "reason": "inventory.md 2.2: 'none; the channel law is stateless; transients are tested in GATE-1T1R'.",
        "solver": None,
    }
    (out_dir / "reference_transients.json").write_text(json.dumps(transients, indent=2) + "\n")

    selfcheck = {
        "gate": "GATE-MOS", "lineage": "primary",
        "note": "Self-check against the testvec acceptance columns with the declared tolerances; "
                "nothing was tuned. cmp_* columns of the CSV files hold the per-row differences.",
        "tolerances": TOLERANCES, "solver_settings": SOLVER_SETTINGS,
        "TV-M1": s1, "TV-M2": s2,
        "reference_transients": "none for this gate",
        "overall_pass": bool(s1["pass"] and s2["pass"]),
    }
    (out_dir / "selfcheck.json").write_text(json.dumps(selfcheck, indent=2) + "\n")

    code_files = {
        "partii_models/__init__.py": root / "models/primary/partii_models/__init__.py",
        "partii_models/mosfet.py": root / "models/primary/partii_models/mosfet.py",
        "partii_models/gate_mos.py": root / "models/primary/partii_models/gate_mos.py",
        "run_gate.py": root / "models/primary/run_gate.py",
        "tests/test_mosfet.py": root / "models/primary/tests/test_mosfet.py",
    }
    meta = {
        "gate": "GATE-MOS", "lineage": "primary", "language": "python",
        "date": date,
        "command_line": argv,
        "code_sha256": {k: sha256_file(p) for k, p in code_files.items() if p.exists()},
        "input_sha256": {k: sha256_file(p) for k, p in inputs.items()},
        "input_notes": {"model_mosfet.md": "inventory.md section 0 lists this file as 636 lines, sha256 prefix "
                                            "e231c59a7a796b27; the file read for this run has the hash above "
                                            "(spec edited after the inventory was built)"},
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "platform": platform.platform()},
        "environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "JULIA_NUM_THREADS")},
        "nice_level": os.nice(0),
        "parameters": {"K_A_per_V2": K, "Vth_V": VTH},
        "tolerances": TOLERANCES,
        "solver": SOLVER_SETTINGS,
        "wall_time_s": {"TV-M1": s1["wall_time_s"], "TV-M2": s2["wall_time_s"],
                        "TV-M2_rerun_tolerances_div10": rerun["rerun_tolerances_divided_by_10"]["wall_time_s"]},
        "guards": {"asserted_in_mosfet.py": ["finite Vg, d, U", "K > 0", "sign(T) == sign(d)",
                                             "root bracketed on [min(0,U), max(0,U)]",
                                             "current-balance residual <= 2e-12 A"],
                   "not_applicable": ["JART |gamma|<0.9999", "JART T>=T0", "JART voltage-band log "
                                      "(no JART model and no transient in GATE-MOS)"]},
        "outputs": ["tv_m1.csv", "tv_m2.csv", "tv_m2_tolerance_rerun.json",
                    "reference_transients.json", "selfcheck.json", "metadata.json"],
        "overall_pass": selfcheck["overall_pass"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return selfcheck
