"""RB0 = GATE-WL-SI, primary lineage (Python float64): Du's SI map against the mpmath vectors.

Implements the A08.3b Text block (``verify/amendments/A08_box5.md``; the new spec section 7.1a) for the primary
code:

* vectors   ``specs/testvec_weilu_du2017_si.csv`` (84 function-level rows, groups S1-S7, mpmath 40 digits)
* model     ``partii_models/weilu_si.py`` (WL-D17-SI, readings A08 DR4a, DR4b, DR4d, DR4g)
* acceptance (frozen, A08 DR12, as printed in the A08.3b Text):
    - every value row: rel <= 1e-12, or abs <= 1e-15 where the reference is 0;
    - every row whose ``expect`` is ``si_input_error`` (S7, and the S2 3c > 1 rows): reported as
      ``si_input_error``, with no number.

Only the input columns of the vector file are read for the computation (w, w0, w_s, V_V, t_p_s, T_s, t_r_s,
V_r_V, and Delta_s for S4).  ``value`` is read only by the comparison step; ``check_value`` and
``unguarded_value`` are never read.  For S5 the primary uses Delta = T - t_w (A08 DR4b) and only checks that the
file's Delta_s column agrees with it.

Outputs (below ``out_dir``): ``rb0_rows.csv``, ``rb0_summary.json``, ``config.json``, ``metadata.json``.
Run from ``PartII_sims/models/primary``::

    nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 \\
        python3 -m partii_models.gate_wl_si --date 2026-11-26
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import mpmath as mp

from . import weilu_si as S

#: A08.3b acceptance (A08 DR12), as printed in the Text block; never relaxed, nothing tuned
TOLERANCES = {
    "value_rows": {"rel": 1e-12, "abs_where_reference_is_zero": 1e-15},
    "si_input_error_rows": "status must be si_input_error and no number is returned",
    "source": "verify/amendments/A08_box5.md, A08.3b Text, 'Acceptance (frozen, A08 DR12)'",
}

#: A08.3b row design: group -> number of rows in the vector file
EXPECTED_GROUP_COUNTS = {"S1_R": 6, "S2_c": 6, "S3_write": 6, "S4_relax": 27, "S5_map": 30, "S6_read": 6,
                         "S7_error": 3}
EXPECTED_ROWS = 84
INPUT_COLUMNS = ("w", "w0", "w_s", "V_V", "t_p_s", "Delta_s", "T_s", "t_r_s", "V_r_V")

#: self-check only (not acceptance): analytic P_T' against a 4th-order central difference within this code
FD_STEP = 1e-5
FD_REL = 1e-6

mp.mp.dps = 50


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(s: str):
    return float(s) if s != "" else None


def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, (int, str)):
        return str(x)
    if isinstance(x, mp.mpf):
        return mp.nstr(x, 6)
    return repr(float(x))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")


# ---------------------------------------------------------------------------
# per-row evaluation (inputs only)
# ---------------------------------------------------------------------------
def compute_row(r: dict) -> dict:
    """Evaluate one vector row from its input columns.  Returns status, value and the inputs used."""
    g, q = r["group"], r["quantity"]
    x = {k: _num(r[k]) for k in INPUT_COLUMNS}
    used: dict = {}
    if g == "S1_R" and q == "R":
        used = {"w": x["w"]}
        fn = lambda: S.window_R(x["w"])                                        # noqa: E731
    elif g == "S2_c" and q in ("c", "3c"):
        used = {"V_p": x["V_V"], "t_p": x["t_p_s"]}
        f = S.write_factor_c if q == "c" else S.three_c
        fn = lambda: f(x["V_V"], x["t_p_s"])                                   # noqa: E731
    elif g in ("S3_write", "S7_error") and q == "w_plus":
        used = {"w": x["w"], "V_p": x["V_V"], "t_p": x["t_p_s"]}
        fn = lambda: S.write_step(x["w"], x["V_V"], x["t_p_s"])                # noqa: E731
    elif g == "S4_relax" and q == "w_relax":
        used = {"w0": x["w0"], "Delta": x["Delta_s"]}
        fn = lambda: S.relax(x["w0"], x["Delta_s"])                            # noqa: E731
    elif g == "S5_map" and q in ("P_T", "dP_T_dw"):
        d_used = S.period_delta_after_write(x["T_s"], x["t_p_s"])            # A08 DR4b: Delta = T - t_w
        used = {"w": x["w"], "V_p": x["V_V"], "t_w": x["t_p_s"], "T": x["T_s"], "Delta_used": d_used,
                "Delta_file": x["Delta_s"],
                "Delta_agrees_rel": abs(d_used - x["Delta_s"]) / x["Delta_s"]}
        f = S.period_map if q == "P_T" else S.period_map_slope
        fn = lambda: f(x["w"], x["T_s"], x["V_V"], x["t_p_s"])                 # noqa: E731
    elif g == "S6_read" and q == "I_frozen":
        used = {"w_s": x["w_s"], "V_r": x["V_r_V"]}
        fn = lambda: S.read_frozen(x["w_s"], x["V_r_V"])                       # noqa: E731
    elif g == "S6_read" and q == "I_bar":
        used = {"w_s": x["w_s"], "V_r": x["V_r_V"], "t_r": x["t_r_s"],
                "wbar": S.read_window_state(x["w_s"], x["t_r_s"])}
        fn = lambda: S.read_window_average(x["w_s"], x["V_r_V"], x["t_r_s"])   # noqa: E731
    else:
        return {"status": "unknown_row_type", "value": None, "reason": f"{g}/{q}", "used": used}
    try:
        v = fn()
    except S.SIInputError as e:
        return {"status": S.SI_INPUT_ERROR, "value": None, "reason": e.reason, "used": used}
    except Exception as e:                                   # kept as a failure, never hidden
        return {"status": f"exception:{type(e).__name__}", "value": None, "reason": str(e), "used": used}
    return {"status": "ok", "value": float(v), "reason": "", "used": used}


def judge_row(r: dict, res: dict) -> dict:
    """Comparison step: the A08 DR12 rule, error computed in mpmath (50 digits) against the 40-digit reference."""
    expect = r["expect"]
    if expect == S.SI_INPUT_ERROR:
        ok = res["status"] == S.SI_INPUT_ERROR and res["value"] is None
        return {"tol_kind": "status", "tol": S.SI_INPUT_ERROR, "abs_err": None, "rel_err": None, "pass": ok}
    assert expect == "value", f"unknown expect {expect!r} in row {r['id']}"
    if res["status"] != "ok":
        return {"tol_kind": "rel_or_abs0", "tol": None, "abs_err": None, "rel_err": None, "pass": False}
    ref = mp.mpf(r["value"])
    err = abs(mp.mpf(res["value"]) - ref)                    # mp.mpf(float) is exact
    if ref == 0:
        tol = TOLERANCES["value_rows"]["abs_where_reference_is_zero"]
        return {"tol_kind": "abs (reference 0)", "tol": tol, "abs_err": err, "rel_err": None,
                "pass": bool(err <= tol)}
    rel = err / abs(ref)
    tol = TOLERANCES["value_rows"]["rel"]
    return {"tol_kind": "rel", "tol": tol, "abs_err": err, "rel_err": rel, "pass": bool(rel <= tol)}


def fd_selfcheck(r: dict) -> dict | None:
    """Self-check (not acceptance): analytic P_T' against a central difference of P_T inside this code."""
    if r["group"] != "S5_map" or r["quantity"] != "dP_T_dw":
        return None
    w, T, V, tw, h = float(r["w"]), float(r["T_s"]), float(r["V_V"]), float(r["t_p_s"]), FD_STEP
    P = lambda u: S.period_map(u, T, V, tw)                   # noqa: E731
    if w - 2 * h >= 0.0 and w + 2 * h <= 1.0:
        fd, kind = (-P(w + 2 * h) + 8 * P(w + h) - 8 * P(w - h) + P(w - 2 * h)) / (12 * h), "central4"
    elif w + 4 * h > 1.0:                                     # one-sided (backward, 4th order) at w = 1
        fd = (25 * P(w) - 48 * P(w - h) + 36 * P(w - 2 * h) - 16 * P(w - 3 * h) + 3 * P(w - 4 * h)) / (12 * h)
        kind = "backward4"
    else:
        fd = (-25 * P(w) + 48 * P(w + h) - 36 * P(w + 2 * h) + 16 * P(w + 3 * h) - 3 * P(w + 4 * h)) / (12 * h)
        kind = "forward4"
    an = S.period_map_slope(w, T, V, tw)
    rel = abs(an - fd) / abs(an)
    return {"id": r["id"], "stencil": kind, "h": h, "analytic": an, "fd": fd, "rel": rel, "pass": rel <= FD_REL}


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------
ROW_HEADER = ["id", "group", "quantity", "w", "w0", "w_s", "V_V", "t_p_s", "Delta_s_used", "T_s", "t_r_s",
              "V_r_V", "expect", "status", "error_reason", "primary_value", "reference_value", "abs_err",
              "rel_err", "tol_kind", "tol", "pass"]


def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    root, out_dir = root.resolve(), out_dir.resolve()
    if root not in out_dir.parents:
        raise RuntimeError(f"refusing to write outside {root}: {out_dir}")
    specs = root / "specs"
    vec_path = specs / "testvec_weilu_du2017_si.csv"
    tol_file = root / "verify" / "box5_tolerances.json"
    tol_file_state = {"path": "verify/box5_tolerances.json",
                      "checked_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                      "exists": tol_file.exists()}
    if tol_file.exists():                                     # hashed for lineage only; its content is not read
        tol_file_state["sha256"] = sha256_file(tol_file)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(vec_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    counts = {}
    for r in rows:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
        assert r["convention"] == S.MODEL_LABEL, f"row {r['id']} convention {r['convention']!r}"
    assert len(rows) == EXPECTED_ROWS, f"{len(rows)} rows, expected {EXPECTED_ROWS}"
    assert counts == EXPECTED_GROUP_COUNTS, f"group counts {counts} != {EXPECTED_GROUP_COUNTS}"

    t0 = time.perf_counter()
    results = [compute_row(r) for r in rows]
    wall_compute = time.perf_counter() - t0
    judged = [judge_row(r, res) for r, res in zip(rows, results)]
    fd = [c for c in (fd_selfcheck(r) for r in rows) if c is not None]
    wall_total = time.perf_counter() - t0

    out_rows = []
    for r, res, j in zip(rows, results, judged):
        u = res["used"]
        out_rows.append([r["id"], r["group"], r["quantity"], r["w"], r["w0"], r["w_s"], r["V_V"], r["t_p_s"],
                         u.get("Delta_used", u.get("Delta")), r["T_s"], r["t_r_s"], r["V_r_V"], r["expect"],
                         res["status"], res["reason"], res["value"],
                         r["value"] if r["expect"] == "value" else "", j["abs_err"], j["rel_err"], j["tol_kind"],
                         j["tol"], j["pass"]])
    with open(out_dir / "rb0_rows.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(ROW_HEADER)
        for row in out_rows:
            w.writerow([_fmt(v) for v in row])

    per_group = {}
    for r, res, j in zip(rows, results, judged):
        gsum = per_group.setdefault(r["group"], {"n_rows": 0, "n_pass": 0, "max_rel_err": 0.0,
                                                 "max_abs_err_at_zero_ref": 0.0, "n_si_input_error": 0})
        gsum["n_rows"] += 1
        gsum["n_pass"] += int(j["pass"])
        if j["rel_err"] is not None:
            gsum["max_rel_err"] = max(gsum["max_rel_err"], float(j["rel_err"]))
        elif j["abs_err"] is not None:
            gsum["max_abs_err_at_zero_ref"] = max(gsum["max_abs_err_at_zero_ref"], float(j["abs_err"]))
        gsum["n_si_input_error"] += int(res["status"] == S.SI_INPUT_ERROR)
    for gsum in per_group.values():
        gsum["pass"] = gsum["n_pass"] == gsum["n_rows"]
    delta_agree = [res["used"]["Delta_agrees_rel"] for r, res in zip(rows, results) if r["group"] == "S5_map"]
    overall = all(j["pass"] for j in judged)
    summary = {
        "run": "RB0", "gate": "GATE-WL-SI", "lineage": "primary", "model_label": S.MODEL_LABEL,
        "overall_pass": overall, "n_rows": len(rows), "n_pass": sum(int(j["pass"]) for j in judged),
        "per_group": per_group,
        "per_row": {r["id"]: ("PASS" if j["pass"] else "FAIL") for r, j in zip(rows, judged)},
        "tolerances": TOLERANCES,
        "s5_delta_check": {"rule": "primary uses Delta = T - t_w (A08 DR4b); the file's Delta_s column is only "
                                   "compared with it", "max_rel_difference": max(delta_agree),
                           "agree_rel_1e-12": max(delta_agree) <= 1e-12},
        "self_checks_not_acceptance": {
            "fd_slope": {"rule": f"analytic P_T' vs 4th-order finite difference, h = {FD_STEP}, rel <= {FD_REL}",
                         "n": len(fd), "pass": all(c["pass"] for c in fd),
                         "max_rel": max(c["rel"] for c in fd), "rows": fd}},
        "wall_time_s": {"compute_84_rows": wall_compute, "compute_judge_selfcheck": wall_total},
    }
    write_json(out_dir / "rb0_summary.json", summary)

    config = {
        "run": "RB0", "gate": "GATE-WL-SI (A08.3b, new spec section 7.1a)", "lineage": "primary",
        "model_label": S.MODEL_LABEL,
        "model_description": "Du 2017 SI map (SI Eqs. 3-5, SI-R) with Du's SI Table 1 values; bare node; "
                             "function-level rows only (no fixed point, train or pattern)",
        "a08_readings_used": {k: S.READINGS[k] for k in ("DR4a", "DR4b", "DR4d", "DR4g")},
        "a08_readings_used_via_vector_inputs": {
            "DR4c": "T = 1/rate (2, 10, 50 ms) enters through the T_s column of S5; S4 Delta values come from "
                    "the Delta_s column"},
        "parameters": vars(S.DU_SI),
        "protocol_constants_in_module": vars(S.OP_A),
        "status_codes": ["ok", S.SI_INPUT_ERROR],
        "input_domain_assertions": S.GUARDS,
        "tolerances": TOLERANCES,
        "tolerance_file_at_run_time": tol_file_state,
        "comparison_arithmetic": "mpmath 50 digits; float64 outputs converted exactly",
        "columns_read_for_computation": list(INPUT_COLUMNS) + ["group", "quantity"],
        "columns_read_for_comparison_only": ["value", "expect"],
        "columns_never_read": ["check_value", "unguarded_value", "rel_diff", "ref_method", "check_method"],
    }
    write_json(out_dir / "config.json", config)

    here = Path(__file__).resolve()
    code_files = {
        "partii_models/weilu_si.py": here.parent / "weilu_si.py",
        "partii_models/gate_wl_si.py": here,
        "tests/test_weilu_si.py": here.parents[1] / "tests" / "test_weilu_si.py",
    }
    inputs = {
        "testvec_weilu_du2017_si.csv": vec_path,
        "model_weilu_du2017.md": specs / "model_weilu_du2017.md",
        "newspec_box5.md": specs / "newspec_box5.md",
        "A08_box5.md": root / "verify" / "amendments" / "A08_box5.md",
        "A08_runlist.md": root / "verify" / "amendments" / "A08_runlist.md",
    }
    meta = {
        "run": "RB0", "gate": "GATE-WL-SI", "lineage": "primary", "language": "python", "date": date,
        "started_utc": tol_file_state["checked_at_utc"],
        "command_line": argv,
        "code_sha256": {k: sha256_file(p) for k, p in code_files.items() if p.exists()},
        "input_sha256": {k: sha256_file(p) for k, p in inputs.items()},
        "input_notes": {
            "newspec_box5.md": ("A08 notes present in this file at run time ('[A08' found)"
                                if "[A08" in inputs["newspec_box5.md"].read_text() else
                                "A08 Text blocks not yet applied to this file at run time (no '[A08' note found); "
                                "the primary applies them from the amendment"),
            "A08_box5.md": "only the Text blocks were used (A08.3b, A08.7, A08.8, A08.9, A08.12, A08.23, A08.28 "
                           "and others read for context)"},
        "versions": {"python": sys.version, "mpmath": mp.__version__, "platform": platform.platform()},
        "environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "JULIA_NUM_THREADS")},
        "nice_level": os.nice(0),
        "tolerance_file_at_run_time": tol_file_state,
        "wall_time_s": summary["wall_time_s"],
        "outputs": ["rb0_rows.csv", "rb0_summary.json", "config.json", "metadata.json"],
        "overall_pass": overall,
    }
    meta["output_sha256"] = {k: sha256_file(out_dir / k) for k in ("rb0_rows.csv", "rb0_summary.json",
                                                                    "config.json")}
    write_json(out_dir / "metadata.json", meta)
    return summary


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    root = Path(__file__).resolve().parents[3]               # PartII_sims/
    ap = argparse.ArgumentParser(description="RB0 = GATE-WL-SI, primary lineage")
    ap.add_argument("--out-dir", type=Path, default=root / "data" / "b5" / "rb0_primary")
    ap.add_argument("--date", default="unknown")
    a = ap.parse_args(argv[1:])
    s = run(root, a.out_dir, a.date, argv)
    for g, gs in s["per_group"].items():
        print(f"{g}: {gs['n_pass']}/{gs['n_rows']} pass  max_rel={gs['max_rel_err']:.3e}  "
              f"si_input_error={gs['n_si_input_error']}")
    print(json.dumps({"overall_pass": s["overall_pass"], "n_pass": s["n_pass"], "n_rows": s["n_rows"],
                      "out_dir": str(a.out_dir)}))
    return 0 if s["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
