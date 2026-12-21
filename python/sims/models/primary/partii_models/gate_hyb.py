"""GATE-HYB runner for the primary (Python) B10 hybrid-circuit implementation (inventory.md §2.8), under Amendment A01.

Amendment A01 (verify/amendments/A01_arithmetic_and_declarations.md), applied explicitly
  A01.1  every circuit-level JART evaluation uses the expm1 form of (C1): ``use_expm1=True`` is passed at every JART call
         site (hybrid_circuits.JART_USE_EXPM1); the literal form is evaluated only as a reported diagnostic column.
  A01.2  within-code exact identities are judged in this lineage's extended-precision route (mpmath, 50 digits).  The three
         binding within-code checks of GATE-HYB (TV-H1.residual = the bracketed-Newton solver tolerance, TV-H1.passivity =
         a sign predicate, TV-H1.jacobian_fd = governed by A01.3) are not exact identities whose tolerance sits below the
         float64 floor, so their binding reading stays float64.  To remove any doubt, residual and passivity are ALSO
         evaluated in the 50-digit route on every binding current row and the verdict of that reading is reported next to
         the float64 one (``A01_2_extended_precision_reading``).  The float64-vs-50-digit current difference is written per
         row as the measured determinacy band (report only).
  A01.3  TV-H1.jacobian_fd uses the central difference with h = 1e-4 V (v_C) and 1e-4 K (T), Forms A and B.
  A01.4  T grid {300, 400, 600, 800, 1000, 1069, 1071, 1200, 1500, 2000} K for the C-1S1R current (with the row grid) and
         the C-HN|x Jacobian (C = 100 pF, Forms A and B).
  A01.5  JART rate out-of-range policy ``oor="legacy_zero"`` passed explicitly (hybrid_circuits.JART_OOR).

Vector set
  TV-H1  C-HN branch current i_J and C-1S1R series current; passivity sign; C-HN|x Jacobian (analytic vs A01.3 FD).
         Acceptance (verify/hyb_tolerances.json): residual <= 1e-15 A + 1e-12|i| (newspec_b10_hybrid.md §3.2); i rel
         <= 1e-12 between codes (comparison step, not checkable here); analytic vs finite-difference Jacobian rel <= 1e-6.
         Binding grid = the GATE-HYB row grid as frozen in verify/hyb_tolerances.json (vector_sets[TV-H1].grid; checked
         at run time): C-HN sigma x V_s x R_s x x x v_C = 72 rows; C-1S1R sigma x V_s x R_s x x x T(A01.4) = 240 rows;
         Jacobian form(A, B) x sigma x V_s x R_s x x x C(100 pF) x v_C x T(A01.4) = 1440 rows.  Supplementary (report only,
         wider coverage, not binding): the primary's pre-A01 native C-HN grid and its native C-1S1R axes with the A01.4 T
         grid.  ``run_gate.py hyb --only tv --grid-file FILE`` evaluates any other key grid.
Reference transient
  RT-H1  frozen C-HN|x at the first oscillating P2 pilot point (sigma = -1, x = 0.5, C = 100 pF), two ICs of P2;
         period rel 1e-4, <x_dot> rel 1e-2, v_C extrema abs 1e-4 V (newspec_b10_hybrid.md §8).  Selection rule
         (stated so that the other lineage can reproduce it independently): walk the P2 pilot grid of
         newspec_b10_hybrid.md §5 P2 at sigma = -1, x = 0.5, C = 100 pF in its listed order, V_s in
         (1.5, 1.7, 1.8, 1.9) V (outer, ascending) and R_s in (0, 1000) Ohm (inner, ascending); for each point
         compute the P1 equilibria (NbO2-PW) and integrate C-HN|x from IC-rest; the first point whose run reaches
         a spiking limit cycle (>= 6 T_C upcrossings with the last three periods equal to rel 1e-3) is selected.

Sub-commands (``--only``), each below the 5-minute laptop limit:
  tv          TV-H1 (binding row grid + supplements, A01.2 50-digit route, monotonicity/passivity scan)
  rth1_scan   RT-H1 selection scan (P1 at the 8 pilot points + coarse P2 classification)
  rth1_rest   RT-H1 from IC-rest (Radau production + tolerances / 10; scipy BDF internal cross-check)
  rth1_hot    RT-H1 from IC-hot  (Radau production + tolerances / 10; scipy BDF internal cross-check)
  all         everything above in order
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy

from . import hybrid_circuits as cc   # the one B10 circuit module of this lineage (circuits.py belongs to GATE-NODE)
from . import jart
from . import jart_mpmath as jm
from . import nbo2 as nb

#: Acceptance tolerances copied from verify/hyb_tolerances.json (frozen; never relaxed).
TOLERANCES = {
    "TV-H1": {"residual": "|res| <= 1e-15 A + 1e-12 |i| (newspec_b10_hybrid.md §3.2), R_s > 0 rows (solver tolerance)",
              "i_rel_between_codes": 1e-12, "jacobian_analytic_vs_fd_rel": 1e-6,
              "jacobian_fd_scheme": cc.FD_SCHEME,
              "passivity": "sign(i_ab) = sign(u) (newspec_b10_hybrid.md §2.2.3, §5 P1)",
              "source": "verify/hyb_tolerances.json (TV-H1); A01.3 for the FD scheme"},
    "RT-H1": {"period_rel": 1e-4, "xdot_mean_rel": 1e-2, "v_C_extrema_abs_V": 1e-4,
              "source": "verify/hyb_tolerances.json (RT-H1); newspec_b10_hybrid.md §8 (P2 row)"},
    "convergence_rule_B10_5": {"scalar_rel_change_under_rtol_div10": 1e-3, "period_rel_change": 1e-6,
                               "source": "newspec_b10_hybrid.md §5 'Convergence'"},
}

# ---------------------------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------------------------
#: GATE-HYB row grid, as frozen in verify/hyb_tolerances.json vector_sets[TV-H1].grid (checked by _check_row_grid).
ROW_GRID = {"sigma": [-1, 1], "V_s_V": [1.5, 1.8], "R_s_ohm": [0.0, 1000.0], "v_C_V": [0.8, 0.95, 1.0], "x": [0.1, 0.5, 0.9]}
#: Amendment A01.4 temperature grid [K].
A01_T_GRID_K = [300.0, 400.0, 600.0, 800.0, 1000.0, 1069.0, 1071.0, 1200.0, 1500.0, 2000.0]
GRID_SRC = "GATE-HYB row grid (verify/hyb_tolerances.json, from inventory.md §1.1.0); T: Amendment A01.4"

GRID_CHN = {k: ROW_GRID[k] for k in ("sigma", "V_s_V", "R_s_ohm", "x", "v_C_V")}
GRID_CHN["source"] = GRID_SRC
GRID_1S1R = {"sigma": ROW_GRID["sigma"], "V_s_V": ROW_GRID["V_s_V"], "R_s_ohm": ROW_GRID["R_s_ohm"], "x": ROW_GRID["x"],
             "T_K": A01_T_GRID_K, "source": GRID_SRC + " (v_C does not enter C-1S1R)"}
GRID_JAC = {"form": ["A", "B"], "sigma": ROW_GRID["sigma"], "V_s_V": ROW_GRID["V_s_V"], "R_s_ohm": ROW_GRID["R_s_ohm"],
            "x": ROW_GRID["x"], "C_F": [1e-10], "v_C_V": ROW_GRID["v_C_V"], "T_K": A01_T_GRID_K,
            "fd_scheme": cc.FD_SCHEME,
            "source": GRID_SRC + "; C = 100 pF, Forms A (NbO2-PW, branch from Eq. (8): metallic iff T > T_C) and B (NbO2-L10)"}
AX_CHN = ["sigma", "V_s_V", "R_s_ohm", "x", "v_C_V"]
AX_1S1R = ["sigma", "V_s_V", "R_s_ohm", "x", "T_K"]
AX_JAC = ["form", "sigma", "V_s_V", "R_s_ohm", "x", "C_F", "v_C_V", "T_K"]

#: P1 V_s axis of newspec_b10_hybrid.md §5 (used for the supplementary native grids and the P1 info table).
P1_VS = [1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.4]
X11 = [round(0.1 * k, 10) for k in range(11)]
SUPP_CHN = {"sigma": [-1, 1], "V_s_V": P1_VS, "R_s_ohm": [0.0, 500.0, 1000.0], "x": X11,
            "v_C_V": [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            "source": "SUPPLEMENTARY (report only): pre-A01 native primary grid; sigma, V_s, R_s: P1 grid (§5 P1); x: every "
                      "10th P1 point; v_C: 0 (power-on, P4) and the E3 axis 0.5-1.1 V (§6.5)"}
SUPP_1S1R = {"sigma": [-1, 1], "V_s_V": [1.2] + P1_VS, "R_s_ohm": [0.0, 500.0, 1000.0], "x": X11, "T_K": A01_T_GRID_K,
             "source": "SUPPLEMENTARY (report only): pre-A01 native primary axes (V_s: E1 pilot (§6.1) united with P1 (§5)), "
                       "T replaced by the A01.4 grid"}

#: RT-H1 search grid (newspec_b10_hybrid.md §5 P2 pilot, at sigma = -1, x = 0.5, C = 100 pF)
RTH1_SIGMA, RTH1_X, RTH1_C = -1, 0.5, 1e-10
RTH1_VS = [1.5, 1.7, 1.8, 1.9]
RTH1_RS = [0.0, 1000.0]

#: Every code file the gate imports or runs (paths relative to models/primary).
CODE_FILES = ["partii_models/__init__.py", "partii_models/hybrid_circuits.py", "partii_models/gate_hyb.py",
              "partii_models/jart.py", "partii_models/jart_mpmath.py", "partii_models/nbo2.py", "run_gate.py",
              "tests/test_hybrid_circuits.py"]
SPEC_FILES = ["specs/newspec_b10_hybrid.md", "specs/model_jart.md", "specs/model_nbo2.md", "specs/inventory.md",
              "specs/decisions.md", "verify/hyb_tolerances.json", "verify/amendments/A01_arithmetic_and_declarations.md"]
MP_DPS = 50


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else str(f)
    if isinstance(o, (complex, np.complexfloating)):
        return {"re": float(np.real(o)), "im": float(np.imag(o))}
    if isinstance(o, cc.HNPoint):
        return {"sigma": o.sigma, "V_s_V": o.Vs, "R_s_ohm": o.Rs, "C_F": o.C, "x": o.x, "form": o.form,
                "nbo2_variant": nb.FORM_ALIASES[o.form]}
    return o


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=1))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_hashes() -> dict:
    here = Path(__file__).resolve().parents[1]   # models/primary
    missing = [f for f in CODE_FILES if not (here / f).exists()]
    if missing:
        raise FileNotFoundError(f"code files missing: {missing}")
    return {f: _sha256(here / f) for f in CODE_FILES}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def _in_band(u, sigma):
    lo, hi = cc.BAND_U[sigma]
    return (np.abs(u) >= lo) & (np.abs(u) <= hi)


def _jart_aux(u, x, sigma):
    """h_dev(sigma*u, x) [1/s], algebraic JART temperature T_J [K] and gamma at the branch voltage, with the guards
    asserted (jart.evaluate check=True raises on |gamma| >= 0.9999 or T < T0); A01.1 / A01.5 passed explicitly."""
    ev = jart.evaluate(cc.native_voltage(u, sigma), jart.N_of_x(x), oor=cc.JART_OOR, use_expm1=cc.JART_USE_EXPM1)
    h = cc.branch_rate(u, x, sigma)
    return np.asarray(h), np.asarray(ev.T), np.asarray(ev.gamma)


def _check_row_grid(root: Path) -> dict:
    """The in-code ROW_GRID must equal the frozen grid of verify/hyb_tolerances.json (read-only)."""
    tol = json.loads((root / "verify/hyb_tolerances.json").read_text())
    frozen = next(v for v in tol["vector_sets"] if v["id"] == "TV-H1")["grid"]
    same = all(sorted(map(float, frozen[k])) == sorted(map(float, ROW_GRID[k])) for k in ROW_GRID) and set(frozen) == set(ROW_GRID)
    if not same:
        raise AssertionError(f"ROW_GRID {ROW_GRID} differs from verify/hyb_tolerances.json grid {frozen}")
    return {"frozen_grid": frozen, "equal_to_in_code_ROW_GRID": True}


# =============================================================================================
# A01.2: 50-digit route (mpmath on the mpmath transcription of (C1); float64 constants as exact inputs)
# =============================================================================================
def _iab_mp(u, sigma: int, N):
    """i_ab(u) = -sigma*I_J(-sigma*u, N) at MP_DPS digits [B10 §2.2.3; J (C1)]."""
    return -sigma * jm.evaluate_mp(-sigma * u, N)["I"]


def _series_root_mp(Vd, R, sigma: int, N, i_guess: float):
    """Exact (50-digit) root of i = i_ab(Vd - R*i): explicit for R = 0, else Anderson-Bjorck in a +-1e-6 relative
    bracket around the float64 solution (r(i) is increasing in i)."""
    if R == 0:
        return _iab_mp(Vd, sigma, N)
    a, b = sorted((mp.mpf(i_guess) * (1 - mp.mpf("1e-6")), mp.mpf(i_guess) * (1 + mp.mpf("1e-6"))))
    return mp.findroot(lambda i: i - _iab_mp(Vd - R * i, sigma, N), (a, b), solver="anderson", tol=mp.mpf(10) ** -45)


def mp50_row(r: dict, kind: str) -> dict:
    """50-digit route for one current row: exact root, float64-vs-exact relative difference (determinacy band), and the
    exact residual of the returned float64 pair i - i_ab(Vd - R*i) (for R = 0: the float64 evaluation error of the
    explicit current)."""
    mp.mp.dps = MP_DPS
    sigma, N = int(r["sigma"]), mp.mpf(float(jart.N_of_x(float(r["x"]))))
    Vs, Rs = mp.mpf(r["V_s_V"]), mp.mpf(r["R_s_ohm"])
    if kind == "chn":
        Vd, R, i_f = Vs - mp.mpf(r["v_C_V"]), Rs, r["i_J_A"]
    else:
        p = cc.NBP
        G = mp.mpf(p.G0) * mp.exp(-mp.mpf(p.gamma) / mp.mpf(r["T_K"]))
        Vd, R, i_f = Vs, Rs + mp.mpf(p.Re) + 1 / G, r["i_A"]
    i_mp = _series_root_mp(Vd, R, sigma, N, i_f)
    u_mp = Vd - R * i_mp
    res_mp = mp.mpf(i_f) - _iab_mp(Vd - R * mp.mpf(i_f), sigma, N)
    tol = cc.RES_ATOL_A + cc.RES_RTOL * abs(i_f)
    return {"i_mp50_A": float(i_mp), "rel_f64_vs_mp50": float(abs((mp.mpf(i_f) - i_mp) / i_mp)),
            "residual_mp50_A": float(res_mp), "residual_mp50_over_tol": float(abs(res_mp) / tol),
            "passive_ok_mp50": bool(mp.sign(i_mp) == mp.sign(u_mp))}


def _rth_mp(T, form: str, metallic):
    p = cc.NBP
    if form == "A":
        return mp.mpf(p.Rmet) if metallic else mp.mpf(p.Rins)
    s = 1 / (1 + mp.exp(-mp.mpf(p.kB_slope) * (T - mp.mpf(p.TC))))
    return mp.mpf(p.Rins) + (mp.mpf(p.Rmet) - mp.mpf(p.Rins)) * s


def chn_rhs_mp(op: cc.HNPoint, v, T, metallic):
    """C-HN|x vector field [B10 §3.2; M §3.5] at MP_DPS digits (diagnostic of the A01.3 check only)."""
    p = cc.NBP
    v, T = mp.mpf(v), mp.mpf(T)
    N = mp.mpf(float(jart.N_of_x(op.x)))
    Vd = mp.mpf(op.Vs) - v
    if op.Rs == 0:
        iJ = _iab_mp(Vd, op.sigma, N)
    else:
        i0 = float(cc.chn_branch(op, float(v)).i)
        iJ = _series_root_mp(Vd, mp.mpf(op.Rs), op.sigma, N, i0)
    G = mp.mpf(p.G0) * mp.exp(-mp.mpf(p.gamma) / T)
    den = 1 + mp.mpf(p.Re) * G
    dv = (iJ - G * v / den) / mp.mpf(op.C)
    dT = (G * v ** 2 / den ** 2 - (T - mp.mpf(p.Tamb)) / _rth_mp(T, op.form, metallic)) / mp.mpf(p.Cth)
    return dv, dT


def jacobian_fd_diagnosis(op: cc.HNPoint, v: float, T: float, metallic, entries: list[tuple[int, int]], Ja) -> list[dict]:
    """For entries failing the A01.3 check: the exact derivative (mp.diff at 50 digits) and the A01.3 central quotient
    evaluated in exact arithmetic, separating FD truncation error from float64 rounding (report only)."""
    mp.mp.dps = MP_DPS
    out = []
    h = {0: cc.FD_STEP_V, 1: cc.FD_STEP_T_K}
    for a, b in entries:
        def comp(z):
            vv, tt = (z, T) if b == 0 else (v, z)
            return chn_rhs_mp(op, vv, tt, metallic)[a]
        z0 = mp.mpf(v if b == 0 else T)
        exact = mp.diff(comp, z0)
        fd_exact = (comp(z0 + mp.mpf(h[b])) - comp(z0 - mp.mpf(h[b]))) / (2 * mp.mpf(h[b]))
        out.append({"entry": f"J{a + 1}{b + 1}", "analytic": float(Ja[a, b]), "exact_mp50": float(exact),
                    "rel_analytic_vs_exact": float(abs((mp.mpf(Ja[a, b]) - exact) / exact)),
                    "A01_3_fd_in_exact_arithmetic": float(fd_exact),
                    "rel_fd_exact_arith_vs_exact_derivative (truncation)": float(abs((fd_exact - exact) / exact))})
    return out


# =============================================================================================
# TV-H1
# =============================================================================================
def tvh1_chn(keys: list[dict], mp_all: bool = False) -> list[dict]:
    """C-HN branch current i_J (newspec_b10_hybrid.md §3.2) at every key (sigma, V_s, R_s, x, v_C)."""
    rows = []
    for sigma in (-1, 1):
        sel = [k for k in keys if int(k["sigma"]) == sigma]
        if not sel:
            continue
        Vs = np.array([float(k["V_s_V"]) for k in sel]); Rs = np.array([float(k["R_s_ohm"]) for k in sel])
        x = np.array([float(k["x"]) for k in sel]); vC = np.array([float(k["v_C_V"]) for k in sel])
        sol = cc.solve_series(Vs - vC, Rs, x, sigma, use_expm1=cc.JART_USE_EXPM1)
        lit = cc.solve_series(Vs - vC, Rs, x, sigma, use_expm1=False)          # A01.1 diagnostic only
        h, TJ, gam = _jart_aux(sol.u, x, sigma)
        tol = cc.RES_ATOL_A + cc.RES_RTOL * np.abs(sol.i)
        vM = cc.native_voltage(sol.u, sigma)
        for j, k in enumerate(sel):
            r = dict(
                row_id=k["row_id"], sigma=sigma, V_s_V=Vs[j], R_s_ohm=Rs[j], x=x[j], v_C_V=vC[j],
                N_d_1e26_m3=float(jart.N_of_x(x[j])), u_V=float(sol.u[j]), vM_native_V=float(vM[j]),
                i_J_A=float(sol.i[j]), residual_A=float(sol.residual[j]), residual_tol_A=float(tol[j]),
                residual_ok=bool(abs(sol.residual[j]) <= tol[j]),
                passive_ok=bool(np.sign(sol.i[j]) == np.sign(sol.u[j])),
                g_S=float(sol.g[j]), r_J_ohm=float(1.0 / sol.g[j]), di_J_dv_C_S=float(-sol.g[j] / (1.0 + Rs[j] * sol.g[j])),
                newton_iterations=int(sol.iterations[j]), h_dev_per_s=float(h[j]), T_J_K=float(TJ[j]),
                gamma=float(gam[j]), in_jart_fit_range_absVM_le_2V=bool(abs(vM[j]) <= cc.JART_FIT_VMAX),
                in_calibrated_band=bool(_in_band(sol.u[j], sigma)),
                i_J_literal_diag_A=float(lit.i[j]),
                rel_expm1_vs_literal=float(abs(sol.i[j] - lit.i[j]) / abs(sol.i[j])))
            rows.append(r)
    rows = sorted(rows, key=lambda r: r["row_id"])
    if mp_all:
        for r in rows:
            r.update(mp50_row(r, "chn"))
    return rows


def tvh1_1s1r(keys: list[dict], mp_all: bool = False) -> list[dict]:
    """C-1S1R series current (newspec_b10_hybrid.md §3.3) at every key (sigma, V_s, R_s, x, T)."""
    rows = []
    for sigma in (-1, 1):
        sel = [k for k in keys if int(k["sigma"]) == sigma]
        if not sel:
            continue
        Vs = np.array([float(k["V_s_V"]) for k in sel]); Rs = np.array([float(k["R_s_ohm"]) for k in sel])
        x = np.array([float(k["x"]) for k in sel]); T = np.array([float(k["T_K"]) for k in sel])
        s = cc.s1r_current(sigma, Vs, Rs, T, x)
        Gt = nb.G(T, cc.NBP)
        lit = cc.solve_series(Vs, Rs + cc.NBP.Re + 1.0 / Gt, x, sigma, use_expm1=False)   # A01.1 diagnostic only
        h, TJ, gam = _jart_aux(s["U_V"], x, sigma)
        tol = cc.RES_ATOL_A + cc.RES_RTOL * np.abs(s["i_A"])
        dT = (s["i_A"] ** 2 / Gt - (T - cc.NBP.Tamb) / nb.Rth(T, "A", cc.NBP)) / cc.NBP.Cth
        for j, k in enumerate(sel):
            rows.append(dict(
                row_id=k["row_id"], sigma=sigma, V_s_V=Vs[j], R_s_ohm=Rs[j], x=x[j], T_K=T[j],
                G_nbo2_S=float(Gt[j]), i_A=float(s["i_A"][j]), U_V=float(s["U_V"][j]),
                vM_native_V=float(s["vM_native_V"][j]), vm_nbo2_V=float(s["vm_nbo2_V"][j]),
                v_core_V=float(s["v_core_V"][j]), residual_A=float(s["residual_A"][j]), residual_tol_A=float(tol[j]),
                residual_ok=bool(abs(s["residual_A"][j]) <= tol[j]), kvl_residual_V=float(s["kvl_residual_V"][j]),
                nbo2_kcl_residual_A=float(s["nbo2_kcl_residual_A"][j]),
                passive_ok=bool(np.sign(s["i_A"][j]) == np.sign(s["U_V"][j])), g_S=float(s["g_S"][j]),
                newton_iterations=int(s["iterations"][j]), dTdt_formA_K_per_s=float(dT[j]),
                h_dev_per_s=float(h[j]), T_J_K=float(TJ[j]), gamma=float(gam[j]),
                in_jart_fit_range_absVM_le_2V=bool(abs(s["vM_native_V"][j]) <= cc.JART_FIT_VMAX),
                in_calibrated_band=bool(_in_band(s["U_V"][j], sigma)),
                i_literal_diag_A=float(lit.i[j]),
                rel_expm1_vs_literal=float(abs(s["i_A"][j] - lit.i[j]) / abs(s["i_A"][j]))))
    rows = sorted(rows, key=lambda r: r["row_id"])
    if mp_all:
        for r in rows:
            r.update(mp50_row(r, "s1r"))
    return rows


def tvh1_jacobian(keys: list[dict], diagnose: bool = True) -> list[dict]:
    """C-HN|x Jacobian (newspec_b10_hybrid.md §3.2), analytic vs the A01.3 central finite difference of the RHS.
    Rows that fail rel 1e-6 get a 50-digit diagnosis (exact derivative, FD quotient in exact arithmetic)."""
    rows = []
    names = ("J11", "J12", "J21", "J22")
    for k in keys:
        op = cc.HNPoint(int(k["sigma"]), float(k["V_s_V"]), float(k["R_s_ohm"]), float(k["C_F"]), float(k["x"]), k["form"])
        v, T = float(k["v_C_V"]), float(k["T_K"])
        met = (T > cc.NBP.TC) if op.form == "A" else None
        Ja = cc.chn_jacobian(op, v, T, met)
        Jf = cc.chn_jacobian_fd(op, v, T, met)
        rel = np.abs(Ja - Jf) / np.abs(Ja)
        eig = np.linalg.eigvals(Ja)
        r = dict(row_id=k["row_id"], form=op.form, sigma=op.sigma, V_s_V=op.Vs, R_s_ohm=op.Rs, x=op.x, C_F=op.C,
                 v_C_V=v, T_K=T, metallic=met if met is not None else "")
        for (a, b), nm in zip(itertools.product((0, 1), (0, 1)), names):
            r[f"{nm}_analytic"] = float(Ja[a, b])
        for (a, b), nm in zip(itertools.product((0, 1), (0, 1)), names):
            r[f"{nm}_fd"] = float(Jf[a, b])
        for (a, b), nm in zip(itertools.product((0, 1), (0, 1)), names):
            r[f"{nm}_rel_err"] = float(rel[a, b])
        r["max_rel_err"] = float(np.max(rel))
        r["pass_rel_1e-6"] = bool(np.max(rel) <= 1e-6)
        r["fd_scheme"] = "A01.3 central h_v=1e-4 V h_T=1e-4 K"
        r["eig1_re_per_s"], r["eig1_im_per_s"] = float(eig[0].real), float(eig[0].imag)
        r["eig2_re_per_s"], r["eig2_im_per_s"] = float(eig[1].real), float(eig[1].imag)
        r["_diagnosis"] = None
        if diagnose and not r["pass_rel_1e-6"]:
            bad = [(a, b) for (a, b) in itertools.product((0, 1), (0, 1)) if rel[a, b] > 1e-6]
            r["_diagnosis"] = jacobian_fd_diagnosis(op, v, T, met, bad, Ja)
        rows.append(r)
    return rows


def _grid_keys(grid: dict, axes: list[str], prefix: str) -> list[dict]:
    keys = []
    for n, combo in enumerate(itertools.product(*(grid[a] for a in axes))):
        d = dict(zip(axes, combo))
        d["row_id"] = f"{prefix}{n:05d}"
        keys.append(d)
    return keys


def monotonicity_scan() -> dict:
    """P1 check (newspec_b10_hybrid.md §5 P1): dI_dev/dv > 0 for v in [-2, 2] V at all 101 x (step 1 mV), with
    dI_dev/dv(v) = dI_J/dV(-v) [J (P2)] from the analytic derivative (A01.1 arithmetic)."""
    v = np.round(np.linspace(-2.0, 2.0, 4001), 12)
    xs = np.round(np.linspace(0.0, 1.0, 101), 12)
    worst = {"min_dIdev_dv_S": math.inf}
    n_bad = 0
    for x in xs:
        _, dI = cc.jart_current_and_dIdV(-v, jart.N_of_x(x), use_expm1=cc.JART_USE_EXPM1)
        n_bad += int(np.sum(dI <= 0))
        k = int(np.argmin(dI))
        if dI[k] < worst["min_dIdev_dv_S"]:
            worst = {"min_dIdev_dv_S": float(dI[k]), "at_v_dev_V": float(v[k]), "at_x": float(x)}
    return {"v_grid": "[-2, 2] V step 1e-3 V (4001 points)", "x_grid": "0..1 step 0.01 (101)",
            "n_points": int(v.size * xs.size), "n_nonpositive": n_bad, "pass": n_bad == 0, **worst}


def derivative_reference_check() -> dict:
    """Analytic dI_J/dV (A01.1 arithmetic) vs a 50-digit mpmath derivative of the transcription in jart_mpmath."""
    mp.mp.dps = MP_DPS
    worst = {"rel": 0.0}
    n = 0
    for x in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        N = float(jart.N_of_x(x))
        for V in (-2.0, -1.5, -1.2, -1.0, -0.9, -0.7, -0.5, -0.3, -0.1, -0.01, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0):
            d = mp.diff(lambda vv: jm.evaluate_mp(vv, N)["I"], mp.mpf(V))
            _, dI = cc.jart_current_and_dIdV(V, N, use_expm1=cc.JART_USE_EXPM1)
            rel = abs(float(dI) - float(d)) / abs(float(d))
            n += 1
            if rel > worst["rel"]:
                worst = {"rel": rel, "V_native_V": V, "x": x}
    return {"n_points": n, "max_rel_analytic_vs_mpmath_derivative": worst["rel"], "worst_at": worst,
            "arithmetic": "A01.1 expm1 form", "note": "float64 rounding of the ExpLin bracket of (C1) on V < 0 sets the floor"}


def mpmath_series_reference(rows: list[dict], kind: str, n_max: int = 120) -> dict:
    """Stratified 50-digit subset for the SUPPLEMENTARY grids (binding rows carry the per-row 50-digit columns)."""
    step = max(1, len(rows) // n_max)
    rels = []
    worst = {"rel": 0.0}
    for r in rows[::step]:
        d = mp50_row(r, kind)
        rels.append(d["rel_f64_vs_mp50"])
        if d["rel_f64_vs_mp50"] > worst["rel"]:
            worst = {"rel": d["rel_f64_vs_mp50"], "row_id": r["row_id"]}
    rels = np.array(rels)
    return {"kind": kind, "n_rows_checked": int(rels.size), "max_rel_float64_vs_50digit": float(rels.max()),
            "median_rel": float(np.median(rels)), "n_rel_gt_1e-12": int(np.sum(rels > 1e-12)), "worst": worst,
            "note": "measures float64 rounding of the specified formulas only (same author); not an independent check"}


def _current_stats(rows, key_i: str, mp_cols: bool) -> dict:
    imp = [r for r in rows if float(r.get("R_s_ohm", 1.0)) > 0 or key_i == "i_A"]    # rows with an implicit solve
    q = np.array([abs(r["residual_A"]) / r["residual_tol_A"] for r in imp]) if imp else np.zeros(1)
    out = {"n_rows": len(rows), "n_rows_implicit_solve": len(imp),
           "n_residual_ok": int(sum(r["residual_ok"] for r in rows)),
           "max_residual_over_tol": float(q.max()), "n_passive_ok": int(sum(r["passive_ok"] for r in rows)),
           "max_abs_residual_A": float(max(abs(r["residual_A"]) for r in rows)),
           "n_outside_jart_fit_range": int(sum(not r["in_jart_fit_range_absVM_le_2V"] for r in rows)),
           "n_in_calibrated_band": int(sum(r["in_calibrated_band"] for r in rows)),
           "max_newton_iterations": int(max(r["newton_iterations"] for r in rows)),
           "max_gamma_abs": float(max(abs(r["gamma"]) for r in rows)),
           "min_T_J_K": float(min(r["T_J_K"] for r in rows)), "max_T_J_K": float(max(r["T_J_K"] for r in rows)),
           "i_range_A": [float(min(r[key_i] for r in rows)), float(max(r[key_i] for r in rows))],
           "A01_1_change_expm1_vs_literal": {
               f"sigma={s:+d}": {"max_rel": float(max([r["rel_expm1_vs_literal"] for r in rows if r["sigma"] == s] or [0.0])),
                                 "n_bit_identical": int(sum(r["rel_expm1_vs_literal"] == 0.0 for r in rows if r["sigma"] == s))}
               for s in (-1, 1)}}
    if mp_cols:
        out["A01_2_float64_vs_mp50"] = {
            f"sigma={s:+d}": {"max_rel": float(max(r["rel_f64_vs_mp50"] for r in rows if r["sigma"] == s)),
                              "median_rel": float(np.median([r["rel_f64_vs_mp50"] for r in rows if r["sigma"] == s])),
                              "n_rel_gt_1e-12": int(sum(r["rel_f64_vs_mp50"] > 1e-12 for r in rows if r["sigma"] == s))}
            for s in (-1, 1)}
        qm = [r["residual_mp50_over_tol"] for r in imp]
        out["A01_2_exact_residual_of_float64_root"] = {
            "max_over_tol_implicit_rows": float(max(qm)) if qm else None,
            "n_implicit_rows_over_tol": int(sum(v > 1.0 for v in qm)),
            "note": "report only: i - i_ab(Vd - R*i) evaluated at 50 digits at the returned float64 (i, u); the binding "
                    "TV-H1.residual is the solver's float64 residual (a solver tolerance, not an exact identity, A01.2)"}
    return out


def run_tv(out_dir: Path, grid_file: Path | None = None, root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    if grid_file is not None:
        keys = list(csv.DictReader(grid_file.open()))
        kind = "chn" if "v_C_V" in keys[0] and "T_K" not in keys[0] else ("s1r" if "T_K" in keys[0] and "C_F" not in keys[0] else "jac")
        if kind == "chn":
            rows = tvh1_chn(keys, mp_all=True)
        elif kind == "s1r":
            rows = tvh1_1s1r(keys, mp_all=True)
        else:
            rows = tvh1_jacobian(keys, diagnose=False)
        path = out_dir / f"tvh1_custom_{kind}_{grid_file.stem}.csv"
        _write_csv(path, [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
        return {"pass": True, "n_rows": len(rows), "wall_time_s": time.perf_counter() - t0, "file": str(path),
                "A01": cc.a01_settings()}
    grid_check = _check_row_grid(root) if root is not None else {"frozen_grid": "not checked (root not given)"}
    k_chn = _grid_keys(GRID_CHN, AX_CHN, "HN")
    k_s1r = _grid_keys(GRID_1S1R, AX_1S1R, "SR")
    k_jac = _grid_keys(GRID_JAC, AX_JAC, "JA")
    assert (len(k_chn), len(k_s1r), len(k_jac)) == (72, 240, 1440), (len(k_chn), len(k_s1r), len(k_jac))
    r_chn = tvh1_chn(k_chn, mp_all=True)
    r_s1r = tvh1_1s1r(k_s1r, mp_all=True)
    r_jac = tvh1_jacobian(k_jac)
    r_xchn = tvh1_chn(_grid_keys(SUPP_CHN, AX_CHN, "HX"))
    r_xs1r = tvh1_1s1r(_grid_keys(SUPP_1S1R, AX_1S1R, "SX"))
    _write_csv(out_dir / "tvh1_chn_branch_current.csv", r_chn)
    _write_csv(out_dir / "tvh1_1s1r_series_current.csv", r_s1r)
    _write_csv(out_dir / "tvh1_chn_jacobian.csv", [{k: v for k, v in r.items() if not k.startswith("_")} for r in r_jac])
    _write_csv(out_dir / "tvh1_supp_chn_native.csv", r_xchn)
    _write_csv(out_dir / "tvh1_supp_1s1r_native.csv", r_xs1r)
    mono = monotonicity_scan()
    dref = derivative_reference_check()
    mref = [mpmath_series_reference(r_xchn, "chn"), mpmath_series_reference(r_xs1r, "s1r")]

    s_chn, s_s1r = _current_stats(r_chn, "i_J_A", True), _current_stats(r_s1r, "i_A", True)
    s_s1r["max_abs_kvl_residual_V"] = float(max(abs(r["kvl_residual_V"]) for r in r_s1r))
    s_s1r["max_abs_nbo2_kcl_residual_A"] = float(max(abs(r["nbo2_kcl_residual_A"]) for r in r_s1r))
    x_chn, x_s1r = _current_stats(r_xchn, "i_J_A", False), _current_stats(r_xs1r, "i_A", False)
    fails = [r for r in r_jac if not r["pass_rel_1e-6"]]
    entry_names = sorted({d["entry"] for r in fails for d in r["_diagnosis"]})
    s_jac = {"n_rows": len(r_jac), "fd_scheme": cc.FD_SCHEME,
             "n_pass": int(sum(r["pass_rel_1e-6"] for r in r_jac)),
             "max_rel_err": float(max(r["max_rel_err"] for r in r_jac)),
             "per_form": {f: {"n_rows": int(sum(r["form"] == f for r in r_jac)),
                              "n_pass": int(sum(r["pass_rel_1e-6"] for r in r_jac if r["form"] == f)),
                              "max_rel_err": float(max(r["max_rel_err"] for r in r_jac if r["form"] == f)),
                              "max_rel_err_per_entry": {nm: float(max(r[f"{nm}_rel_err"] for r in r_jac if r["form"] == f))
                                                        for nm in ("J11", "J12", "J21", "J22")}}
                          for f in ("A", "B")},
             "failing_rows": [{"row_id": r["row_id"], "form": r["form"], "sigma": r["sigma"], "V_s_V": r["V_s_V"],
                               "R_s_ohm": r["R_s_ohm"], "x": r["x"], "v_C_V": r["v_C_V"], "T_K": r["T_K"],
                               "max_rel_err": r["max_rel_err"], "diagnosis_mp50": r["_diagnosis"]} for r in fails],
             "failing_entries": entry_names,
             "failing_distinct_points_(form,v_C,T)": sorted({(r["form"], r["v_C_V"], r["T_K"]) for r in fails})}
    guards_ok = all(abs(r["gamma"]) < jart.GAMMA_GUARD and r["T_J_K"] >= jart.T0 for r in r_chn + r_s1r + r_xchn + r_xs1r)
    imp_chn = [r for r in r_chn if r["R_s_ohm"] > 0]
    imp_all = imp_chn + r_s1r                       # rows with an implicit (bracketed-Newton) solve
    diag = [d for r in fails for d in r["_diagnosis"]]
    binding = {
        "TV-H1.residual": {"pass": all(r["residual_ok"] for r in r_chn + r_s1r),
                           "C-HN_max_over_tol_Rs_gt_0": s_chn["max_residual_over_tol"] if imp_chn else None,
                           "C-1S1R_max_over_tol": s_s1r["max_residual_over_tol"],
                           "arithmetic": "float64 (the solver tolerance of newspec_b10_hybrid.md §3.2, binding reading)",
                           "A01_2_extended_precision_reading": {
                               "pass": all(r["residual_mp50_over_tol"] <= 1.0 for r in imp_all),
                               "max_over_tol_implicit_rows": float(max(r["residual_mp50_over_tol"] for r in imp_all)),
                               "n_rows": len(imp_all),
                               "definition": "i - i_ab(Vd - R*i) at 50 digits at the returned float64 i (R_s > 0 C-HN rows "
                                             "and every C-1S1R row), same tolerance 1e-15 A + 1e-12|i|"}},
        "TV-H1.passivity": {"pass": all(r["passive_ok"] for r in r_chn + r_s1r),
                            "n_rows": len(r_chn) + len(r_s1r),
                            "A01_2_extended_precision_reading": {
                                "pass": all(r["passive_ok_mp50"] for r in r_chn + r_s1r),
                                "definition": "sign(i) = sign(u) of the 50-digit root"}},
        "TV-H1.jacobian_fd": {"pass": s_jac["n_pass"] == s_jac["n_rows"], "n_pass": s_jac["n_pass"],
                              "n_rows": s_jac["n_rows"], "max_rel_err": s_jac["max_rel_err"], "scheme": cc.FD_SCHEME,
                              "failing_distinct_points_(form,v_C,T)": s_jac["failing_distinct_points_(form,v_C,T)"],
                              "failing_entries": entry_names,
                              "diagnosis_of_failures_mp50": ({
                                  "max_rel_analytic_vs_exact_derivative": float(max(d["rel_analytic_vs_exact"] for d in diag)),
                                  "min_rel_fd_in_exact_arithmetic_vs_exact_derivative": float(min(
                                      d["rel_fd_exact_arith_vs_exact_derivative (truncation)"] for d in diag)),
                                  "reading": "if the analytic entry equals the 50-digit derivative and the A01.3 quotient "
                                             "evaluated in exact arithmetic is itself > 1e-6 off, the excess is truncation of "
                                             "the A01.3 central difference, not rounding and not an analytic-Jacobian error"}
                                  if diag else None)},
        "TV-H1.i_codes": "primary_vs_independent: not checkable inside this lineage",
    }
    ok = all(v["pass"] for k, v in binding.items() if isinstance(v, dict))
    summary = {"set": "TV-H1", "pass": bool(ok), "binding_within_code": binding, "tolerances": TOLERANCES["TV-H1"],
               "A01": cc.a01_settings(), "row_grid_check": grid_check,
               "grids": {"C-HN": GRID_CHN, "C-1S1R": GRID_1S1R, "Jacobian": GRID_JAC,
                         "supplementary_C-HN": SUPP_CHN, "supplementary_C-1S1R": SUPP_1S1R},
               "grid_note": ("Binding = GATE-HYB row grid (72 C-HN, 240 C-1S1R, 1440 Jacobian rows). Row ids are positional "
                             "in the itertools.product order of the axes (C-HN: sigma, V_s, R_s, x, v_C; C-1S1R: sigma, V_s, "
                             "R_s, x, T; Jacobian: form, sigma, V_s, R_s, x, C, v_C, T); join on the physical key."),
               "C-HN": s_chn, "C-1S1R": s_s1r, "Jacobian": s_jac,
               "supplementary": {"C-HN_native": x_chn, "C-1S1R_native": x_s1r,
                                 "all_residual_ok": all(r["residual_ok"] for r in r_xchn + r_xs1r),
                                 "all_passive_ok": all(r["passive_ok"] for r in r_xchn + r_xs1r),
                                 "mpmath_series_reference": mref},
               "monotonicity_P1": mono, "jart_guards_inactive_on_all_rows": bool(guards_ok),
               "analytic_derivative_reference": dref,
               "files": {"binding": ["tvh1_chn_branch_current.csv", "tvh1_1s1r_series_current.csv", "tvh1_chn_jacobian.csv"],
                         "supplementary": ["tvh1_supp_chn_native.csv", "tvh1_supp_1s1r_native.csv"]},
               "wall_time_s": time.perf_counter() - t0}
    summary["n_rows"] = len(r_chn) + len(r_s1r) + len(r_jac)
    _write_json(out_dir / "tvh1_summary.json", summary)
    return summary


# =============================================================================================
# RT-H1
# =============================================================================================
def _eq_table(op: cc.HNPoint) -> dict:
    r = cc.chn_equilibria(op)
    eqs = r["equilibria"]
    return {"op": op, "n_equilibria": len(eqs), "Tc_pseudo_equilibrium": r["Tc_pseudo_equilibrium"],
            "all_unstable": all(not e["type"].startswith("stable") for e in eqs),
            "equilibria": [{k: e[k] for k in ("T_K", "branch", "v_C_V", "i_A", "u_V", "vM_native_V", "type",
                                               "eigenvalues", "h_dev_per_s", "F_residual_V", "kcl_residual_A",
                                               "chord_R_ohm", "metallic", "F_residual_ok_1e_12V", "U_in_jart_fit_range")} for e in eqs],
            "F_residual_violations_1e_12V": r["F_residual_violations_1e_12V"], "_eqs": eqs}


def coarse_classify(op: cc.HNPoint, eqs: list) -> dict:
    """Coarse P2 classification for the RT-H1 selection scan: Radau rtol 1e-6 (atol x1e3 of production),
    max_step = tau_el/200, from IC-rest, until 6 T_C upcrossings or 60 tau_el.  'oscillating' iff >= 6 upcrossings
    and the last three upcrossing intervals agree to rel 1e-3."""
    ic = cc.p2_ics(op, eqs)["IC-rest"]
    e0 = min(eqs, key=lambda e: e["T_K"])
    tau_el = (op.Rs + e0["chord_R_ohm"]) * op.C
    tol = cc.P2_PRODUCTION.divided(1e-3)
    ctrl = lambda run: "6 spikes" if len(run.events["ETup"]) >= 6 else None
    run = cc.integrate_frozen(op, ic["v_C_V"], ic["T_K"], 60 * tau_el, tol, max_step_s=tau_el / 200, chunk_s=5 * tau_el,
                              metallic0=ic["metallic"], controller=ctrl, max_spikes=400)
    t_up, _ = run.event_array("ETup")
    per = np.diff(t_up)
    osc = bool(t_up.size >= 6 and np.ptp(per[-3:]) / per[-1] < 1e-3)
    return {"label": "oscillating (spiking)" if osc else "not oscillating within 60 tau_el",
            "n_TC_upcrossings": int(t_up.size), "period_estimate_s": float(per[-1]) if per.size else None,
            "tau_el_s": tau_el, "t_end_s": run.t_end_s, "wall_time_s": run.wall_s, "tolerances": tol.as_dict()}


def run_rth1_scan(out_dir: Path, log=print) -> dict:
    t0 = time.perf_counter()
    table, selected = [], None
    for Vs in RTH1_VS:
        for Rs in RTH1_RS:
            op = cc.HNPoint(RTH1_SIGMA, Vs, Rs, RTH1_C, RTH1_X, "A")
            et = _eq_table(op)
            entry = {k: v for k, v in et.items() if k != "_eqs"}
            entry["coarse_P2"] = coarse_classify(op, et["_eqs"])
            log(f"  V_s={Vs} R_s={Rs}: {[(round(e['T_K'], 2), e['branch'], e['type']) for e in et['equilibria']]} "
                f"-> {entry['coarse_P2']['label']} (P~{entry['coarse_P2']['period_estimate_s']})")
            if selected is None and entry["coarse_P2"]["label"].startswith("oscillating"):
                selected = {"V_s_V": Vs, "R_s_ohm": Rs, "period_estimate_s": entry["coarse_P2"]["period_estimate_s"]}
            table.append(entry)
    # information only: P1 at R_s = 0 over the full P1 V_s range (no transient)
    info = []
    for Vs in P1_VS:
        et = _eq_table(cc.HNPoint(RTH1_SIGMA, Vs, 0.0, RTH1_C, RTH1_X, "A"))
        info.append({"V_s_V": Vs, "equilibria": [(e["T_K"], e["branch"], e["type"]) for e in et["equilibria"]],
                     "all_unstable": et["all_unstable"]})
    res = {"selection_rule": __doc__.split("Selection rule")[1].split("Sub-commands")[0].strip(),
           "fixed": {"sigma": RTH1_SIGMA, "x": RTH1_X, "C_F": RTH1_C, "nbo2_variant": "NbO2-PW (Form A)"},
           "search_order": {"V_s_V (outer)": RTH1_VS, "R_s_ohm (inner)": RTH1_RS}, "table": table,
           "selected": selected,
           "operating_point_handover": {"note": "hyb_tolerances.json operating_point_note: resolved once by the primary and "
                                                "handed to the verifier as an input", "sigma": RTH1_SIGMA, "x": RTH1_X,
                                        "C_F": RTH1_C, "nbo2_variant": "NbO2-PW (Form A)",
                                        "V_s_V": selected["V_s_V"] if selected else None,
                                        "R_s_ohm": selected["R_s_ohm"] if selected else None},
           "P1_info_full_Vs_range_Rs0": info, "A01": cc.a01_settings(), "code_sha256": _code_hashes(),
           "wall_time_s": time.perf_counter() - t0}
    _write_json(out_dir / "rt_h1_selection_scan.json", res)
    return res


COMPARED = ("period_s", "xdot_mean_per_s", "v_C_max_V", "v_C_min_V", "T_max_K", "T_min_K", "dx_per_cycle", "epsilon_cyc",
            "u_min_V", "u_max_V", "phi_band", "tau_band", "mean_i_J_A", "energy_per_cycle_J", "max_abs_v_core_V",
            "T_J_max_at_umax_K", "gamma_abs_at_umax")


def _changes(a: dict, b: dict) -> dict:
    out = {}
    for k in COMPARED:
        if k in a and k in b and isinstance(a[k], (int, float)) and isinstance(b[k], (int, float)):
            d = b[k] - a[k]
            out[k] = {"abs": d, "rel": (abs(d) / abs(a[k])) if a[k] != 0 else (0.0 if d == 0 else math.inf)}
    return out


def _load_scan(out_dir: Path, log) -> dict:
    """The selection scan of THIS code version: re-run when missing or produced by other code (hash check)."""
    scan_path = out_dir / "rt_h1_selection_scan.json"
    if scan_path.exists():
        scan = json.loads(scan_path.read_text())
        if scan.get("code_sha256") == _code_hashes():
            return scan
        log("  rt_h1_selection_scan.json was produced by other code (sha256 mismatch): re-running the scan")
    return json.loads(json.dumps(_jsonable(run_rth1_scan(out_dir, log))))


def run_rth1_ic(out_dir: Path, ic_name: str, log=print) -> dict:
    scan = _load_scan(out_dir, log)
    sel = scan["selected"]
    if sel is None:
        raise RuntimeError("RT-H1: no oscillating pilot point found by the selection scan")
    op = cc.HNPoint(RTH1_SIGMA, sel["V_s_V"], sel["R_s_ohm"], RTH1_C, RTH1_X, "A")
    eqs = cc.chn_equilibria(op)["equilibria"]
    ic = cc.p2_ics(op, eqs)[ic_name]
    # max_step = P_est/200 with P_est = 0.99 x the coarse-scan period (spec: max_step <= P_est/200 when cycling)
    ms = 0.99 * sel["period_estimate_s"] / 200.0
    out = {"name": "RT-H1", "ic_name": ic_name, "op": op, "ic": ic, "A01": cc.a01_settings(),
           "ic_definition": {"IC-rest": "lowest-T P1 equilibrium of C-HN|x + 1e-3 V in v_C (branch of that equilibrium)",
                             "IC-hot": "(v_C, T) = (0.80 V, 1500 K), metallic branch"}[ic_name],
           "max_step_rule": "0.99 * P_coarse/200 (P_coarse from rt_h1_selection_scan.json), identical in the /10 rerun",
           "cycle_criterion": {"dv_C_V": cc.CYCLE_DV_V, "dT_K": cc.CYCLE_DT_K, "dP_rel": cc.CYCLE_DP_REL,
                               "averaged_periods": cc.N_AVG_PERIODS, "section": "Sigma_max (local maxima of v_C)"},
           "tolerance_reference": TOLERANCES["RT-H1"]}
    runs = {}
    for lbl, tol in (("production", cc.P2_PRODUCTION), ("tol_div10", cc.P2_PRODUCTION.divided(10.0))):
        t0 = time.perf_counter()
        m = cc.p2_run(op, ic, eqs, tol, max_step_s=ms, log=log)
        m["wall_time_total_s"] = time.perf_counter() - t0
        log(f"  {ic_name} {lbl}: {m['attractor']} P={m.get('period_s')} <xdot>={m.get('xdot_mean_per_s')} "
            f"vC=[{m.get('v_C_min_V')}, {m.get('v_C_max_V')}] wall={m['wall_time_total_s']:.1f}s")
        if lbl == "production" and m["attractor"] == "cycle":
            tr = cc.one_period_trace(m["_run"], m["t_window_s"][0], m["period_s"])
            np.savez(out_dir / f"RT-H1_{ic_name}_trace.npz", **tr)
        runs[lbl] = m
    # internal method-family cross-check (not a gate quantity): scipy BDF at production tolerances, same max_step
    t0 = time.perf_counter()
    mb = cc.p2_run(op, ic, eqs, cc.P2_PRODUCTION, max_step_s=ms, log=log, method="BDF")
    mb["wall_time_total_s"] = time.perf_counter() - t0
    log(f"  {ic_name} BDF cross-check: {mb['attractor']} P={mb.get('period_s')} <xdot>={mb.get('xdot_mean_per_s')} "
        f"wall={mb['wall_time_total_s']:.1f}s")
    out["internal_crosscheck_BDF"] = {"measurements": mb,
                                      "change_vs_Radau_production": _changes(runs["production"], mb)
                                      if mb["attractor"] == "cycle" == runs["production"]["attractor"] else None,
                                      "note": "same lineage, same equations; checks the integrator only"}
    out["production"] = runs["production"]
    out["rerun_tol_div10"] = runs["tol_div10"]
    if runs["production"]["attractor"] == "cycle" and runs["tol_div10"]["attractor"] == "cycle":
        ch = _changes(runs["production"], runs["tol_div10"])
        out["change_div10_vs_production"] = ch
        out["convergence_rule_B10_5"] = {
            "period_rel_change": ch["period_s"]["rel"], "period_ok_le_1e-6": ch["period_s"]["rel"] <= 1e-6,
            "max_other_scalar_rel_change": max(v["rel"] for k, v in ch.items() if k != "period_s"
                                                and k not in ("phi_band", "tau_band")),
            "others_ok_le_1e-3": all(v["rel"] <= 1e-3 for k, v in ch.items() if k not in ("period_s", "phi_band", "tau_band")),
            "note": "phi_band and tau_band are exactly 0 when the trajectory never enters the band (relative change undefined)"}
    out["compared"] = {k: runs["production"].get(k) for k in COMPARED}
    out["compared"]["attractor"] = runs["production"]["attractor"]
    out["compared"]["cycle_kind"] = runs["production"].get("cycle_kind")
    out["band_validity"] = {
        "band_u_V": cc.BAND_U[op.sigma], "native_band_vM_V": [0.9, 1.2] if op.sigma == -1 else [-1.1, -0.6],
        "u_range_V": [runs["production"].get("u_min_V"), runs["production"].get("u_max_V")],
        "phi_band": runs["production"].get("phi_band"), "label": runs["production"].get("band_label"),
        "statement": "JART device voltage stays below the calibrated RESET band (0.9-1.2 V native): model extrapolation"
        if runs["production"].get("u_max_V", 0) < 0.9 else "see phi_band / label"}
    out["code_sha256"] = _code_hashes()
    _write_json(out_dir / f"RT-H1_{ic_name}.json", out)
    return out


def merge_rth1(out_dir: Path) -> dict | None:
    parts = {n: out_dir / f"RT-H1_{n}.json" for n in ("IC-rest", "IC-hot")}
    have = {n: json.loads(p.read_text()) for n, p in parts.items() if p.exists()}
    if not have:
        return None
    m = {"name": "RT-H1", "definition": "frozen C-HN|x at the first oscillating P2 pilot point (sigma=-1, x=0.5, "
                                         "C=100 pF), two ICs of P2 (inventory.md §2.8)",
         "tolerances_between_codes": TOLERANCES["RT-H1"], "op": next(iter(have.values()))["op"],
         "code_sha256_per_ic": {n: d.get("code_sha256") for n, d in have.items()},
         "per_ic": {n: {"compared": d["compared"], "change_div10_vs_production": d.get("change_div10_vs_production"),
                        "convergence_rule_B10_5": d.get("convergence_rule_B10_5"),
                        "solver": d["production"]["solver"], "tolerances": d["production"]["tolerances"],
                        "tolerances_div10": d["rerun_tol_div10"]["tolerances"],
                        "max_step_s": d["production"]["max_step_s"],
                        "wall_time_s": {"production": d["production"]["wall_time_total_s"],
                                        "tol_div10": d["rerun_tol_div10"]["wall_time_total_s"]},
                        "internal_BDF_change": {k: v["rel"] for k, v in
                                                (d.get("internal_crosscheck_BDF", {}).get("change_vs_Radau_production") or {}).items()
                                                if k in ("period_s", "xdot_mean_per_s", "v_C_max_V", "v_C_min_V")}}
                    for n, d in have.items()}}
    if len(have) == 2 and all(d["compared"]["attractor"] == "cycle" for d in have.values()):
        a, b = have["IC-rest"]["compared"], have["IC-hot"]["compared"]
        m["IC_rest_vs_IC_hot"] = {"same_attractor": True,
                                  "period_rel": abs(a["period_s"] - b["period_s"]) / a["period_s"],
                                  "xdot_rel": abs(a["xdot_mean_per_s"] - b["xdot_mean_per_s"]) / abs(a["xdot_mean_per_s"]),
                                  "v_C_max_abs_V": abs(a["v_C_max_V"] - b["v_C_max_V"]),
                                  "v_C_min_abs_V": abs(a["v_C_min_V"] - b["v_C_min_V"])}
    _write_json(out_dir / "RT-H1.json", m)
    return m


# =============================================================================================
# metadata and entry point
# =============================================================================================
def _update_metadata(root: Path, out_dir: Path, date: str, argv: list, sub: str, wall: float, extra: dict) -> None:
    path = out_dir / "metadata.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    hashes = _code_hashes()
    meta.update({
        "gate": "GATE-HYB (inventory.md §2.8)", "lineage": "primary (Python)", "date": date,
        "amendment": "A01 (verify/amendments/A01_arithmetic_and_declarations.md), applied after the Phase 2 coherence audit",
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "mpmath": mp.__version__, "platform": platform.platform()},
        "spec_sha256": {f: _sha256(root / f) for f in SPEC_FILES},
        "code_sha256_latest": hashes,
        "hybrid_circuits_py_sha256": hashes["partii_models/hybrid_circuits.py"],
        "A01_settings": {
            "A01.1": cc.a01_settings(),
            "A01.2": ("within-code exact identities in the 50-digit mpmath route; the binding reading of the GATE-HYB "
                      "within-code checks (solver residual, passivity sign, A01.3 FD) is float64; residual and passivity are "
                      "also judged in the 50-digit route on every binding current row (A01_2_extended_precision_reading in "
                      "tvh1_summary.json), and the per-row float64-vs-50-digit current (determinacy band) is reported"),
            "A01.3": cc.FD_SCHEME,
            "A01.4": {"T_grid_K": A01_T_GRID_K, "applies_to": "C-1S1R current (row grid) and C-HN|x Jacobian (C = 100 pF, Forms A and B)"},
            "A01.5": {"oor": cc.JART_OOR, "rule": jart.arithmetic_metadata(use_expm1=cc.JART_USE_EXPM1, oor=cc.JART_OOR)["oor_rule"]},
            "extended_precision": f"mpmath {mp.__version__}, {MP_DPS} digits (jart_mpmath transcription; float64 constants as exact inputs)"},
        "grids": {"binding_row_grid": ROW_GRID, "row_grid_source": "verify/hyb_tolerances.json vector_sets[TV-H1].grid "
                  "(inventory.md §1.1.0 row GATE-HYB)", "A01_4_T_grid_K": A01_T_GRID_K,
                  "n_rows": {"C-HN": 72, "C-1S1R": 240, "Jacobian": 1440}},
        "solvers": {
            "TV-H1_static": ("hybrid_circuits.solve_series: vectorised bracketed Newton (bisection when a step leaves the "
                             "bracket), analytic dI_J/dV; stop at |r| <= 1e-3*tol, step <= 4 ulp, bracket <= 4 ulp, or "
                             "best |r| <= tol after >= 8 iterations; asserted |r| <= 1e-15 A + 1e-12|i| (float64); maxiter 80"),
            "TV-H1_extended_precision": "mpmath findroot (Anderson-Bjorck), tol 1e-45, 50 digits",
            "P1_equilibria": "brentq on Phi(T), 4001-point grid per NbO2-PW branch, xtol 1e-12 K, rtol 4 eps; U(i) by brentq xtol 1e-16 V",
            "RT-H1": {"integrator": "scipy.integrate.solve_ivp Radau (analytic Jacobian, dense output, located events; "
                                    "Form A T_C terminal event + branch switch + restart)",
                      "tolerances_production": cc.P2_PRODUCTION.as_dict(),
                      "tolerances_tol_div10": cc.P2_PRODUCTION.divided(10.0).as_dict(),
                      "max_step_rule": "0.99 * P_coarse/200, identical in the /10 rerun",
                      "internal_crosscheck": "scipy BDF at production tolerances (same lineage)",
                      "selection_scan": "Radau rtol 1e-6 (production atol x 1e3), max_step tau_el/200"}},
        "model_variants": {"JART": "JART VCM v1b explicit fit, nominal deterministic (model_jart.md); Part II normalisation",
                           "NbO2": "Messaris simplified core + R_e; Form A = NbO2-PW primary (DEC-NBO2-FORM); Form B rows "
                                   "in the Jacobian set (A01.4)"},
        "decisions_applied": ["DEC-JART-OOR read as A01.5 (legacy_zero + (S6)); guards asserted, no clip, no floor",
                              "DEC-JART-BOUNDS/CONST/COEF (bounds 0.008/20, analytic zero at x=1)",
                              "DEC-VALIDITY-BANDS (band status logged per run)", "DEC-NBO2-FORM", "DEC-NBO2-KB",
                              "DEC-B10-MODEL (JART only, algebraic JART temperature)", "DEC-METHOD-FAMILY (scipy Radau)"],
        "tolerances": TOLERANCES,
    })
    runs = meta.setdefault("runs", {})
    runs[sub] = {"command_line": " ".join(argv), "code_sha256": hashes, "wall_time_s": wall, "date": date, **extra}
    meta["code_hash_consistent_across_runs"] = len({json.dumps(r["code_sha256"], sort_keys=True) for r in runs.values()}) == 1
    rth = {n: runs[k].get("tol_div10") for n, k in (("IC-rest", "rth1_rest"), ("IC-hot", "rth1_hot")) if k in runs}
    meta["tol_div10_rerun"] = {"rule": "inventory.md §2 clause (2): every rtol/atol divided by 10, max_step unchanged",
                               "per_ic": rth}
    _write_json(path, meta)


def run(root: Path, out_dir: Path, date: str, argv: list) -> dict:
    ap = argparse.ArgumentParser(prog="run_gate.py hyb")
    ap.add_argument("--only", default="tv", choices=["tv", "rth1_scan", "rth1_rest", "rth1_hot", "all"])
    ap.add_argument("--grid-file", type=Path, default=None)
    args, _ = ap.parse_known_args(argv[2:] if len(argv) > 2 else [])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = ["tv", "rth1_scan", "rth1_rest", "rth1_hot"] if args.only == "all" else [args.only]
    summary_path = out_dir / "selfcheck_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    result = {"overall_pass": True, "summary_keys": []}
    log = lambda s: print(s, flush=True)
    for sub in subs:
        t0 = time.perf_counter()
        extra = {}
        log(f"[hyb] {sub}")
        if sub == "tv":
            s = run_tv(out_dir, args.grid_file, root)
            if args.grid_file is None:
                summary["TV-H1"] = {"pass": s["pass"], "n_rows": s["n_rows"], "binding_within_code": s["binding_within_code"],
                                    "jacobian_failing_distinct_points": s["Jacobian"]["failing_distinct_points_(form,v_C,T)"],
                                    "A01_1_change": {"C-HN": s["C-HN"]["A01_1_change_expm1_vs_literal"],
                                                     "C-1S1R": s["C-1S1R"]["A01_1_change_expm1_vs_literal"]},
                                    "A01_2_determinacy": {"C-HN": s["C-HN"]["A01_2_float64_vs_mp50"],
                                                          "C-1S1R": s["C-1S1R"]["A01_2_float64_vs_mp50"]},
                                    "monotonicity_pass": s["monotonicity_P1"]["pass"],
                                    "supplementary_residual_and_passivity_ok": s["supplementary"]["all_residual_ok"]
                                    and s["supplementary"]["all_passive_ok"]}
                extra = {"binding_within_code": s["binding_within_code"]}
            result["TV-H1"] = s
            result["summary_keys"].append("TV-H1")
            result["overall_pass"] &= bool(s["pass"])
        elif sub == "rth1_scan":
            s = run_rth1_scan(out_dir, log)
            summary["RT-H1_selection"] = {"selected": s["selected"], "wall_time_s": s["wall_time_s"]}
            extra = {"selected": s["selected"]}
            result["RT-H1_scan"] = {"pass": s["selected"] is not None, "wall_time_s": s["wall_time_s"]}
            result["summary_keys"].append("RT-H1_scan")
            result["overall_pass"] &= s["selected"] is not None
        else:
            ic = {"rth1_rest": "IC-rest", "rth1_hot": "IC-hot"}[sub]
            s = run_rth1_ic(out_dir, ic, log)
            merge_rth1(out_dir)
            conv = s.get("convergence_rule_B10_5", {})
            summary[f"RT-H1_{ic}"] = {"compared": s["compared"], "convergence_rule_B10_5": conv}
            extra = {"tol_div10": {"tolerances": s["rerun_tol_div10"]["tolerances"],
                                   "change_div10_vs_production": s.get("change_div10_vs_production"),
                                   "convergence_rule_B10_5": conv}}
            key = f"RT-H1_{ic}"
            ok = s["compared"]["attractor"] == "cycle"
            result[key] = {"pass": ok, "wall_time_s": time.perf_counter() - t0}
            result["summary_keys"].append(key)
            result["overall_pass"] &= ok
        wall = time.perf_counter() - t0
        log(f"[hyb] {sub} done in {wall:.1f} s")
        run_key = sub if (sub != "tv" or args.grid_file is None) else f"tv_custom_{args.grid_file.stem}"
        _update_metadata(root, out_dir, date, argv, run_key, wall, extra)
        _write_json(summary_path, summary)
    result["summary"] = summary
    return result
