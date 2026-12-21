"""GATE-NBO2 runner for the primary (Python) NbO2 implementation (inventory.md §2.5).

Vector sets
  TV-B1  specs/testvec_nbo2.csv (196 rows, G1-G11), per-row |x - value| <= max(rel_tol|value|, abs_tol)
         [model_nbo2.md §8]
  TV-B2  B10 DC-curve landmarks of M* under Form A [newspec_b10_hybrid.md §2.1]; |dT| <= 1e-3 K,
         |dV| <= 1e-6 V [newspec_b10_hybrid.md §8]
Reference transients (compared later against the Julia verifier; here every compared quantity is
computed, with a rerun at tolerances / 10)
  RT-B1  single cell PS-1 (1.2 V, 1 kOhm, 100 pF) from (0.9 V, 300 K), Form A, >= 40 periods
  RT-B2  as RT-B1 with Form B
  RT-B3  PS-L (1.5 V) from (0.9 V, 300 K), Forms A and B
  RT-B4  pair PS-1 (Cc/C = 0.1), start phase offset 0.45 cycles, 150 cycles (Form A; Form B supplement)
  RT-B5  Form C at 1.5 V from (0.9 V, 300 K) (optional)

Sub-commands (``--only``) keep each invocation below the laptop limit of 5 minutes:
  tv (TV-B1 + TV-B2 + unit self-checks), rtb1, rtb2, rtb3, rtb4, rtb4b (Form B supplement), rtb5, all.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from . import nbo2 as nb
from . import nbo2_transients as tr

#: Acceptance tolerances copied from inventory.md §2.5 before the first run (never relaxed).
TOLERANCES = {
    "TV-B1": "per row |x - value| <= max(rel_tol*|value|, abs_tol) (model_nbo2.md §8)",
    "TV-B2": {"dT_K": 1e-3, "dV_V": 1e-6, "source": "newspec_b10_hybrid.md §2.1 and §8"},
    "RT-B1": {"label": "identical between codes (reported, not prescribed)", "period_rel": 1e-6,
              "V_extremes_abs_V": 1e-5, "T_max_abs_K": 0.5, "source": "newspec_section06.md E6.06 (ODE vs ODE)"},
    "RT-B2": "as RT-B1",
    "RT-B3": {"label": "identical between codes (reported, not prescribed)",
              "equilibrium_endpoint_abs_V": 1e-8, "equilibrium_endpoint_abs_K": 1e-5,
              "source": "newspec_section06.md §5.3"},
    "RT-B4": {"LD_label": "identical between codes (reported, not prescribed)", "theta_abs_cycles": 1e-4,
              "source": "newspec_section06.md §8.2 E6.10"},
    "RT-B5": {"label": "identical between codes", "period_rel_if_both_oscillate": 1e-6},
}

#: Table II printed temperatures used to pick the named stationary state among the roots of
#: f(T, V) = 0 at the printed V (model_nbo2.md §8, Table II reproduction table).
TABLE_II_PRINTED_T = {"Q_alpha": 307.0, "Q_beta": 1069.9, "Q_gamma": 648.6}

#: TV-B2 printed landmarks [newspec_b10_hybrid.md §2.1, table "DC curve landmarks"].
TVB2_LANDMARKS = [
    ("upper_fold", "upper fold (local max of v_m on insulating branch)", 394.928, 1.003363, 7.62332e-5),
    ("lower_fold", "lower fold (local min of v_m on insulating branch)", 717.188, 0.899617, 4.25535e-4),
    ("TC_minus", "T -> T_C- (insulating side)", 1070.0, 0.963637, 8.58775e-4),
    ("TC_plus", "T -> T_C+ (metallic side)", 1070.0, 0.785776, 7.00269e-4),
]

X0_COLD = (0.9, 300.0)   # IC1 cold start (V, T) [S6 §2.4, E6.06]


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else str(f)
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    return o


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=1))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_decisions(p: nb.NbO2Params) -> None:
    """DEC-NBO2-KB: k_B = 8.62e-5 eV/K in every Part II run."""
    assert p.kB == 8.62e-5, "DEC-NBO2-KB requires k_B = 8.62e-5 eV/K"


# --------------------------------------------------------------------------------------------
# TV-B1
# --------------------------------------------------------------------------------------------
def _f(s: str):
    return float(s) if s not in ("", None) else None


def evaluate_tvb1_row(r: dict, cache: dict) -> tuple[float, str]:
    """Evaluate one row of specs/testvec_nbo2.csv with the primary code. Returns (value, method)."""
    q, grp, form = r["quantity"], r["group"], (r["rth_form"] or None)
    kB = _f(r["kB_eV_per_K"]) or 8.62e-5
    Re = _f(r["Re_ohm"])
    p = nb.NbO2Params(kB=kB, Re=Re if Re is not None else 300.0)
    T_str = r["T_K"]
    met = None
    if T_str == "1070+":
        T, met = 1070.0, True
    else:
        T = _f(T_str)
    vm, vc = _f(r["v_m_V"]), _f(r["v_core_V"])

    if q == "G0":
        return p.G0, "Eq.(23)"
    if q.startswith("gamma"):
        return p.gamma, "g*Ea/(2kB)"
    if q.startswith("dTdt jump"):
        return nb.formA_jump(p), "M §7.3 item 4"
    if q.startswith("tau_th_ins"):
        return p.Rins * p.Cth, "Rins*Cth"
    if q.startswith("tau_th_met"):
        return p.Rmet * p.Cth, "Rmet*Cth"
    if q == "G(T)":
        return float(nb.G(T, p)), "Eq.(22)"
    if q == "dG/dT":
        return float(nb.dG_dT(T, p)), "Eq.(39)"
    if q == "b(T,v)":
        return float(nb.pf_b(T, vc, p)), "Eq.(5)"
    if q == "Gfull(T,v)":
        return float(nb.G_full(T, vc, p)), "Eq.(3)-(5), series for b<2"
    if q.startswith("Gfull(T,0)"):
        return float(nb.G_full(T, 0.0, p)), "Eq.(3) at v=0 (bracket 1/8)"
    if q == "Rth(T)":
        return float(nb.Rth(T, form, p, met)), f"Rth form {form}"
    if q == "dRth/dT":
        return float(nb.dRth_dT(T, form, p, met)), f"dRth/dT form {form} (stable)"
    if q == "v_core (simplified)":
        return float(nb.electrode_split(vm, T, p)[0]), "closed-form split"
    if q == "i_terminal (simplified)":
        return float(nb.electrode_split(vm, T, p)[1]), "closed-form split"
    if q == "v_core (full PF, implicit)":
        return nb.electrode_split_full(vm, T, p)[0], "brentq on h(v)"
    if q == "i_terminal (full PF, implicit)":
        return nb.electrode_split_full(vm, T, p)[1], "brentq on h(v)"
    if q.startswith("dT/dt (core only"):
        return float(nb.dTdt_core(vc, T, form, p, met)), "Eq.(24) core voltage"
    if grp.startswith("G6") and q == "dT/dt":
        return float(nb.dTdt_terminal(vm, T, form, p, met)), "M §3.5"
    if grp.startswith("G7"):
        cell = nb.Cell(_f(r["Vin_V"]), _f(r["RL_ohm"]), _f(r["C_F"]))
        V1, T1 = _f(r["V1_V"]), _f(r["T1_K"])
        dV, dT = nb.cell_rhs(V1, T1, cell, form or "A", p, met)
        return float(dV if q == "dVc/dt" else dT), "M §5.2"
    if grp.startswith("G8"):
        cell = nb.Cell(_f(r["Vin_V"]), _f(r["RL_ohm"]), _f(r["C_F"]))
        d = nb.pair_rhs(_f(r["V1_V"]), _f(r["V2_V"]), _f(r["T1_K"]), _f(r["T2_K"]), cell, _f(r["Cc_F"]), form or "A", p)
        idx = {"dV1/dt": 0, "dV2/dt": 1, "dT1/dt": 2, "dT2/dt": 3}[q]
        return float(d[idx]), "M §5.3"
    if grp.startswith("G9"):
        V, I = nb.dc_curve_core(T, form, p, met)
        return float(I if q.startswith("I_DC") else V), "Eqs.(25)-(26)"
    if grp.startswith("G10"):
        name = q[q.index("(Q_") + 1: q.index(")", q.index("(Q_"))]
        key = ("G10", vc, name)
        if key not in cache:
            roots = nb.stationary_T_core(vc, form, p)
            Tp = TABLE_II_PRINTED_T[name]
            pick = min(roots, key=lambda d: abs(d["T_K"] - Tp))
            ss = nb.small_signal_core(vc, pick["T_K"], form, p, pick["metallic"])
            cache[key] = (pick["T_K"], ss, [d["T_K"] for d in roots])
        Ts, ss, allr = cache[key]
        how = f"root of f(T,V)=0 nearest Table II T={TABLE_II_PRINTED_T[name]} K among {['%.6f' % x for x in allr]}"
        if q.startswith("T stationary"):
            return Ts, how
        if q.startswith("I ("):
            return ss["I_A"], "Eq.(21)/(26) at " + how
        if q.startswith("R1"):
            return ss["R1_ohm"], "Eq.(47)"
        if q.startswith("R2"):
            return ss["R2_ohm"], "Eq.(48) with c0+a12*b11 = a11*b12"
        if q.startswith("L ("):
            return ss["L_H"], "Eq.(49) with c0+a12*b11 = a11*b12"
        if q.startswith("pole"):
            return ss["pole_per_s"], "Eq.(50)"
    if grp.startswith("G11"):
        cell = nb.Cell(_f(r["Vin_V"]), _f(r["RL_ohm"]), _f(r["C_F"]))
        key = ("G11", cell, form)
        if key not in cache:
            cache[key] = nb.cell_equilibria(cell, form, p)
        eqs = cache[key]
        k = int(q[q.index("[") + 1: q.index("]")])
        e = eqs[k]
        if q.startswith("T_eq"):
            return e["T_K"], f"root {k} of R(T) (increasing T), Newton-polished; {len(eqs)} roots"
        if q.startswith("Vc_eq"):
            return e["V_V"], "N_V(T*)"
        if q.startswith("trace"):
            return e["trace"], "M §5.2 Jacobian"
        if q.startswith("det"):
            return e["det"], "M §5.2 Jacobian"
    raise KeyError(f"row {r['id']}: quantity {q!r} not mapped")


def run_tvb1(root: Path, out_dir: Path) -> dict:
    src = root / "specs" / "testvec_nbo2.csv"
    rows = list(csv.DictReader(src.open()))
    cache: dict = {}
    t0 = time.perf_counter()
    out_rows, n_pass, worst = [], 0, []
    group_stats: dict = {}
    for r in rows:
        x, how = evaluate_tvb1_row(r, cache)
        val = float(r["value"])
        rel_tol, abs_tol = float(r["rel_tol"]), float(r["abs_tol"])
        allowed = max(rel_tol * abs(val), abs_tol)
        err = abs(x - val)
        ok = err <= allowed
        n_pass += ok
        rel = err / abs(val) if val != 0 else float("inf") if err else 0.0
        o = dict(r)
        o.update({"computed": repr(float(x)), "abs_err": f"{err:.3e}", "rel_err": f"{rel:.3e}",
                  "allowed_err": f"{allowed:.3e}", "err_over_allowed": f"{(err / allowed) if allowed else 0.0:.3e}",
                  "pass": "PASS" if ok else "FAIL", "method": how})
        out_rows.append(o)
        g = group_stats.setdefault(r["group"], {"n": 0, "pass": 0, "max_err_over_allowed": 0.0, "max_rel_err": 0.0})
        g["n"] += 1
        g["pass"] += ok
        g["max_err_over_allowed"] = max(g["max_err_over_allowed"], err / allowed if allowed else 0.0)
        if math.isfinite(rel):
            g["max_rel_err"] = max(g["max_rel_err"], rel)
        worst.append((err / allowed if allowed else 0.0, r["id"]))
    wall = time.perf_counter() - t0
    path = out_dir / "TV-B1_testvec_nbo2_primary.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    worst.sort(reverse=True)
    return {"set": "TV-B1", "source": str(src.relative_to(root)), "n_rows": len(rows), "n_pass": int(n_pass),
            "pass": n_pass == len(rows), "groups": group_stats, "worst_err_over_allowed": worst[:8],
            "failures": [o["id"] for o in out_rows if o["pass"] == "FAIL"], "wall_time_s": wall, "output": path.name,
            "tolerance": TOLERANCES["TV-B1"]}


# --------------------------------------------------------------------------------------------
# TV-B2
# --------------------------------------------------------------------------------------------
def run_tvb2(out_dir: Path) -> dict:
    p = nb.DEFAULT
    _assert_decisions(p)
    t0 = time.perf_counter()
    lm = nb.dc_landmarks_formA(p)
    tol = TOLERANCES["TV-B2"]
    rows, ok_all = [], True
    for key, desc, T_s, V_s, i_s in TVB2_LANDMARKS:
        c = lm[key]
        dT, dV = abs(c["T_K"] - T_s), abs(c["v_m_V"] - V_s)
        di_rel = abs(c["i_A"] - i_s) / i_s
        ok = dT <= tol["dT_K"] and dV <= tol["dV_V"]
        ok_all &= ok
        rows.append({"landmark": key, "description": desc, "rth_form": "A", "Re_ohm": p.Re,
                     "T_K_spec": T_s, "v_m_V_spec": V_s, "i_A_spec": i_s,
                     "T_K": repr(c["T_K"]), "v_m_V": repr(c["v_m_V"]), "i_A": repr(c["i_A"]), "v_core_V": repr(c["v_core_V"]),
                     "abs_dT_K": f"{dT:.3e}", "abs_dV_V": f"{dV:.3e}", "rel_di_informational": f"{di_rel:.3e}",
                     "pass": "PASS" if ok else "FAIL",
                     "method": "brentq on analytic dv_m/dT = 0 (folds); R_ins / R_met at T_C (end points)"})
    path = out_dir / "TV-B2_dc_landmarks_primary.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return {"set": "TV-B2", "n_rows": len(rows), "n_pass": sum(r["pass"] == "PASS" for r in rows), "pass": bool(ok_all),
            "tolerance": tol, "rows": rows, "wall_time_s": time.perf_counter() - t0, "output": path.name,
            "note": "printed landmark T has 3 decimals, so the 1e-3 K tolerance is close to the print resolution (5e-4 K)"}


# --------------------------------------------------------------------------------------------
# unit self-checks (identities, Jacobians, symmetries) -- supplementary to the vector sets
# --------------------------------------------------------------------------------------------
def unit_selfchecks() -> dict:
    p = nb.DEFAULT
    out = {}
    T = np.linspace(990.0, 1150.0, 3201)
    lit, stab = nb.Rth_formB_literal(T, p), nb.Rth(T, "B", p)
    out["formB_literal_vs_stable_Rth_max_rel"] = float(np.max(np.abs(lit - stab) / stab))
    # literal Eq. (40) is only usable in float64 while (1 + exp(10|T - T_C|))^2 does not overflow
    # (|T - T_C| < ~35 K, model_nbo2.md §7.4); compare inside +-30 K
    Tn = np.linspace(1040.0, 1100.0, 1201)
    dl, ds = nb.dRth_formB_literal(Tn, p), nb.dRth_dT(Tn, "B", p)
    out["formB_literal_vs_stable_dRth_max_rel_within_30K"] = float(np.max(np.abs(dl - ds) / ds))
    # Jacobian vs central differences (cell and pair, all forms, away from T_C for Form A)
    worst = 0.0
    for form in nb.FORMS:
        for n, Cc in ((1, 0.0), (2, 1e-11)):
            net = nb.Network(nb.PS1, form, n=n, Cc=Cc)
            for x in ([0.95, 640.0], [0.82, 1500.0], [0.9, 1069.95]) if n == 1 else ([0.9, 0.85, 400.0, 1500.0], [0.95, 0.8, 1069.95, 700.0]):
                x = np.array(x, float)
                met = tuple(bool(x[n + j] > p.TC) for j in range(n))
                J = net.jac(x, met)
                h = np.r_[np.full(n, 1e-7), np.full(n, 1e-6)]
                Jfd = np.zeros_like(J)
                for k in range(2 * n):
                    e = np.zeros(2 * n)
                    e[k] = h[k]
                    Jfd[:, k] = (net.rhs(x + e, met) - net.rhs(x - e, met)) / (2 * h[k])
                scale = np.maximum(np.abs(J), np.abs(J).max(axis=1, keepdims=True) * 1e-6)
                worst = max(worst, float(np.max(np.abs(J - Jfd) / scale)))
    out["jacobian_vs_central_difference_max_rel"] = worst
    # pair sum / difference identities [S6 §3.4]
    net = nb.Network(nb.PS1, "A", n=2, Cc=1e-11)
    x = np.array([0.9, 0.85, 400.0, 1500.0])
    f = net.rhs(x, (False, True))
    r = (nb.PS1.Vin - x[:2]) / nb.PS1.RL - nb.device_current(x[:2], x[2:])
    out["pair_sigma_identity_rel"] = float(abs(nb.PS1.C * 0.5 * (f[0] + f[1]) - 0.5 * (r[0] + r[1])) / abs(0.5 * (r[0] + r[1])))
    out["pair_delta_identity_rel"] = float(abs((nb.PS1.C + 2e-11) * (f[0] - f[1]) - (r[0] - r[1])) / abs(r[0] - r[1]))
    # R2/L literal vs identity at the Table II states
    rels = []
    for V, Tp in ((0.5, 307.0), (0.65, 1069.9), (0.8, 648.6)):
        roots = nb.stationary_T_core(V, "B", p)
        Ts = min(roots, key=lambda d: abs(d["T_K"] - Tp))["T_K"]
        ss = nb.small_signal_core(V, Ts, "B", p)
        rels.append(abs(ss["R2_literal_ohm"] - ss["R2_ohm"]) / abs(ss["R2_ohm"]))
    out["R2_literal_vs_identity_rel_at_TableII"] = rels
    # equivalence of P2 characteristic polynomial roots and Jacobian eigenvalues is not part of this gate
    out["pass"] = (out["formB_literal_vs_stable_Rth_max_rel"] < 1e-14 and out["jacobian_vs_central_difference_max_rel"] < 1e-5
                   and out["formB_literal_vs_stable_dRth_max_rel_within_30K"] < 1e-9
                   and out["pair_sigma_identity_rel"] < 1e-12 and out["pair_delta_identity_rel"] < 1e-12)
    return out


# --------------------------------------------------------------------------------------------
# Single-cell reference transients (RT-B1, RT-B2, RT-B3, RT-B5)  [E6.06 regime tests]
# --------------------------------------------------------------------------------------------
def _traj_summary(traj: tr.Trajectory) -> dict:
    return {"solver": "scipy.integrate.solve_ivp(method='Radau', analytic jac, dense_output)",
            "tolerances": traj.tol.as_dict(), "t_start_s": traj.t_start, "t_end_s": traj.t_end,
            "wall_time_s": traj.wall_s, "stats": traj.stats, "n_switches": len(traj.switches),
            "n_ET_up": len(traj.events["ETup"][0]), "n_ET_down": len(traj.events["ETdown"][0]),
            "final_state": {"V_V": float(traj.x_end[0]), "T_K": float(traj.x_end[1])},
            "checks": tr.run_checks(traj)}


def _compared_cell(traj: tr.Trajectory) -> dict:
    """The quantities RT-B1/B2/B3/B5 compare, from one trajectory."""
    cs = tr.cycle_stats(traj)
    eq = tr.equilibrium_tests(traj)
    out = {"n_ET_up": cs["n_ET_up"], "final_state": eq["final_state"], "equilibrium_tests_pass": eq["pass"],
           "equilibrium_abs_dV_V": eq["abs_dV_V"], "equilibrium_abs_dT_K": eq["abs_dT_K"]}
    if cs.get("oscillating") and "period_mean_s" in cs:
        out.update({"period_mean_W_s": cs["period_mean_s"], "period_last_s": cs["period_last_s"],
                    "period_rel_spread_W": cs["period_rel_spread"], **{f"last_cycle_{k}": v for k, v in cs["last_cycle"].items()}})
    return out


def _delta(a: dict, b: dict) -> dict:
    d = {}
    for k, v in a.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k in b and isinstance(b[k], (int, float)):
            d[k] = {"abs": abs(b[k] - v), "rel": abs(b[k] - v) / abs(v) if v else None}
        elif isinstance(v, dict) and isinstance(b.get(k), dict):
            d[k] = _delta(v, b[k])
    return d


def cell_regime_pipeline(form: str, cell: nb.Cell, x0, t_h: float, log=print) -> dict:
    """E6.06 regime classification of one single-cell start, with every check the label needs.

    1. production run (S6 §5.2 tolerances) over t_h; if it oscillates and t_h < 60 periods, the
       horizon is extended to 80 periods and the run repeated (C1);
    2. equilibrium tests (final state vs Newton-refined equilibrium, stability, flat late window);
    3. cycle tests C1-C6: C4 horizon doubling and rtol 1e-9 -> 1e-11, C5 Floquet (variational
       with saltation / planar closed form / finite-difference return map), C6 balance identities;
    4. 4x horizon if neither label is reached (then 'undecided');
    5. rerun at tolerances / 10 with the same compared quantities and their changes."""
    p = nb.DEFAULT
    _assert_decisions(p)
    net = nb.Network(cell, form)
    out = {"form": form, "form_alias": nb.FORM_ALIASES[form], "circuit": {"Vin_V": cell.Vin, "RL_ohm": cell.RL, "C_F": cell.C},
           "initial_state": {"V_V": x0[0], "T_K": x0[1]}, "params": p.as_dict()}
    log(f"  production run form {form}, Vin={cell.Vin}, horizon {t_h:.3e} s")
    R0 = tr.integrate(net, x0, t_h)
    cs = tr.cycle_stats(R0)
    if cs.get("oscillating") and "period_mean_s" in cs and t_h < 60.0 * cs["period_mean_s"] and not tr.equilibrium_tests(R0)["pass"]:
        t_h = 80.0 * cs["period_mean_s"]
        log(f"  horizon extended to {t_h:.3e} s (80 periods)")
        R0 = tr.integrate(net, x0, t_h)
        cs = tr.cycle_stats(R0)
    out["horizon_s"] = t_h
    out["production"] = _traj_summary(R0)
    out["production"]["switch_log_first"] = R0.switches[:6]
    eq = tr.equilibrium_tests(R0)
    out["equilibrium_tests"] = eq
    out["cycle_stats"] = cs
    label, tests = None, {}
    if eq["pass"]:
        n_et = cs["n_ET_up"]
        T_star = eq["nearest_equilibrium"]["T_K"]
        if n_et >= 2:
            label = f"transient_oscillation({n_et})"
            tests["then_hot_equilibrium"] = bool(T_star > p.TC)
        elif T_star > p.TC and n_et >= 1:
            label = "latch_hot"
        else:
            label = f"equilibrium(T*={T_star:.6f} K)"
    elif cs.get("oscillating") and "period_mean_s" in cs:
        log("  cycle tests: horizon doubling, tight ladder run, Floquet, balance")
        P = cs["period_mean_s"]
        tests["C1"] = {"periods_in_horizon": cs["periods_in_horizon"], "cycles_in_second_half": cs["n_cycles_second_half"],
                       "pass": bool(cs["periods_in_horizon"] >= 60 and cs["n_cycles_second_half"] >= 20 and cs["window_ok"])}
        tests["C2"] = {"period_rel_spread_last20": cs["period_rel_spread"], "pass": bool(cs["period_rel_spread"] < 1e-6)}
        tests["C3"] = {"amplitude_rel_change": cs["amplitude_rel_change"],
                       "pass": bool(max(cs["amplitude_rel_change"].values()) < 1e-6)}
        R2h = tr.integrate(net, x0, 2 * t_h)
        cs2 = tr.cycle_stats(R2h)
        Rt = tr.integrate(net, x0, t_h, tr.LADDER_TIGHT)
        cst = tr.cycle_stats(Rt)
        tests["C4"] = {"period_2h_s": cs2["period_mean_s"], "rel_change_horizon_doubling": abs(cs2["period_mean_s"] / P - 1),
                       "period_rtol1e-11_s": cst["period_mean_s"], "rel_change_rtol_1e-9_to_1e-11": abs(cst["period_mean_s"] / P - 1),
                       "tight_tolerances": tr.LADDER_TIGHT.as_dict(), "wall_2h_s": R2h.wall_s, "wall_tight_s": Rt.wall_s}
        tests["C4"]["pass"] = bool(tests["C4"]["rel_change_horizon_doubling"] < 1e-7 and tests["C4"]["rel_change_rtol_1e-9_to_1e-11"] < 1e-6)
        mono = tr.monodromy_cell(net, cs["section_state"], tr.LADDER_TIGHT)
        fd = tr.return_map_fd(net, cs["section_state"], 1e-6, tr.LADDER_TIGHT)
        Mn = float(np.linalg.norm(np.array(mono["M"])))
        res_var = 64 * np.finfo(float).eps * max(Mn, 1.0)
        res_fd = 2 * tr.LADDER_TIGHT.rtol * abs(cs["section_state"][0]) / (2 * fd["h_V"])
        mu2c, mu2v = mono["mu2_closed_form"], mono["mu2_variational"]
        if abs(mu2c) > 1e3 * res_var:
            c5_mode = "relative"
            agree = mono["closed_vs_variational_rel"] < 1e-5
        else:
            c5_mode = "resolution_limited"
            agree = abs(mu2v) <= res_var and abs(fd["mu2_fd"]) <= res_fd
        tests["C5"] = {"mu2_closed_form": mu2c, "ln_mu2_closed_form": mono["int_trJ_dt"] + math.log(mono["saltation_product"]),
                       "mu2_variational": mu2v, "mu2_fd": fd["mu2_fd"], "trivial_multiplier_error": mono["trivial_multiplier_error"],
                       "variational_resolution": res_var, "fd_resolution": res_fd, "comparison_mode": c5_mode,
                       "strict_relative_agreement_1e-5": (mono["closed_vs_variational_rel"] < 1e-5),
                       "monodromy": mono, "finite_difference": fd}
        tests["C5"]["pass"] = bool(abs(mu2c) < 0.99 and abs(mu2v) < 0.99 and agree and mono["trivial_multiplier_error"] < 1e-6)
        t_a, t_b = cs["last_cycle_t_s"]
        bal = tr.balance_identities_cell(R0, t_a, t_b)
        tests["C6"] = {**bal, "pass": bool(bal["electrical_rel_residual"] < 1e-6 and bal["thermal_rel_residual"] < 1e-6)}
        if all(tests[k]["pass"] for k in ("C1", "C2", "C3", "C4", "C5", "C6")):
            label = "cycle"
    if label is None:
        log("  neither label reached: 4x horizon rerun")
        R4 = tr.integrate(net, x0, 4 * t_h)
        eq4, cs4 = tr.equilibrium_tests(R4), tr.cycle_stats(R4)
        out["four_x_horizon"] = {"summary": _traj_summary(R4), "equilibrium_tests": eq4, "cycle_stats": cs4}
        label = "undecided"
        if eq4["pass"]:
            label = "latch_hot" if (eq4["nearest_equilibrium"]["T_K"] > p.TC and cs4["n_ET_up"] == 1) else \
                (f"transient_oscillation({cs4['n_ET_up']})" if cs4["n_ET_up"] >= 2 else "equilibrium")
    out["regime_label"] = label
    out["regime_tests"] = tests
    compared = _compared_cell(R0)
    if "C5" in tests:
        # mu2 itself (~1e-165 at PS-1) is below float64 resolution; ln(mu2) from the planar closed
        # form is the comparable Floquet quantity (C5 note in the JSON)
        compared["ln_mu2_closed_form"] = tests["C5"]["ln_mu2_closed_form"]
    out["compared"] = compared
    log("  rerun at tolerances / 10")
    Rd = tr.integrate(net, x0, t_h, tr.PRODUCTION.divided(10.0))
    cd = _compared_cell(Rd)
    out["rerun_tol_div10"] = {"summary": _traj_summary(Rd), "compared": cd, "change_vs_production": _delta(compared, cd)}
    out["_trajectory"] = R0
    return out


def _save_trace(path: Path, traj: tr.Trajectory, dt: float = 2.5e-10) -> None:
    n = traj.net.n
    t = np.arange(traj.t_start, traj.t_end, dt)
    X = np.array([traj.x(s) for s in t]).T
    ev = {f"{k}_node{j}_s": traj.event_times(k, j) for k in ("ETup", "ETdown", "EVup", "Vmax", "Vmin", "Tmax", "Tmin")
          for j in range(n)}
    sw = np.array([[s["t_s"], s["node"], s["direction"]] for s in traj.switches]) if traj.switches else np.zeros((0, 3))
    np.savez_compressed(path, time_s=t, states=X, state_names=np.array([f"V{j+1}_V" for j in range(n)] + [f"T{j+1}_K" for j in range(n)]),
                        switch_log_t_node_dir=sw, **ev)


def run_cell_rt(name: str, form: str, cell: nb.Cell, t_h: float, out_dir: Path, log=print) -> dict:
    t0 = time.perf_counter()
    res = cell_regime_pipeline(form, cell, X0_COLD, t_h, log=log)
    traj = res.pop("_trajectory")
    _save_trace(out_dir / f"{name}_trace.npz", traj)
    res["reference_transient"] = name
    key = name.split("_")[0]                       # "RT-B3_formA" -> "RT-B3"
    res["tolerance_vs_verifier"] = TOLERANCES["RT-B1"] if key == "RT-B2" else TOLERANCES[key]
    res["trace_file"] = f"{name}_trace.npz"
    res["wall_time_total_s"] = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------------------------
# RT-B4: coupled pair
# --------------------------------------------------------------------------------------------
def run_rtb4(form: str, out_dir: Path, name: str, phase_offset: float = 0.45, phi1: float = 0.2, dV2: float = 0.0,
             n_cycles: int = 150, log=print) -> dict:
    """Pair at PS-1 (C_c = 0.1*C) from node 1 at x_cyc(0.2), node 2 at x_cyc(0.2 + 0.45) (E6.10 slice B1
    convention, dV2 = 0); isolated cycle from the cold-start isolated run (>= 40 periods) [S6 §5.6]."""
    p = nb.DEFAULT
    _assert_decisions(p)
    t0 = time.perf_counter()
    Cc = 0.1 * nb.PS1.C
    iso_net = nb.Network(nb.PS1, form)
    log(f"  isolated run form {form} for x_cyc")
    iso = tr.integrate(iso_net, X0_COLD, 1e-5)
    cs = tr.cycle_stats(iso)
    assert cs["periods_in_horizon"] >= 40
    t_a, t_b = cs["last_cycle_t_s"]
    P0 = t_b - t_a
    x1 = tr.cell_phase_state(iso, phi1)
    x2 = tr.cell_phase_state(iso, phi1 + phase_offset)
    x0 = np.array([x1[0], x2[0] + dV2, x1[1], x2[1]])
    for Tj in x0[2:]:
        assert abs(Tj - p.TC) >= 0.5, "IC within 0.5 K of T_C [S6 §5.1]"
    V_star = cs["V_star_V"]
    net2 = nb.Network(nb.PS1, form, n=2, Cc=Cc)
    out = {"reference_transient": name, "form": form, "form_alias": nb.FORM_ALIASES[form],
           "circuit": {"Vin_V": nb.PS1.Vin, "RL_ohm": nb.PS1.RL, "C_F": nb.PS1.C, "Cc_F": Cc, "Cc_over_C": 0.1},
           "isolated_cycle": {"P0_s": P0, "t_a_s": t_a, "t_b_s": t_b, "V_star_V": V_star, "wall_s": iso.wall_s,
                              "tolerances": iso.tol.as_dict()},
           "start": {"phi1_cycles": phi1, "phase_offset_cycles": phase_offset, "dV2_V": dV2,
                     "x0": {"V1_V": x0[0], "V2_V": x0[1], "T1_K": x0[2], "T2_K": x0[3]},
                     "initial_branches_formA": [bool(x0[2] > p.TC), bool(x0[3] > p.TC)] if form == "A" else None,
                     "invariant_start": False},
           "tolerance_vs_verifier": TOLERANCES["RT-B4"], "params": p.as_dict()}

    def one(tol, horizon_cycles):
        t_h = horizon_cycles * P0
        R = tr.integrate(net2, x0, t_h, tol, V_star=V_star, extrema=False)
        ldT = tr.locking_diagnostic(R.event_times("ETup", 0), R.event_times("ETup", 1), R.t_start, R.t_end)
        ldV = tr.locking_diagnostic(R.event_times("EVup", 0), R.event_times("EVup", 1), R.t_start, R.t_end)
        summ = {"solver": "scipy.integrate.solve_ivp(method='Radau', analytic jac, dense_output)",
                "tolerances": tol.as_dict(), "horizon_isolated_periods": horizon_cycles, "t_end_s": R.t_end,
                "wall_time_s": R.wall_s, "stats": R.stats, "n_switches": len(R.switches),
                "n_ET_up": [len(R.events["ETup"][0]), len(R.events["ETup"][1])],
                "final_state": R.x_end.tolist(), "checks": tr.run_checks(R),
                "grazing_switches": sum(s["grazing"] for s in R.switches)}
        return R, ldT, ldV, summ

    log(f"  pair run form {form}, {n_cycles} isolated periods")
    R, ldT, ldV, summ = one(tr.PRODUCTION, n_cycles)
    horizon_used = n_cycles
    if not ldT["locked"]:
        log("  not locked: 4x horizon rerun")
        out["first_attempt"] = {"summary": summ, "LD_ET": ldT}
        horizon_used = 4 * n_cycles
        R, ldT, ldV, summ = one(tr.PRODUCTION, horizon_used)
    label = ldT["label"] if ldT["locked"] else "undecided"
    out["production"] = summ
    out["LD_ET"] = ldT
    out["LD_EV"] = ldV
    out["LD_label"] = label
    out["theta_mean_ET_cycles"] = ldT.get("theta_mean_cycles")
    out["theta_mean_EV_cycles"] = ldV.get("theta_mean_cycles")
    if ldT.get("theta_mean_cycles") is not None and ldV.get("theta_mean_cycles") is not None:
        out["ET_vs_EV_theta_circ_dist"] = tr.circ_dist(ldT["theta_mean_cycles"], ldV["theta_mean_cycles"])
    _save_trace(out_dir / f"{name}_trace.npz", R, dt=5e-10)
    out["trace_file"] = f"{name}_trace.npz"
    if horizon_used > n_cycles:
        # laptop rule: a 4x-horizon pair rerun at tolerances / 10 would exceed 5 minutes; defer it
        out["rerun_tol_div10"] = {"deferred": "4x horizon was needed; the /10 rerun exceeds the 5-minute laptop limit"}
        out["wall_time_total_s"] = time.perf_counter() - t0
        return out
    log("  rerun at tolerances / 10")
    Rd, ldTd, ldVd, summd = one(tr.PRODUCTION.divided(10.0), horizon_used)
    out["rerun_tol_div10"] = {"summary": summd, "LD_label": ldTd["label"] if ldTd["locked"] else "undecided",
                              "theta_mean_ET_cycles": ldTd.get("theta_mean_cycles"),
                              "theta_mean_EV_cycles": ldVd.get("theta_mean_cycles"),
                              "theta_change_ET_cycles": (tr.circ_dist(ldTd["theta_mean_cycles"], ldT["theta_mean_cycles"])
                                                         if ldTd.get("theta_mean_cycles") is not None and ldT.get("theta_mean_cycles") is not None else None),
                              "P1_mean_s": ldTd.get("P1_mean_s"),
                              "P1_rel_change": (abs(ldTd["P1_mean_s"] / ldT["P1_mean_s"] - 1) if ldTd.get("P1_mean_s") and ldT.get("P1_mean_s") else None)}
    out["wall_time_total_s"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------------------------------
# entry point (called by run_gate.py)
# --------------------------------------------------------------------------------------------
CODE_FILES = ["partii_models/nbo2.py", "partii_models/nbo2_transients.py", "partii_models/gate_nbo2.py",
              "run_gate.py", "tests/test_nbo2.py"]
SPEC_FILES = ["specs/model_nbo2.md", "specs/newspec_section06.md", "specs/newspec_b10_hybrid.md",
              "specs/testvec_nbo2.csv", "specs/inventory.md", "specs/decisions.md"]


def _update_metadata(root: Path, out_dir: Path, date: str, argv: list, sub: str, wall: float) -> None:
    here = Path(__file__).resolve().parents[1]   # models/primary
    path = out_dir / "metadata.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    hashes = {f: _sha256(here / f) for f in CODE_FILES if (here / f).exists()}
    meta.update({
        "gate": "GATE-NBO2 (inventory.md §2.5)", "lineage": "primary (Python)",
        "date": date,
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "mpmath": __import__("mpmath").__version__, "platform": platform.platform()},
        "spec_sha256": {f: _sha256(root / f) for f in SPEC_FILES},
        "code_sha256_latest": hashes,
        "decisions_applied": ["DEC-NBO2-FORM (Form A primary, Form B mandatory twin, Form C legacy only)",
                              "DEC-NBO2-KB (k_B = 8.62e-5 eV/K)"],
        "tolerances": TOLERANCES,
    })
    runs = meta.setdefault("runs", {})
    runs[sub] = {"command_line": " ".join(argv), "code_sha256": hashes, "wall_time_s": wall, "date": date}
    own = [f for f in CODE_FILES if f != "run_gate.py"]   # run_gate.py is shared with the other gates
    meta["nbo2_code_hash_consistent_across_runs"] = len({json.dumps({f: r["code_sha256"].get(f) for f in own}, sort_keys=True)
                                                         for r in runs.values()}) == 1
    _write_json(path, meta)


def run(root: Path, out_dir: Path, date: str, argv: list) -> dict:
    ap = argparse.ArgumentParser(prog="run_gate.py nbo2")
    ap.add_argument("--only", default="tv", choices=["tv", "rtb1", "rtb2", "rtb3", "rtb4", "rtb4b", "rtb5", "all"])
    args, _ = ap.parse_known_args(argv[2:] if len(argv) > 2 else [])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = ["tv", "rtb1", "rtb2", "rtb3", "rtb4", "rtb4b", "rtb5"] if args.only == "all" else [args.only]
    summary_path = out_dir / "selfcheck_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    result = {"overall_pass": True, "summary_keys": []}
    log = lambda s: print(s, flush=True)
    for sub in subs:
        t0 = time.perf_counter()
        log(f"[nbo2] {sub}")
        if sub == "tv":
            b1 = run_tvb1(root, out_dir)
            b2 = run_tvb2(out_dir)
            uc = unit_selfchecks()
            _write_json(out_dir / "TV-B1_summary.json", b1)
            _write_json(out_dir / "TV-B2_summary.json", b2)
            _write_json(out_dir / "unit_selfchecks.json", uc)
            summary["TV-B1"] = {k: b1[k] for k in ("n_rows", "n_pass", "pass", "failures", "worst_err_over_allowed")}
            summary["TV-B2"] = {"n_rows": b2["n_rows"], "n_pass": b2["n_pass"], "pass": b2["pass"],
                                "max_dT_K": max(float(r["abs_dT_K"]) for r in b2["rows"]),
                                "max_dV_V": max(float(r["abs_dV_V"]) for r in b2["rows"])}
            summary["unit_selfchecks_pass"] = uc["pass"]
            result.update({"TV-B1": {**b1, "wall_time_s": b1["wall_time_s"]}, "TV-B2": b2})
            result["summary_keys"] += ["TV-B1", "TV-B2"]
            result["overall_pass"] &= b1["pass"] and b2["pass"]
        elif sub in ("rtb1", "rtb2", "rtb5"):
            name, form, cell = {"rtb1": ("RT-B1", "A", nb.PS1), "rtb2": ("RT-B2", "B", nb.PS1),
                                "rtb5": ("RT-B5", "C", nb.PSL)}[sub]
            res = run_cell_rt(name, form, cell, 1e-5, out_dir, log)
            _write_json(out_dir / f"{name}.json", res)
            summary[name] = {"label": res["regime_label"], **{k: res["compared"].get(k) for k in
                             ("period_mean_W_s", "last_cycle_V_max_V", "last_cycle_V_min_V", "last_cycle_T_max_K")},
                             "rerun_div10_period_rel_change": res["rerun_tol_div10"]["change_vs_production"].get("period_mean_W_s", {}).get("rel")}
        elif sub == "rtb3":
            both = {}
            for form in ("A", "B"):
                res = run_cell_rt(f"RT-B3_form{form}", form, nb.PSL, 2e-6, out_dir, log)
                both[form] = res
                _write_json(out_dir / f"RT-B3_form{form}.json", res)
                eq = res["equilibrium_tests"]
                summary[f"RT-B3_form{form}"] = {"label": res["regime_label"], "final_state": eq["final_state"],
                                                "refined_equilibrium": {"V_V": eq["nearest_equilibrium"]["V_V"], "T_K": eq["nearest_equilibrium"]["T_K"]},
                                                "abs_dV_V": eq["abs_dV_V"], "abs_dT_K": eq["abs_dT_K"],
                                                "endpoint_within_1e-8V_1e-5K": bool(eq["abs_dV_V"] <= 1e-8 and eq["abs_dT_K"] <= 1e-5)}
        elif sub in ("rtb4", "rtb4b"):
            form, name = ("A", "RT-B4") if sub == "rtb4" else ("B", "RT-B4_formB_supplement")
            res = run_rtb4(form, out_dir, name, log=log)
            _write_json(out_dir / f"{name}.json", res)
            summary[name] = {"LD_label": res["LD_label"], "theta_mean_ET_cycles": res["theta_mean_ET_cycles"],
                             "theta_mean_EV_cycles": res["theta_mean_EV_cycles"],
                             "rerun_div10_label": res["rerun_tol_div10"].get("LD_label"),
                             "rerun_div10_theta_change_cycles": res["rerun_tol_div10"].get("theta_change_ET_cycles")}
        wall = time.perf_counter() - t0
        log(f"[nbo2] {sub} done in {wall:.1f} s")
        _update_metadata(root, out_dir, date, argv, sub, wall)
        _write_json(summary_path, summary)
    result["summary"] = summary
    return result
