"""E6.00 ngspice lineage: cycle analysis of one stored ngspice trajectory (accepted points only).

Usage: python3 -I analyze.py <data_dir> <run_id> [--save-window | --save-window-light]

Reads <run_id>_traj.npz and <run_id>_run.json, writes <run_id>_analysis.json and, with
--save-window, <run_id>_window.npz (accepted points and a uniform 10 ps resampling of v, T, i over W;
--save-window-light stores the uniform resampling and the event arrays only).

Definitions (spec §5.6, E6.06, §5.3/A06.14, §3.7, §3.8):
- E_T: T crosses TC upward. Crossing times by linear interpolation between accepted points.
- W: the last 20 complete cycles between consecutive E_T events; it must lie in the second half.
- Cycle tests: C1 (horizon >= 60 periods, >= 20 cycles in the second half), C2 (period relative
  spread over W), C3 (relative change of V and T extremes between the two halves of W), C5 (mu2
  by the planar closed form ln mu2 = integral of tr J over one period; Form B, no saltation term),
  C6 (both balance identities of §3.8 written for the current-driven cells). C4 is evaluated by
  summarize.py across runs.
- Exit report over the whole periods of W: T_min, T_max, time-weighted fractions with T > 2000 K and
  T > TC (piecewise-linear T between accepted points), the phase interval of each exit, max |v|
  (core) and max |i|.

Quadrature for ln mu2 (two estimates, both along the ngspice accepted points):
- 'trap': trapezoid rule on the accepted points.
- 'hybrid' (reported value): outside the band |T - TC| < 3 K, 4-point Gauss-Legendre per accepted
  interval on the cubic Hermite interpolant (end slopes = spec RHS at the accepted states). In an
  accepted interval that touches the band, the J22 part is integrated in T, int J22 dt =
  int J22/f_T dT (V linear in T, composite 4-point Gauss-Legendre with <= 0.01 K panels), which
  resolves the 0.44 K logistic layer that a single ngspice step crosses; the J11 part stays
  trapezoidal. The T-substitution needs T monotone in the interval (f_T of one sign, checked).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e600_lib as L  # noqa: E402

DATA, RUN = Path(sys.argv[1]), sys.argv[2]
SAVE_W = "--save-window" in sys.argv
SAVE_WL = "--save-window-light" in sys.argv
meta = json.loads((DATA / f"{RUN}_run.json").read_text())
cell = meta["cell"]
z = np.load(meta.get("traj_path", str(DATA / f"{RUN}_traj.npz")))
t, V, T = z["time_s"], z["V_state_V"], z["T_K"]
tstop = meta["solver"]["tstop_s"]
NW = 20
T_HOT = 2000.0
BAND = 3.0
GL_X, GL_W = np.polynomial.legendre.leggauss(4)


def crossings(t, y, level, direction):
    if direction > 0:
        k = np.where((y[:-1] <= level) & (y[1:] > level))[0]
    else:
        k = np.where((y[:-1] > level) & (y[1:] <= level))[0]
    return t[k] + (level - y[k]) / (y[k + 1] - y[k]) * (t[k + 1] - t[k])


def interp_state(tq):
    return np.interp(tq, t, V), np.interp(tq, t, T)


def segment(ta, tb):
    """Accepted points strictly inside (ta, tb) plus linearly interpolated end states."""
    m = (t > ta) & (t < tb)
    Va, Ta = interp_state(ta)
    Vb, Tb = interp_state(tb)
    return (np.concatenate([[ta], t[m], [tb]]), np.concatenate([[Va], V[m], [Vb]]),
            np.concatenate([[Ta], T[m], [Tb]]))


def time_above(ts, ys, level):
    """Time with y > level and the list of (enter, leave) intervals, y piecewise linear."""
    tot, ivs, start = 0.0, [], (ts[0] if ys[0] > level else None)
    tiny = 1e-9 * (ts[-1] - ts[0])
    for k in range(ts.size - 1):
        y0, y1, t0, t1 = ys[k], ys[k + 1], ts[k], ts[k + 1]
        a0, a1 = y0 > level, y1 > level
        if a0 and a1:
            tot += t1 - t0
        elif a0 != a1:
            tc = t0 + (level - y0) / (y1 - y0) * (t1 - t0)
            if a0:
                tot += tc - t0
                ivs.append((start, tc))
                start = None
            else:
                tot += t1 - tc
                start = tc
    if start is not None:
        ivs.append((start, ts[-1]))
    # drop zero-length intervals created by rounding of the interpolated end state at T = TC
    ivs = [(a, b) for a, b in ivs if b - a > tiny]
    return tot, ivs


def lnmu2_period(ts, Vs, Ts):
    J11, J22 = L.jac_terms(cell, Vs, Ts)
    trap = float(np.trapezoid(J11 + J22, ts))
    band = (np.minimum(Ts[:-1], Ts[1:]) < L.TC + BAND) & (np.maximum(Ts[:-1], Ts[1:]) > L.TC - BAND)
    kb = np.where(band)[0]
    kn = np.where(~band)[0]
    # non-band intervals: Hermite-GL of tr J
    tot = 0.0
    if kn.size:
        tsa, tsb = ts[kn], ts[kn + 1]
        Va, Vb, Ta, Tb = Vs[kn], Vs[kn + 1], Ts[kn], Ts[kn + 1]
        dVa, dTa = L.rhs(cell, Va, Ta)
        dVb, dTb = L.rhs(cell, Vb, Tb)
        h = tsb - tsa
        for x, w in zip(GL_X, GL_W):
            s = 0.5 * (x + 1.0)
            h00, h10, h01, h11 = 2*s**3 - 3*s**2 + 1, s**3 - 2*s**2 + s, -2*s**3 + 3*s**2, s**3 - s**2
            Vq = h00 * Va + h10 * h * dVa + h01 * Vb + h11 * h * dVb
            Tq = h00 * Ta + h10 * h * dTa + h01 * Tb + h11 * h * dTb
            tot += np.sum(0.5 * w * h * L.trJ(cell, Vq, Tq))
    diag = {"n_band_intervals": int(kb.size), "band_dt_model_over_dt_ngspice": [], "band_monotone_ok": True,
            "band_contrib_J22": []}
    for k in kb:
        h = ts[k + 1] - ts[k]
        j11a, _ = L.jac_terms(cell, Vs[k], Ts[k])
        j11b, _ = L.jac_terms(cell, Vs[k + 1], Ts[k + 1])
        tot += 0.5 * h * (j11a + j11b)
        Ta_, Tb_ = Ts[k], Ts[k + 1]
        dTT = Tb_ - Ta_
        npan = max(1, int(np.ceil(abs(dTT) / 0.01)))
        edges = np.linspace(Ta_, Tb_, npan + 1)
        Tn = (0.5 * (edges[:-1] + edges[1:])[:, None] + 0.5 * np.diff(edges)[:, None] * GL_X[None, :]).ravel()
        Wn = (0.5 * np.diff(edges)[:, None] * GL_W[None, :]).ravel()
        Vn = Vs[k] + (Vs[k + 1] - Vs[k]) * (Tn - Ta_) / dTT if dTT != 0 else np.full_like(Tn, Vs[k])
        _, fT = L.rhs(cell, Vn, Tn)
        _, J22n = L.jac_terms(cell, Vn, Tn)
        ok = dTT != 0 and np.all(np.sign(fT) == np.sign(dTT)) and np.all(np.abs(fT) > 0)
        if not ok:
            diag["band_monotone_ok"] = False
            _, j22a = L.jac_terms(cell, Vs[k], Ts[k])
            _, j22b = L.jac_terms(cell, Vs[k + 1], Ts[k + 1])
            tot += 0.5 * h * (j22a + j22b)
            continue
        c = float(np.sum(Wn * J22n / fT))
        dt_model = float(np.sum(Wn / fT))
        tot += c
        diag["band_contrib_J22"].append(c)
        diag["band_dt_model_over_dt_ngspice"].append(dt_model / h)
    r = np.array(diag["band_dt_model_over_dt_ngspice"]) if diag["band_dt_model_over_dt_ngspice"] else np.array([np.nan])
    diag["band_dt_ratio_min"], diag["band_dt_ratio_max"] = float(np.nanmin(r)), float(np.nanmax(r))
    diag["band_J22_integral_sum"] = float(np.sum(diag["band_contrib_J22"]))
    del diag["band_dt_model_over_dt_ngspice"], diag["band_contrib_J22"]
    return float(tot), trap, diag


# ---------------- events, window ----------------
E_up = crossings(t, T, L.TC, +1)
E_dn = crossings(t, T, L.TC, -1)
res = {"run_id": RUN, "cell": cell, "tstop_s": tstop, "n_accepted": int(t.size),
       "n_E_T": int(E_up.size)}
if E_up.size < NW + 1:
    res["label_note"] = "fewer than 21 E_T events"
    (DATA / f"{RUN}_analysis.json").write_text(json.dumps(res, indent=1))
    raise SystemExit("too few E_T events")
Ew = E_up[-(NW + 1):]
Pk = np.diff(Ew)
Pbar = float(Pk.mean())
res["window"] = {"t_start_s": float(Ew[0]), "t_end_s": float(Ew[-1]), "in_second_half": bool(Ew[0] >= tstop / 2)}
res["period_s"] = Pbar
res["periods_in_W_s"] = Pk.tolist()
res["horizon_in_periods"] = tstop / Pbar
res["cycles_in_second_half"] = int(np.sum((E_up[:-1] >= tstop / 2) & (E_up[1:] <= tstop)))
res["E_T_up_s"] = E_up.tolist()
res["E_T_down_s"] = E_dn.tolist()

# ---------------- per-period quantities ----------------
per = []
for k in range(NW):
    ta, tb = Ew[k], Ew[k + 1]
    ts, Vs, Ts = segment(ta, tb)
    i, vc = L.device(cell, Vs, Ts)
    P = tb - ta
    hot, hot_iv = time_above(ts, Ts, T_HOT)
    met, met_iv = time_above(ts, Ts, L.TC)
    ln_h, ln_t, dg = lnmu2_period(ts, Vs, Ts)
    # balance identities (§3.8, current drive): electrical  I0*V = i*v + i^2*Re (+ d/dt C V^2/2)
    #                                           thermal     i*v = (T - Tamb)/Rth (+ d/dt Cth T)
    Ein = np.trapezoid(L.I0 * Vs, ts)
    Ecore = np.trapezoid(i * vc, ts)
    ERe = np.trapezoid(i ** 2 * L.Re, ts) if cell == "F11V1" else 0.0
    Ecool = np.trapezoid((Ts - L.Tamb) / L.RthB(Ts), ts)
    per.append({
        "t_a_s": float(ta), "P_s": float(P),
        "V_max": float(Vs.max()), "V_min": float(Vs.min()),
        "vcore_max": float(vc.max()), "vcore_min": float(vc.min()),
        "T_max": float(Ts.max()), "T_min": float(Ts.min()),
        "i_max": float(np.abs(i).max()), "abs_vcore_max": float(np.abs(vc).max()),
        "frac_T_gt_2000": hot / P, "frac_T_gt_TC": met / P,
        "exit_2000_phase": [((a - ta) / P, (b - ta) / P) for a, b in hot_iv],
        "exit_TC_phase": [((a - ta) / P, (b - ta) / P) for a, b in met_iv],
        "ln_mu2_hybrid": ln_h, "ln_mu2_trap": ln_t, "ln_mu2_diag": dg,
        "balance_electrical_rel": float((Ein - Ecore - ERe) / Ein),
        "balance_electrical_boundary_term_rel": float(0.5 * L.Ccap * (Vs[-1] ** 2 - Vs[0] ** 2) / Ein),
        "balance_thermal_rel": float((Ecore - Ecool) / Ecore),
        "balance_thermal_boundary_term_rel": float(L.Cth * (Ts[-1] - Ts[0]) / Ecore),
        "n_points": int(ts.size),
    })
res["per_period"] = per
arr = lambda key: np.array([p[key] for p in per])
half1, half2 = slice(0, NW // 2), slice(NW // 2, NW)


def rel_change(key, fmax):
    a1 = fmax(arr(key)[half1])
    a2 = fmax(arr(key)[half2])
    return float(abs(a2 - a1) / abs(a1))


def phase_mean(key):
    n = {len(p[key]) for p in per}
    if n == {0}:
        return "none (no exit in any period of W)"
    if n == {1}:
        return np.mean([p[key][0] for p in per], axis=0).tolist()
    return "see per_period"


ln_h = arr("ln_mu2_hybrid")
ln_t = arr("ln_mu2_trap")
Ptot = float(np.sum(Pk))
summary = {
    "period_s": Pbar,
    "frequency_Hz": 1.0 / Pbar,
    "V_state_max": float(arr("V_max").max()), "V_state_min": float(arr("V_min").min()),
    "v_core_max": float(arr("vcore_max").max()), "v_core_min": float(arr("vcore_min").min()),
    "T_max": float(arr("T_max").max()), "T_min": float(arr("T_min").min()),
    "max_abs_i_A": float(arr("i_max").max()), "max_abs_v_core_V": float(arr("abs_vcore_max").max()),
    "exit_frac_T_gt_2000_W": float(np.sum(arr("frac_T_gt_2000") * Pk) / Ptot),
    "exit_frac_T_gt_TC_W": float(np.sum(arr("frac_T_gt_TC") * Pk) / Ptot),
    "exit_frac_T_gt_2000_per_period_minmax": [float(arr("frac_T_gt_2000").min()), float(arr("frac_T_gt_2000").max())],
    "exit_frac_T_gt_TC_per_period_minmax": [float(arr("frac_T_gt_TC").min()), float(arr("frac_T_gt_TC").max())],
    "exit_2000_phase_intervals_mean": phase_mean("exit_2000_phase"),
    "exit_TC_phase_intervals_mean": phase_mean("exit_TC_phase"),
    "n_exits_2000_per_period": sorted({len(p["exit_2000_phase"]) for p in per}),
    "n_exits_TC_per_period": sorted({len(p["exit_TC_phase"]) for p in per}),
    "ln_mu2_hybrid_mean": float(ln_h.mean()), "ln_mu2_hybrid_spread": float(ln_h.max() - ln_h.min()),
    "ln_mu2_trap_mean": float(ln_t.mean()), "ln_mu2_trap_spread": float(ln_t.max() - ln_t.min()),
    "ln_mu2_hybrid_minus_trap": float(ln_h.mean() - ln_t.mean()),
    "mu2_hybrid": float(np.exp(ln_h.mean())),
    "band_monotone_ok_all": all(p["ln_mu2_diag"]["band_monotone_ok"] for p in per),
    "band_dt_ratio_range": [min(p["ln_mu2_diag"]["band_dt_ratio_min"] for p in per),
                            max(p["ln_mu2_diag"]["band_dt_ratio_max"] for p in per)],
    "band_J22_integral_per_period_mean": float(np.mean([p["ln_mu2_diag"]["band_J22_integral_sum"] for p in per])),
    "balance_electrical_rel_maxabs": float(np.abs(arr("balance_electrical_rel")).max()),
    "balance_thermal_rel_maxabs": float(np.abs(arr("balance_thermal_rel")).max()),
    "balance_electrical_boundary_term_rel_maxabs": float(np.abs(arr("balance_electrical_boundary_term_rel")).max()),
    "balance_thermal_boundary_term_rel_maxabs": float(np.abs(arr("balance_thermal_boundary_term_rel")).max()),
}
res["summary"] = summary
tests = {
    "C1": {"horizon_in_periods": tstop / Pbar, "cycles_in_second_half": res["cycles_in_second_half"],
           "W_in_second_half": res["window"]["in_second_half"],
           "pass": bool(tstop / Pbar >= 60 and res["cycles_in_second_half"] >= 20 and res["window"]["in_second_half"])},
    "C2": {"period_rel_spread_W": float((Pk.max() - Pk.min()) / Pbar)},
    "C3": {"V_max": rel_change("V_max", np.max), "V_min": rel_change("V_min", np.min),
           "T_max": rel_change("T_max", np.max), "T_min": rel_change("T_min", np.min)},
    "C5": {"ln_mu2": float(ln_h.mean()), "abs_mu2_lt_0.99": bool(ln_h.mean() < np.log(0.99))},
    "C6": {"electrical_rel_maxabs": summary["balance_electrical_rel_maxabs"],
           "thermal_rel_maxabs": summary["balance_thermal_rel_maxabs"]},
}
tests["C2"]["pass_ODE_1e-6"] = tests["C2"]["period_rel_spread_W"] < 1e-6
tests["C2"]["pass_SPICE_1e-3"] = tests["C2"]["period_rel_spread_W"] < 1e-3
c3max = max(tests["C3"][k] for k in ("V_max", "V_min", "T_max", "T_min"))
tests["C3"]["max"] = c3max
tests["C3"]["pass_ODE_1e-6"] = c3max < 1e-6
tests["C3"]["pass_SPICE_1e-3"] = c3max < 1e-3
c6max = max(tests["C6"]["electrical_rel_maxabs"], tests["C6"]["thermal_rel_maxabs"])
tests["C6"]["pass_ODE_1e-6"] = c6max < 1e-6
tests["C6"]["pass_SPICE_1e-3"] = c6max < 1e-3
res["cycle_tests_single_run"] = tests

# whole-horizon range report (non-window)
i_all, vc_all = L.device(cell, V, T)
res["range_whole_horizon"] = {"T_min": float(T.min()), "T_max": float(T.max()),
                              "max_abs_v_core": float(np.abs(vc_all).max()), "max_abs_i": float(np.abs(i_all).max())}
res["sha256"] = {"analyze.py": hashlib.sha256((HERE / "analyze.py").read_bytes()).hexdigest(),
                 "e600_lib.py": hashlib.sha256((HERE / "e600_lib.py").read_bytes()).hexdigest(),
                 "traj_npz": meta["sha256"]["traj_npz"]}
(DATA / f"{RUN}_analysis.json").write_text(json.dumps(res, indent=1))

if SAVE_W:
    m = (t >= Ew[0]) & (t <= Ew[-1])
    tu = np.arange(Ew[0], Ew[-1], 10e-12)
    Vu, Tu = interp_state(tu)
    iu, vcu = L.device(cell, Vu, Tu)
    ia, vca = L.device(cell, V[m], T[m])
    np.savez_compressed(DATA / f"{RUN}_window.npz", time_s=tu, V_state_V=Vu, v_core_V=vcu, T_K=Tu, i_A=iu,
                        acc_time_s=t[m], acc_V_state_V=V[m], acc_T_K=T[m], acc_i_A=ia,
                        T_up_TC_s=E_up, T_down_TC_s=E_dn, W_edges_s=Ew,
                        note=np.array("uniform 10 ps samples are linear interpolation of the accepted points"))
elif SAVE_WL:
    tu = np.arange(Ew[0], Ew[-1], 10e-12)
    Vu, Tu = interp_state(tu)
    iu, vcu = L.device(cell, Vu, Tu)
    np.savez_compressed(DATA / f"{RUN}_window.npz", time_s=tu, V_state_V=Vu, v_core_V=vcu, T_K=Tu, i_A=iu,
                        T_up_TC_s=E_up, T_down_TC_s=E_dn, W_edges_s=Ew,
                        note=np.array("light window: uniform 10 ps samples (linear interpolation of the accepted "
                                      "points); accepted points are in the run's traj npz"))

print(json.dumps({"run": RUN, "summary": summary, "tests": tests}, indent=1))
