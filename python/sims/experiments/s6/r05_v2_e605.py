#!/usr/bin/env python3
"""R05-V2 = E6.05 H-V PILOT on V2 under fallback B (A06.16; A06.37 (b); spec E6.05 with A06.20;
run list row R05: "H-V pilot only: dVin = +-1e-3 and +-1e-2 V at each Hopf point of the G2 set H
(4 |H| runs), plus l1 from two methods").  PRIMARY code (Python).

Declared before any R05-V2 run (2026-11-28):
  * H_V2 = {H1, H2, H3, H4} from G2-V2 (reports/s6/g2v2_judge.md §1, 41-digit strings), not
    recomputed.  The 16 Vin values are the judge's strings (H +- dV in exact decimals; float64 of
    the string is the run input).  V2 cell (s6v2_lib.v2_net): R_L = 1 kOhm, R_e = 300 Ohm,
    C = 100 pF across M*.
  * Form per Hopf point.  The run list says "A (= B there)", which holds at H1 and H2 (T* = 395 K,
    716 K, both forms Hopf there, G2-V2).  H3 and H4 are Hopf points of Form B only (T* within 1 K
    of T_C; Form A has none there, G2-V2), so they run in Form B.  No Form A run is made at H3/H4 and
    no Form B twin at H1/H2.
  * Start: the Newton-refined equilibrium (gated nb.cell_equilibria) at that Vin ON THE HOPF POINT'S
    SEGMENT of the equilibrium curve Vin(T), the segment being the T-interval between consecutive
    folds (G2-V2 segments: H1, H2 on A-ins-seg0; H3 on B-seg2; H4 on B-seg0), with det J > 0, plus
    1e-4 V on the V component (terminal node; T unchanged).  If that segment has no equilibrium at
    the Vin (the Vin lies beyond the segment's fold), the E6.05 start is UNDEFINED AS SPECIFIED: the
    point is recorded as not run with the reason and the fold voltage, and no substitute start is
    made.  (From the G2-V2 folds this is expected at H3 - 1e-2, H3 - 1e-3, H4 + 1e-3, H4 + 1e-2.)
  * Horizon >= max(200 Hopf periods, 20/|Re lambda|), rounded up to 0.1 us; Hopf period 1/f_H with
    f_H from G2-V2.  Radau rtol 1e-10 (atol 1e-11 V, 1e-7 K), max_step 2 ns; Form A events (T = TC)
    as usual, Form B non-terminal T = TC monitoring.
  * Growth/decay rate: z(t) = w^H (x(t) - x*) in scaled coordinates (V, T/1000 K), w the left
    eigenvector of J (scaled) for lambda with Im > 0; ln|z| fitted linearly on uniform samples (40 per
    Hopf period) from t = 0 up to the first sample with |z| > 3 |z(0)| (unstable side) or
    |z| < 1e-4 |z(0)| (stable side), or the horizon (at least 3 samples).  If the eigenvalues are
    real, the mode of the largest real eigenvalue is used (reported).  Acceptance (E6.05):
    |rate/Re lambda - 1| < 5 % at |dV| = 1e-3 V.
  * Long-time outcome per run: final distance to x*, number of E_T events, max T, late
    peak-to-peak and late V-maximum spacing; exit report (A06.14).  No regime label and no type
    claim (E6.05 interpretation rules; as wave 1).
  * Hopf conditions at each H (mpmath 50 digits): tr J, det J, |tr J|/sqrt(det J); transversality
    dRe(lambda)/dVin by central difference (dVin = 1e-6 V, mp).
  * First Lyapunov coefficient l1 (Kuznetsov 2004 §3.5 eq. (3.20); the wave-1 routine
    r05_e605.l1_kuznetsov, code only).  Coordinates (V [V], theta = T/1000 K), tau = t/1e-7 s,
    <q,q> = 1; also SI.  kappa_V = 2|q_V| sqrt(|dRe lambda/dVin|/(|l1| w0)), kappa_T likewise.
    Method 1: exact symbolic derivatives (sympy, exact rational parameters) of the V2 field in the
    run's form (Form A insulating: R_th = R_ins; Form B: the logistic R_th with k = 10 1/K), in
    mpmath at 50 digits at the mp equilibrium.  Method 2: central finite-difference multilinear
    forms of the float64 primary RHS (V2Net), per-coordinate steps h = (h_V, h_theta) and h/2.
    Step rule (a priori): h_V = 1e-3; h_theta = 1e-3 (1 K) where |T* - T_C| > 50 K (H1, H2), and
    h_theta = 1e-6 (1 mK, 1 % of the 0.1 K Form B layer width) where |T* - T_C| <= 50 K (H3, H4).
    Acceptance (E6.05): same sign and within 10 % (method 2 at h/2 against method 1); the
    step-halving change is reported.  The step rule is not revised after any result.
  * Pool size from PARTII_WORKERS (default 4); OMP/BLAS threads = 1.
Run:  PARTII_WORKERS=1 nice -n 10 python3 experiments/s6/r05_v2_e605.py
Output: data/s6/R05_V2/primary/.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import math
import platform
import sys
import time
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L        # noqa: E402
import s6v2_lib as V2     # noqa: E402
from s6_lib import nb, tr  # noqa: E402
from r05_e605 import l1_kuznetsov   # noqa: E402  (code only)

SCRIPT = "experiments/s6/r05_v2_e605.py"
EXTRA_CODE = [SCRIPT, "experiments/s6/r05_e605.py"] + V2.CODE_FILES_V2
OUT = L.ROOT / "data" / "s6" / "R05_V2" / "primary"
RL, C = V2.RL1, V2.C1
TOL = L.PRODUCTION.divided(10.0)   # rtol 1e-10, atol 1e-11 V / 1e-7 K, max_step 2 ns
DPERT = 1e-4
FORM_OF = {"H1": "A", "H2": "A", "H3": "B", "H4": "B"}
SEGMENT_OF = {"H1": "A-ins-seg0", "H2": "A-ins-seg0", "H3": "B-seg2", "H4": "B-seg0"}


def hopf_info(g2):
    rows = V2.hopf_points_by_name(g2)
    info = {}
    for h in V2.H_V2:
        r = [x for x in rows[h] if x["form"] == FORM_OF[h]]
        assert len(r) == 1 and r[0]["segment"] == SEGMENT_OF[h], (h, r)
        r = r[0]
        seg = [s for s in V2.segments(g2, FORM_OF[h]) if s["segment"] == SEGMENT_OF[h]][0]
        info[h] = {"form": FORM_OF[h], "segment": seg, "T_H_mp": r["T_K_mp"], "f_H_Hz": float(r["f_H_Hz"]),
                   "V_node_H_mp": r["V_node_V_mp"], "dRe_lambda_dVin_G2V2": float(r["dRe_lambda_dVin_per_sV"])}
    return info


def eq_on_segment(net, seg, T_H):
    eqs = nb.cell_equilibria(net.cell, net.form, net.p)
    lo, hi = float(Decimal(seg["T_lo_K"])), float(Decimal(seg["T_hi_K"]))
    cand = [e for e in eqs if lo < e["T_K"] <= hi and e["det"] > 0]
    allT = [(e["T_K"], e["det"] > 0) for e in eqs]
    if not cand:
        return None, allT
    return min(cand, key=lambda e: abs(e["T_K"] - T_H)), allT


def task(args):
    h, dv, vin_s, info, code_hash = args
    rid = f"R05V2_{h}_dV{dv}"
    t0, c0 = time.perf_counter(), time.process_time()
    form = info["form"]
    vin = float(vin_s)
    net = V2.v2_net(vin, form, RL=RL, C=C)
    seg = info["segment"]
    e, allT = eq_on_segment(net, seg, float(Decimal(info["T_H_mp"])))
    base = {"run_id": rid, "run": "R05-V2", "experiment": "E6.05 H-V pilot on V2", "hopf_point": h, "H_V_41digits": V2.H_V2[h],
            "dVin_V": dv, "Vin_string": vin_s, "Vin_V": vin, "Vin_repr": repr(vin), "form": form, "cell": L.describe_net(net),
            "hopf_segment": seg, "all_equilibria_T_K_detpos": allT, "code_sha256_combined": code_hash,
            "host": platform.node(), "platform": L.platform_info()}
    if e is None:
        fold = seg["Vin_hi_V"] if float(Decimal(vin_s)) > float(Decimal(seg["Vin_hi_V"])) else seg["Vin_lo_V"]
        if SEGMENT_OF[h] == "B-seg2":
            fold = seg["Vin_lo_V"]
        if SEGMENT_OF[h] == "B-seg0":
            fold = seg["Vin_hi_V"]
        out = {**base, "status": "not_run_start_undefined",
               "reason": (f"no equilibrium with det J > 0 on the Hopf point's segment {SEGMENT_OF[h]} "
                          f"(T in ({seg['T_lo_K']}, {seg['T_hi_K']}] K) at this Vin: the Vin lies beyond the segment's fold at "
                          f"Vin = {fold} V; the E6.05 start 'equilibrium + 1e-4 V' is undefined as specified; no substitute start"),
               "fold_Vin_V": fold, "task_wall_s": time.perf_counter() - t0, "task_cpu_s": time.process_time() - c0}
        L.write_json(OUT / "runs" / f"{rid}.json", out)
        return {"run_id": rid, "status": out["status"]}
    xeq = np.array([e["V_V"], e["T_K"]])
    x0 = xeq + np.array([DPERT, 0.0])
    scale = np.array([1.0, L.T_SCALE])
    J = e["J"]
    Js = np.diag(1 / scale) @ J @ np.diag(scale)
    lam, Rv = np.linalg.eig(Js)
    Wl = np.linalg.inv(Rv)
    if np.all(np.abs(np.imag(lam)) > 0):
        k = int(np.argmax(np.imag(lam)))
        mode = "complex pair"
    else:
        k = int(np.argmax(np.real(lam)))
        mode = "real eigenvalues: largest real eigenvalue"
    re_lam = float(np.real(lam[k]))
    TH = 1.0 / info["f_H_Hz"]
    horizon = math.ceil(max(200 * TH, 20.0 / abs(re_lam)) / 1e-7) * 1e-7
    c1 = time.process_time()
    R = tr.integrate(net, x0, horizon, TOL, extrema=True)
    cpu_int = time.process_time() - c1
    ts = np.arange(0.0, R.t_end, TH / 40.0)
    X = L.sample_traj(R, ts)
    dX = (X - xeq[:, None]) / scale[:, None]
    z = Wl[k] @ dX
    az = np.abs(z)
    stop = np.nonzero(az > 3 * az[0])[0] if re_lam > 0 else np.nonzero(az < 1e-4 * az[0])[0]
    n_fit = max(int(stop[0]) if len(stop) else len(ts), 3)
    coef = np.polyfit(ts[:n_fit], np.log(az[:n_fit]), 1)
    rate = float(coef[0])
    resid = np.log(az[:n_fit]) - np.polyval(coef, ts[:n_fit])
    t_acc, x_acc = R.accepted()
    late = t_acc >= R.t_end - 0.1 * R.t_end
    vmax_t = np.array([ev[0] for ev in R.events["Vmax"][0] if ev[0] >= R.t_end - 0.1 * R.t_end])
    out = {**base, "status": "ok",
           "equilibrium": {"T_K": repr(float(e["T_K"])), "V_V": repr(float(e["V_V"])), "segment": SEGMENT_OF[h], "branch": e["branch"],
                           "residual_W": e["residual_W"],
                           "eigenvalues_per_s": [[float(np.real(x)), float(np.imag(x))] for x in e["eigenvalues"]],
                           "trace_per_s": e["trace"], "det_per_s2": e["det"], "type": e["type"]},
           "start_state": {"V_V": repr(float(x0[0])), "T_K": repr(float(x0[1])), "perturbed_component": "V (terminal node)",
                           "perturbation_V": DPERT},
           "tolerances": TOL.as_dict(), "horizon_s": horizon,
           "horizon_rule": {"200_hopf_periods_s": 200 * TH, "20_over_abs_Re_lambda_s": 20.0 / abs(re_lam)},
           "fit": {"mode": mode, "Re_lambda_predicted_per_s": re_lam, "Im_lambda_per_s": float(np.imag(lam[k])),
                   "rate_fitted_per_s": rate, "rel_dev": abs(rate / re_lam - 1), "n_samples": n_fit,
                   "t_fit_end_s": float(ts[n_fit - 1]), "max_abs_resid_ln": float(np.max(np.abs(resid))),
                   "abs_z0": float(az[0]), "abs_z_end_fit": float(az[n_fit - 1]),
                   "acceptance_applies": dv in ("1e-3", "-1e-3"), "pass_5pct": bool(abs(rate / re_lam - 1) < 0.05)},
           "outcome": {"n_ET_up": len(R.events["ETup"][0]), "n_switches": len(R.switches), "T_max_K": float(np.max(x_acc[1])),
                       "T_min_K": float(np.min(x_acc[1])), "final_state": [float(v) for v in R.x_end],
                       "final_abs_dV_V": float(abs(R.x_end[0] - xeq[0])), "final_abs_dT_K": float(abs(R.x_end[1] - xeq[1])),
                       "late_p2p_V": float(np.ptp(x_acc[0, late])), "late_p2p_T_K": float(np.ptp(x_acc[1, late])),
                       "late_Vmax_mean_spacing_s": float(np.mean(np.diff(vmax_t))) if len(vmax_t) > 2 else None,
                       "hopf_period_s": TH,
                       "first_TC_crossing_s": (float(R.switches[0]["t_s"]) if R.switches else
                                               (float(R.events["ETup"][0][0]) if len(R.events["ETup"][0]) else None))},
           "run_checks": V2.run_checks_v2(R),
           "run_stats": {"wall_s": R.wall_s, "cpu_s": cpu_int, **R.stats}}
    out["exit_report"] = L.exit_report(R, None)
    L.save_traj_npz(OUT / "traces" / f"{rid}.npz", R, dt=TH / 40.0, accepted=True)
    out["trace_file"] = f"traces/{rid}.npz"
    out["task_wall_s"] = time.perf_counter() - t0
    out["task_cpu_s"] = time.process_time() - c0
    L.write_json(OUT / "runs" / f"{rid}.json", out)
    return {"run_id": rid, "status": "ok", "rate_rel_dev": out["fit"]["rel_dev"], "n_ET_up": out["outcome"]["n_ET_up"],
            "wall_s": out["task_wall_s"]}


# ---------------------------------------------------------------------------------------------
# Hopf conditions and l1 (algebraic, main process)
# ---------------------------------------------------------------------------------------------
def fd_l1(Fs, y0, As, hv):
    """FD multilinear forms with per-coordinate steps hv = (h_V, h_theta)."""
    E = np.diag(hv)
    D2 = np.zeros((2, 2, 2))
    D3 = np.zeros((2, 2, 2, 2))
    f0 = Fs(y0)
    for j in range(2):
        for k in range(2):
            if j == k:
                D2[:, j, j] = (Fs(y0 + E[j]) - 2 * f0 + Fs(y0 - E[j])) / hv[j] ** 2
            else:
                D2[:, j, k] = (Fs(y0 + E[j] + E[k]) - Fs(y0 + E[j] - E[k]) - Fs(y0 - E[j] + E[k]) + Fs(y0 - E[j] - E[k])) / (4 * hv[j] * hv[k])
    for j in range(2):
        D3[:, j, j, j] = (Fs(y0 + 2 * E[j]) - 2 * Fs(y0 + E[j]) + 2 * Fs(y0 - E[j]) - Fs(y0 - 2 * E[j])) / (2 * hv[j] ** 3)
    for j in range(2):
        for k in range(2):
            if j == k:
                continue
            val = ((Fs(y0 + E[j] + E[k]) - 2 * Fs(y0 + E[k]) + Fs(y0 - E[j] + E[k]))
                   - (Fs(y0 + E[j] - E[k]) - 2 * Fs(y0 - E[k]) + Fs(y0 - E[j] - E[k]))) / (2 * hv[j] ** 2 * hv[k])
            for (a, b, c) in ((j, j, k), (j, k, j), (k, j, j)):
                D3[:, a, b, c] = val
    tr_ = As[0, 0] + As[1, 1]
    det_ = As[0, 0] * As[1, 1] - As[0, 1] * As[1, 0]
    w0 = math.sqrt(det_ - tr_ ** 2 / 4)
    Bf = lambda x, y: [complex(np.einsum("jk,j,k->", D2[i], np.array(x), np.array(y))) for i in range(2)]   # noqa: E731
    Cf = lambda x, y, z: [complex(np.einsum("jkl,j,k,l->", D3[i], np.array(x), np.array(y), np.array(z))) for i in range(2)]   # noqa: E731
    A_c = [[complex(As[i, j]) for j in range(2)] for i in range(2)]
    l1, q, p, terms = l1_kuznetsov(A_c, Bf, Cf, w0, None)
    return {"l1": l1, "w0": w0, "q": [complex(a) for a in q], "terms": terms, "steps_scaled": list(hv),
            "abs_tr_over_sqrt_det_float64": abs(tr_) / math.sqrt(det_)}


def hopf_algebra(info):
    import mpmath as mp
    import sympy as sp
    mp.mp.dps = 50
    Pp = nb.DEFAULT
    R = sp.Rational
    par = {k: R(repr(getattr(Pp, k))) for k in ("A", "d", "Ea", "kB", "Cth", "sigma0", "TC", "Tamb", "Rins", "Rmet", "g", "c", "a0", "Re", "kB_slope")}
    G0 = par["sigma0"] * (2 * par["a0"] + 1) * par["c"] * par["A"] / (2 * par["d"])
    gam = par["g"] * par["Ea"] / (2 * par["kB"])
    RLr, Cr, Re = R(1000), R(1, 10 ** 10), par["Re"]
    out = {}
    for h in V2.H_V2:
        form = info[h]["form"]
        Vin_mp = mp.mpf(V2.H_V2[h])
        T_H0 = mp.mpf(info[h]["T_H_mp"])

        def Rth_mp(T):
            if form == "A":
                return mp.mpf(par["Rins"])
            return mp.mpf(par["Rins"]) + (mp.mpf(par["Rmet"]) - mp.mpf(par["Rins"])) / (1 + mp.exp(-mp.mpf(par["kB_slope"]) * (T - mp.mpf(par["TC"]))))

        def Gmp(T):
            return mp.mpf(G0) * mp.exp(-mp.mpf(gam) / T)

        def res_T(T, Vin):
            g_ = Gmp(T)
            return g_ * Vin ** 2 / (1 + (mp.mpf(RLr) + mp.mpf(Re)) * g_) ** 2 - (T - mp.mpf(par["Tamb"])) / Rth_mp(T)

        def eq_at(Vin, T0=T_H0):
            T = mp.findroot(lambda T: res_T(T, Vin), T0)
            g_ = Gmp(T)
            return Vin * (1 + mp.mpf(Re) * g_) / (1 + (mp.mpf(RLr) + mp.mpf(Re)) * g_), T

        res_h = {}
        for coords in ("scaled", "SI"):
            Vs, ys = sp.symbols("V y", real=True)
            Vin_s = sp.Symbol("Vin", real=True)
            if coords == "scaled":
                Tex, tu, ysc = 1000 * ys, R(1, 10 ** 7), R(1, 1000)
            else:
                Tex, tu, ysc = ys, R(1), R(1)
            Gex = G0 * sp.exp(-gam / Tex)
            den = 1 + Re * Gex
            if form == "A":
                Rth_ex = par["Rins"]
            else:
                Rth_ex = par["Rins"] + (par["Rmet"] - par["Rins"]) / (1 + sp.exp(-par["kB_slope"] * (Tex - par["TC"])))
            F1 = tu * ((Vin_s - Vs) / RLr - Gex * Vs / den) / Cr
            F2 = tu * ysc * (Gex * Vs ** 2 / den ** 2 - (Tex - par["Tamb"]) / Rth_ex) / par["Cth"]
            F = [F1, F2]
            X = [Vs, ys]
            Jx = [[sp.diff(F[i], X[j]) for j in range(2)] for i in range(2)]
            Bx = [[[sp.diff(F[i], X[j], X[k]) for k in range(2)] for j in range(2)] for i in range(2)]
            Cx = [[[[sp.diff(F[i], X[j], X[k], X[l]) for l in range(2)] for k in range(2)] for j in range(2)] for i in range(2)]
            fJ = sp.lambdify((Vs, ys, Vin_s), Jx, modules="mpmath")
            fB = sp.lambdify((Vs, ys, Vin_s), Bx, modules="mpmath")
            fC = sp.lambdify((Vs, ys, Vin_s), Cx, modules="mpmath")
            V0, T0 = eq_at(Vin_mp)
            y0 = T0 / 1000 if coords == "scaled" else T0
            A = fJ(V0, y0, Vin_mp)
            Bt = fB(V0, y0, Vin_mp)
            Ct = fC(V0, y0, Vin_mp)
            tr_ = A[0][0] + A[1][1]
            det_ = A[0][0] * A[1][1] - A[0][1] * A[1][0]
            w0 = mp.sqrt(det_ - tr_ ** 2 / 4)
            Bf = lambda x, y: [sum(Bt[i][j][k] * x[j] * y[k] for j in range(2) for k in range(2)) for i in range(2)]   # noqa: E731
            Cf = lambda x, y, z: [sum(Ct[i][j][k][l] * x[j] * y[k] * z[l] for j in range(2) for k in range(2) for l in range(2)) for i in range(2)]   # noqa: E731
            l1, q, p, terms = l1_kuznetsov(A, Bf, Cf, w0, mp)
            dVin = mp.mpf("1e-6")

            def re_lam(Vin):
                vv, TT = eq_at(Vin, T0)
                yy = TT / 1000 if coords == "scaled" else TT
                AA = fJ(vv, yy, Vin)
                return (AA[0][0] + AA[1][1]) / 2
            dre = (re_lam(Vin_mp + dVin) - re_lam(Vin_mp - dVin)) / (2 * dVin)
            kv = 2 * abs(q[0]) * mp.sqrt(abs(dre) / (abs(l1) * w0))
            kT = 2 * abs(q[1]) * mp.sqrt(abs(dre) / (abs(l1) * w0)) * (1000 if coords == "scaled" else 1)
            res_h[coords] = {"l1": l1, "w0": float(w0), "tr_J": float(tr_), "det_J": float(det_),
                             "abs_tr_over_sqrt_det": float(abs(tr_) / mp.sqrt(det_)),
                             "dRe_lambda_dVin": float(dre), "q": [complex(a) for a in q], "terms": terms,
                             "kappa_V_V_per_sqrtV": float(kv), "kappa_T_K_per_sqrtV": float(kT),
                             "units": ("l1 per (scaled amplitude)^2, time in 1e-7 s, theta = T/1000 K" if coords == "scaled"
                                       else "l1 per (SI amplitude)^2, V in V, T in K, t in s"),
                             "V_eq_V": mp.nstr(V0, 25), "T_eq_K": mp.nstr(T0, 25),
                             "T_eq_vs_G2V2_abs_K": float(abs(T0 - T_H0))}
        # method 2: FD on the float64 primary RHS (scaled coordinates)
        net = V2.v2_net(float(Vin_mp), form, RL=RL, C=C)
        e, _ = eq_on_segment(net, info[h]["segment"], float(T_H0))
        sc = np.array([1.0, L.T_SCALE])
        m = (e["metallic"],)
        Fs = lambda y: L.TIME_UNIT * net.rhs(y * sc, m) / sc   # noqa: E731
        y0 = np.array([e["V_V"], e["T_K"]]) / sc
        As = L.TIME_UNIT * np.diag(1 / sc) @ net.jac(y0 * sc, m) @ np.diag(sc)
        near_tc = abs(e["T_K"] - nb.DEFAULT.TC) <= 50.0
        h1 = np.array([1e-3, 1e-6 if near_tc else 1e-3])
        fd = {"h": fd_l1(Fs, y0, As, h1), "h/2": fd_l1(Fs, y0, As, h1 / 2)}
        l1_sym = res_h["scaled"]["l1"]
        l1_fd = fd["h/2"]["l1"]
        out[h] = {"Vin_H_V": V2.H_V2[h], "form": form, "segment": SEGMENT_OF[h], "method1_symbolic_mp50": res_h,
                  "method2_fd_float64_scaled": fd, "fd_step_rule": "h_V = 1e-3; h_theta = 1e-6 if |T* - TC| <= 50 K else 1e-3; then h/2",
                  "fd_near_TC": bool(near_tc),
                  "comparison": {"l1_sym_scaled": l1_sym, "l1_fd_scaled_h/2": l1_fd, "same_sign": bool(np.sign(l1_sym) == np.sign(l1_fd)),
                                 "rel_dev": abs(l1_fd / l1_sym - 1),
                                 "pass_10pct": bool(np.sign(l1_sym) == np.sign(l1_fd) and abs(l1_fd / l1_sym - 1) < 0.1),
                                 "fd_step_halving_rel_change": abs(fd["h/2"]["l1"] / fd["h"]["l1"] - 1)},
                  "hopf_conditions": {"abs_tr_over_sqrt_det_mp": res_h["scaled"]["abs_tr_over_sqrt_det"],
                                      "pass_1e-9": bool(res_h["scaled"]["abs_tr_over_sqrt_det"] < 1e-9), "det_positive": bool(res_h["scaled"]["det_J"] > 0),
                                      "dRe_lambda_dVin_per_sV_SI": res_h["SI"]["dRe_lambda_dVin"],
                                      "dRe_lambda_dVin_G2V2_per_sV": info[h]["dRe_lambda_dVin_G2V2"],
                                      "transversality_sign": int(np.sign(res_h["SI"]["dRe_lambda_dVin"])),
                                      "omega_H_rad_s_SI": res_h["SI"]["w0"], "f_H_Hz": res_h["SI"]["w0"] / (2 * math.pi),
                                      "f_H_G2V2_Hz": info[h]["f_H_Hz"]},
                  "l1_sign": "negative (supercritical by l1 alone)" if l1_sym < 0 else "positive (subcritical by l1 alone)",
                  "note": "No Hopf-type claim from the pilot (E6.05 interpretation rules need the full H-V set with amplitude law, hysteresis and sweeps)."}
    return out


def main():
    g2 = V2.g2v2_inputs()
    if not g2["all_ok"]:
        raise SystemExit("G2-V2 hash check failed")
    js = V2.check_judge_strings()
    if not js["pass"]:
        raise SystemExit(f"judge strings check failed: {js}")
    info = hopf_info(g2)
    hashes = L.code_hashes(EXTRA_CODE)
    code_hash = L.hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    t0, c0 = time.perf_counter(), time.process_time()
    alg = hopf_algebra(info)
    alg["wall_s"] = time.perf_counter() - t0
    alg["cpu_s"] = time.process_time() - c0
    alg["hopf_info_from_G2V2"] = info
    L.write_json(OUT / "hopf_l1.json", alg)
    for h in V2.H_V2:
        print(h, alg[h]["comparison"], alg[h]["hopf_conditions"]["dRe_lambda_dVin_per_sV_SI"], flush=True)
    tasks = [(h, dv, s, info[h], code_hash) for h in V2.H_V2 for dv, s in zip(V2.R05_DV, V2.R05_POINTS[h])]
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    t1 = time.perf_counter()
    res = []
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(task, tasks):
            res.append(r)
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    L.write_json(OUT / "pool_meta.json", {"script": SCRIPT, "code_sha256": hashes, "code_sha256_combined": code_hash, "pool_workers": workers,
                                          "pool_wall_s": time.perf_counter() - t1, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "host": platform.node(), "g2v2_inputs_all_ok": g2["all_ok"], "judge_strings_check": js,
                                          "results": res, "platform": L.platform_info()})
    L.write_sha256sums(OUT)


if __name__ == "__main__":
    main()
