#!/usr/bin/env python3
"""R05 = E6.05 H-V PILOT on the analysis cell AC, Form A (= B there; A06.20, run list row R05).
PRIMARY code (Python).

Declared before any run (2026-11-26):
  * H = {H1, H2} from G2 (reports/s6/g2_judge.md §1; 40-digit values).  Not recomputed.
  * 8 runs: Vin = H_k + dV, dV in {-1e-2, -1e-3, +1e-3, +1e-2} V, R_L = 1 kOhm (Rs = 1300 Ohm),
    C = 100 pF, Form A.
  * Start: the Newton-refined equilibrium at that Vin on the Hopf point's branch (insulating for H1,
    metallic for H2), plus 1e-4 V on the v component (T unchanged).  Start states are written to
    17 significant digits in the JSON.
  * Horizon >= max(200 Hopf periods, 20/|Re lambda|), rounded up to 0.1 us.  Radau rtol 1e-10
    (atol 1e-11 V, 1e-7 K), max_step 2 ns; Form A events (T = TC) as usual.
  * Growth/decay rate: z(t) = w^H (x(t) - x*) in scaled coordinates (v, T/1000 K), w the left
    eigenvector of J (scaled) for lambda with Im > 0, normalised w^H r = 1.  ln|z| is fitted
    linearly on uniform samples (40 per Hopf period) from t = 0 up to the first sample where
    |z| > 3 |z(0)| (unstable side) or |z| < 1e-4 |z(0)| (stable side), or the horizon.
    Acceptance (E6.05): |rate/Re lambda - 1| < 5 % at |dV| = 1e-3 V.  If the eigenvalues at a
    point are real, the fit uses the eigenvector of the largest real eigenvalue (reported).
  * Long-time outcome per run: final distance to x*, number of E_T events, max T, late
    peak-to-peak and late V-maximum spacing (no type claim: the pilot cannot support one, E6.05
    interpretation rules).
  * Hopf conditions at H (float64 and mpmath 50 digits): tr J, det J, |tr J|/sqrt(det J);
    transversality dRe(lambda)/dVin by central difference (dVin = 1e-6 V, mp).
  * First Lyapunov coefficient l1 (Kuznetsov 2004, §3.5, eq. (3.20)),
        l1 = (1/(2 w0)) Re[<p, C(q,q,qbar)> - 2 <p, B(q, A^-1 B(q,qbar))> + <p, B(qbar, (2 i w0 - A)^-1 B(q,q))>],
    A q = i w0 q, A^T p = -i w0 p, <q,q> = 1, <p,q> = 1, <a,b> = conj(a)^T b.
    Normalisation and scaling declared: coordinates (v [V], theta = T/1000 K), time tau = t/1e-7 s,
    <q,q> = 1 in those coordinates (l1 in units of 1/(scaled amplitude)^2).  Also in SI coordinates
    (v [V], T [K], t [s]).  Scale-free companion: kappa_v = 2|q_v| sqrt(|dRe lambda/dVin|/(|l1| w0))
    [V/sqrt(V)] (predicted small-cycle v half-amplitude per sqrt|Vin - H| on the side where it would
    exist), and kappa_T likewise [K/sqrt(V)]; identical in both coordinate systems.
    Method 1: exact symbolic derivatives (sympy, exact rational parameters) evaluated in mpmath at
    50 digits at the mp equilibrium.  Method 2: central finite-difference multilinear forms of the
    float64 primary RHS (nbo2.Network under substitution S), steps h and h/2 (h = 1e-3 in scaled
    units).  Acceptance (E6.05): same sign and within 10 %.
Run:  python3 experiments/s6/r05_e605.py
Output: data/s6/R05/primary/.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import math
import sys
import time
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402
from s6_lib import nb, tr   # noqa: E402

SCRIPT = "experiments/s6/r05_e605.py"
OUT = L.ROOT / "data" / "s6" / "R05" / "primary"
H40 = {"H1": "1.072422801574116771700527536265879714719", "H2": "1.796121029158688223809625669257861183623"}
BRANCH = {"H1": False, "H2": True}           # metallic flag of the Hopf branch (G2: A-ins / A-met)
T_H_G2 = {"H1": "387.1676349758211879094742", "H2": "1325.813419353841732428507"}
F_H_G2 = {"H1": 16814091.61466245802135415, "H2": 66379404.19857544462887960}
JUDGE_POINTS = ["1.0624228015741168", "1.0714228015741168", "1.0734228015741168", "1.0824228015741168",
                "1.7861210291586882", "1.7951210291586882", "1.7971210291586882", "1.8061210291586882"]
DVS = ["-1e-2", "-1e-3", "1e-3", "1e-2"]
RL, C = 1000.0, 1e-10
TOL = L.PRODUCTION.divided(10.0)   # rtol 1e-10, atol 1e-11 V / 1e-7 K, max_step 2 ns
DPERT = 1e-4


def points():
    """The 8 Vin values exactly as printed in g2_judge.md §1 (H rounded to 17 significant digits,
    then +/- dV in exact decimal arithmetic by the judge).  They differ from float(H40 + dV) by at
    most 1 ulp; the judge's strings are used so that both codes run the same inputs."""
    pts = []
    k = 0
    for h in ("H1", "H2"):
        for dv in DVS:
            vin = float(JUDGE_POINTS[k])
            k += 1
            assert abs(vin - float(Decimal(H40[h]) + Decimal(dv))) <= 4.5e-16, (h, dv, vin)
            pts.append((h, dv, vin))
    return pts


def eq_on_branch(net, h):
    eqs = nb.cell_equilibria(net.cell, "A", net.p)
    cand = [e for e in eqs if e["metallic"] == BRANCH[h]]
    Th = float(T_H_G2[h])
    return min(cand, key=lambda e: abs(e["T_K"] - Th))


def task(args):
    h, dv, vin, code_hash = args
    rid = f"R05_{h}_dV{dv}"
    t0, c0 = time.perf_counter(), time.process_time()
    net = L.ac_net(vin, "A", RL=RL, C=C)
    e = eq_on_branch(net, h)
    xeq = np.array([e["V_V"], e["T_K"]])
    x0 = xeq + np.array([DPERT, 0.0])
    scale = np.array([1.0, L.T_SCALE])
    J = e["J"]
    Js = np.diag(1 / scale) @ J @ np.diag(scale)
    lam, Rv = np.linalg.eig(Js)
    Wl = np.linalg.inv(Rv)          # rows: left eigenvectors with w_k^H... (W @ R = I)
    if np.all(np.abs(np.imag(lam)) > 0):
        k = int(np.argmax(np.imag(lam)))
        mode = "complex pair"
    else:
        k = int(np.argmax(np.real(lam)))
        mode = "real eigenvalues: largest real eigenvalue"
    re_lam = float(np.real(lam[k]))
    TH = 1.0 / F_H_G2[h]
    horizon = math.ceil(max(200 * TH, 20.0 / abs(re_lam)) / 1e-7) * 1e-7
    c1 = time.process_time()
    R = tr.integrate(net, x0, horizon, TOL, extrema=True)
    cpu_int = time.process_time() - c1
    ts = np.arange(0.0, R.t_end, TH / 40.0)
    X = L.sample_traj(R, ts)
    dX = (X - xeq[:, None]) / scale[:, None]
    z = Wl[k] @ dX
    az = np.abs(z)
    if re_lam > 0:
        stop = np.nonzero(az > 3 * az[0])[0]
    else:
        stop = np.nonzero(az < 1e-4 * az[0])[0]
    n_fit = int(stop[0]) if len(stop) else len(ts)
    n_fit = max(n_fit, 3)
    coef = np.polyfit(ts[:n_fit], np.log(az[:n_fit]), 1)
    rate = float(coef[0])
    resid = np.log(az[:n_fit]) - np.polyval(coef, ts[:n_fit])
    # long-time outcome
    t_acc, x_acc = R.accepted()
    late = t_acc >= R.t_end - 0.1 * R.t_end
    vmax_t = np.array([ev[0] for ev in R.events["Vmax"][0] if ev[0] >= R.t_end - 0.1 * R.t_end])
    out = {"run_id": rid, "run": "R05", "experiment": "E6.05 H-V pilot", "hopf_point": h, "H_V_40digits": H40[h], "dVin_V": dv,
           "Vin_V": vin, "Vin_repr": repr(vin), "form": "A", "cell": L.describe_net(net),
           "equilibrium": {"T_K": repr(float(e["T_K"])), "v_V": repr(float(e["V_V"])), "branch": e["branch"], "residual_W": e["residual_W"],
                           "eigenvalues_per_s": [[float(np.real(x)), float(np.imag(x))] for x in e["eigenvalues"]],
                           "trace_per_s": e["trace"], "det_per_s2": e["det"]},
           "start_state": {"v_V": repr(float(x0[0])), "T_K": repr(float(x0[1])), "perturbed_component": "v", "perturbation_V": DPERT},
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
                       "hopf_period_s": TH, "first_TC_crossing_s": (float(R.switches[0]["t_s"]) if R.switches else None)},
           "run_stats": {"wall_s": R.wall_s, "cpu_s": cpu_int, **R.stats}, "code_sha256_combined": code_hash}
    out["exit_report"] = L.exit_report(R, None)
    L.save_traj_npz(OUT / "traces" / f"{rid}.npz", R, dt=TH / 40.0, accepted=True)
    out["trace_file"] = f"traces/{rid}.npz"
    out["task_wall_s"] = time.perf_counter() - t0
    out["task_cpu_s"] = time.process_time() - c0
    L.write_json(OUT / "runs" / f"{rid}.json", out)
    return {"run_id": rid, "rate_rel_dev": out["fit"]["rel_dev"], "n_ET_up": out["outcome"]["n_ET_up"], "wall_s": out["task_wall_s"]}


# ---------------------------------------------------------------------------------------------
# Hopf conditions and l1 (algebraic, main process)
# ---------------------------------------------------------------------------------------------
def l1_kuznetsov(A, B, Cf, w0, mp):
    """A: 2x2 (mp or complex), B(x,y), Cf(x,y,z) callables returning 2-vectors (complex)."""
    A11, A12, A21, A22 = A[0][0], A[0][1], A[1][0], A[1][1]
    I = mp.mpc(0, 1) if mp is not None else 1j
    q = [A12, I * w0 - A11]
    p = [A21, -(A11 + I * w0)]
    conj = (lambda x: mp.conj(x)) if mp is not None else np.conj
    sq = (lambda x: mp.sqrt(x)) if mp is not None else np.sqrt
    nq = sq(sum(conj(a) * a for a in q))
    q = [a / nq for a in q]
    s = sum(conj(a) * b for a, b in zip(p, q))
    p = [a / conj(s) for a in p]
    qb = [conj(a) for a in q]

    def ip(a, b):
        return sum(conj(x) * y for x, y in zip(a, b))

    def solve(M, r):
        det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
        return [(M[1][1] * r[0] - M[0][1] * r[1]) / det, (-M[1][0] * r[0] + M[0][0] * r[1]) / det]

    Bqqb = B(q, qb)
    Bqq = B(q, q)
    t1 = ip(p, Cf(q, q, qb))
    t2 = ip(p, B(q, solve(A, Bqqb)))
    M2 = [[2 * I * w0 - A11, -A12], [-A21, 2 * I * w0 - A22]]
    t3 = ip(p, B(qb, solve(M2, Bqq)))
    val = (t1 - 2 * t2 + t3) / (2 * w0)
    re = (lambda x: mp.re(x)) if mp is not None else np.real
    return float(re(val)), q, p, {"C_term": complex(t1), "B_Ainv_term": complex(t2), "B_2iw_term": complex(t3)}


def hopf_algebra():
    import mpmath as mp
    import sympy as sp
    mp.mp.dps = 50
    P = nb.DEFAULT
    R = sp.Rational
    par = {k: R(repr(getattr(P, k))) for k in ("A", "d", "Ea", "kB", "Cth", "sigma0", "TC", "Tamb", "Rins", "Rmet", "g", "c", "a0")}
    G0 = par["sigma0"] * (2 * par["a0"] + 1) * par["c"] * par["A"] / (2 * par["d"])
    gam = par["g"] * par["Ea"] / (2 * par["kB"])
    Rs, Cc = R(1300), R(1, 10 ** 10)
    out = {}
    for h in ("H1", "H2"):
        Rth = par["Rmet"] if BRANCH[h] else par["Rins"]
        Vin_mp = mp.mpf(H40[h])
        res_T = lambda T, Vin: mp.mpf(G0) * mp.exp(-mp.mpf(gam) / T) * Vin ** 2 / (1 + Rs * mp.mpf(G0) * mp.exp(-mp.mpf(gam) / T)) ** 2 - (T - par["Tamb"]) / mp.mpf(Rth)

        def eq_at(Vin):
            T = mp.findroot(lambda T: res_T(T, Vin), mp.mpf(T_H_G2[h]))
            Gt = mp.mpf(G0) * mp.exp(-mp.mpf(gam) / T)
            return mp.mpf(Vin) / (1 + Rs * Gt), T

        res_h = {}
        for coords in ("scaled", "SI"):
            vs, ys = sp.symbols("v y", real=True)
            Vin_s = sp.Symbol("Vin", real=True)
            if coords == "scaled":
                Tex, tu, ysc = 1000 * ys, R(1, 10 ** 7), R(1, 1000)
            else:
                Tex, tu, ysc = ys, R(1), R(1)
            Gex = G0 * sp.exp(-gam / Tex)
            F1 = tu * ((Vin_s - vs) / Rs - Gex * vs) / Cc
            F2 = tu * ysc * (Gex * vs ** 2 - (Tex - par["Tamb"]) / Rth) / par["Cth"]
            F = [F1, F2]
            X = [vs, ys]
            Jx = [[sp.diff(F[i], X[j]) for j in range(2)] for i in range(2)]
            Bx = [[[sp.diff(F[i], X[j], X[k]) for k in range(2)] for j in range(2)] for i in range(2)]
            Cx = [[[[sp.diff(F[i], X[j], X[k], X[l]) for l in range(2)] for k in range(2)] for j in range(2)] for i in range(2)]
            fJ = sp.lambdify((vs, ys, Vin_s), Jx, modules="mpmath")
            fB = sp.lambdify((vs, ys, Vin_s), Bx, modules="mpmath")
            fC = sp.lambdify((vs, ys, Vin_s), Cx, modules="mpmath")
            v0, T0 = eq_at(Vin_mp)
            y0 = T0 / 1000 if coords == "scaled" else T0
            A = fJ(v0, y0, Vin_mp)
            Bt = fB(v0, y0, Vin_mp)
            Ct = fC(v0, y0, Vin_mp)
            tr_ = A[0][0] + A[1][1]
            det_ = A[0][0] * A[1][1] - A[0][1] * A[1][0]
            w0 = mp.sqrt(det_ - tr_ ** 2 / 4)
            Bf = lambda x, y: [sum(Bt[i][j][k] * x[j] * y[k] for j in range(2) for k in range(2)) for i in range(2)]   # noqa: E731
            Cf = lambda x, y, z: [sum(Ct[i][j][k][l] * x[j] * y[k] * z[l] for j in range(2) for k in range(2) for l in range(2)) for i in range(2)]   # noqa: E731
            l1, q, p, terms = l1_kuznetsov(A, Bf, Cf, w0, mp)
            # transversality by central difference (mp)
            dVin = mp.mpf("1e-6")
            def re_lam(Vin):
                vv, TT = eq_at(Vin)
                yy = TT / 1000 if coords == "scaled" else TT
                AA = fJ(vv, yy, Vin)
                return (AA[0][0] + AA[1][1]) / 2
            dre = (re_lam(Vin_mp + dVin) - re_lam(Vin_mp - dVin)) / (2 * dVin)
            kv = 2 * abs(q[0]) * mp.sqrt(abs(dre) / (abs(l1) * w0))
            kT = 2 * abs(q[1]) * mp.sqrt(abs(dre) / (abs(l1) * w0)) * (1000 if coords == "scaled" else 1)
            res_h[coords] = {"l1": l1, "w0": float(w0), "tr_J": float(tr_), "det_J": float(det_),
                             "abs_tr_over_sqrt_det": float(abs(tr_) / mp.sqrt(det_)),
                             "dRe_lambda_dVin": float(dre), "q": [complex(a) for a in q], "terms": terms,
                             "kappa_v_V_per_sqrtV": float(kv), "kappa_T_K_per_sqrtV": float(kT),
                             "units": ("l1 per (scaled amplitude)^2, time in 1e-7 s, theta = T/1000 K" if coords == "scaled"
                                       else "l1 per (SI amplitude)^2, v in V, T in K, t in s"),
                             "v_eq_V": float(v0), "T_eq_K": float(T0)}
        # method 2: FD on the float64 primary RHS (scaled coordinates)
        net = L.ac_net(float(Vin_mp), "A", RL=RL, C=C)
        e = eq_on_branch(net, h)
        sc = np.array([1.0, L.T_SCALE])
        m = (BRANCH[h],)
        Fs = lambda y: L.TIME_UNIT * net.rhs(y * sc, m) / sc   # noqa: E731
        y0 = np.array([e["V_V"], e["T_K"]]) / sc
        As = L.TIME_UNIT * np.diag(1 / sc) @ net.jac(y0 * sc, m) @ np.diag(sc)
        fd = {}
        for hstep in (1e-3, 5e-4):
            D2 = np.zeros((2, 2, 2))
            D3 = np.zeros((2, 2, 2, 2))
            E = np.eye(2) * hstep
            f0 = Fs(y0)
            for j in range(2):
                for k in range(2):
                    if j == k:
                        D2[:, j, j] = (Fs(y0 + E[j]) - 2 * f0 + Fs(y0 - E[j])) / hstep ** 2
                    else:
                        D2[:, j, k] = (Fs(y0 + E[j] + E[k]) - Fs(y0 + E[j] - E[k]) - Fs(y0 - E[j] + E[k]) + Fs(y0 - E[j] - E[k])) / (4 * hstep ** 2)
            for j in range(2):
                D3[:, j, j, j] = (Fs(y0 + 2 * E[j]) - 2 * Fs(y0 + E[j]) + 2 * Fs(y0 - E[j]) - Fs(y0 - 2 * E[j])) / (2 * hstep ** 3)
            for j in range(2):
                for k in range(2):
                    if j == k:
                        continue
                    # d3F/dxj^2 dxk
                    val = ((Fs(y0 + E[j] + E[k]) - 2 * Fs(y0 + E[k]) + Fs(y0 - E[j] + E[k]))
                           - (Fs(y0 + E[j] - E[k]) - 2 * Fs(y0 - E[k]) + Fs(y0 - E[j] - E[k]))) / (2 * hstep ** 3)
                    for (a, b, c) in ((j, j, k), (j, k, j), (k, j, j)):
                        D3[:, a, b, c] = val
            tr_ = As[0, 0] + As[1, 1]
            det_ = As[0, 0] * As[1, 1] - As[0, 1] * As[1, 0]
            w0 = math.sqrt(det_ - tr_ ** 2 / 4)
            Bf = lambda x, y, D2=D2: [complex(np.einsum("jk,j,k->", D2[i], np.array(x), np.array(y))) for i in range(2)]   # noqa: E731
            Cf = lambda x, y, z, D3=D3: [complex(np.einsum("jkl,j,k,l->", D3[i], np.array(x), np.array(y), np.array(z))) for i in range(2)]   # noqa: E731
            A_c = [[complex(As[i, j]) for j in range(2)] for i in range(2)]
            l1, q, p, terms = l1_kuznetsov(A_c, Bf, Cf, w0, None)
            fd[f"h={hstep:g}"] = {"l1": l1, "w0": w0, "q": [complex(a) for a in q], "terms": terms,
                                  "abs_tr_over_sqrt_det_float64": abs(tr_) / math.sqrt(det_)}
        l1_sym = res_h["scaled"]["l1"]
        l1_fd = fd["h=0.0005"]["l1"]
        out[h] = {"Vin_H_V": H40[h], "branch": "metallic" if BRANCH[h] else "insulating", "method1_symbolic_mp50": res_h,
                  "method2_fd_float64_scaled": fd,
                  "comparison": {"l1_sym_scaled": l1_sym, "l1_fd_scaled_h5e-4": l1_fd, "same_sign": bool(np.sign(l1_sym) == np.sign(l1_fd)),
                                 "rel_dev": abs(l1_fd / l1_sym - 1), "pass_10pct": bool(np.sign(l1_sym) == np.sign(l1_fd) and abs(l1_fd / l1_sym - 1) < 0.1),
                                 "fd_step_halving_rel_change": abs(fd["h=0.0005"]["l1"] / fd["h=0.001"]["l1"] - 1)},
                  "hopf_conditions": {"abs_tr_over_sqrt_det_mp": res_h["scaled"]["abs_tr_over_sqrt_det"],
                                      "pass_1e-9": bool(res_h["scaled"]["abs_tr_over_sqrt_det"] < 1e-9), "det_positive": bool(res_h["scaled"]["det_J"] > 0),
                                      "dRe_lambda_dVin_per_sV_SI": res_h["SI"]["dRe_lambda_dVin"],
                                      "transversality_sign": int(np.sign(res_h["SI"]["dRe_lambda_dVin"])),
                                      "omega_H_rad_s_SI": res_h["SI"]["w0"], "f_H_Hz": res_h["SI"]["w0"] / (2 * math.pi)},
                  "l1_sign": "negative (supercritical by l1 alone)" if l1_sym < 0 else "positive (subcritical by l1 alone)",
                  "note": "No Hopf-type claim from the pilot (E6.05 interpretation rules need the full H-V set with amplitude law, hysteresis and sweeps)."}
    return out


def main():
    hashes = L.code_hashes([SCRIPT])
    code_hash = L.hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    t0 = time.perf_counter()
    c0 = time.process_time()
    alg = hopf_algebra()
    alg["wall_s"] = time.perf_counter() - t0
    alg["cpu_s"] = time.process_time() - c0
    L.write_json(OUT / "hopf_l1.json", alg)
    for h in ("H1", "H2"):
        print(h, alg[h]["comparison"], alg[h]["hopf_conditions"]["dRe_lambda_dVin_per_sV_SI"], flush=True)
    tasks = [(h, dv, vin, code_hash) for (h, dv, vin) in points()]
    t1 = time.perf_counter()
    with get_context("spawn").Pool(4) as pool:
        for r in pool.imap_unordered(task, tasks):
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    L.write_json(OUT / "pool_meta.json", {"script": SCRIPT, "code_sha256": hashes, "pool_workers": 4,
                                          "pool_wall_s": time.perf_counter() - t1, "date": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
