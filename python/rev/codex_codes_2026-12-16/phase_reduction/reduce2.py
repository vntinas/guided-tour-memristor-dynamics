#!/usr/bin/env python3
"""reduce.py -- phase reduction of the pair and of the three cells from the loaded-cell phase response.

Pair:   C' dV_i/dt = r_i + kap2*C' * r_j   with C' = C(1+2q)/(1+q),  kap2 = Cc/(C(C+2Cc)),  q = Cc/C
K3:     C'' dV_i/dt = r_i + ...           with C'' = C(1+3q)/(1+q), kap3 = Cc/(C(C+3Cc))
Phase (in seconds): dth_i/dt = 1 + sum_j H(th_j - th_i),  H(psi) = (1/P) int Z(s) kap r(s+psi) ds.
"""
import sys

sys.dont_write_bytecode = True
import glob
import json
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "leadmaps" / "names"))
import render_s6_coupled as R1  # noqa: E402

C, Cc = 1e-10, 1e-11
FORM = sys.argv[1]
OUT = {}


def load(name, kap):
    d = np.load(HERE / name)
    P = float(d["period_s"]); ts = d["t_s"]; N = len(ts)
    Z = np.interp(ts, np.r_[d["tau_s"][-1] - P, d["tau_s"], d["tau_s"][0] + P],
                  np.r_[d["Z_s_per_V"][-1], d["Z_s_per_V"], d["Z_s_per_V"][0]])
    r = d["r_A"]
    # H[k] = mean_s Z[s] * kap * r[s + k]
    H = np.real(np.fft.ifft(np.conj(np.fft.fft(Z)) * np.fft.fft(kap * r))) / N
    norm = float(np.mean(Z * r / float(d["Ceff_F"])))     # share of the voltage direction in Z.F = 1
    return P, N, H, Z, r, d, norm


def Hf(H, N):
    def f(x):                       # x in cycles
        y = (np.asarray(x, float) % 1.0) * N
        i = np.floor(y).astype(int) % N; w = y - np.floor(y)
        return (1 - w) * H[i] + w * H[(i + 1) % N]
    return f


def pair():
    P, N, H, Z, r, d, norm = load(f"prc_{FORM}_pair.npz", Cc / (C * (C + 2 * Cc)))
    h = Hf(H, N)
    x = np.arange(N) / N
    G = h(-x) - h(x)                                  # d(chi)/dt, chi in seconds per second
    sgn = np.sign(G); idx = np.nonzero(sgn[:-1] * sgn[1:] < 0)[0]
    zeros = []
    for i in idx:
        x0 = x[i] - G[i] * (x[i + 1] - x[i]) / (G[i + 1] - G[i])
        slope = (G[i + 1] - G[i]) / ((x[i + 1] - x[i]) * P)       # 1/s
        Pl = P / (1 + float(h(x0)))
        zeros.append(dict(lag=float(x0), slope_per_s=float(slope), locked_period_ns=Pl * 1e9,
                          multiplier_per_cycle=float(np.exp(slope * Pl))))
    # in-phase (lag 0): slope by central difference
    e = 2.0 / N
    s0 = float((h(-e) - h(e) - (h(e) - h(-e))) / (2 * e * P))
    P0l = P / (1 + float(h(0.0)))
    OUT["pair"] = dict(loaded_period_ns=P * 1e9, ZV_share=norm, zeros=zeros,
                       in_phase=dict(slope_per_s=s0, locked_period_ns=P0l * 1e9, multiplier_per_cycle=float(np.exp(s0 * P0l))),
                       measured=dict(period_ns=144.368, return_map_slope=0.717))
    # measured change of lag per cycle from the ten stored runs
    emp = []
    for p in sorted(glob.glob(str(R1.R08 / "runs/t4/T4_r0.10_Phi*_H300.json"))):
        ev = json.loads(Path(p).read_text())["events"]["ETup"]
        _, ph = R1.lags(ev[0], ev[1])
        emp.append(np.c_[ph[:-1], np.diff(ph)])
    emp = np.vstack(emp)
    np.savez(HERE / f"pair_reduction_{FORM}.npz", x=x, G=G, H=h(x), P=P, Z=Z, r=r, V=d["V"], emp=emp, t=d["t_s"])
    return P, h


def k3():
    P, N, H, Z, r, d, norm = load(f"prc_{FORM}_k3.npz", Cc / (C * (C + 3 * Cc)))
    h = Hf(H, N)

    def F(a, b):
        return (h(-a) + h(b - a) - h(a) - h(b), h(-b) + h(a - b) - h(a) - h(b))

    def per(a, b):
        return P / (1 + float(h(a)) + float(h(b)))

    fps = []
    for a0 in np.linspace(0.02, 0.98, 25):
        for b0 in np.linspace(0.02, 0.98, 25):
            sol, info, ok, _ = fsolve(lambda z: np.array(F(z[0], z[1]), float), [a0, b0], full_output=True, xtol=1e-12)
            if ok != 1:
                continue
            a, b = sol % 1.0
            if any(min(abs(a - q["a"]), 1 - abs(a - q["a"])) < 2e-3 and min(abs(b - q["b"]), 1 - abs(b - q["b"])) < 2e-3 for q in fps):
                continue
            e = 1e-4
            J = np.array([[(F(a + e, b)[i] - F(a - e, b)[i]) / (2 * e) for i in range(2)],
                          [(F(a, b + e)[i] - F(a, b - e)[i]) / (2 * e) for i in range(2)]]).T / P
            ev = np.linalg.eigvals(J)
            kind = "stable" if np.all(ev.real < 0) else ("unstable" if np.all(ev.real > 0) else "saddle")
            fps.append(dict(a=float(a), b=float(b), kind=kind, eig_per_s=[complex(v).real for v in ev],
                            eig_imag=[complex(v).imag for v in ev], period_ns=per(a, b) * 1e9))
    fps.sort(key=lambda q: (q["kind"], q["a"], q["b"]))
    # basins on a grid
    M = 240
    g = (np.arange(M) + 0.5) / M
    A, B = np.meshgrid(g, g, indexing="ij")
    a, b = A.copy(), B.copy()
    dt = 0.25 * P / np.max(np.abs(H)) / 200
    for _ in range(40000):
        fa, fb = F(a, b)
        a = a + fa * dt / P; b = b + fb * dt / P
    a %= 1.0; b %= 1.0
    st = [q for q in fps if q["kind"] == "stable"]
    lab = np.full(A.shape, -1)
    for i, q in enumerate(st):
        da = np.minimum(abs(a - q["a"]), 1 - abs(a - q["a"])); db = np.minimum(abs(b - q["b"]), 1 - abs(b - q["b"]))
        lab[(da < 0.01) & (db < 0.01)] = i
    frac = {f"({q['a']:.3f},{q['b']:.3f})": float(np.mean(lab == i)) for i, q in enumerate(st)}
    # predicted outcome of the 64 stored starts from their first measured lags
    r11 = json.loads(R1.F["r11"].read_text())
    rows = []
    for s in r11["starts"]:
        ic = s["ic"]
        ev = json.loads((R1.R11 / f"runs/A1x/A1x_ic{ic:02d}.json").read_text())["events"]["ETup"]
        _, p2 = R1.lags(ev[0], ev[1]); _, p3 = R1.lags(ev[0], ev[2])
        i = min(int(p2[0] * M), M - 1); j = min(int(p3[0] * M), M - 1)
        pred = lab[i, j]
        da = [min(abs(p2[-1] - q["a"]), 1 - abs(p2[-1] - q["a"])) + min(abs(p3[-1] - q["b"]), 1 - abs(p3[-1] - q["b"])) for q in st]
        act = int(np.argmin(da)) if min(da) < 0.03 else -2
        rows.append((ic, float(p2[0]), float(p3[0]), int(pred), act, float(p2[-1]), float(p3[-1])))
    agree = sum(1 for q in rows if q[3] == q[4])
    OUT["k3"] = dict(loaded_period_ns=P * 1e9, ZV_share=norm, fixed_points=fps, basin_fraction=frac,
                     unconverged_fraction=float(np.mean(lab == -1)),
                     starts_predicted_correctly=agree, starts_total=len(rows),
                     mismatches=[q for q in rows if q[3] != q[4]],
                     measured=dict(splay_period_ns=162.692, two_plus_one_lag=0.3069, two_plus_one_period_ns=151.28))
    np.savez(HERE / f"k3_reduction_{FORM}.npz", g=g, lab=lab, H=h(np.arange(N) / N), P=P, rows=np.array(rows),
             st=np.array([[q["a"], q["b"]] for q in st]),
             others=np.array([[q["a"], q["b"], 1.0 if q["kind"] == "saddle" else 0.0] for q in fps if q["kind"] != "stable"]))


pair(); k3()
(HERE / f"reduction_summary_{FORM}.json").write_text(json.dumps(OUT, indent=1))

