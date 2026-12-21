"""IMPLY in the language of Fig. 5(b) (Vasilis, 6 Dec 2026: "plot something like figure 5(b) with sweeping
state of P in the x axis"). With x_P held, Q is one device behind the one-port of Eq. (s4_imply_port).
Map: SET rate of Q, f(v_Q, x_Q), over (x_P, x_Q) at V_P = 1.2 V, V_Q = 1.6 V, R_G = 17.5 kOhm.
Curves: state of Q reached from x_Q = 0.1 after tau = 10 us, 106 us, 1 ms, for each held x_P.
Output: data/imply_q_ratemap.npz
"""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SIMS = Path(_REPO + "/sims")
sys.path.insert(0, str(SIMS / "models" / "primary"))
VP, VQ, RG = 1.2, 1.6, 17.5e3
XP = np.linspace(0.01, 0.99, 99)
XQ = np.linspace(0.005, 0.995, 199)
XF = np.linspace(0.1, 0.99, 4000)
TAUS = np.array([10e-6, 106e-6, 1e-3])


def column(xP):
    from scipy.optimize import brentq
    from s2s4_s4imp import device as dev
    I = lambda v, x: float(dev.I_port(np.array([v]), np.array([x]))[0])
    f = lambda v, x: float(dev.f_port(np.array([v]), np.array([x]))[0])

    def vq(x):
        g = lambda v: I(v, x) - (VQ - v) / RG + I(VP - VQ + v, xP)
        return brentq(g, -0.5, VQ, xtol=1e-14)
    vmap = np.array([vq(x) for x in XQ]); rmap = np.array([f(v, x) for v, x in zip(vmap, XQ)])
    rf = np.array([f(vq(x), x) for x in XF])
    inv = 1.0 / np.where(rf > 0, rf, np.nan)
    T = np.r_[0.0, np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(XF))]
    reached = []
    for tau in TAUS:
        reached.append(np.interp(tau, T, XF) if np.all(np.isfinite(T)) and T[-1] > tau else
                       (XF[-1] if np.all(np.isfinite(T)) else np.nan))
    return vmap, rmap, np.array(reached), T


if __name__ == "__main__":
    with Pool(28) as pool:
        res = pool.map(column, list(XP))
    V = np.array([r[0] for r in res]).T; F = np.array([r[1] for r in res]).T
    X = np.array([r[2] for r in res]); T = np.array([r[3] for r in res])
    np.savez(HERE / "data" / "imply_q_ratemap.npz", XP=XP, XQ=XQ, vQ=V, rate=F, taus=TAUS, reached=X,
             XF=XF, T=T, VP=VP, VQ=VQ, RG=RG)
    for xp in (0.1, 0.8):
        k = int(np.argmin(abs(XP - xp)))
        t04 = np.interp(0.4, XF, T[k]); t02 = np.interp(0.2, XF, T[k])
        print(f"x_P={XP[k]:.2f}: t(0.1->0.2)={t02:.3g} s, t(0.1->0.4)={t04:.3g} s, reached={X[k]}")
