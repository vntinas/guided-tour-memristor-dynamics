"""IMPLY in the language of Fig. 5(b) (Vasilis, 6 Dec 2026: "plot something like figure 5(b) with sweeping
state of P in the x axis"). With x_P held, Q is one device behind the one-port of Eq. (s4_imply_port).
Map: SET rate of Q, f(v_Q, x_Q), over (x_P, x_Q) at V_P = 1.2 V, V_Q = 1.6 V, R_G = 17.5 kOhm.
Curves: state of Q reached from x_Q = 0.1 after tau = 10 us, 106 us, 1 ms, for each held x_P.
Output: data/imply_q_ratemap_grid.npz (supplement grid over voltage pairs and R_G)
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
XP = np.linspace(0.01, 0.99, 99)
XQ = np.linspace(0.005, 0.995, 199)
XF = np.linspace(0.1, 0.99, 4000)
TAUS = np.array([10e-6, 106e-6, 1e-3])


def column(args):
    xP, VP, VQ, RG = args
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


PAIRS = [(1.2, 1.6), (1.5, 2.0), (1.0, 1.6)]
RGS = [10e3, 17.5e3, 28e3]

if __name__ == "__main__":
    out = {}
    with Pool(28) as pool:
        for ip, (VP, VQ) in enumerate(PAIRS):
            for ir, RG in enumerate(RGS):
                res = pool.map(column, [(x, VP, VQ, RG) for x in XP])
                out[f"rate_{ip}_{ir}"] = np.array([r[1] for r in res]).T
                out[f"reached_{ip}_{ir}"] = np.array([r[2] for r in res])
                print(VP, VQ, RG, out[f"reached_{ip}_{ir}"][[9, 79], 1], flush=True)
    np.savez(HERE / "data" / "imply_q_ratemap_grid.npz", XP=XP, XQ=XQ, taus=TAUS, pairs=np.array(PAIRS),
             RGS=np.array(RGS), **out)
