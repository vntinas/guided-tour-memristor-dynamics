"""Fast pair (x1, vg) at frozen residue x2. Equilibria, stability, periodic orbits, mean filament."""
import sys, json
sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from multiprocessing import Pool
from nmodel import P, Rd

def f2(t, y, p, V, x2):
    x1, vg = y; x = x1 + x2
    E = (V - vg) / (p["al"] + abs(1 - x)) if V > vg else 0.0
    return [-(p["g1"] + p["be"]) * x1 + p["mu"] * E, ((V - vg) / Rd(x, p) - vg / p["Rc"]) / p["Cg"]]

def eqs(p, V, x2):
    """equilibria: vg slaved, g(x1)=0"""
    def g(x1):
        r = Rd(x1 + x2, p); vg = V * p["Rc"] / (p["Rc"] + r)
        return -(p["g1"] + p["be"]) * x1 + p["mu"] * (V - vg) / (p["al"] + abs(1 - x1 - x2))
    xs = np.concatenate([np.linspace(0, 1.2, 24001), 1 - x2 + np.linspace(-0.01, 0.01, 4001)]); xs = np.unique(xs[xs >= 0])
    gv = np.array([g(a) for a in xs]); out = []
    for i in np.nonzero(gv[:-1] * gv[1:] < 0)[0]:
        x1 = brentq(g, xs[i], xs[i + 1], xtol=1e-14); vg = V * p["Rc"] / (p["Rc"] + Rd(x1 + x2, p))
        y = np.array([x1, vg]); J = np.zeros((2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = 1e-8
            J[:, k] = (np.array(f2(0, y + d, p, V, x2)) - np.array(f2(0, y - d, p, V, x2))) / 2e-8
        ev = np.linalg.eigvals(J); out.append([x1, vg, float(ev.real.max()), float(abs(ev.imag).max())])
    return out

def job(a):
    key, V, x2 = a; p = P[key]; e = eqs(p, V, x2)
    s = solve_ivp(f2, (0, 0.4), [0.0, 0.0], method="LSODA", args=(p, V, x2), rtol=1e-8, atol=[1e-11, 1e-10], max_step=1e-3)
    m = s.t > 0.3; x1 = s.y[0][m]; vg = s.y[1][m]; t = s.t[m]
    r = dict(key=key, Vin=V, x2=x2, eq=e, x1_min=float(x1.min()), x1_max=float(x1.max()), vg_min=float(vg.min()), vg_max=float(vg.max()),
             x1_mean=float(np.trapz(x1, t) / (t[-1] - t[0])))
    mid = 0.5 * (vg.min() + vg.max())
    if np.ptp(vg) > 1e-5:
        i = np.nonzero((vg[:-1] < mid) & (vg[1:] >= mid))[0]
        if len(i) > 2:
            tc = t[i]; r["period"] = float(np.diff(tc).mean())
            mm = (t >= tc[0]) & (t <= tc[-1]); r["x1_mean"] = float(np.trapz(x1[mm], t[mm]) / (tc[-1] - tc[0]))
    return r

if __name__ == "__main__":
    jobs = [(k, V, float(x2)) for k, V in (("T7", 0.15), ("T7", 0.3), ("T7", 0.45), ("T1", 0.23)) for x2 in np.linspace(0, 0.95, 96)]
    with Pool(8) as pool, open("fast.jsonl", "w") as f:
        for r in pool.imap_unordered(job, jobs): f.write(json.dumps(r) + "\n")
    print("done")
