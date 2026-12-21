"""Eigenvalues of the linearized neuron model along its branch of equilibria and over design parameters (11 Dec 2026).
Analytic Jacobian of the printed model at an equilibrium with x<1 and V>vg. Algebra only, no time integration."""
import sys, json
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import brentq
from nmodel import P

def branch(x, p):
    k = (p["g1"] + p["be"]) * p["g2"] / (p["g2"] + p["be"]); em = np.expm1(1 / p["lam"])
    R = p["Ron"] * x + p["Roff"] * np.expm1((1 - x) / p["lam"]) / em
    V = k * x * (p["al"] + 1 - x) / p["mu"] * (p["Rc"] + R) / R
    return V, V * p["Rc"] / (p["Rc"] + R), R

def J(x, p):
    V, vg, R = branch(x, p); em = np.expm1(1 / p["lam"]); d = p["al"] + 1 - x
    Ex = (V - vg) / d ** 2; Rp = p["Ron"] - p["Roff"] * np.exp((1 - x) / p["lam"]) / (p["lam"] * em)
    a = p["mu"] * Ex; c = -(V - vg) * Rp / (R ** 2 * p["Cg"])
    return np.array([[-(p["g1"] + p["be"]) + a, a, -p["mu"] / d], [p["be"], -p["g2"], 0.0], [c, c, -(1 / R + 1 / p["Rc"]) / p["Cg"]]])

def lead(x, p):
    return np.linalg.eigvals(J(x, p)).real.max()

def xgrid():
    return np.unique(np.concatenate([np.linspace(1e-4, 0.9, 1800), 1 - np.logspace(-1, -6.5, 2600)]))

def features(p):
    """folds (Vin at the extrema of V(x)) and the Hopf point on the high branch"""
    xs = xgrid(); V = branch(xs, p)[0]; i = np.nonzero(np.diff(np.sign(np.diff(V))))[0] + 1
    out = dict(folds=[float(V[k]) for k in i], fold_x=[float(xs[k]) for k in i])
    if len(i) >= 2:
        hi = xs[xs > xs[i[1]]]; s = np.array([lead(x, p) for x in hi]); k = np.nonzero((s[:-1] > 0) & (s[1:] <= 0))[0]
        if len(k):
            xh = brentq(lead, hi[k[-1]], hi[k[-1] + 1], args=(p,), xtol=1e-13)
            ev = np.linalg.eigvals(J(xh, p)); out.update(hopf=float(branch(xh, p)[0]), hopf_x=float(xh), hopf_vg=float(branch(xh, p)[1]), hopf_f=float(abs(ev.imag).max() / (2 * np.pi)))
    return out

if __name__ == "__main__":
    p = dict(P["T7"]); print("T7", features(p)); print("T1", features(dict(P["T1"])))
    xs = xgrid(); V, vg, R = branch(xs, p); ev = np.array([np.sort_complex(np.linalg.eigvals(J(x, p))) for x in xs])
    np.savez("eig_branch.npz", x=xs, V=V, vg=vg, ev=ev)
    res = dict(Rc=[], Cg=[], mu=[], be=[])
    for Rc in np.logspace(7, 10.5, 71): q = dict(p, Rc=float(Rc)); res["Rc"].append(dict(val=float(Rc), **features(q)))
    for Cg in np.logspace(-12.5, -9, 71): q = dict(p, Cg=float(Cg)); res["Cg"].append(dict(val=float(Cg), **features(q)))
    for be in np.linspace(0, 60, 61): q = dict(p, be=float(be)); res["be"].append(dict(val=float(be), **features(q)))
    json.dump(res, open("eig_maps.json", "w")); print("done")
    for k in ("Rc", "Cg", "be"):
        r = res[k]; print(k, [(round(a["val"], 14), [round(v, 4) for v in a["folds"]], round(a.get("hopf", float("nan")), 4)) for a in r[::14]])
