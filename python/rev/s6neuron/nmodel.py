"""Deterministic 1M1T1R neuron of Zhao et al. (printed Eqs. S1-S4), scratch copy for Section 6 (10 Dec 2026).
Rule at x=1: resistance floored at Ron (r_fl=1)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

P = dict(
    T1=dict(mu=150., al=0.01, be=20., g1=600., g2=5., lam=0.2, Ron=1e6, Roff=1e12, Cg=1e-11, Rc=250e6),
    T7=dict(mu=300., al=0.01, be=20., g1=600., g2=5., lam=0.2, Ron=1e6, Roff=1e12, Cg=1e-11, Rc=1e9),
)


def Rd(x, p, floor=True):
    r = p["Ron"] * x + p["Roff"] * np.expm1((1 - x) / p["lam"]) / np.expm1(1 / p["lam"])
    return np.maximum(r, p["Ron"]) if floor else r


def rhs(t, y, p, vin):
    x1, x2, vg = y
    x = x1 + x2
    V = vin(t) if callable(vin) else vin
    E = (V - vg) / (p["al"] + abs(1 - x)) if V > vg else 0.0
    return [-(p["g1"] + p["be"]) * x1 + p["mu"] * E, -p["g2"] * x2 + p["be"] * x1,
            ((V - vg) / Rd(x, p) - vg / p["Rc"]) / p["Cg"]]


def eq_of_x(x, p):
    """Equilibrium with channel x<1: returns Vin, x1, x2, vg."""
    k = (p["g1"] + p["be"]) * p["g2"] / (p["g2"] + p["be"])     # decay coefficient
    r = Rd(x, p, False)
    # mu*(V-vg)/(al+1-x) = k x ; vg = V Rc/(Rc+Rd)  -> V - vg = V Rd/(Rc+Rd)
    V = k * x * (p["al"] + 1 - x) / p["mu"] * (p["Rc"] + r) / r
    x1 = p["g2"] * x / (p["g2"] + p["be"])
    return V, x1, x - x1, V * p["Rc"] / (p["Rc"] + r)


def jac(y, p, V, h=1e-7):
    f0 = np.array(rhs(0, y, p, V)); J = np.zeros((3, 3))
    for i in range(3):
        d = np.zeros(3); d[i] = h * max(1, abs(y[i]))
        J[:, i] = (np.array(rhs(0, y + d, p, V)) - np.array(rhs(0, y - d, p, V))) / (2 * d[i])
    return J


def run(p, vin, T, y0=(0, 0, 0), rtol=1e-8, atol=(1e-11, 1e-11, 1e-10), **kw):
    return solve_ivp(rhs, (0, T), y0, method="LSODA", args=(p, vin), rtol=rtol, atol=atol, **kw)


if __name__ == "__main__":
    import time
    for k, p in P.items():
        xs = np.linspace(1e-6, 0.99999, 400001)
        V = eq_of_x(xs, p)[0]
        d = np.diff(V); i = np.nonzero(d[:-1] * d[1:] < 0)[0] + 1
        print(k, "folds Vin", V[i], "x", xs[i])
        # Hopf: scan upper branch
        prev = None
        for x in np.linspace(xs[i[-1]] if len(i) else 0.5, 0.99999, 4000):
            Vx, a, b, g = eq_of_x(x, p)
            ev = np.linalg.eigvals(jac(np.array([a, b, g]), p, Vx)); m = ev.real.max()
            if prev is not None and prev > 0 >= m:
                print("  stabilises at Vin=%.4f x=%.5f vg=%.4f ev=%s" % (Vx, x, g, ev))
            prev = m
    t0 = time.time(); s = run(P["T7"], 0.3, 1.0); print("T7 0.3V 1s: nfev", s.nfev, "wall %.1fs" % (time.time() - t0), s.status, s.y[:, -1], (s.y[0]+s.y[1]).max())
