"""Fast pair at frozen residue, input 0.15 V: equilibrium curve (parametric in the channel length, exact) and a finer
set of short runs near the two ends of the spiking range (11 Dec 2026). Single process, short."""
import sys, json
sys.dont_write_bytecode = True
import numpy as np
from nmodel import P, Rd
from fast import f2, job
V = 0.15; p = P["T7"]
x = np.unique(np.concatenate([np.linspace(1e-4, 0.97, 3000), 1 - np.logspace(-1.6, -7, 3000), 1 + np.logspace(-7, -1.6, 600)]))
vg = V * p["Rc"] / (p["Rc"] + Rd(x, p)); x1 = p["mu"] * (V - vg) / ((p["g1"] + p["be"]) * (p["al"] + np.abs(1 - x))); x2 = x - x1
lead = np.empty(len(x))
for i in range(len(x)):
    y = np.array([x1[i], vg[i]]); J = np.zeros((2, 2))
    for k in range(2):
        d = np.zeros(2); d[k] = 1e-9 * max(1.0, 0) if k == 0 else 1e-9
        J[:, k] = (np.array(f2(0, y + d, p, V, x2[i])) - np.array(f2(0, y - d, p, V, x2[i]))) / (2 * d[k])
    lead[i] = np.linalg.eigvals(J).real.max()
np.savez("fast_eqcurve.npz", x=x, x1=x1, x2=x2, vg=vg, lead=lead)
m = (x2 >= 0) & (x2 <= 0.95)
i = np.nonzero(np.diff(np.sign(np.diff(x2))))[0] + 1; print("turning points (x2, x):", [(round(x2[k], 4), round(x[k], 5)) for k in i])
s = np.nonzero(np.diff(np.sign(lead)))[0]; print("stability changes (x2, x):", [(round(x2[k], 4), round(x[k], 6)) for k in s])
with open("fast_fine.jsonl", "w") as f:
    for v in list(np.round(np.arange(0.490, 0.5301, 0.004), 4)) + list(np.round(np.arange(0.86, 0.9101, 0.005), 4)):
        r = job(("T7", V, float(v))); f.write(json.dumps(r) + "\n"); print(v, "period" in r, round(r["x1_min"] + v, 4), round(r["x1_max"] + v, 4))
