"""IMPLY pulse map for the approved design point (V_P 1.2 V, V_Q 1.6 V, R_G 17.5 kOhm), same construction as part 2
of compute_s4.py, with the scratch copy of s2s4_s4imp (prod_s4imp/pkg, patched by patch_copy.py).
Output: data/imply_pulsemap_new.npz"""
import sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prod_s4imp" / "pkg"))
from s2s4_s4imp import traj as tj                      # noqa: E402
from s2s4_s4imp.common import case_x0, R_SEL, V_P, V_Q, FIG  # noqa: E402
assert (V_P, V_Q, R_SEL) == (1.2, 1.6, 17500.0), (V_P, V_Q, R_SEL)

NS = 4
imp = np.load(FIG / "FIG-S4-IMPLY" / "panel_a.npz")
tau = float(imp["tau_sel_s"])
d = 0.01
s = np.linspace(-d, d, NS + 1)
perim = ([(a, -d) for a in s[:-1]] + [(d, b) for b in s[:-1]] + [(a, d) for a in s[::-1][:-1]] +
         [(-d, b) for b in s[::-1][:-1]])
pts = perim + [(0.0, 0.0)]
res_all = {}
for pq in ["00", "01", "10", "11"]:
    x0s, xts = [], []
    for dp, dq in pts:
        x0 = np.array(case_x0(pq)) + np.array([dp, dq])
        r = tj.integrate(R_SEL, x0, with_events=False, t_end=1.2 * tau)
        xt = np.asarray(tj.states_at(r, np.array([tau])))[:, 0]
        x0s.append(x0); xts.append(xt)
    res_all[f"x0_{pq}"] = np.array(x0s)
    res_all[f"xt_{pq}"] = np.array(xts)
    print(pq, np.array(xts).min(0), np.array(xts).max(0), flush=True)
np.savez(HERE / "data" / "imply_pulsemap_new.npz", tau=tau, R=R_SEL, n_perim=len(perim), **res_all)
print("done tau", tau)
