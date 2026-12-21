import sys; sys.dont_write_bytecode = True
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "leadmaps" / "names"))
import render_s6_coupled as R1
PS = R1.PS
d = np.load(HERE / "line_runs.npz"); U = d["ups"]
w = lambda x: (x + 0.5) % 1 - 0.5
pos, mult = [], []
for i in range(len(d["s"])):
    u = U[i]; P = np.diff(u[0]); n = len(P)
    k1 = np.minimum(np.searchsorted(u[1], u[0][:n], "right"), u.shape[1] - 1)
    k2 = np.minimum(np.searchsorted(u[2], u[0][:n], "right"), u.shape[1] - 1)
    l1 = ((u[1][k1] - u[0][:n]) / P) % 1; l2 = ((u[2][k2] - u[0][:n]) / P) % 1
    sep = w(l2 - l1)
    ok = (np.abs(sep[:-1]) < 0.015) & (np.abs(sep[1:]) < 0.03) & (np.arange(n - 1) >= 1)
    pos += list(0.5 * (l1[:-1] + l2[:-1])[ok]); mult += list((sep[1:] / sep[:-1])[ok])
pos, mult = np.array(pos), np.array(mult)
# first-order reduction: multiplier across the line, per cycle, at phase difference x = 1 - lag
k = np.load(HERE / "k3_reduction_A.npz"); H = k["H"]; N = len(H); Pk = float(k["P"])
h = lambda v: np.interp((np.asarray(v) % 1) * N, np.arange(N + 1), np.r_[H, H[0]])
lag = np.linspace(0.05, 0.95, 181); x = 1 - lag; e = 2e-3
# transverse coordinate a - b ; d(a' - b')/d(a - b) at a = x + e/2, b = x - e/2
F = lambda a, b: (h(-a) + h(b - a) - h(a) - h(b), h(-b) + h(a - b) - h(a) - h(b))
fa, fb = F(x + e / 2, x - e / 2)
rate = (fa - fb) / e                       # per unit of reduced time (cycles of the loaded cell)
per = 1.0 / (1 + h(x) + h(x))              # locked period over loaded period, on the line
theo = np.exp(rate * per)
b = np.linspace(0.06, 0.62, 29); c = 0.5 * (b[1:] + b[:-1])
med = np.array([np.median(mult[(pos >= lo) & (pos < hi)]) if np.any((pos >= lo) & (pos < hi)) else np.nan for lo, hi in zip(b[:-1], b[1:])])
print("binned full-model multiplier:", [(round(float(a), 3), round(float(m), 3)) for a, m in zip(c, med) if np.isfinite(m)])
print("theory at lags 0.1..0.6:", [(round(float(l), 2), round(float(np.interp(l, lag, theo)), 3)) for l in (0.1, 0.2, 0.25, 0.28, 0.3, 0.31, 0.35, 0.4, 0.5, 0.6)])
PS.apply()
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(PS.W1_IN if hasattr(PS, "W1_IN") else 3.5, 2.6))
ax.axhline(1, color=PS.MUTE, lw=PS.LW["zero"])
ax.plot(lag, theo, color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"], label="first-order reduction")
ax.plot(pos, mult, "o", ms=2.6, mfc=PS.WHITE, mec=PS.INK, mew=0.7, ls="none", label="full model")
ax.axvline(0.307, color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"])
ax.set(xlim=(0.05, 0.65), ylim=(0.5, 3.2), xlabel="Lag of the joined cells (cycles)", ylabel="Growth of the offset per cycle")
ax.legend(loc="upper right")
fig.savefig(HERE / "fig_line_stability_draft.pdf"); fig.savefig(HERE / "fig_line_stability_draft.png", dpi=130)
np.savez(HERE / "line_stability.npz", pos=pos, mult=mult, lag=lag, theo=theo)
