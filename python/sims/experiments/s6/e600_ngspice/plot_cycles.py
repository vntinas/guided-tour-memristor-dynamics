"""E6.00 ngspice lineage: diagnostic plot (not a paper figure) of the last two cycles of W.

Usage: python3 -I plot_cycles.py <data_dir> <out_png>
Reads R00a_ngB_window.npz and R00b_ngB_window.npz (accepted points within W).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
fig, axs = plt.subplots(3, 2, figsize=(11, 7.5), dpi=130, sharex="col")
for j, (run, name) in enumerate((("R00a_ngB", "F11 (C across M)"), ("R00b_ngB", "F11-V1 (C across M* = Re + M)"))):
    z = np.load(DATA / f"{run}_window.npz")
    Ew = z["W_edges_s"]
    m = (z["acc_time_s"] >= Ew[-3]) & (z["acc_time_s"] <= Ew[-1])
    t = (z["acc_time_s"][m] - Ew[-3]) * 1e9
    V, T, i = z["acc_V_state_V"][m], z["acc_T_K"][m], z["acc_i_A"][m]
    axs[0, j].plot(t, V, color="#1b7837", lw=1)
    axs[0, j].set_ylabel("V(vc) / V")
    axs[0, j].set_title(f"{name}: last two cycles of W, ngspice Form B (declared run)", fontsize=9)
    axs[1, j].plot(t, T, color="#b2182b", lw=1)
    axs[1, j].axhline(2000, color="0.4", lw=0.8, ls="--")
    axs[1, j].axhline(1070, color="0.6", lw=0.8, ls=":")
    axs[1, j].text(t[-1], 2000, " 2000 K FIT-SAMPLED end", fontsize=7, va="bottom", ha="right", color="0.3")
    axs[1, j].text(t[-1], 1070, " TC", fontsize=7, va="bottom", ha="right", color="0.4")
    axs[1, j].set_ylabel("T / K")
    axs[2, j].plot(t, i * 1e3, color="#2166ac", lw=1)
    axs[2, j].set_ylabel("i / mA")
    axs[2, j].set_xlabel("t - t(E_T) / ns")
fig.tight_layout()
fig.savefig(OUT)
