"""Supplement grid of the held-P rate map of Q: rows are source pairs, columns are loads R_G.
Reads data/imply_q_ratemap_grid.npz. Same colours and curve styles as the main-text map."""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
SIMS = Path(_REPO + "/sims")
sys.path.insert(0, str(SIMS / "figures" / "style"))
import partii_style as PS  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors, patheffects as pe  # noqa: E402

HERE = Path(__file__).resolve().parent
d = np.load(HERE / "data" / "imply_q_ratemap_grid.npz")
INK, AMBER = "#14213D", "#A66B24"
RATE_CMAP = colors.LinearSegmentedColormap.from_list(
    "rate", ["#FBFCFD", "#D6ECE8", "#8CCABF", "#3E9C93", "#0E6A6A", "#14213D"])
lo, hi = -9.0, 6.0
halo = [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]
sty = [(r"$10\,\mu$s", 0.8, (2, 1.5)), (r"$106\,\mu$s", 1.5, None), ("1 ms", 0.8, (5, 2))]
pairs, rgs = d["pairs"], d["RGS"]

fig, axs = plt.subplots(3, 3, figsize=(PS.W2_IN, 5.6), layout="constrained", sharex=True, sharey=True)
for ip in range(3):
    for ir in range(3):
        ax = axs[ip, ir]
        Z = np.log10(np.where(d[f"rate_{ip}_{ir}"] > 0, d[f"rate_{ip}_{ir}"], np.nan))
        m = ax.pcolormesh(d["XP"], d["XQ"], np.clip(Z, lo, hi), cmap=RATE_CMAP, norm=colors.Normalize(lo, hi),
                          shading="gouraud", rasterized=True, zorder=0)
        ax.contour(d["XP"], d["XQ"], Z, levels=[-6, 0, 3], colors=["white"], linewidths=0.45)
        for j, (lab, lw, dash) in enumerate(sty):
            k = dict(color=INK, lw=lw, label=lab, zorder=4)
            if dash:
                k["dashes"] = dash
            else:
                k["path_effects"] = halo
            ax.plot(d["XP"], d[f"reached_{ip}_{ir}"][:, j], **k)
        for y in (0.2, 0.4):
            ax.axhline(y, color="white", lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=2)
        for xp in (0.1, 0.8):
            ax.axvline(xp, color=AMBER, lw=0.9, dashes=(2, 2), zorder=3)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
        if ip == 0:
            ax.set_title(rf"$R_G={rgs[ir] / 1e3:g}\,\mathrm{{k}}\Omega$", fontsize=PS.FS["label"])
        if ir == 0:
            vp, vq = pairs[ip]
            ax.set_ylabel(rf"$V_P={vp:g}$, $V_Q={vq:g}\,\mathrm{{V}}$" "\n" r"state $x_Q$")
        if ip == 2:
            ax.set_xlabel(r"fixed state $x_P$")
        if ip == 0 and ir == 0:
            for xp, lab in ((0.1, "00"), (0.8, "10")):
                ax.text(xp + 0.02, 0.04, lab, ha="left", va="bottom", color=AMBER, fontsize=PS.FS["small"],
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=6)
leg = axs[0, 2].legend(loc="upper right", handlelength=2.4, frameon=True, framealpha=0.9, facecolor="white",
                       edgecolor="none", fontsize=PS.FS["small"])
leg.set_zorder(10)
cb = fig.colorbar(m, ax=axs, fraction=0.04, pad=0.02, aspect=30, shrink=0.6)
cb.outline.set_visible(False)
ks = list(range(-9, 7, 3)); cb.set_ticks(ks); cb.set_ticklabels([r"$10^{%d}$" % k for k in ks])
cb.ax.tick_params(labelsize=PS.FS["tick"], length=2, width=0.5)
cb.set_label(r"$\dot x_Q$ (s$^{-1}$)", fontsize=PS.FS["label"], labelpad=2)
for k, ax in enumerate(axs.flat):
    PS.panel_tag(ax, "abcdefghi"[k])
fig.savefig(HERE / "imply_q_ratemap_grid_v2.pdf", dpi=400)
print("wrote imply_q_ratemap_grid_v1.pdf")
