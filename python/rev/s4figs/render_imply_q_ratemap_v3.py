"""Render the IMPLY Q rate map in the style of Fig. 5(b): x_P on the horizontal axis plays the role of R_s.
Reads data/imply_q_ratemap.npz. Same rate colormap and colour range as Fig. 5(b)."""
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
d = np.load(HERE / "data" / "imply_q_ratemap.npz")
INK, AMBER, MUTE = "#14213D", "#A66B24", "#A3ACB9"
RATE_CMAP = colors.LinearSegmentedColormap.from_list(
    "rate", ["#FBFCFD", "#D6ECE8", "#8CCABF", "#3E9C93", "#0E6A6A", "#14213D"])
lo, hi = -9.0, 6.0

fig, ax = plt.subplots(figsize=(PS.W1_IN, 2.75), layout="constrained")
Z = np.log10(np.where(d["rate"] > 0, d["rate"], np.nan))
m = ax.pcolormesh(d["XP"], d["XQ"], np.clip(Z, lo, hi), cmap=RATE_CMAP, norm=colors.Normalize(lo, hi),
                  shading="gouraud", rasterized=True, zorder=0)
cs = ax.contour(d["XP"], d["XQ"], Z, levels=[-6, 0, 3], colors=["white"], linewidths=0.45)
ax.clabel(cs, fmt={lv: r"$10^{%d}$" % lv for lv in (-6, 0, 3)}, fontsize=PS.FS["small"], inline=True,
          inline_spacing=2, colors="white")
halo = [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]
sty = [(r"$10\,\mu$s", 0.8, (2, 1.5)), (r"$\tau=106\,\mu$s", 1.5, None), ("1 ms", 0.8, (5, 2))]
for j, (lab, lw, dash) in enumerate(sty):
    k = dict(color=INK, lw=lw, label=lab, zorder=4)
    if dash:
        k["dashes"] = dash
    else:
        k["path_effects"] = halo
    ax.plot(d["XP"], d["reached"][:, j], **k)
for y in (0.2, 0.4):
    ax.axhline(y, color="white", lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=2)
for xp, lab in ((0.1, "00"), (0.8, "10")):
    ax.axvline(xp, color=AMBER, lw=0.9, dashes=(2, 2), zorder=3)
    ax.text(xp, 1.015, lab, ha="center", va="bottom", color=AMBER, fontsize=PS.FS["small"],
            transform=ax.get_xaxis_transform())
ax.text(0.985, 0.415, "bit 1 above", ha="right", va="bottom", fontsize=PS.FS["small"], color="white")
ax.text(0.985, 0.185, "bit 0 below", ha="right", va="top", fontsize=PS.FS["small"], color="white")
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"fixed state $x_P$", ylabel=r"state $x_Q$")
ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), handlelength=2.4, frameon=True, framealpha=0.9,
                facecolor="white", edgecolor="none", fontsize=PS.FS["small"])
leg.set_zorder(10)
cb = fig.colorbar(m, ax=ax, fraction=0.05, pad=0.02, aspect=26)
cb.outline.set_visible(False)
ks = list(range(-9, 7, 3)); cb.set_ticks(ks); cb.set_ticklabels([r"$10^{%d}$" % k for k in ks])
cb.ax.tick_params(labelsize=PS.FS["tick"], length=2, width=0.5)
cb.set_label(r"$\dot x_Q$ (s$^{-1}$)", fontsize=PS.FS["label"], labelpad=2)
fig.savefig(HERE / "imply_q_ratemap_v3.pdf", dpi=400)
print("wrote imply_q_ratemap_v3.pdf")
