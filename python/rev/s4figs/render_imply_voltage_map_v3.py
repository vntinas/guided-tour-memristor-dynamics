"""IMPLY source-voltage selection map (Vasilis, 6 Dec 2026). Data: data/imply_voltage_map.npz (imply_voltage_map.py).

For each source pair (V_P, V_Q) on the 0.05 V grid, the best of 18 loads R_G (6 to 80 kOhm) that passes the screens
of imply_design_sweep.task (device voltages inside V_LIMITS, local rate below RATE_LIMIT, condition drift <= DELTA_P,
input 00 entering x_Q >= 0.4 before input 10 leaves x_Q > 0.2, horizon 1 ms).
(a) window width log10(min(t10, 1 ms) / t00) of the best load; pairs with no window and pairs whose every window
    fails the rate screen are marked. Guide: V_Q - V_P = V_1ms, the ideal-source voltage at which Q leaves the
    logical-0 region (0.1 -> 0.2) in exactly 1 ms (flight time of Eq. s2_isolated).
(b) load R_G of the best design.
"""
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_s4_v6 as V  # noqa: E402
PS = V.PS
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, BoundaryNorm  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

V_1MS = 0.525          # computed from the flight time of the JART port model, 0.1 -> 0.2, t_f = 1 ms
H = 1e-3
d = np.load(HERE / "data" / "imply_voltage_map.npz")
VQ, VP, R, t00, t10 = d["VQ"], d["VP"], d["R"], d["t00"], d["t10"]
win = np.isfinite(t00) & (t00 < t10)
fast, drift = win & ~(d["fmax"] < 1e8), win & ~(d["dP"] <= 0.02)
ok = win & ~fast & ~drift
print("runs with window", win.sum(), "kept", ok.sum(), "printed kept", d["ok"].sum(), "too fast", fast.sum(), "drift only", (drift & ~fast).sum(),
      "voltage only", (win & ~d["ok"] & ok).sum())
with np.errstate(divide="ignore", invalid="ignore"):
    marg = np.where(ok, np.log10(np.minimum(t10, H) / t00), np.nan)

vps = np.round(np.arange(1.0, 2.351, 0.05), 2)
vqs = np.round(np.arange(1.30, 2.401, 0.05), 2)
M = np.full((vqs.size, vps.size), np.nan); RB = M.copy(); CAT = np.zeros(M.shape, int)  # 0 none, 1 ok, 2 rate, 3 nowin
for i, q in enumerate(vqs):
    for j, p in enumerate(vps):
        s = np.isclose(VQ, q) & np.isclose(VP, p)
        if not s.any():
            continue
        if ok[s].any():
            k = np.flatnonzero(s)[np.nanargmax(marg[s])]
            M[i, j], RB[i, j], CAT[i, j] = marg[k], R[k], 1
        elif win[s].any():
            CAT[i, j] = 2
        else:
            CAT[i, j] = 3

ep = np.r_[vps - 0.025, vps[-1] + 0.025]; eq = np.r_[vqs - 0.025, vqs[-1] + 0.025]
fig, axs = plt.subplots(1, 2, figsize=(PS.W2_IN, 3.0), sharey=True, layout="constrained")
for ax in axs:
    iy2, ix2 = np.nonzero(CAT == 2)
    ax.add_collection(PatchCollection([Rectangle((ep[j], eq[i]), 0.05, 0.05) for i, j in zip(iy2, ix2)],
                                      facecolor=PS.LIGHT, edgecolor=PS.GHOST, hatch="///", lw=0, zorder=2.5))
    iy, ix = np.nonzero(CAT == 3)
    ax.plot(vps[ix], vqs[iy], "o", ms=1.6, color=PS.MUTE, zorder=1, lw=0)
    x = np.array([1.0, 2.35])
    ax.plot(x, x + V_1MS, **{**V.GUIDE, "zorder": 3})
    ax.plot(x, x, color=PS.GRAY, lw=PS.LW["thin"], zorder=3)
    ax.plot(1.2, 1.6, "*", ms=9, color=PS.INK, mec=PS.WHITE, mew=0.5, zorder=6)
    ax.set_xlim(ep[0], 2.3); ax.set_ylim(eq[0], 2.5)
    ax.set_xlabel(r"$V_P$ (V)")
    ax.set_aspect("equal")
axs[0].set_ylabel(r"$V_Q$ (V)")

ca = PS.CMAP_SPEED
m0 = axs[0].pcolormesh(ep, eq, M, cmap=ca, vmin=-0.6, vmax=4.5, shading="flat", rasterized=True, zorder=2)
cb = fig.colorbar(m0, ax=axs[0], shrink=0.8, pad=0.02)
cb.set_label("window width (decades)")
rb_levels = np.unique(R)
cols = PS.ramp("ord", 6)
edges = np.array([5.5e3, 8e3, 11e3, 16e3, 24e3, 36e3, 81e3])
m1 = axs[1].pcolormesh(ep, eq, RB, cmap=ListedColormap(cols), norm=BoundaryNorm(edges, 6), shading="flat",
                       rasterized=True, zorder=2)
cb1 = fig.colorbar(m1, ax=axs[1], shrink=0.8, pad=0.02, ticks=[8e3, 11e3, 16e3, 24e3, 36e3])
cb1.ax.set_yticklabels(["8", "11", "16", "24", "36"])
cb1.set_label(r"best load $R_G$ (k$\Omega$)")

a = axs[0]
fs = PS.FS["small"]
for ax in axs:
    ax.text(1.0, 2.43, "no window", color=PS.GRAY, fontsize=fs, ha="left", va="bottom")
    ax.text(1.62, 2.36, "SET of Q\ntoo fast", color=PS.GRAY, fontsize=fs, ha="center", va="top", zorder=7,
                bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"))
a.text(1.06, 1.06 + V_1MS + 0.02, r"$V_Q-V_P=0.53\,$V", color=PS.GRAY, fontsize=fs, rotation=45,
       rotation_mode="anchor", ha="left", va="bottom", zorder=7,
       bbox=dict(boxstyle="square,pad=0.05", fc=PS.WHITE, ec="none"))
for ax in axs:
    ax.annotate("selected design", xy=(1.2, 1.6), xytext=(1.55, 1.42), color=PS.INK, fontsize=fs, ha="left",
                va="center", bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"),
                arrowprops=dict(arrowstyle="-", color=PS.INK, lw=PS.LW["leader"], shrinkB=5))
fig.get_layout_engine().set(rect=(0, 0, 1, 0.95)); PS.panel_tag(axs[0], "a"); PS.panel_tag(axs[1], "b")
out = HERE / "imply_voltage_map_v3.pdf"
PS.save_pdf(fig, out, sources=[HERE / "data" / "imply_voltage_map.npz"], close=False)
fig.savefig(out.with_suffix(".png"), dpi=200)
print("wrote", out, "ok pairs", int((CAT == 1).sum()), "rate", int((CAT == 2).sum()), "nowin", int((CAT == 3).sum()))
