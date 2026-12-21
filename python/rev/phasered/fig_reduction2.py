#!/usr/bin/env python3
"""fig_reduction2.py -- analysis figure of the phase reduction, draft 2 (9 Dec 2026, scratch). Plotting only.
(a) phase line of the pair for both laws, (b) lag plane of the three cells, step law, with the stored runs,
(c) lag plane of the three cells, smooth law."""
import sys

sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "leadmaps" / "names"))
import render_s6_coupled as R1  # noqa: E402

PS = R1.PS
TINT2 = "#F3E3C3"


def broken(x, y):
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    j = np.nonzero((np.abs(np.diff(x)) > 0.5) | (np.abs(np.diff(y)) > 0.5))[0]
    return np.insert(x, j + 1, np.nan), np.insert(y, j + 1, np.nan)


def saddle(ax, x, y):
    ax.plot([x], [y], "D", ms=5.0, mfc=PS.WHITE, mec=PS.ROSE, mew=1.1, ls="none", zorder=6, clip_on=False)


def plane(ax, form, paths):
    from matplotlib.colors import ListedColormap
    k = np.load(HERE / f"k3_reduction_{form}.npz")
    S = json.loads((HERE / f"reduction_summary_{form}.json").read_text())["k3"]
    g = k["g"]; lab = k["lab"].astype(float); lab[lab < 0] = np.nan
    st = k["st"]
    # tint by the ordering of the end state (lag of cell 2 below or above lag of cell 3)
    tint = np.where(np.isnan(lab), np.nan, np.where(st[np.nan_to_num(lab).astype(int), 0] < st[np.nan_to_num(lab).astype(int), 1], 0.0, 1.0))
    tint = tint[::-1, ::-1]      # lag = 1 - phase difference
    ax.pcolormesh(g, g, tint.T, cmap=ListedColormap([PS.TEAL_L, TINT2]), vmin=-0.5, vmax=1.5, shading="nearest",
                  rasterized=True, zorder=0)
    Hk = k["H"]; N = len(Hk)
    h = lambda v: np.interp((np.asarray(v) % 1) * N, np.arange(N + 1), np.r_[Hk, Hk[0]])  # noqa: E731
    q = (np.arange(16) + 0.5) / 16
    A, B = np.meshgrid(q, q, indexing="ij")
    Ap, Bp = 1 - A, 1 - B        # phase differences at the lags (A, B)
    U = -(h(-Ap) + h(Bp - Ap) - h(Ap) - h(Bp)); W = -(h(-Bp) + h(Ap - Bp) - h(Ap) - h(Bp))
    PS.direction_field(ax, A, B, U, W, color=PS.GRAY, length=6.0)
    n_good = n_bad = 0
    if paths:
        r11 = json.loads(R1.F["r11"].read_text())
        for s in r11["starts"]:
            ic = s["ic"]; good = s["A1x"]["pattern"].startswith("splay")
            ev = json.loads((R1.R11 / f"runs/A1x/A1x_ic{ic:02d}.json").read_text())["events"]["ETup"]
            _, p2 = R1.lags(ev[0], ev[1]); _, p3 = R1.lags(ev[0], ev[2]); n = min(len(p2), len(p3))
            xx, yy = broken(p2[:n], p3[:n])
            ax.plot(xx, yy, color=PS.INK if good else PS.ROSE, lw=0.7 if good else 1.4, zorder=3 if good else 5)
            ax.plot([p2[0]], [p3[0]], "o", ms=2.4, mfc=PS.WHITE, mec=PS.INK if good else PS.ROSE, mew=0.6, ls="none", zorder=4)
            n_good += good; n_bad += (not good)
    kinds = {}
    for fp in S["fixed_points"]:
        a, b = (1 - fp["a"]) % 1.0, (1 - fp["b"]) % 1.0
        a = 0.0 if (a < 0.01 or a > 0.99) else a; b = 0.0 if (b < 0.01 or b > 0.99) else b
        kinds[fp["kind"]] = kinds.get(fp["kind"], 0) + 1
        for da in ((0, 1) if a == 0 else (0,)):
            for db in ((0, 1) if b == 0 else (0,)):
                if fp["kind"] == "stable":
                    PS.eq_marker(ax, a + da, b + db, "stable", size=7.0)
                elif fp["kind"] == "saddle" and not (a == 0 and b == 0):
                    saddle(ax, a + da, b + db)
                else:
                    PS.eq_marker(ax, a + da, b + db, "unstable")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Lag of cell 2 (cycles)", ylabel="Lag of cell 3 (cycles)")
    tk = [0, 1 / 3, 2 / 3, 1]; tl = ["0", "1/3", "2/3", "1"]
    ax.set_xticks(tk); ax.set_xticklabels(tl); ax.set_yticks(tk); ax.set_yticklabels(tl)
    print(form, "fixed points", kinds, [(round(f["a"], 4), round(f["b"], 4), f["kind"], round(f["period_ns"], 2)) for f in S["fixed_points"]],
          "basins", S["basin_fraction"], "unconverged", S["unconverged_fraction"], "paths", n_good, n_bad)


def phase_line(ax, forms):
    for row, (form, name) in enumerate(forms):
        d = np.load(HERE / f"pair_reduction_{form}.npz"); x, G = d["x"], d["G"]
        y = -row
        ax.plot([0, 1], [y, y], color=PS.INK, lw=PS.LW["thin"], zorder=2)
        for xc in (0.08, 0.2, 0.32, 0.43, 0.57, 0.68, 0.8, 0.92):
            sgn = np.sign(np.interp(xc, x, G))
            ax.annotate("", xy=(xc + 0.022 * sgn, y), xytext=(xc - 0.022 * sgn, y),
                        arrowprops=dict(arrowstyle="-|>", color=PS.INK, lw=PS.LW["thin"], mutation_scale=9), zorder=3)
        PS.eq_marker(ax, 0.5, y, "stable", size=7.0)
        PS.eq_marker(ax, 0.0, y, "unstable"); PS.eq_marker(ax, 1.0, y, "unstable")
        ax.text(-0.04, y, name, ha="right", va="center", fontsize=PS.FS["annot"])
        i = len(x) // 2
        slope = (G[i + 1] - G[i - 1]) / (x[i + 1] - x[i - 1])
        print(form, "pair: G max", G.max(), "slope at 0.5 per cycle", slope, "multiplier", np.exp(slope * (1.0 / (1 + d["H"][i]))),
              "locked period ns", float(d["P"]) / (1 + d["H"][i]) * 1e9, "sign changes", int(np.sum(np.sign(G[1:-1][:-1]) * np.sign(G[1:-1][1:]) < 0)))
    ax.set(xlim=(-0.02, 1.02), ylim=(-len(forms) + 0.45, 0.55), xlabel="Lag of cell 2 (cycles)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([]); ax.spines["left"].set_visible(False)


def main():
    PS.apply()
    import matplotlib.pyplot as plt
    forms = [(f, n) for f, n in (("A", "step law"), ("B", "smooth law")) if (HERE / f"k3_reduction_{f}.npz").exists()]
    fig = plt.figure(figsize=(PS.W2_IN, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.2, 1])
    aa = fig.add_subplot(gs[0, :]); phase_line(aa, forms); PS.panel_tag(aa, "a")
    for j, (form, _) in enumerate(forms):
        ax = fig.add_subplot(gs[1, j]); plane(ax, form, paths=(form == "A")); PS.panel_tag(ax, "bc"[j])
    print("LINT:", PS.lint_figure(fig))
    fig.savefig(HERE / "fig_phase_reduction_draft2.pdf")
    fig.savefig(HERE / "fig_phase_reduction_draft2.png", dpi=110)


if __name__ == "__main__":
    main()
