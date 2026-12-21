#!/usr/bin/env python3
"""render_s6_coupled3.py -- third draft of the coupled-cell figures (9 Dec 2026, scratch copy only).

Plotting only; nothing is simulated. Stored runs under PartII_sims/data/s6 (read only).
  fig_s6_pair_v7.pdf  (a) TikZ slot, (b) traces, (c) switching-event raster, first cycles and after locking,
                      (d) lag against time for the ten starts
  fig_s6_k3_v7.pdf    (a) TikZ slot, (b) phase dials at the start and after locking for a start that reaches three
                      phases and for one that does not, (c),(d) rasters of the same two starts
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import glob  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import render_s6_coupled as R1  # noqa: E402

PS, F, R08, R11 = R1.PS, R1.F, R1.R08, R1.R11
COL = None
SPAN = 0.9e-6


def styles():
    return ([PS.INK, PS.SLATE, PS.AMBER],
            [dict(marker="o", ms=5.2, mfc=PS.INK, mec=PS.WHITE, mew=0.6),
             dict(marker="s", ms=5.0, mfc=PS.SLATE, mec=PS.WHITE, mew=0.6),
             dict(marker="D", ms=4.8, mfc=PS.AMBER, mec=PS.INK, mew=0.5)])


def raster(fig, spec, ev, letter, guides=True):
    """Two windows of equal length: the first cycles and the last cycles of the stored run."""
    col, _ = styles()
    n = len(ev)
    ev = [np.asarray(e, float) for e in ev]
    t_first = min(e[0] for e in ev); t_last = min(e[-1] for e in ev)
    wins = [(t_first - 0.04e-6, t_first - 0.04e-6 + SPAN), (t_last + 0.02e-6 - SPAN, t_last + 0.02e-6)]
    sub = spec.subgridspec(1, 2, wspace=0.08)
    axes = []
    for j, (w0, w1) in enumerate(wins):
        ax = fig.add_subplot(sub[j])
        if guides:
            e = ev[0][(ev[0] >= w0) & (ev[0] <= w1)]
            ax.vlines(e * 1e6, -0.5, n - 0.5, color=PS.MUTE, lw=PS.LW["guide"], linestyles=[(0, PS.DASH["guide"])], zorder=1)
        for k in range(n):
            e = ev[k][(ev[k] >= w0) & (ev[k] <= w1)]
            ax.vlines(e * 1e6, k - 0.32, k + 0.32, color=col[k], lw=1.8, zorder=3)
        ax.set(xlim=(w0 * 1e6, w1 * 1e6), ylim=(n - 0.4, -0.6))
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"cell {k + 1}" for k in range(n)] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Time (µs), first cycles" if j == 0 else "Time (µs), after locking")
        axes.append(ax)
    PS.panel_tag(axes[0], letter)
    return axes


def pair(plt):
    fig = plt.figure(figsize=(PS.W2_IN, 4.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1])
    top = gs[0].subgridspec(1, 2, width_ratios=[0.9, 2.1])
    bot = gs[1].subgridspec(1, 2, width_ratios=[1.45, 1])
    used = [F["anti"]]
    aa = fig.add_subplot(top[0]); aa.axis("off"); PS.panel_tag(aa, "a")
    d = np.load(F["anti"], allow_pickle=False)
    t0 = d["time_s"][0]; t = (d["time_s"] - t0) * 1e9
    V1, V2 = d["states"][0], d["states"][1]
    ab = fig.add_subplot(top[1])
    ab.plot(t, V1, color=PS.INK, lw=PS.LW["data"], label=r"$V_1$")
    ab.plot(t, V2, color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"], label=r"$V_2$")
    e1 = (d["ETup1_s"] - t0) * 1e9; e2 = (d["ETup2_s"] - t0) * 1e9
    e1 = e1[(e1 >= 0) & (e1 <= t[-1])]; e2 = e2[(e2 >= 0) & (e2 <= t[-1])]
    ab.plot(e1, np.interp(e1, t, V1), "o", ms=4.6, mfc=PS.INK, mec=PS.WHITE, mew=0.6, ls="none", zorder=6)
    ab.plot(e2, np.interp(e2, t, V2), "s", ms=4.4, mfc=PS.SLATE, mec=PS.WHITE, mew=0.6, ls="none", zorder=6)
    vmax = max(V1.max(), V2.max()); vmin = min(V1.min(), V2.min()); dv = vmax - vmin
    k = 1; m = int(np.searchsorted(e2, e1[k], side="right"))
    R1.span(ab, e1[k], e1[k + 1], vmax + 0.24 * dv, "one period")
    R1.span(ab, e1[k], e2[m], vmax + 0.07 * dv, "lag")
    for x in (e1[k], e1[k + 1], e2[m]):
        ab.plot([x, x], [vmin, vmax + 0.3 * dv], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    ab.set(xlabel="Time (ns)", ylabel=r"$V_1$, $V_2$ (V)", xlim=(0, t[-1]), ylim=(vmin - 0.06 * dv, vmax + 0.42 * dv))
    ab.legend(loc="upper right", ncol=2, borderaxespad=0.1, columnspacing=1.2)
    PS.panel_tag(ab, "b")
    # choose the stored start whose first lag is closest to 0.2
    runs = []
    for p in sorted(glob.glob(str(R08 / "runs/t4/T4_r0.10_Phi*_H300.json"))):
        ev = json.loads(Path(p).read_text())["events"]["ETup"]
        tt, ph = R1.lags(ev[0], ev[1]); runs.append((Path(p), ev, tt, ph)); used.append(Path(p))
    pick = min(range(len(runs)), key=lambda i: abs(runs[i][3][0] - 0.1))
    print("raster run:", runs[pick][0].name, "first lag", runs[pick][3][0], "last lag", runs[pick][3][-1],
          "first events", runs[pick][1][0][0], runs[pick][1][1][0], "last", runs[pick][1][0][-1])
    raster(fig, bot[0], runs[pick][1], "c")
    ad = fig.add_subplot(bot[1])
    tmax = 2.6
    ad.plot([0, tmax], [0.5, 0.5], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    for i, (_, _, tt, ph) in enumerate(runs):
        if i != pick:
            ad.plot(tt * 1e6, ph, "-", color=PS.GRAY, lw=PS.LW["thin"], zorder=3)
    ad.plot(runs[pick][2] * 1e6, runs[pick][3], "-o", color=PS.INK, lw=PS.LW["data"], ms=2.8, mfc=PS.INK, mec="none", zorder=4)
    PS.eq_marker(ad, tmax, 0.5, "stable")
    ad.set(xlim=(0, tmax), ylim=(0, 1), xlabel="Time (µs)", ylabel=r"Lag $\varphi_k$")
    ad.set_yticks([0, 0.25, 0.5, 0.75, 1]); ad.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ad.text(0.97, 0.56, "anti-phase", transform=ad.transAxes, ha="right", va="bottom", fontsize=PS.FS["annot"])
    for y, va in ((0.03, "bottom"), (0.97, "top")):
        ad.text(0.97, y, "in-phase", transform=ad.transAxes, ha="right", va=va, color=PS.SLATE, fontsize=PS.FS["annot"])
    PS.panel_tag(ad, "d")
    print("LINT pair:", PS.lint_figure(fig))
    R1.slot(fig, aa, "fig_s6_pair_v7.pdf", "a")
    R1.save(fig, "fig_s6_pair_v7.pdf", used)


def dial(ax, lagv, caption):
    col, mk = styles()
    th = np.linspace(0, 2 * np.pi, 241)
    ax.plot(np.sin(th), np.cos(th), color=PS.GRAY, lw=PS.LW["thin"], zorder=1)
    for f in (0, 1 / 3, 2 / 3):
        a = 2 * np.pi * f
        ax.plot([0.9 * np.sin(a), 1.0 * np.sin(a)], [0.9 * np.cos(a), 1.0 * np.cos(a)], color=PS.GRAY, lw=PS.LW["thin"])
    order = sorted(range(len(lagv)), key=lambda k: -k)
    same = len(lagv) == 3 and min(abs(lagv[1] - lagv[2]), 1 - abs(lagv[1] - lagv[2])) < 0.02
    for k in order:
        a = 2 * np.pi * lagv[k]
        ax.plot([0, np.sin(a)], [0, np.cos(a)], color=col[k], lw=PS.LW["data"], zorder=3 + k, solid_capstyle="round")
        m = dict(mk[k])
        if same and k == 2:
            m["ms"] = m["ms"] + 3.6
            ax.plot([np.sin(a)], [np.cos(a)], ls="none", zorder=5, **m)
        else:
            ax.plot([np.sin(a)], [np.cos(a)], ls="none", zorder=6 + k, **m)
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25)); ax.set_box_aspect(1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(caption, labelpad=2)


def k3(plt):
    r11 = json.loads(F["r11"].read_text())
    A = {s["ic"]: s["A1x"] for s in r11["starts"]}
    ok = [ic for ic in sorted(A) if A[ic]["pattern"].startswith("splay")]
    bad = [ic for ic in sorted(A) if not A[ic]["pattern"].startswith("splay")]
    assert (len(A), len(ok), len(bad)) == (64, 60, 4)
    used = [F["r11"]]
    fig = plt.figure(figsize=(PS.W2_IN, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.75, 1])
    top = gs[0].subgridspec(1, 2, width_ratios=[1.25, 1])
    aa = fig.add_subplot(top[0]); aa.axis("off"); PS.panel_tag(aa, "a")
    dg = top[1].subgridspec(2, 2, hspace=0.3, wspace=0.0)
    bot = gs[1].subgridspec(1, 2, wspace=0.22)
    def spread(ic):
        ev = json.loads((R11 / f"runs/A1x/A1x_ic{ic:02d}.json").read_text())["events"]["ETup"]
        _, a = R1.lags(ev[0], ev[1]); _, b = R1.lags(ev[0], ev[2])
        d = abs(a[0] - b[0]); return min(d, 1 - d)
    print("bad starts, first-lag separation:", {ic: round(spread(ic), 3) for ic in bad})
    ic_bad = bad[0]
    for row, (ic, n_of, letter) in enumerate(((ok[0], len(ok), "c"), (ic_bad, len(bad), "d"))):
        pj = R11 / f"runs/A1x/A1x_ic{ic:02d}.json"; used.append(pj)
        ev = json.loads(pj.read_text())["events"]["ETup"]
        _, p2 = R1.lags(ev[0], ev[1]); _, p3 = R1.lags(ev[0], ev[2])
        print("ic", ic, "first lags", p2[0], p3[0], "last", p2[-1], p3[-1], "first events", [e[0] for e in ev])
        a0 = fig.add_subplot(dg[row, 0]); dial(a0, [0.0, p2[0], p3[0]], "at the start")
        a1 = fig.add_subplot(dg[row, 1]); dial(a1, [0.0, p2[-1], p3[-1]], f"after locking, {n_of} of 64 starts")
        if row == 0:
            PS.panel_tag(a0, "b")
            a0.text(0, 1.14, "0", ha="center", va="bottom", fontsize=PS.FS["annot"], color=PS.GRAY)
            a0.text(1.14 * np.sin(2 * np.pi / 3), 1.14 * np.cos(2 * np.pi / 3), "1/3", ha="left", va="top",
                    fontsize=PS.FS["annot"], color=PS.GRAY)
            a0.text(1.14 * np.sin(4 * np.pi / 3), 1.14 * np.cos(4 * np.pi / 3), "2/3", ha="right", va="top",
                    fontsize=PS.FS["annot"], color=PS.GRAY)
        raster(fig, bot[row], ev, letter)
    print("LINT k3:", PS.lint_figure(fig))
    R1.slot(fig, aa, "fig_s6_k3_v7.pdf", "a")
    R1.save(fig, "fig_s6_k3_v7.pdf", used)


def main():
    PS.apply()
    import matplotlib.pyplot as plt
    pair(plt); k3(plt)
    print(json.dumps(R1.SLOTS))


if __name__ == "__main__":
    main()
