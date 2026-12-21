#!/usr/bin/env python3
"""render_s6_coupled.py -- draft redesign of the coupled-cell figures (9 Dec 2026, scratch copy only).

Plotting only; nothing is simulated. All data are the stored runs under PartII_sims/data/s6 (read only).
Writes out/ :
  fig_s6_pair_v5.pdf  (a) empty TikZ slot for the pair circuit, (b) V1 and V2 in the anti-phase state with the
                      switching events, (c) V1 against V2 plane, (d) lag against time from ten starts,
                      (e) map of the 64 x 17 starts by outcome
  fig_s6_k3_v5.pdf    (a) empty TikZ slot for the three-cell circuit, (b) V1, V2, V3 traces,
                      (c), (d) polar phase plots (angle = lag relative to cell 1, radius = time) of the first
                      start that reaches three phases and the first start in which two cells end in phase

    python -B render_s6_coupled.py
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')

import sys

sys.dont_write_bytecode = True

import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

SIMS = Path(_REPO + "/sims")
HERE = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(SIMS / "figures" / "style"))
import partii_style as PS  # noqa: E402

S6 = SIMS / "data" / "s6"
R08 = S6 / "R08_V2" / "primary"
R11 = S6 / "R11_V2" / "primary"
F = dict(anti=R08 / "traces/T4_r0.10_Phi0.45_H300.npz",
         iso=S6 / "R06_V2/primary/traces/R06V2_Vin1.20_IC1_A.npz",
         b1=S6 / "R10_V2/primary/R10_V2_summary.json",
         r11=R11 / "R11_V2_summary.json")
SLOTS = []


def save(fig, name, paths):
    out = HERE / name
    PS.save_pdf(fig, out, sources=[str(p) for p in paths])
    with open(out.with_suffix(".sources.sha256"), "w", newline="\n") as fh:
        for p in paths:
            fh.write(f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {Path(p).relative_to(SIMS).as_posix()}\n")


def slot(fig, ax, name, letter):
    fig.canvas.draw()
    pos = ax.get_position()
    SLOTS.append(dict(figure=name, panel=letter, lower_left=(round(pos.x0, 3), round(pos.y0, 3)),
                      size=(round(pos.width, 3), round(pos.height, 3)), units="fractions of figure width and height"))


def lags(t1, t2):
    """Lag of the other cell relative to cell 1, Eq. (lag) of the text: first event of the other cell after
    t1[k], as a fraction of the period t1[k+1] - t1[k]. Returns the times t1[k] and the lags."""
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    tt, ph = [], []
    for k in range(len(t1) - 1):
        m = np.searchsorted(t2, t1[k], side="right")
        if m >= len(t2):
            break
        tt.append(t1[k]); ph.append(((t2[m] - t1[k]) / (t1[k + 1] - t1[k])) % 1.0)
    return np.asarray(tt), np.asarray(ph)


def span(ax, x0, x1, y, text):
    """A measured interval on a trace panel: thin grey double arrow with a word above it."""
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="<->", color=PS.GRAY, lw=PS.LW["leader"], shrinkA=0, shrinkB=0,
                                mutation_scale=6))
    ax.text(0.5 * (x0 + x1), y, text, ha="center", va="bottom", fontsize=PS.FS["annot"], color=PS.INK)


# ------------------------------------------------------------------------------------------- PAIR
def pair(plt):
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(PS.W2_IN, 4.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1])
    top = gs[0].subgridspec(1, 3, width_ratios=[0.9, 1.28, 0.86])
    bot = gs[1].subgridspec(1, 2, width_ratios=[1, 1.2])
    used = [F["anti"], F["iso"], F["b1"]]
    # (a) circuit slot
    aa = fig.add_subplot(top[0]); aa.axis("off"); PS.panel_tag(aa, "a")
    # (b) anti-phase traces with the switching events
    d = np.load(F["anti"], allow_pickle=False)
    t0 = d["time_s"][0]
    t = (d["time_s"] - t0) * 1e9
    V1, V2 = d["states"][0], d["states"][1]
    ab = fig.add_subplot(top[1])
    ab.plot(t, V1, color=PS.INK, lw=PS.LW["data"], label=r"$V_1$")
    ab.plot(t, V2, color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"], label=r"$V_2$")
    e1 = (d["ETup1_s"] - t0) * 1e9; e2 = (d["ETup2_s"] - t0) * 1e9
    e1 = e1[(e1 >= 0) & (e1 <= t[-1])]; e2 = e2[(e2 >= 0) & (e2 <= t[-1])]
    ab.plot(e1, np.interp(e1, t, V1), "o", ms=4.6, mfc=PS.INK, mec=PS.WHITE, mew=0.6, ls="none", zorder=6)
    ab.plot(e2, np.interp(e2, t, V2), "s", ms=4.4, mfc=PS.SLATE, mec=PS.WHITE, mew=0.6, ls="none", zorder=6)
    vmax = max(V1.max(), V2.max()); vmin = min(V1.min(), V2.min()); dv = vmax - vmin
    k = 1
    m = int(np.searchsorted(e2, e1[k], side="right"))
    span(ab, e1[k], e1[k + 1], vmax + 0.24 * dv, "one period")
    span(ab, e1[k], e2[m], vmax + 0.07 * dv, "lag")
    for x in (e1[k], e1[k + 1], e2[m]):
        ab.plot([x, x], [vmin, vmax + 0.3 * dv], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    ab.set(xlabel="Time (ns)", ylabel=r"$V_1$, $V_2$ (V)", xlim=(0, t[-1]), ylim=(vmin - 0.06 * dv, vmax + 0.42 * dv))
    ab.legend(loc="upper right", ncol=2, borderaxespad=0.1, columnspacing=1.2)
    PS.panel_tag(ab, "b")
    # (c) V1 against V2
    ac = fig.add_subplot(top[2])
    iso = np.load(F["iso"], allow_pickle=False)
    ei = iso["ETup_s"]; sel = (iso["fine_time_s"] >= ei[-2]) & (iso["fine_time_s"] <= ei[-1])
    vi = iso["fine_states"][0][sel]
    lo, hi = min(vmin, vi.min()) - 0.03, max(vmax, vi.max()) + 0.03
    ac.plot([lo, hi], [lo, hi], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    ac.plot([vi.min(), vi.max()], [vi.min(), vi.max()], color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"],
            zorder=2)
    a, b = np.searchsorted(d["time_s"], d["ETup1_s"][-3]), np.searchsorted(d["time_s"], d["ETup1_s"][-2])
    ac.plot(V1[a:b + 1], V2[a:b + 1], color=PS.INK, lw=PS.LW["data"], zorder=3)
    PS.tangent_arrows(ac, V1[a:b + 1], V2[a:b + 1], n=4, color=PS.INK)
    ac.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel=r"$V_1$ (V)", ylabel=r"$V_2$ (V)")
    tk = [0.8, 0.9, 1.0]
    ac.set_xticks(tk); ac.set_yticks(tk)
    ac.text(0.04, 0.96, "anti-phase", transform=ac.transAxes, ha="left", va="top", color=PS.INK,
            fontsize=PS.FS["annot"])
    ac.text(hi - 0.004, vi.max() - 0.058, "in-phase", ha="right", va="center", color=PS.SLATE,
            fontsize=PS.FS["annot"])
    PS.panel_tag(ac, "c")
    # (d) lag against time from ten starts
    ad = fig.add_subplot(bot[0])
    runs = sorted(glob.glob(str(R08 / "runs/t4/T4_r0.10_Phi*_H300.json")))
    tmax = 2.6
    ad.plot([0, tmax], [0.5, 0.5], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    final = []
    for p in runs:
        j = json.loads(Path(p).read_text()); ev = j["events"]["ETup"]
        tt, ph = lags(ev[0], ev[1])
        ad.plot(tt * 1e6, ph, "-o", color=PS.INK, lw=PS.LW["thin"], ms=2.4, mfc=PS.INK, mec="none", zorder=3)
        final.append(ph[-1]); used.append(Path(p))
    assert max(abs(np.asarray(final) - 0.5)) < 1e-6
    PS.eq_marker(ad, tmax, 0.5, "stable")
    ad.set(xlim=(0, tmax), ylim=(0, 1), xlabel=r"Time (µs)", ylabel=r"Lag $\varphi_k$")
    ad.set_yticks([0, 0.25, 0.5, 0.75, 1]); ad.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ad.text(0.97, 0.56, "anti-phase", transform=ad.transAxes, ha="right", va="bottom", fontsize=PS.FS["annot"])
    ad.text(0.97, 0.03, "in-phase", transform=ad.transAxes, ha="right", va="bottom", color=PS.SLATE,
            fontsize=PS.FS["annot"])
    ad.text(0.97, 0.97, "in-phase", transform=ad.transAxes, ha="right", va="top", color=PS.SLATE,
            fontsize=PS.FS["annot"])
    PS.panel_tag(ad, "d")
    # (e) map of starts by outcome
    ae = fig.add_subplot(bot[1])
    b1 = json.loads(F["b1"].read_text())
    code = {"anti_phase": 0, "in_phase": 1, "invariant": 2}
    M = np.array([[code[c] for c in row] for row in b1["b1_label_grid_rows_k64_cols_dV2"]])   # (64, 17)
    cnt = {k: int((M == v).sum()) for k, v in code.items()}
    assert M.shape == (64, 17) and cnt == dict(anti_phase=1077, in_phase=10, invariant=1), cnt
    sh = np.arange(64) / 64.0
    sh = np.where(sh >= 0.5, sh - 1.0, sh)
    order = np.argsort(sh)
    sh, M = sh[order], M[order]
    dvs = np.arange(-40, 41, 5)
    ae.pcolormesh(sh, dvs, np.zeros_like(M.T), cmap=ListedColormap([PS.TEAL_L]), vmin=-0.5, vmax=0.5, shading="nearest",
                  edgecolors="none", rasterized=True)
    hw, hh = 0.5 / 64, 2.5
    for i, jx in zip(*np.nonzero(M == 1)):
        ae.add_patch(Rectangle((sh[i] - hw, dvs[jx] - hh), 2 * hw, 2 * hh, fc=PS.AMBER, ec=PS.INK, lw=0.5, zorder=3))
    for i, jx in zip(*np.nonzero(M == 2)):
        ae.add_patch(Rectangle((sh[i] - hw, dvs[jx] - hh), 2 * hw, 2 * hh, fc=PS.WHITE, ec=PS.INK, lw=0.5, zorder=3))
        ae.plot(sh[i], dvs[jx], "x", ms=3.0, mec=PS.INK, mew=0.7, zorder=4)
    ae.set(xlabel="Phase shift of cell 2 at the start (cycles)", ylabel=r"Offset of $V_2$ at the start (mV)",
           xlim=(-0.5 - hw, 0.5 - hw), ylim=(-42.5, 42.5))
    ae.set_xticks([-0.5, -0.25, 0, 0.25]); ae.set_yticks([-40, -20, 0, 20, 40])
    ae.text(0.25, 0.5, f"anti-phase\n{cnt['anti_phase']} starts", transform=ae.transAxes, ha="center", va="center",
            fontsize=PS.FS["annot"], color=PS.INK)
    hs = [Line2D([], [], ls="none", marker="s", ms=5, mfc=PS.AMBER, mec=PS.INK, mew=0.5,
                 label=f"in-phase, {cnt['in_phase']} starts"),
          Line2D([], [], ls="none", marker="s", ms=5, mfc=PS.WHITE, mec=PS.INK, mew=0.5, label="start without shift")]
    ae.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2, columnspacing=1.4,
              handletextpad=0.3)
    PS.panel_tag(ae, "e")
    print("LINT pair:", PS.lint_figure(fig))
    slot(fig, aa, "fig_s6_pair_v5.pdf", "a")
    save(fig, "fig_s6_pair_v5.pdf", used)


# ------------------------------------------------------------------------------------------- THREE CELLS
def k3(plt):
    r11 = json.loads(F["r11"].read_text())
    A = {s["ic"]: s["A1x"] for s in r11["starts"]}
    n_all = len(A)
    ok = [ic for ic in sorted(A) if A[ic]["pattern"].startswith("splay")]
    bad = [ic for ic in sorted(A) if not A[ic]["pattern"].startswith("splay")]
    assert (n_all, len(ok), len(bad)) == (64, 60, 4)
    ic_ok, ic_bad = ok[0], bad[0]
    used = [F["r11"]]
    fig = plt.figure(figsize=(PS.W2_IN, 3.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.3, 1.1, 1.0, 1.0])
    aa = fig.add_subplot(gs[0]); aa.axis("off"); PS.panel_tag(aa, "a")
    sty = [dict(color=PS.INK, lw=PS.LW["data"]),
           dict(color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"]),
           dict(color=PS.AMBER, lw=PS.LW["data"], dashes=PS.DASH["slow"])]
    mk = [dict(marker="o", ms=4.6, mfc=PS.INK, mec=PS.WHITE, mew=0.6),
          dict(marker="s", ms=4.4, mfc=PS.SLATE, mec=PS.WHITE, mew=0.6),
          dict(marker="D", ms=4.2, mfc=PS.AMBER, mec=PS.INK, mew=0.5)]
    # (b) traces of the first start that reaches three phases
    pz = R11 / f"runs/A1x/A1x_ic{ic_ok:02d}.npz"; pj = R11 / f"runs/A1x/A1x_ic{ic_ok:02d}.json"
    z = np.load(pz, allow_pickle=False); ev = json.loads(pj.read_text())["events"]["ETup"]
    used += [pz, pj]
    t0 = z["time_s"][0]; t = (z["time_s"] - t0) * 1e9
    ab = fig.add_subplot(gs[1])
    for n in range(3):
        ab.plot(t, z["states"][n], label=rf"$V_{n + 1}$", **sty[n])
        e = (np.asarray(ev[n]) - t0) * 1e9; e = e[(e >= 0) & (e <= t[-1])]
        ab.plot(e, np.interp(e, t, z["states"][n]), ls="none", zorder=6, **mk[n])
    V = z["states"][:3]; dv = V.max() - V.min()
    e1 = (np.asarray(ev[0]) - t0) * 1e9; e1 = e1[e1 >= 0]
    ab.set(xlabel="Time (ns)", ylabel=r"$V_1$, $V_2$, $V_3$ (V)", xlim=(0, e1[3] + 0.12 * (e1[1] - e1[0])),
           ylim=(V.min() - 0.06 * dv, V.max() + 0.34 * dv))
    ab.legend(loc="upper center", ncol=3, borderaxespad=0.1, columnspacing=1.0, handlelength=2.2)
    PS.panel_tag(ab, "b")
    # (c), (d) polar phase plots
    rmax = 2.0
    for col, ic, letter, count in ((2, ic_ok, "c", len(ok)), (3, ic_bad, "d", len(bad))):
        pj = R11 / f"runs/A1x/A1x_ic{ic:02d}.json"; used.append(pj)
        ev = json.loads(pj.read_text())["events"]["ETup"]
        ax = fig.add_subplot(gs[col], projection="polar")
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        ax.set_ylim(0, rmax); ax.set_rticks([1, 2]); ax.set_yticklabels([])
        ax.set_thetagrids([0, 120, 240], labels=["0", "1/3", "2/3"])
        ax.grid(color=PS.GHOST, lw=PS.LW["zero"]); ax.spines["polar"].set_color(PS.GRAY)
        ax.spines["polar"].set_linewidth(PS.LW["spine"])
        ax.tick_params(pad=3.0)
        ends = []
        ax.plot([0, 0], [0, rmax], zorder=3, **sty[0]); ends.append(0.0)
        for n in (1, 2):
            tt, ph = lags(ev[0], ev[n])
            keep = tt * 1e6 <= rmax
            th = np.unwrap(2 * np.pi * ph[keep])
            ax.plot(th, tt[keep] * 1e6, zorder=3 + n, **sty[n])
            ends.append(float(ph[-1]))
        big = [dict(mk[0], ms=6.0), dict(mk[1], ms=5.6), dict(mk[2], ms=5.4)]
        same = abs(((ends[1] - ends[2] + 0.5) % 1.0) - 0.5) < 1e-3
        if same:
            big[2] = dict(big[2], ms=8.6)
        for n in (2, 1, 0):
            ax.plot([2 * np.pi * ends[n]], [rmax], ls="none", clip_on=False, zorder=9 + (2 - n), **big[n])
        for r in (1,):
            ax.text(np.pi, r, f"{r} µs", ha="center", va="center", fontsize=PS.FS["small"], color=PS.GRAY,
                    bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"), zorder=2)
        ax.set_xlabel(f"Lag relative to cell 1\n{count} of {n_all} starts", labelpad=4)
        PS.panel_tag(ax, letter, pad=10.0)
        print(f"polar ({letter}) ic {ic}: final lags", [round(x, 4) for x in ends])
    print("LINT k3:", PS.lint_figure(fig))
    slot(fig, aa, "fig_s6_k3_v5.pdf", "a")
    save(fig, "fig_s6_k3_v5.pdf", used)


def main():
    PS.apply()
    import matplotlib.pyplot as plt
    pair(plt)
    k3(plt)
    print(json.dumps(SLOTS))


if __name__ == "__main__":
    main()
