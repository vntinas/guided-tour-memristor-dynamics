"""Toy CRS figure (18 Dec 2026, Vasilis: CRS basics with a threshold model analysed in Part I, then JART).
Two first-order Pershin-Di Ventra devices, Part I parameters (Part I Table C.2). Write +-1.5 V, read 1.0 V, 100 ms.
(a) regions of the state plane at the write voltage with the write path, (b) the same at the read voltage with the
read paths, (c) final states against the source voltage (thresholds), (d) alternating writes.
Data: s4figs/data/pdcrs_traces.npz and pdcrs_runs.json (crs_pd/compute_pdcrs*.py, HomePower)."""
import sys, json
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_s4_v6 as R6  # noqa: E402
from render_s4_v6 import PS, plt, ticker, mcolors, Rectangle, DAT, OUT, LWD, GUIDE, SECOND  # noqa: E402
from render_s4_crs_v8 import HALO  # noqa: E402

RON, ROFF, VT = 2e3, 1e4, 0.6
UW, UR = 1.5, 1.0
M_ = lambda x: ROFF - (ROFF - RON) * x  # noqa: E731
A_ = dict(c=PS.INK, m="o", d=None); B_ = dict(c=PS.SLATE, m="s", d=SECOND)


def plane(ax):
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.06, 1.06); ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=PS.MUTE, lw=0.6, zorder=2))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(r"state $x_A$"); ax.set_ylabel(r"state $x_B$")


def zones(ax, U, labels):
    g = np.linspace(0, 1, 401); XA, XB = np.meshgrid(g, g)
    sh = M_(XA) / (M_(XA) + M_(XB))
    a_on = U * sh > VT; b_on = U * (1 - sh) > VT
    code = np.where(a_on & b_on, 2, np.where(a_on, 1, np.where(b_on, 3, 0)))
    cm = mcolors.ListedColormap([PS.WHITE, PS.TEAL_L, PS.AMBER_L, PS.ROSE_L])
    ax.pcolormesh(g, g, code, cmap=cm, vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True, zorder=0)
    ax.contour(g, g, U * sh, levels=[VT], colors=[PS.INK], linewidths=0.6, zorder=1)
    ax.contour(g, g, U * (1 - sh), levels=[VT], colors=[PS.INK], linewidths=0.6, zorder=1)
    for txt, xy, rot in labels:
        ax.text(*xy, txt, ha="center", va="center", fontsize=PS.FS["small"], color=PS.INK, rotation=rot, zorder=9)


def fig():
    T = np.load(DAT / "pdcrs_traces.npz"); RUN = json.load(open(DAT / "pdcrs_runs.json"))
    f = plt.figure(figsize=(PS.W2_IN, 3.30), layout="none")
    gs = f.add_gridspec(2, 3, width_ratios=[1, 1, 1.0], height_ratios=[1, 0.36], wspace=0.42, hspace=0.62,
                        left=0.07, right=0.985, bottom=0.115, top=0.955)
    aa = f.add_subplot(gs[0, 0]); ab = f.add_subplot(gs[0, 1]); ac = f.add_subplot(gs[0, 2])
    ad = f.add_subplot(gs[1, :])

    # (a) write voltage: where each device switches, and the write path from bit 0
    zones(aa, UW, [("A sets", (0.22, 0.74), 0), ("B resets", (0.76, 0.27), 0), ("both switch", (0.50, 0.50), 45)])
    x, y, t = T["w0_xA"], T["w0_xB"], T["w0_t"]
    kw = R6.lkw(A_); kw["path_effects"] = HALO
    aa.plot(x, y, zorder=5, clip_on=False, **kw); R6.ends(aa, x, y, A_)
    for tm in (0.01, 0.02, 0.03):
        k = np.searchsorted(t, tm)
        aa.plot(x[k], y[k], "d", ms=4.2, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8, clip_on=False)
    for txt, xy, ha, va in (("bit 0", (0.05, 0.94), "left", "top"), ("bit 1", (0.94, 0.05), "right", "bottom"),
                            ("ON", (0.90, 0.90), "right", "top")):
        aa.text(*xy, txt, ha=ha, va=va, fontsize=PS.FS["small"], color=PS.INK, zorder=9,
                bbox=dict(boxstyle="square,pad=0.08", fc=PS.WHITE, ec="none"))
    plane(aa); PS.panel_tag(aa, "a")

    # (b) read voltage: a band where neither device switches; the read paths from both bits
    zones(ab, UR, [("A sets", (0.22, 0.74), 0), ("B resets", (0.76, 0.27), 0), ("no switching", (0.50, 0.50), 45)])
    for nm, spec in (("r0", A_), ("r1", B_)):
        x, y = T[f"{nm}_xA"], T[f"{nm}_xB"]
        kw = R6.lkw(spec); kw["path_effects"] = HALO
        ab.plot(x, y, zorder=5, clip_on=False, **kw); R6.ends(ab, x, y, spec)
    for txt, xy, ha, va, col in (("bit 0", (0.05, 0.94), "left", "top", PS.INK), ("bit 1", (0.94, 0.05), "right", "bottom", PS.SLATE),
                                 ("ON", (0.90, 0.90), "right", "top", PS.INK)):
        ab.text(*xy, txt, ha=ha, va=va, fontsize=PS.FS["small"], color=col, zorder=9,
                bbox=dict(boxstyle="square,pad=0.08", fc=PS.WHITE, ec="none"))
    plane(ab); PS.panel_tag(ab, "b")

    # (c) final states after one pulse from bit 0 against the source voltage
    S = np.array(RUN["scan"]); th1, th2 = RUN["thr"]
    ac.axvspan(th1, th2, color=PS.AMBER_L, lw=0, zorder=0)
    for v in (th1, th2):
        ac.axvline(v, **GUIDE)
    ac.plot(S[:, 0], S[:, 1], zorder=4, **R6.lkw(A_)); ac.plot(S[:, 0], S[:, 2], zorder=4, **R6.lkw(B_))
    ac.text(1.0, 0.30, "read", ha="center", va="center", fontsize=PS.FS["small"], color=PS.GRAY)
    ac.text(1.6, 0.5, "write", ha="center", va="center", fontsize=PS.FS["small"], color=PS.GRAY)
    ac.text(0.55, 0.12, r"$x_A$", ha="center", va="center", fontsize=PS.FS["small"], color=PS.INK)
    ac.text(0.55, 0.88, r"$x_B$", ha="center", va="center", fontsize=PS.FS["small"], color=PS.SLATE)
    ac.set_xlim(0.4, 2.0); ac.set_ylim(-0.03, 1.03)
    ac.set_xticks([th1, th2, 2.0])
    ac.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ac.set_yticks([0, 0.5, 1]); ac.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ac.set_xlabel(r"source voltage $U$ (V)"); ac.set_ylabel("final state")
    PS.panel_tag(ac, "c")

    # (d) alternating writes of +1.5 V and -1.5 V
    t = 1e3 * T["cyc_t"]
    for k in range(1, 6):
        ad.axvline(100 * k, **GUIDE)
    ad.plot(t, T["cyc_xA"], zorder=4, **R6.lkw(A_)); ad.plot(t, T["cyc_xB"], zorder=4, **R6.lkw(B_))
    for k in range(6):
        ad.text(100 * k + 62, 0.5, "+" if k % 2 == 0 else "\u2212", ha="center", va="center",
                fontsize=PS.FS["small"], color=PS.GRAY)
    ad.text(40, 0.80, r"$x_A$", ha="center", va="center", fontsize=PS.FS["small"], color=PS.INK)
    ad.text(40, 0.20, r"$x_B$", ha="center", va="center", fontsize=PS.FS["small"], color=PS.SLATE)
    ad.set_xlim(0, 600); ad.set_ylim(-0.03, 1.03); ad.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ad.set_yticks([0, 0.5, 1]); ad.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ad.set_xlabel("time (ms)"); ad.set_ylabel("state")
    PS.panel_tag(ad, "d")
    PS.save_pdf(f, OUT / "crs_pd_v1.pdf", sources=[DAT / "pdcrs_traces.npz", DAT / "pdcrs_runs.json"])
    print("wrote crs_pd_v1.pdf")


if __name__ == "__main__":
    fig()
