"""CRS figure v8 (18 Dec 2026, Vasilis: the CRS part follows the analysis, the working principles and the limit).
Write U = 1.2 V, tau = 10 us, bits prepared at (0.1, 0.5) and (0.5, 0.1); read 0.8 V, 1 us.
(a) v_A over the state plane with the write paths, (b) joint speed with the first and second write paths,
(c) pulse map of the read, (d) erase time of the conducting device against its starting state,
(e) state left by the write against the state erased (one write after another).
Data: s4figs/data/crs_v8.npz (compute_crs_v8.py, HomePower), v8_all.jsonl and v8_read.jsonl (crs_v8.py and
crs_v8r.py, Strato). Same figure system as render_s4_v7.py."""
import sys, json
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_s4_v6 as R6  # noqa: E402
from render_s4_v6 import PS, plt, ticker, mcolors, Rectangle, Polygon, DAT, OUT, LWD, GUIDE, SECOND  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402

HALO = [pe.Stroke(linewidth=LWD + 1.6, foreground=PS.WHITE), pe.Normal()]
LO, HI = 0.2, 0.4          # decode levels shared with the IMPLY read: resistive at or below 0.2, conducting at or above 0.4
REG = (((0, LO, HI, 1), "bit 0", (0.03, 0.97), "left", "top"),
       ((HI, 1, 0, LO), "bit 1", (0.97, 0.03), "right", "bottom"),
       ((HI, 1, HI, 1), "ON", (0.97, 0.97), "right", "top"))


def regions(ax, ec=None, labels=True, tc=None):
    for (x0, x1, y0, y1), lab, xy, ha, va in REG:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ec or PS.INK, lw=0.8, ls=PS.ls("guide"),
                               zorder=3))
        if labels:
            ax.text(*xy, lab, ha=ha, va=va, fontsize=PS.FS["small"], color=tc or PS.INK, zorder=9,
                    bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"))


def first_cross(t, y, lev, below=True):
    m = (y <= lev) if below else (y >= lev)
    return t[np.argmax(m)] if m.any() else np.nan


def crs():
    d = np.load(DAT / "crs_v8.npz")
    R = [json.loads(l) for l in open(DAT / "v8_all.jsonl")]
    RR = [json.loads(l) for l in open(DAT / "v8_read.jsonl")]
    meta = R[0]; UW, TW = meta["UW"], meta["TW"]
    g = d["field_grid"]; vA = d["field_vA"]
    assert np.allclose(vA - d["field_vB"], UW, atol=1e-9)

    fig = plt.figure(figsize=(PS.W2_IN, 4.75))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.80])
    aa, ab, ac = (fig.add_subplot(gs[0, k]) for k in range(3))
    sub = gs[1, :].subgridspec(1, 2, wspace=0.28)
    ad = fig.add_subplot(sub[0, 0]); ae = fig.add_subplot(sub[0, 1], sharex=ad)
    W1 = dict(c=PS.INK, m="o", d=None); W2 = dict(c=PS.SLATE, m="s", d=SECOND)

    # (a) voltage across A over the state plane, write paths from both prepared bits
    cm = PS._lab_cmap("vpos", [PS.WHITE, "#B4D8D7", PS.TEAL])
    m = aa.pcolormesh(g, g, vA, cmap=cm, vmin=0, vmax=UW, shading="gouraud", rasterized=True)
    cs = aa.contour(g, g, vA, levels=[0.3, 0.6, 0.9], colors=[PS.INK], linewidths=0.5)
    aa.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=PS.FS["small"], inline_spacing=1)
    regions(aa)
    for nm, spec in (("P0", W1), ("P1", W1)):
        x, y = d[f"{nm}_xA"], d[f"{nm}_xB"]
        kw = R6.lkw(spec); kw["path_effects"] = HALO
        aa.plot(x, y, zorder=4, **kw); R6.ends(aa, x, y, spec)
    R6.unit_plane(aa, r"state $x_A$", r"state $x_B$")
    R6.inset_cbar(aa, m, r"$v_A$ (V)", [0, 0.6, 1.2], [0.52, 1.07, 0.46, 0.035], fmt=lambda v: f"{v:g}")
    PS.panel_tag(aa, "a")

    # (b) joint speed with direction arrows, first write from bit 0 and second write from the written bit 0
    spd = np.hypot(d["field_fA"], d["field_fB"]); L = np.log10(np.maximum(spd, 1e-3))
    ms_ = ab.pcolormesh(g, g, L, cmap=PS.CMAP_SPEED, vmin=-3, vmax=12, shading="gouraud", rasterized=True)
    k = slice(5, None, 10); Xg, Yg = np.meshgrid(g[k], g[k])
    two = mcolors.ListedColormap([PS.INK, PS.WHITE])
    fa = PS.FlowField(ab, Xg, Yg, d["field_fA"][k, k], d["field_fB"][k, k], speed=L[k, k],
                      norm=mcolors.BoundaryNorm([-99, 4.5, 99], 2), length=5.0, cmap=two)
    fa.set_zorder(2)
    regions(ab, ec=PS.WHITE, labels=False)
    for nm, spec in (("P0", W1), ("W0", W2)):
        x, y, t = d[f"{nm}_xA"], d[f"{nm}_xB"], d[f"{nm}_t"]
        kw = R6.lkw(spec); kw["path_effects"] = HALO
        ab.plot(x, y, zorder=4, **kw); R6.ends(ab, x, y, spec)
        for tm in (1e-9, 1e-6):
            kk = np.searchsorted(t, tm)
            ab.plot(x[kk], y[kk], "d", ms=4.6, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8)
    for txt, xy, col in (("first write", (0.40, 0.33), PS.INK), ("second write", (0.50, 0.80), PS.SLATE)):
        ab.text(*xy, txt, ha="center", va="center", fontsize=PS.FS["small"], color=col, zorder=9,
                bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"))
    R6.unit_plane(ab, r"state $x_A$", r"state $x_B$")
    R6.inset_cbar(ab, ms_, r"$\|\dot{X}\|$ (s$^{-1}$)", [-3, 3, 9], [0.52, 1.07, 0.46, 0.035],
                  fmt=lambda v: rf"$10^{{{int(v)}}}$")
    PS.panel_tag(ab, "b")

    # (c) pulse map of the read: squares within +-0.01 of the prepared and written bits and their images
    regions(ac)
    for nm, spec in (("P0", W1), ("W0", W1), ("P1", W2), ("W1", W2)):
        rec = [r for r in RR if r["name"] == "R" + nm]
        c = np.array(meta[nm])
        ctr = [r for r in rec if np.max(np.abs(np.array(r["x0"]) - c)) < 1e-12][0]
        per = [r for r in rec if r is not ctr]
        ang0 = np.array([np.arctan2(r["x0"][1] - c[1], r["x0"][0] - c[0]) for r in per]); o = np.argsort(ang0)
        X0 = np.array([per[i]["x0"] for i in o]); XT = np.array([per[i]["end"] for i in o])
        ac.add_patch(Polygon(X0, closed=True, fc=PS.WHITE, ec=spec["c"], lw=0.8, zorder=3))
        if np.hypot(*(np.array(ctr["end"]) - c)) > 0.05:
            ac.annotate("", xy=ctr["end"], xytext=c, arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=0.6,
                        mutation_scale=6, shrinkA=4, shrinkB=4), zorder=2)
        ac.add_patch(Polygon(XT, closed=True, fc=spec["c"], ec=spec["c"], lw=0.8, zorder=4))
    for txt, xy, ha, col in (("prepared", (0.30, 0.535), "center", PS.INK), ("written", (0.40, 0.76), "center", PS.INK),
                             ("prepared", (0.46, 0.10), "right", PS.SLATE), ("written", (0.725, 0.24), "center", PS.SLATE)):
        ac.text(*xy, txt, ha=ha, va="center" if ha == "right" else "bottom", fontsize=PS.FS["small"], color=col,
                zorder=9)
    R6.unit_plane(ac, r"state $x_A$", r"state $x_B$")
    PS.panel_tag(ac, "c")

    # (d) erase time of the conducting device against its starting state, and (e) the state the write leaves
    E = sorted([r for r in R if r["kind"] == "erase" and r["U"] == UW], key=lambda r: r["x0"])
    x0 = np.array([r["x0"] for r in E]); te = np.array([r["t_erase"] if r["t_erase"] else np.nan for r in E])
    xl = np.array([r["xA_at_erase"] if r["xA_at_erase"] is not None else np.nan for r in E])
    ok = np.isfinite(te)
    lte = np.log10(te[ok]); xs = x0[ok]
    win = xs[lte <= np.log10(TW)]
    lo_w, hi_w = win.min(), win.max()
    # band edges where the curve crosses tau (log-linear interpolation between samples)
    def cross(a, b):
        return a[0] + (np.log10(TW) - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
    i = np.flatnonzero(lte <= np.log10(TW)); i0, i1 = i[0], i[-1]
    lo_w = cross((xs[i0 - 1], lte[i0 - 1]), (xs[i0], lte[i0])); hi_w = cross((xs[i1], lte[i1]), (xs[i1 + 1], lte[i1 + 1]))
    for ax in (ad, ae):
        ax.axvspan(lo_w, hi_w, color=PS.AMBER_L, lw=0, zorder=0)
    ad.plot(xs, te[ok], color=PS.INK, lw=LWD, zorder=4)
    beyond = x0[~ok]
    ad.plot(beyond, np.full(beyond.size, 10.0), "^", ms=3.4, color=PS.GRAY, zorder=4, clip_on=False)
    ad.text(beyond.mean(), 2.5, "not within\n10 s", ha="center", va="top", fontsize=PS.FS["small"], color=PS.GRAY)
    ad.axhline(TW, **GUIDE)
    ad.text(0.99, TW / 1.6, r"pulse duration $\tau$", ha="right", va="top", fontsize=PS.FS["small"], color=PS.GRAY)
    ad.text(0.66, 3e-4, "one write", ha="left", va="center", fontsize=PS.FS["small"], color=PS.GRAY)
    P0B = meta["P0"][1]; WB = meta["W1"][0]
    tP = 10 ** np.interp(P0B, xs, lte); tW = 10 ** np.interp(WB, xs, lte)
    ad.plot(P0B, tP, "o", ms=4.4, mfc=PS.WHITE, mec=PS.INK, mew=1.0, zorder=6)
    ad.plot(WB, tW, "o", ms=4.4, color=PS.INK, mec=PS.WHITE, mew=0.5, zorder=6)
    ad.annotate("", xy=(WB, tW), xytext=(P0B, tP), arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=0.6,
                mutation_scale=6, shrinkA=4, shrinkB=4, connectionstyle="arc3,rad=-0.25"), zorder=5)
    ad.set_yscale("log"); ad.set_ylim(1e-6, 10); ad.set_xlim(0.3, 1.0)
    ad.yaxis.set_major_locator(ticker.LogLocator(numticks=8)); ad.yaxis.set_minor_locator(ticker.NullLocator())
    ad.set_xlabel(r"initial state $x_B$"); ad.set_ylabel(r"RESET time of $B$ (s)")
    ad.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    PS.panel_tag(ad, "d")

    ae.plot([0.3, 1.0], [0.3, 1.0], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    okl = np.isfinite(xl)
    ae.plot(x0[okl], xl[okl], color=PS.INK, lw=LWD, zorder=4)
    for U, col in ((2.0, PS.GRAY),):
        E2 = sorted([r for r in R if r["kind"] == "erase" and r["U"] == U], key=lambda r: r["x0"])
        ae.plot([r["x0"] for r in E2], [r["xA_at_erase"] for r in E2], color=col, lw=PS.LW["thin"],
                dashes=SECOND, zorder=3)
    # one write after another from the prepared state 0.5: up to the curve, across to the diagonal
    a = P0B; b = float(np.interp(a, x0[okl], xl[okl]))
    ae.plot([a, a, b], [a, b, b], color=PS.SLATE, lw=PS.LW["thin"], zorder=5)
    ae.plot(a, a, "o", ms=4.4, mfc=PS.WHITE, mec=PS.INK, mew=1.0, zorder=6)
    ae.plot(b, b, "o", ms=4.4, color=PS.INK, mec=PS.WHITE, mew=0.5, zorder=6)
    ae.text(0.83, 0.70, "identity", ha="left", va="center", fontsize=PS.FS["small"], color=PS.GRAY, rotation=0)
    ae.text(0.56, 0.86, r"$U=1.2$ V", ha="right", va="center", fontsize=PS.FS["small"], color=PS.INK)
    ae.text(0.90, 0.965, r"$U=2$ V", ha="center", va="top", fontsize=PS.FS["small"], color=PS.GRAY)
    ae.set_xlim(0.3, 1.0); ae.set_ylim(0.3, 1.02)
    ae.set_xlabel(r"initial state $x_B$"); ae.set_ylabel(r"final state $x_A$")
    ae.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    PS.panel_tag(ae, "e")
    PS.save_pdf(fig, OUT / "crs_v8.pdf", sources=[DAT / "crs_v8.npz", DAT / "v8_all.jsonl", DAT / "v8_read.jsonl"])
    print("wrote crs_v8.pdf; erase window", round(lo_w, 3), round(hi_w, 3), "t(prepared)", tP, "t(written)", tW)


if __name__ == "__main__":
    crs()
