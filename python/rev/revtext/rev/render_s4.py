"""Section 4 figures of the revision (20 Dec 2026). Data: s4figs/data (crs_v8.npz, v8_all.jsonl, v8_read.jsonl,
pdcrs_traces.npz, pdcrs_runs.json, imply_*), checked against review/verify/s4calc*.py. Args: pd write rewrite thr imply"""
import sys, json
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
SP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SP / "s4figs")); sys.path.insert(0, str(SP / "crs_pd"))
import render_s4_v6 as R6
from render_s4_v6 import PS, plt, ticker, mcolors, Rectangle, Polygon, DAT, LWD, GUIDE, SECOND
from render_s4_crs_v8 import HALO, regions, REG
from render_s4_crs_pd import zones, plane, A_, B_, M_, UW as UPD, UR
import pdcrs as PD
OUT = SP / "figures"; BD = SP / "build_rev" / "figures"
W1 = dict(c=PS.INK, m="o", d=None); W2 = dict(c=PS.SLATE, m="s", d=SECOND)
FS = PS.FS["small"]
plt.rcParams['figure.constrained_layout.use'] = False
BB = dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none")


def save(fig, name):
    fig.set_layout_engine('none')
    PS.save_pdf(fig, OUT / f"{name}.pdf", close=False); fig.savefig(SP / "revtext" / "rev" / "s4" / f"{name}.png", dpi=170); plt.close(fig)


def gfmt(ax, x=True, y=True):
    g = ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212"))
    if x: ax.xaxis.set_major_formatter(g)
    if y: ax.yaxis.set_major_formatter(g)


def pd():
    T = np.load(DAT / "pdcrs_traces.npz"); RUN = json.load(open(DAT / "pdcrs_runs.json"))
    f = plt.figure(figsize=(PS.W2_IN, 3.30))
    gs = f.add_gridspec(2, 3, width_ratios=[1, 1, 1.0], height_ratios=[1, 0.36], wspace=0.42, hspace=0.62, left=0.07, right=0.985, bottom=0.115, top=0.955)
    aa, ab, ac = (f.add_subplot(gs[0, k]) for k in range(3)); ad = f.add_subplot(gs[1, :])
    zones(aa, UPD, [("SET of A", (0.24, 0.76), 0), ("RESET\nof B", (0.80, 0.27), 0), ("both switch", (0.50, 0.50), 45)])
    x, y, t = T["w0_xA"], T["w0_xB"], T["w0_t"]; kw = R6.lkw(A_); kw["path_effects"] = HALO
    aa.plot(x, y, zorder=5, clip_on=False, **kw); R6.ends(aa, x, y, A_)
    for tm in (0.01, 0.02, 0.03):
        k = np.searchsorted(t, tm); aa.plot(x[k], y[k], "d", ms=4.2, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8, clip_on=False)
    lab = (("bit 0", (0.05, 0.94), "left", "top"), ("bit 1", (0.94, 0.05), "right", "bottom"), ("ON", (0.90, 0.90), "right", "top"))
    for txt, xy, ha, va in lab: aa.text(*xy, txt, ha=ha, va=va, fontsize=FS, color=PS.INK, zorder=9, bbox=BB)
    plane(aa); PS.panel_tag(aa, "a")
    zones(ab, UR, [("SET of A", (0.24, 0.76), 0), ("RESET\nof B", (0.80, 0.27), 0), ("no switching", (0.50, 0.50), 45)])
    for nm, spec in (("r0", A_), ("r1", B_)):
        x, y = T[f"{nm}_xA"], T[f"{nm}_xB"]; kw = R6.lkw(spec); kw["path_effects"] = HALO
        ab.plot(x, y, zorder=5, clip_on=False, **kw); R6.ends(ab, x, y, spec)
    for (txt, xy, ha, va), col in zip(lab, (PS.INK, PS.SLATE, PS.INK)): ab.text(*xy, txt, ha=ha, va=va, fontsize=FS, color=col, zorder=9, bbox=BB)
    plane(ab); PS.panel_tag(ab, "b")
    S = np.array(RUN["scan"]); th1, th2 = RUN["thr"]; ton = 0.7918
    ac.axvspan(ton, th2, color=PS.AMBER_L, lw=0, zorder=0)
    for v in (th1, th2): ac.axvline(v, **GUIDE)
    ac.axhline(0.4, **GUIDE)
    ac.plot(S[:, 0], S[:, 1], zorder=4, **R6.lkw(A_)); ac.plot(S[:, 0], S[:, 2], zorder=4, **R6.lkw(B_))
    ac.text(1.03, 0.20, "read", ha="center", va="center", fontsize=FS, color=PS.GRAY); ac.text(1.6, 0.55, "write", ha="center", va="center", fontsize=FS, color=PS.GRAY)
    ac.text(1.98, 0.42, r"$x_A=0.4$", ha="right", va="bottom", fontsize=FS, color=PS.GRAY)
    ac.text(0.55, 0.12, r"$x_A$", ha="center", va="center", fontsize=FS, color=PS.INK); ac.text(0.55, 0.88, r"$x_B$", ha="center", va="center", fontsize=FS, color=PS.SLATE)
    ac.set_xlim(0.4, 2.0); ac.set_ylim(-0.03, 1.03); ac.set_xticks([0.4, th1, th2, 1.6, 2.0]); ac.set_yticks([0, 0.5, 1]); gfmt(ac)
    ac.set_xlabel(r"source voltage $U$ (V)"); ac.set_ylabel("final state"); PS.panel_tag(ac, "c")
    t = 1e3 * T["cyc_t"]
    for k in range(1, 6): ad.axvline(100 * k, **GUIDE)
    ad.plot(t, T["cyc_xA"], zorder=4, **R6.lkw(A_)); ad.plot(t, T["cyc_xB"], zorder=4, **R6.lkw(B_))
    for k in range(6): ad.text(100 * k + 66, 0.5, ("+" if k % 2 == 0 else "\u2212") + "1.5 V", ha="center", va="center", fontsize=FS, color=PS.GRAY)
    ad.text(40, 0.80, r"$x_A$", ha="center", va="center", fontsize=FS, color=PS.INK); ad.text(40, 0.20, r"$x_B$", ha="center", va="center", fontsize=FS, color=PS.SLATE)
    ad.set_xlim(0, 600); ad.set_ylim(-0.03, 1.03); ad.set_xticks([0, 100, 200, 300, 400, 500, 600]); ad.set_yticks([0, 0.5, 1]); gfmt(ad)
    ad.set_xlabel("time (ms)"); ad.set_ylabel("state"); PS.panel_tag(ad, "d"); save(f, "crs_pd_v2")


def data():
    return np.load(DAT / "crs_v8.npz"), [json.loads(l) for l in open(DAT / "v8_all.jsonl")], [json.loads(l) for l in open(DAT / "v8_read.jsonl")]


def cbar(fig, ax, m, label, ticks, fmt):
    p = ax.get_position(); cax = fig.add_axes([p.x0 + p.width * .50, p.y1 + .046, p.width * .48, .014]); cb = plt.colorbar(m, cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False); cax.tick_params(labelsize=FS, length=1.5, width=0.5, color=PS.GRAY, pad=1); cb.set_ticklabels([fmt(t) for t in ticks])
    cax.text(-.06, .5, label, transform=cax.transAxes, ha='right', va='center', fontsize=FS, color=PS.INK)


def write():
    d, R, RR = data(); meta = R[0]; g = d["field_grid"]; vA = d["field_vA"]
    f = plt.figure(figsize=(PS.W2_IN, 4.55)); a1, a2 = .235, .235 * PS.W2_IN / 4.55
    aa = f.add_axes([.065, .56, a1, a2]); ab = f.add_axes([.395, .56, a1, a2]); ac = f.add_axes([.735, .56, .25, a2])
    ad = f.add_axes([.065, .08, a1, a2 * .88]); ad.set_position([.065, .08, .245 * .88, a2 * .88]); ae = f.add_axes([.395, .08, .59, a2 * .88])
    cm = PS._lab_cmap("vpos", [PS.WHITE, "#B4D8D7", PS.TEAL])
    m = aa.pcolormesh(g, g, vA, cmap=cm, vmin=0, vmax=1.2, shading="gouraud", rasterized=True)
    cs = aa.contour(g, g, vA, levels=[0.3, 0.6, 0.9], colors=[PS.INK], linewidths=0.5); aa.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=FS, inline_spacing=1)
    regions(aa)
    for nm in ("P0", "P1"):
        x, y = d[f"{nm}_xA"], d[f"{nm}_xB"]; kw = R6.lkw(W1); kw["path_effects"] = HALO; aa.plot(x, y, zorder=4, **kw); R6.ends(aa, x, y, W1)
    R6.unit_plane(aa, r"state $x_A$", r"state $x_B$"); cbar(f, aa, m, r"$v_A$ (V)", [0, 0.6, 1.2], lambda v: f"{v:g}"); PS.panel_tag(aa, "a")
    spd = np.hypot(d["field_fA"], d["field_fB"]); L = np.log10(np.maximum(spd, 1e-3))
    ms_ = ab.pcolormesh(g, g, L, cmap=PS.CMAP_SPEED, vmin=-3, vmax=12, shading="gouraud", rasterized=True)
    k = slice(5, None, 10); Xg, Yg = np.meshgrid(g[k], g[k]); two = mcolors.ListedColormap([PS.INK, PS.WHITE])
    fa = PS.FlowField(ab, Xg, Yg, d["field_fA"][k, k], d["field_fB"][k, k], speed=L[k, k], norm=mcolors.BoundaryNorm([-99, 4.5, 99], 2), length=5.0, cmap=two); fa.set_zorder(2)
    regions(ab, ec=PS.WHITE, labels=False)
    x, y, t = d["P0_xA"], d["P0_xB"], d["P0_t"]; kw = R6.lkw(W1); kw["path_effects"] = HALO; ab.plot(x, y, zorder=4, **kw); R6.ends(ab, x, y, W1)
    for tm in (1e-9, 1e-6):
        kk = np.searchsorted(t, tm); ab.plot(x[kk], y[kk], "d", ms=4.6, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8)
    R6.unit_plane(ab, r"state $x_A$", r"state $x_B$"); cbar(f, ab, ms_, r"$\|\dot{X}\|$ (s$^{-1}$)", [-3, 3, 9], lambda v: rf"$10^{{{int(v)}}}$"); PS.panel_tag(ab, "b")
    # (c) states against time
    for v in (.2, .4): ac.axhline(v, **GUIDE)
    ac.plot(t, x, zorder=4, **R6.lkw(W1)); ac.plot(t, y, zorder=4, **R6.lkw(dict(W2)))
    for tm in (1e-9, 1e-6):
        kk = np.searchsorted(t, tm); ac.plot(tm, x[kk], "d", ms=4.6, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8)
    ac.set_xscale("log"); ac.set_xlim(1e-12, 1e-5); ac.set_ylim(0, 1); ac.set_xticks([1e-12, 1e-9, 1e-6]); ac.xaxis.set_minor_locator(ticker.NullLocator()); ac.set_yticks([0, .2, .4, 1]); gfmt(ac, x=False)
    ac.text(3e-12, .035, r"$x_A$", fontsize=FS, color=PS.INK, va='bottom'); ac.text(3e-12, .53, r"$x_B$", fontsize=FS, color=PS.SLATE, va='bottom')
    ac.text(4e-11, .80, "SET of A", fontsize=FS, color=PS.INK, ha='center'); ac.text(9e-7, .28, "RESET\nof B", fontsize=FS, color=PS.SLATE, ha='right', va='center')
    ac.set_xlabel("time (s)"); ac.set_ylabel("state"); PS.panel_tag(ac, "c")
    # (d) pulse map of the read
    regions(ad)
    for nm, spec in (("P0", W1), ("W0", W1), ("P1", W2), ("W1", W2)):
        rec = [r for r in RR if r["name"] == "R" + nm]; c = np.array(meta[nm]); ctr = [r for r in rec if np.max(np.abs(np.array(r["x0"]) - c)) < 1e-12][0]
        per = [r for r in rec if r is not ctr]; o = np.argsort([np.arctan2(r["x0"][1] - c[1], r["x0"][0] - c[0]) for r in per]); X0 = np.array([per[i]["x0"] for i in o]); XT = np.array([per[i]["end"] for i in o])
        ad.add_patch(Polygon(X0, closed=True, fc=PS.WHITE, ec=spec["c"], lw=0.8, zorder=3))
        if np.hypot(*(np.array(ctr["end"]) - c)) > 0.05:
            ad.annotate("", xy=ctr["end"], xytext=c, arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=0.6, mutation_scale=6, shrinkA=4, shrinkB=4), zorder=2)
        ad.add_patch(Polygon(XT, closed=True, fc=spec["c"], ec=spec["c"], lw=0.8, zorder=4))
    for txt, xy, ha, col in (("prepared", (0.30, 0.535), "center", PS.INK), ("written", (0.40, 0.76), "center", PS.INK), ("prepared", (0.46, 0.10), "right", PS.SLATE), ("written", (0.725, 0.24), "center", PS.SLATE)):
        ad.text(*xy, txt, ha=ha, va="center" if ha == "right" else "bottom", fontsize=FS, color=col, zorder=9, bbox=dict(boxstyle='square,pad=0.05', fc=PS.WHITE, ec='none') if ha == 'center' and xy[1] > .5 else None)
    R6.unit_plane(ad, r"state $x_A$", r"state $x_B$"); PS.panel_tag(ad, "d")
    # (e) read current
    ae.axhspan(45, 150, color=PS.AMBER_L, lw=0, zorder=0); ae.axhline(100, **GUIDE)
    for nm, c, ds in (("W0", PS.INK, None), ("P0", PS.INK, SECOND), ("W1", PS.SLATE, None), ("P1", PS.SLATE, SECOND)):
        r = [q for q in R if q["kind"] == "read" and q["name"] == nm and abs(q["U"] - .8) < 1e-9][0]; tt = np.array(r["t"]); ii = 1e6 * np.array(r["i"]); kw = dict(color=c, lw=LWD, zorder=4)
        if ds: kw["dashes"] = ds
        ae.plot(tt, ii, **kw); print(nm, 'end current', ii[-1])
    ae.set_xscale("log"); ae.set_xlim(1e-11, 1e-6); ae.set_ylim(0, 230); ae.set_yticks([0, 50, 100, 150, 200]); ae.xaxis.set_major_locator(ticker.LogLocator(numticks=9))
    for txt, xx, yy, c in (("written bit 0", 3e-9, 196, PS.INK), ("prepared bit 0", 1.0e-7, 137, PS.INK), ("written bit 1", 3e-11, 51, PS.SLATE), ("prepared bit 1", 3e-11, 8, PS.SLATE)):
        ae.text(xx, yy, txt, fontsize=FS, color=c, ha='left' if xx < 5e-9 else 'right', va='bottom')
    ae.text(1.3e-11, 104, "current threshold", fontsize=FS, color=PS.GRAY, va='bottom'); ae.set_xlabel("time during the read (s)"); ae.set_ylabel(r"cell current ($\mu$A)"); PS.panel_tag(ae, "e"); save(f, "crs_write_v1")


def rewrite():
    d, R, RR = data(); meta = R[0]; TW = meta["TW"]
    f = plt.figure(figsize=(PS.W2_IN, 2.5)); h = .255 * PS.W2_IN / 2.5
    aa = f.add_axes([.06, .17, .255, h]); ad = f.add_axes([.405, .17, .245, h]); ae = f.add_axes([.735, .17, .25, h])
    aa.plot([0, 1], [0, 1], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1); regions(aa, ec=PS.MUTE)
    r = PD.run(1.5, (.1, .5), .1, n=20001); k = int(np.argmax(r["xB"] <= .1)); aa.plot(r["xA"][:k + 1], r["xB"][:k + 1], color=PS.AMBER, lw=LWD, zorder=3); aa.plot(r["xA"][k], r["xB"][k], "D", ms=3.6, color=PS.AMBER, mec=PS.WHITE, mew=.4, zorder=6)
    aa.text(.465, .13, "PD", fontsize=FS, color=PS.AMBER, ha='right', va='center')
    for nm, s in (("P0", W1), ("W0", W2)):
        x, y = d[f"{nm}_xA"], d[f"{nm}_xB"]; kw = R6.lkw(s); kw["path_effects"] = HALO; aa.plot(x, y, zorder=4, **kw); R6.ends(aa, x, y, s)
    w1, w0 = meta["W1"], meta["W0"]
    aa.annotate("", xy=w0, xytext=w1, arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=0.6, mutation_scale=6, shrinkA=5, shrinkB=5), zorder=5)
    aa.text(.55, .77, "second write", fontsize=FS, color=PS.SLATE, ha='center', va='bottom', bbox=BB, zorder=3.5); aa.text(.765, .33, "first\nwrite", fontsize=FS, color=PS.INK, ha='left', va='center')
    R6.unit_plane(aa, r"state $x_A$", r"state $x_B$"); PS.panel_tag(aa, "a")
    E = sorted([r for r in R if r["kind"] == "erase" and r["U"] == 1.2], key=lambda r: r["x0"]); x0 = np.array([r["x0"] for r in E]); te = np.array([r["t_erase"] or np.nan for r in E], float)
    xl = np.array([r["xA_at_erase"] if r["xA_at_erase"] is not None else np.nan for r in E], float); ok = np.isfinite(te); xs, lt = x0[ok], np.log10(te[ok]); i = np.flatnonzero(lt <= np.log10(TW))
    cr = lambda a, b: a[0] + (np.log10(TW) - a[1]) * (b[0] - a[0]) / (b[1] - a[1]); lo = cr((xs[i[0] - 1], lt[i[0] - 1]), (xs[i[0]], lt[i[0]])); hi = cr((xs[i[-1]], lt[i[-1]]), (xs[i[-1] + 1], lt[i[-1] + 1])); print('reset window', lo, hi)
    for ax in (ad, ae): ax.axvspan(lo, hi, color=PS.AMBER_L, lw=0, zorder=0); ax.set_xlim(.3, 1); ax.set_xticks([.4, .6, .8, 1]); ax.set_xlabel(r"initial state $x_B$")
    ad.plot(xs, 10 ** lt, color=PS.INK, lw=LWD, zorder=4); ad.axhline(TW, **GUIDE); ad.text(.99, TW / 1.8, r"pulse duration $\tau$", ha="right", va="top", fontsize=FS, color=PS.GRAY)
    by = x0[~ok]; ad.plot(by, np.full(by.size, 10.), "^", ms=3.2, color=PS.GRAY, clip_on=False, zorder=4); ad.text(by.mean(), 2.2, "longer\nthan 10 s", ha="center", va="top", fontsize=FS, color=PS.GRAY)
    a, b = meta["P0"][1], w1[0]; ta, tb = (10 ** np.interp(q, xs, lt) for q in (a, b)); ad.plot(a, ta, "o", ms=4.4, mfc=PS.WHITE, mec=PS.INK, mew=1., zorder=6); ad.plot(b, tb, "s", ms=4.2, color=PS.SLATE, mec=PS.WHITE, mew=.5, zorder=6)
    ad.text(b + .03, tb, "second write", ha='left', va='top', fontsize=FS, color=PS.SLATE); ad.text(a + .03, ta * .8, "first", ha='left', va='top', fontsize=FS, color=PS.INK, visible=False)
    ad.set_yscale("log"); ad.set_ylim(1e-6, 10); ad.yaxis.set_major_locator(ticker.LogLocator(numticks=5)); ad.yaxis.set_minor_locator(ticker.NullLocator()); ad.set_ylabel(r"RESET time of $B$ (s)", labelpad=2); gfmt(ad, y=False); PS.panel_tag(ad, "b")
    ae.plot([.3, 1], [.3, 1], color=PS.AMBER, lw=LWD, zorder=2); okl = np.isfinite(xl); ae.plot(x0[okl], xl[okl], color=PS.INK, lw=LWD, zorder=4)
    E2 = sorted([r for r in R if r["kind"] == "erase" and r["U"] == 2.0], key=lambda r: r["x0"]); ae.plot([r["x0"] for r in E2], [r["xA_at_erase"] for r in E2], color=PS.GRAY, lw=PS.LW["thin"], dashes=SECOND, zorder=3)
    b2 = float(np.interp(a, x0[okl], xl[okl])); c2 = float(np.interp(b2, x0[okl], xl[okl])); ae.plot([a, a, b2, b2], [a, b2, b2, c2], color=PS.SLATE, lw=PS.LW["thin"], zorder=5)
    ae.plot(a, a, "o", ms=4.4, mfc=PS.WHITE, mec=PS.INK, mew=1., zorder=6); ae.plot(b2, b2, "s", ms=4.2, color=PS.SLATE, mec=PS.WHITE, mew=.5, zorder=6)
    ae.text(.80, .74, "PD", fontsize=FS, color=PS.AMBER, ha='left', va='center'); ae.text(.545, .84, "1.2 V", fontsize=FS, color=PS.INK, ha='right', va='center'); ae.text(.90, .985, "2 V", fontsize=FS, color=PS.GRAY, ha='center', va='top')
    ae.set_ylim(.3, 1.02); ae.set_yticks([.4, .6, .8, 1]); gfmt(ae); ae.set_ylabel(r"state $x_A$ when $x_B=0.2$", labelpad=2); PS.panel_tag(ae, "c"); save(f, "crs_rewrite_v1")


def thr():
    d, R, RR = data(); f = plt.figure(figsize=(PS.W1_IN, 2.1)); ax = f.add_axes([.13, .2, .84, .75])
    for v in (.2, .4): ax.axhline(v, **GUIDE)
    p = sorted((r for r in R if r["kind"] == "read" and r["name"] == "P0"), key=lambda r: r["U"]); U = [r["U"] for r in p]
    at = lambda r, k, T: float(np.interp(np.log(T), np.log(r["t"]), r[k]))
    for T, ds in ((1e-5, None), (1e-4, SECOND)):
        for k, c, mk in (("xA", PS.INK, "o"), ("xB", PS.SLATE, "s")):
            kw = dict(color=c, lw=LWD, marker=mk, ms=2.8)
            if ds: kw["dashes"] = ds
            ax.plot(U, [at(r, k, T) for r in p], clip_on=False, zorder=4, **kw)
    ax.text(.95, .735, r"$x_A$", fontsize=FS, color=PS.INK, ha='center', va='center'); ax.text(.90, .455, r"$x_B$", fontsize=FS, color=PS.SLATE, ha='center', va='center')
    ax.set_xlim(.4, 1.2); ax.set_ylim(0, .8); ax.set_yticks([0, .2, .4, .6, .8]); gfmt(ax); ax.set_xlabel(r"source voltage $U$ (V)"); ax.set_ylabel("final state"); save(f, "crs_thresholds_v1")


if __name__ == "__main__":
    for q in sys.argv[1:]: globals()[q]()
