"""IMPLY figure v7 (6 Dec 2026, Vasilis: panel (a) shows ||dX/dt|| under the arrows). Built from v6: rebuilt on the Part II figure system (PartII_sims/specs/figure_style.md, PS tokens).

Rules applied (one system for both figures):
  colour = meaning   INK main data, SLATE second entity (dashed), GRAY context or formal (dotted), MUTE guides,
                     AMBER operating window and time marks, magnitude maps on the slate ramp (CMAP_SPEED).
                     TEAL and ROSE are not used, since nothing here is SET/RESET or stable/unstable by role.
  two encodings      every distinction carries colour plus line style, marker shape or a direct label.
  markers            open marker = start, filled marker = end or value at the selected duration.
  guides             thresholds and the selected duration are thin dotted MUTE lines with a short label.
  bands              decode regions are LIGHT tints with dotted edges and a text label, the same in every x_Q axis.
  planes             [0,1]^2, equal aspect, ticks 0, 0.5, 1, the same direction-field arrows coloured by speed.
  text               lower-case descriptive axis labels with symbol and unit, direct labels before legends,
                     frameless legends inside a free corner. No alpha, shadows, background tint or grid.
  order              panel letters follow reading order.
Data: PartII_sims FIG-S4-CRSW, FIG-S4-IMPLY, FIG-S4-WIN (read only) and s4figs/data (compute_s4.py).
"""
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
from matplotlib import ticker, colors as mcolors  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
HALO = [pe.Stroke(linewidth=1.4 + 1.6, foreground="#FFFFFF"), pe.Normal()]

OUT = Path(__file__).resolve().parents[2] / "s4figs"
DAT = OUT / "data"
CW = SIMS / "data/s2s4/s4crs/primary/fig/FIG-S4-CRSW"
IM = OUT.parent / "prod_s4imp/root/data/s2s4/s4imp/primary/fig/FIG-S4-IMPLY"
WI = OUT.parent / "prod_s4imp/root/data/s2s4/s4imp/primary/fig/FIG-S4-WIN"

LWD = PS.LW["data"]
EX = (8.013e-3, 9.635e-3)
GUIDE = dict(color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
SECOND = PS.DASH["second"]
# IMPLY inputs: the two inputs that set the window in INK and SLATE, the two steady inputs as GRAY context
INP = {"00": dict(c=PS.INK, m="o", d=None), "10": dict(c=PS.SLATE, m="s", d=SECOND),
       "01": dict(c=PS.GRAY, m="^", d=None), "11": dict(c=PS.GRAY, m="D", d=None)}


def lkw(spec, lw=LWD):
    k = dict(color=spec["c"], lw=lw)
    if spec["d"]:
        k["dashes"] = spec["d"]
    return k


def unit_plane(ax, xl, yl):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(xl); ax.set_ylabel(yl)


def logt(ax, lo, hi):
    ax.set_xscale("log"); ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(ticker.LogLocator(numticks=12))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


def inset_cbar(ax, mappable, label, ticks, box, fmt=None):
    cax = ax.inset_axes(box)
    cb = plt.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=PS.FS["small"], length=1.5, width=0.5, color=PS.GRAY, pad=1)
    if fmt:
        cb.set_ticklabels([fmt(t) for t in ticks])
    cax.set_title(label, fontsize=PS.FS["small"], color=PS.INK, pad=1.5, loc="left")
    cax.patch.set_alpha(0)
    return cb


def field(ax, grid, U, V, step):
    k = slice(step // 2, None, step)
    X, Y = np.meshgrid(grid[k], grid[k])
    return PS.direction_field(ax, X, Y, U[k, k], V[k, k], color=PS.MUTE, length=5.5)


def ends(ax, x, y, spec, ms=4.4):
    ax.plot(x[0], y[0], spec["m"], ms=ms, mfc=PS.WHITE, mec=spec["c"], mew=1.0, zorder=7, clip_on=False)
    ax.plot(x[-1], y[-1], spec["m"], ms=ms, color=spec["c"], mec=PS.WHITE, mew=0.5, zorder=7, clip_on=False)


def decode_bands(ax, qlo, qhi, labels=True, xl=0.015):
    for v in (qlo, qhi):
        ax.axhline(v, **GUIDE)
    if labels:
        ax.text(xl, qlo - 0.02, "bit 0 below", transform=ax.get_yaxis_transform(), ha="left", va="top",
                fontsize=PS.FS["small"], color=PS.GRAY, zorder=1)
        ax.text(xl, qhi + 0.02, "bit 1 above", transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=PS.FS["small"], color=PS.GRAY, zorder=1)


# ================================================================== CRS
def crs():
    sh = np.load(DAT / "crs_vshare.npz")
    fld = np.load(CW / "panel_a_field.npz")
    pa = np.load(CW / "panel_a_paths.npz")
    st = np.load(CW / "panel_b_states.npz")
    vo = np.load(CW / "panel_c_voltages.npz")

    fig = plt.figure(figsize=(PS.W1_IN, 4.75))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.55, 0.9, 0.9])
    aa, ab = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ac = fig.add_subplot(gs[1, :]); ad = fig.add_subplot(gs[2, :], sharex=ac)
    BIT = {0: dict(c=PS.INK, m="o", d=None), 1: dict(c=PS.INK, m="o", d=SECOND)}
    marks = [1e-9, 1e-6, 1e-5]

    # (a) voltage share on the magnitude ramp, white labelled contours, the two storage regions
    g = sh["grid"]; S = sh["vA_over_U"]
    m = aa.pcolormesh(g, g, S, cmap=PS.CMAP_SPEED, vmin=0, vmax=1, shading="auto", rasterized=True)
    cs = aa.contour(g, g, S, levels=[0.1, 0.5, 0.9], colors=[PS.WHITE], linewidths=0.6)
    aa.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=PS.FS["small"], inline_spacing=1,
              manual=[(0.10, 0.30), (0.75, 0.78), (0.45, 0.06)])
    for (x0, x1, y0, y1), lab, xy in (((0, 0.2, 0.7, 1.0), "bit 0", (0.03, 0.66)),
                                      ((0.7, 1.0, 0, 0.2), "bit 1", (0.97, 0.235))):
        aa.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=PS.INK, lw=0.7,
                               ls=PS.ls("guide"), zorder=3))
        aa.text(*xy, lab, ha="left" if xy[0] < 0.5 else "right", va="top" if xy[1] > 0.5 else "bottom",
                fontsize=PS.FS["small"], color=PS.INK,
                bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"), zorder=4)
    unit_plane(aa, r"state $x_A$", r"state $x_B$")
    inset_cbar(aa, m, r"$v_A/U$", [0, 0.5, 1], [0.50, 1.07, 0.48, 0.035], fmt=lambda v: f"{v:g}")
    PS.panel_tag(aa, "a")

    # (b) phase plane: direction field coloured by speed, both write paths, time marks
    unit_plane(ab, r"state $x_A$", r"state $x_B$")
    field(ab, fld["grid"], fld["fA"], fld["fB"], 8)
    for b, spec in BIT.items():
        y = pa[f"bit{b}_y_dense"]; rap = pa[f"bit{b}_rapid_dense"]; t = st[f"bit{b}_t_dense"]
        ok = np.where(rap, np.nan, 1.0)
        ab.plot(y[0] * ok, y[1] * ok, zorder=4, **lkw(spec))
        edge = rap.copy(); edge[1:] |= rap[:-1]; edge[:-1] |= rap[1:]
        ab.plot(np.where(edge, y[0], np.nan), y[1], color=PS.GRAY, lw=PS.LW["thin"], ls=PS.ls("formal"), zorder=3)
        ends(ab, y[0], y[1], spec)
        for tm in marks:
            k = np.searchsorted(t, tm)
            if k < t.size:
                ab.plot(y[0, k], y[1, k], "d", ms=4.6, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8)
    PS.note(ab, "bit 0", (0.1, 0.8), xytext=(0.12, 0.93), leader=False, ha="left", fontsize=PS.FS["small"],
            box=True)
    PS.note(ab, "bit 1", (0.8, 0.1), xytext=(0.62, 0.16), leader=False, ha="right", fontsize=PS.FS["small"],
            box=True)
    PS.panel_tag(ab, "b")

    # (c), (d) states and voltages: device A INK, device B SLATE; bit 0 solid, bit 1 dashed; formal parts GRAY dotted
    DEV = ((0, "A", PS.INK, "vA"), (1, "B", PS.SLATE, "vB"))
    for b, spec in BIT.items():
        t = st[f"bit{b}_t_dense"]; y = st[f"bit{b}_y_dense"]; rap = st[f"bit{b}_rapid_dense"]
        mm = t > 0
        for k, name, col, vkey in DEV:
            for ax, yy in ((ac, y[k]), (ad, vo[f"bit{b}_{vkey}_dense"])):
                kw = dict(color=col, lw=LWD, zorder=3)
                if spec["d"]:
                    kw["dashes"] = spec["d"]
                ax.plot(t[mm], np.where(rap, np.nan, yy)[mm], **kw)
                edge = rap.copy(); edge[1:] |= rap[:-1]; edge[:-1] |= rap[1:]
                ax.plot(t[mm], np.where(edge, yy, np.nan)[mm], color=PS.GRAY, lw=PS.LW["thin"],
                        ls=PS.ls("formal"), zorder=2)
    for tm in marks:
        for ax in (ac, ad):
            ax.axvline(tm, **GUIDE)
        ac.plot(tm, 1.0, "d", ms=4.6, color=PS.AMBER, mec=PS.INK, mew=0.5, zorder=8, clip_on=False,
                transform=ac.get_xaxis_transform())
    logt(ad, 1e-14, 1e-4)
    ac.set_ylim(-0.03, 1.05); ac.set_yticks([0, 0.5, 1]); ac.set_ylabel(r"states $x_A$, $x_B$")
    ad.set_ylim(-2.3, 2.3); ad.set_yticks([-2, 0, 2]); ad.set_ylabel("device voltage (V)")
    ad.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    ad.set_xlabel(r"time $t$ (s)")
    PS.shared_x([ac, ad])
    for ax, ys in ((ac, (0.93, 0.13)), (ad, (1.25, -1.35))):
        for (k, name, col, _), yv in zip(DEV, ys):
            ax.text(2.2e-14, yv, f"${name}$", color=col, fontsize=PS.FS["annot"], ha="left", va="center")
    h = [plt.Line2D([], [], color=PS.INK, lw=LWD), plt.Line2D([], [], color=PS.INK, lw=LWD, dashes=SECOND),
         plt.Line2D([], [], color=PS.GRAY, lw=PS.LW["thin"], ls=PS.ls("formal"))]
    ac.legend(h, ["from bit 0", "from bit 1", "below 1 ns"], loc="center right", bbox_to_anchor=(1.0, 0.42),
              ncol=1, frameon=False, handlelength=2.0, borderaxespad=0.2)
    PS.panel_tag(ac, "c"); PS.panel_tag(ad, "d")
    PS.save_pdf(fig, OUT / "crs_v6.pdf", sources=[CW / "panel_a_field.npz", CW / "panel_a_paths.npz",
                                                   CW / "panel_b_states.npz", CW / "panel_c_voltages.npz",
                                                   DAT / "crs_vshare.npz"])
    print("wrote crs_v6.pdf")


# ================================================================== IMPLY
def imply():
    a = np.load(IM / "panel_a.npz")
    b = np.load(IM / "panel_b.npz")
    pm = np.load(DAT / "imply_pulsemap_new.npz")
    wc = np.load(WI / "panel_c.npz")
    wb = np.load(WI / "panel_b.npz", allow_pickle=True)
    tau = float(a["tau_sel_s"]); xs = float(a["nullcline_xQ_star"])
    qlo, qhi = float(b["R_inv_0p2"]), float(b["R_inv_0p4"])

    fig = plt.figure(figsize=(PS.W2_IN, 4.7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1.25, 1])
    aa, ab = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ac = fig.add_subplot(gs[1, 0:2]); ad = fig.add_subplot(gs[:, 2])

    # (a) phase plane on the joint speed ||dX/dt||, X = (x_P, x_Q), with white direction arrows
    unit_plane(aa, r"state $x_P$", r"state $x_Q$")
    gg = a["phase_grid"]
    J = np.log10(a["joint_rate_magnitude"])
    gp = np.r_[0.0, gg, 1.0]; Jp = np.pad(J, 1, mode="edge")
    mj = aa.pcolormesh(gp, gp, Jp, cmap=PS.CMAP_SPEED, vmin=-6, vmax=9, shading="gouraud", rasterized=True)
    k_ = slice(2, None, 4)
    Xg, Yg = np.meshgrid(gg[k_], gg[k_])
    # arrows white on the dark (fast) part of the map and ink on the light (slow) part, so all stay visible
    two = mcolors.ListedColormap([PS.INK, PS.WHITE])
    fa = PS.FlowField(aa, Xg, Yg, a["phase_field_fP"][k_, k_], a["phase_field_fQ"][k_, k_], speed=J[k_, k_],
                      norm=mcolors.BoundaryNorm([-99, 1.0, 99], 2), length=5.0, cmap=two)
    fa.set_zorder(2)
    for v in (qlo, qhi):
        aa.axhline(v, color=PS.WHITE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1.8)
    aa.axhline(xs, color=PS.WHITE, lw=PS.LW["nullcline"] + 0.2, dashes=PS.DASH["nullcline"], zorder=2)
    PS.note(aa, r"$v_P = 0$", (0.5, xs), xytext=(0.5, xs - 0.06), leader=False, ha="center", va="top",
            fontsize=PS.FS["small"], box=True)
    for pq, spec in INP.items():
        y = a[f"nominal_{pq}_states"]; k = int(a[f"nominal_{pq}_tau_index"])
        aa.plot(y[0, k:], y[1, k:], color=PS.GHOST, lw=PS.LW["thin"], zorder=3)
        kw = lkw(spec); kw["path_effects"] = HALO
        aa.plot(y[0, :k + 1], y[1, :k + 1], zorder=4, **kw)
        ends(aa, y[0, :k + 1], y[1, :k + 1], spec)
    for pq, xy, ha in (("00", (0.14, 0.10), "left"), ("10", (0.76, 0.10), "right"),
                       ("01", (0.14, 0.80), "left"), ("11", (0.76, 0.86), "right")):
        aa.text(*xy, pq, ha=ha, va="center", fontsize=PS.FS["small"], color=INP[pq]["c"], zorder=8,
                bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"))
    inset_cbar(aa, mj, r"$\|\dot{X}\|$ (s$^{-1}$)", [-6, 0, 6], [0.52, 1.07, 0.46, 0.035],
               fmt=lambda v: r"$10^{%d}$" % int(v))
    PS.panel_tag(aa, "a")

    # (b) pulse map of the +-0.01 preparation squares at tau
    unit_plane(ab, r"state $x_P$", r"state $x_Q$")
    decode_bands(ab, qlo, qhi, labels=False)
    ab.axhline(xs, color=PS.INK, lw=PS.LW["nullcline"], dashes=PS.DASH["nullcline"], zorder=2)
    n = int(pm["n_perim"])
    for pq, spec in INP.items():
        x0 = pm[f"x0_{pq}"]; xt = pm[f"xt_{pq}"]
        ab.add_patch(Polygon(x0[:n], closed=True, fc=PS.WHITE, ec=spec["c"], lw=0.8, zorder=3))
        if np.hypot(*(xt[n] - x0[n])) > 0.05:
            ab.annotate("", xy=xt[n], xytext=x0[n], arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=0.6,
                        mutation_scale=6, shrinkA=4, shrinkB=4), zorder=2)
        ab.add_patch(Polygon(xt[:n], closed=True, fc=spec["c"], ec=spec["c"], lw=0.8, zorder=4))
    for pq, xy, ha in (("00", (0.13, 0.10), "left"), ("10", (0.78, 0.10), "right"),
                       ("01", (0.13, 0.80), "left"), ("11", (0.77, 0.80), "right")):
        ab.text(*xy, pq, ha=ha, va="center", fontsize=PS.FS["small"], color=INP[pq]["c"], zorder=8)
    ins = ab.inset_axes([0.34, 0.535, 0.52, 0.21])   # v11: to the right, clear of the 00 marker and arrow
    xt = pm["xt_00"]
    ins.add_patch(Polygon(xt[:n], closed=True, fc=PS.INK, ec=PS.INK, lw=0.6))
    ins.axhline(qhi, **GUIDE)
    ins.text(0.0995, qhi + 0.0025, r"$x_Q$ = 0.4", ha="center", va="bottom", fontsize=PS.FS["small"], color=PS.GRAY)
    ins.set_xlim(0.085, 0.115); ins.set_ylim(0.392, 0.438)
    ins.set_xticks([0.09, 0.11]); ins.set_yticks([0.41, 0.43]); ins.yaxis.tick_right()
    ins.tick_params(labelsize=PS.FS["small"], length=1.5, pad=1)
    ins.set_facecolor(PS.WHITE)
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color(PS.GRAY)
    # v11: zoom box and one leader to the inset, clear of the 00 marker, the arrow and the tick labels
    ab.add_patch(Rectangle((0.085, 0.392), 0.030, 0.046, fill=False, ec=PS.GRAY, lw=0.5, zorder=5))
    ab.plot([0.115, 0.34], [0.438, 0.60], color=PS.GRAY, lw=0.5, zorder=5)
    PS.panel_tag(ab, "b")

    # (c) output state against duration
    t = a["time_s"]
    decode_bands(ac, qlo, qhi, xl=0.50)   # v11: labels moved right, clear of the 00 curve
    ac.axvline(tau, **GUIDE)
    ac.text(tau, 1.0, r" $\tau$", transform=ac.get_xaxis_transform(), ha="left", va="top",
            fontsize=PS.FS["annot"], color=PS.INK)
    for pq, spec in INP.items():
        ac.plot(t[1:], b[f"nominal_{pq}_xQ"][1:], zorder=4, **lkw(spec))
        ac.plot(tau, float(b[f"nominal_{pq}_xQ_at_tau_sel"]), spec["m"], ms=4.4, color=spec["c"],
                mec=PS.WHITE, mew=0.5, zorder=6)
    for txt, yv, col in (("01, 11", 0.80, PS.GRAY), ("10", 0.16, PS.SLATE), ("00", 0.50, PS.INK)):
        ac.text(1.15e-3, yv, txt, ha="left", va="center", fontsize=PS.FS["small"], color=col, clip_on=False)
    logt(ac, 1e-10, 1e-3)
    ac.set_ylim(0, 1.0); ac.set_yticks([0, qlo, qhi, 1])
    ac.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ac.set_xlabel(r"operation duration $\tau$ (s)"); ac.set_ylabel(r"state $x_Q$")
    PS.panel_tag(ac, "c")

    # (d) design window over load and duration from the integrated cell sweep (pair 1.6/1.2 V)
    sw = np.load(DAT / "imply_rg_tradeoff.npz")
    assert np.allclose(sw["pairs"][0], [1.6, 1.2])
    TS, RS = sw["TS"], sw["RS"] / 1e3
    xq, fm, vx, vn = sw["xQ"][0], sw["fmax"][0], sw["vmax"][0], sw["vmin"][0]
    def first(x, lev):
        i = np.flatnonzero(x >= lev)
        return TS[i[0]] if i.size else np.inf
    t00 = np.array([max(first(xq[k, 0, i, j], 0.4) for i in range(3) for j in range(3)) for k in range(RS.size)])
    t10 = np.array([min(first(xq[k, 1, i, j], 0.2) for i in range(3) for j in range(3)) for k in range(RS.size)])
    ok_v = (vx[..., -1].max(axis=(1, 2, 3)) <= 1.1) & (vn[..., -1].min(axis=(1, 2, 3)) >= -1.2)
    ok_f = fm[..., -1].max(axis=(1, 2, 3)) <= 0.1 / 1e-9
    assert ok_v.all()
    f00, f10 = np.isfinite(t00), np.isfinite(t10)
    lf = np.log10(fm[..., -1].max(axis=(1, 2, 3)))
    k1 = int(np.flatnonzero(lf <= 8.0)[0])
    R_rate = float(np.interp(8.0, lf[[k1, k1 - 1]], RS[[k1, k1 - 1]]))
    # loads next to the 10 ms limit, worst of nine starts, review/verify/s4calc4.py and s4calc5.py (20 Dec 2026)
    RS = np.r_[RS[:f00.sum()], 24.75, 25.0, RS[f00.sum():]]; t00 = np.r_[t00[:f00.sum()], EX[0], EX[1], t00[f00.sum():]]; t10 = np.r_[t10[:f00.sum()], np.inf, np.inf, t10[f00.sum():]]
    f00, f10 = np.isfinite(t00), np.isfinite(t10)
    Rf = np.linspace(14.0, 26.0, 1200)
    x0 = 10 ** np.interp(Rf, RS[f00], np.log10(t00[f00] * 1e6), right=np.inf)
    x1 = np.minimum(10 ** np.interp(Rf, RS[f10], np.log10(t10[f10] * 1e6), right=9.0), 1e4)
    good = x0 < x1
    ad.fill_betweenx(Rf, x0, x1, where=good & (Rf >= R_rate), color=PS.AMBER_L, lw=0, zorder=0)
    plt.rcParams["hatch.color"] = PS.MUTE
    ad.fill_betweenx(Rf, x0, x1, where=good & (Rf <= R_rate), facecolor="none", edgecolor=PS.MUTE, hatch="////",
                     lw=0, zorder=0)
    ad.plot([x0[Rf >= R_rate][0], x1[Rf >= R_rate][0]], [R_rate, R_rate], color=PS.MUTE, lw=PS.LW["guide"], zorder=1)
    ad.plot(t00[f00] * 1e6, RS[f00], color=INP["00"]["c"], lw=LWD, zorder=4)
    ad.plot(t10[f10] * 1e6, RS[f10], color=INP["10"]["c"], lw=LWD, dashes=SECOND, zorder=4)
    ad.plot(float(wc["star_tau_s"]) * 1e6, float(wc["star_load_ohm"]) / 1e3, "*", ms=9, color=PS.INK,
            mec=PS.WHITE, mew=0.5, zorder=7)
    ad.set_xscale("log"); ad.set_xlim(0.1, 1e4); ad.set_ylim(14.0, 26.0)
    ad.set_xticks([0.1, 1, 10, 100, 1e3, 1e4])
    ad.set_xticklabels(["0.1", "1", "10", "100", r"$10^3$", r"$10^4$"])
    ad.set_xlabel(r"operation duration $\tau$ ($\mu$s)"); ad.set_ylabel(r"load $R_G$ (k$\Omega$)")
    fs = PS.FS["small"]
    bb = dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none")
    lead = dict(arrowstyle="-", lw=PS.LW["leader"])
    ad.annotate("input 00\nreaches bit 1", xy=(150, 20.6), xytext=(2.0, 22.6), ha="center", va="center", fontsize=fs,
                color=INP["00"]["c"], arrowprops=dict(color=INP["00"]["c"], **lead))
    ad.annotate("input 10\nleaves bit 0", xy=(2000, 15.0), xytext=(110, 14.65), ha="center", va="center",
                fontsize=fs, color=INP["10"]["c"], bbox=bb, arrowprops=dict(color=INP["10"]["c"], **lead))
    ad.text(1300, 19.2, "correct\noutput", ha="center", va="center", fontsize=fs, color=PS.INK)
    ad.annotate("selected\noperation", xy=(106, 17.5), xytext=(1.0, 19.2), ha="center", va="center",
                fontsize=fs, color=PS.INK, arrowprops=dict(color=PS.INK, shrinkB=5, **lead))
    ad.text(60, 16.05, "switching\nbelow 1 ns", ha="center", va="center", fontsize=fs, color=PS.INK, bbox=bb)
    PS.panel_tag(ad, "d")
    PS.save_pdf(fig, OUT.parent / "figures" / "imply_v13.pdf", sources=[IM / "panel_a.npz", IM / "panel_b.npz", WI / "panel_b.npz",
                                                     WI / "panel_c.npz", DAT / "imply_pulsemap_new.npz", DAT / "imply_rg_tradeoff.npz"])
    print("wrote imply_v13.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["imply"]
    if "crs" in which:
        crs()
    if "imply" in which:
        imply()
