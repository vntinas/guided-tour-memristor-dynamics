"""Section 4 figures, v6: rebuilt on the Part II figure system (PartII_sims/specs/figure_style.md, PS tokens).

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

OUT = Path(__file__).resolve().parent
DAT = OUT / "data"
CW = SIMS / "data/s2s4/s4crs/primary/fig/FIG-S4-CRSW"
IM = SIMS / "data/s2s4/s4imp/primary/fig/FIG-S4-IMPLY"
WI = SIMS / "data/s2s4/s4imp/primary/fig/FIG-S4-WIN"

LWD = PS.LW["data"]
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


def decode_bands(ax, qlo, qhi, labels=True):
    for v in (qlo, qhi):
        ax.axhline(v, **GUIDE)
    if labels:
        ax.text(0.015, qlo - 0.02, "read as 0 below", transform=ax.get_yaxis_transform(), ha="left", va="top",
                fontsize=PS.FS["small"], color=PS.GRAY, zorder=1)
        ax.text(0.015, qhi + 0.02, "read as 1 above", transform=ax.get_yaxis_transform(), ha="left",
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
    pm = np.load(DAT / "imply_pulsemap.npz")
    wc = np.load(WI / "panel_c.npz")
    wb = np.load(WI / "panel_b.npz", allow_pickle=True)
    tau = float(a["tau_sel_s"]); xs = float(a["nullcline_xQ_star"])
    qlo, qhi = float(b["R_inv_0p2"]), float(b["R_inv_0p4"])

    fig = plt.figure(figsize=(PS.W2_IN, 4.7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1.25, 1])
    aa, ab = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ac = fig.add_subplot(gs[1, 0:2]); ad = fig.add_subplot(gs[:, 2])

    # (a) phase plane
    unit_plane(aa, r"state $x_P$", r"state $x_Q$")
    decode_bands(aa, qlo, qhi, labels=False)
    gg = a["phase_grid"]
    field(aa, gg, a["phase_field_fP"], a["phase_field_fQ"], 4)
    aa.axhline(xs, color=PS.INK, lw=PS.LW["nullcline"], dashes=PS.DASH["nullcline"], zorder=2)
    PS.note(aa, r"$v_P = 0$", (0.5, xs), xytext=(0.5, xs - 0.06), leader=False, ha="center", va="top",
            fontsize=PS.FS["small"], box=True)
    for pq, spec in INP.items():
        y = a[f"nominal_{pq}_states"]; k = int(a[f"nominal_{pq}_tau_index"])
        aa.plot(y[0, k:], y[1, k:], color=PS.GHOST, lw=PS.LW["thin"], zorder=3)
        aa.plot(y[0, :k + 1], y[1, :k + 1], zorder=4, **lkw(spec))
        ends(aa, y[0, :k + 1], y[1, :k + 1], spec)
    for pq, xy, ha in (("00", (0.14, 0.10), "left"), ("10", (0.76, 0.10), "right"),
                       ("01", (0.14, 0.80), "left"), ("11", (0.76, 0.86), "right")):
        aa.text(*xy, pq, ha=ha, va="center", fontsize=PS.FS["small"], color=INP[pq]["c"], zorder=8,
                bbox=dict(boxstyle="square,pad=0.1", fc=PS.WHITE, ec="none"))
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
    ins = ab.inset_axes([0.24, 0.50, 0.40, 0.27])
    xt = pm["xt_00"]
    ins.add_patch(Polygon(xt[:n], closed=True, fc=PS.INK, ec=PS.INK, lw=0.6))
    ins.axhline(qhi, **GUIDE)
    ins.text(0.113, qhi - 0.0005, r"$x_Q$ = 0.4", ha="right", va="top", fontsize=PS.FS["small"], color=PS.GRAY)
    ins.set_xlim(0.085, 0.115); ins.set_ylim(0.396, 0.406)
    ins.set_xticks([0.09, 0.11]); ins.set_yticks([0.398, 0.402])
    ins.tick_params(labelsize=PS.FS["small"], length=1.5, pad=1)
    ins.set_facecolor(PS.WHITE)
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color(PS.GRAY)
    ab.indicate_inset_zoom(ins, edgecolor=PS.GRAY, lw=0.5, alpha=1)
    PS.panel_tag(ab, "b")

    # (c) output state against duration
    t = a["time_s"]
    decode_bands(ac, qlo, qhi)
    ac.axvline(tau, **GUIDE)
    ac.text(tau, 1.0, r" $\tau$", transform=ac.get_xaxis_transform(), ha="left", va="top",
            fontsize=PS.FS["annot"], color=PS.INK)
    for pq, spec in INP.items():
        ac.plot(t[1:], b[f"nominal_{pq}_xQ"][1:], zorder=4, **lkw(spec))
        ac.plot(tau, float(b[f"nominal_{pq}_xQ_at_tau_sel"]), spec["m"], ms=4.4, color=spec["c"],
                mec=PS.WHITE, mew=0.5, zorder=6)
    for txt, yv, col in (("01, 11", 0.80, PS.GRAY), ("10", 0.62, PS.SLATE), ("00", 0.47, PS.INK)):
        ac.text(1.15e-3, yv, txt, ha="left", va="center", fontsize=PS.FS["small"], color=col, clip_on=False)
    logt(ac, 1e-10, 1e-3)
    ac.set_ylim(0, 1.0); ac.set_yticks([0, qlo, qhi, 1])
    ac.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ac.set_xlabel(r"operation duration $\tau$ (s)"); ac.set_ylabel(r"state $x_Q$")
    PS.panel_tag(ac, "c")

    # (d) logical success over duration and load: AMBER operating cells, LIGHT screened cells, white wrong output
    loads = wc["loads_ohm"] / 1e3; tg = wc["duration_grid_s"] * 1e6; code = wc["load_map_code"]
    dt = np.median(np.diff(tg))
    fills = {2: dict(fc=PS.AMBER, ec=PS.INK, lw=0.6), 1: dict(fc=PS.LIGHT, ec=PS.MUTE, lw=0.5)}
    for j in range(loads.size):
        row = code[j]
        for val, sty in fills.items():
            on = np.r_[False, row == val, False].astype(int)
            st_, en_ = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1) - 1
            for s_, e_ in zip(st_, en_):
                x0_, x1_ = tg[s_] - dt / 2, tg[e_] + dt / 2
                ad.add_patch(Rectangle((x0_, j - 0.36), x1_ - x0_, 0.72, zorder=2, **sty))
    for lab, R in (("28k", 28000.0), ("27k", 27000.0)):
        j = int(np.argmin(abs(wc["loads_ohm"] - R)))
        t10 = float(wb[f"marker_36_starts_{lab}_earliest_10_departure_s"]) * 1e6
        t00 = float(wb[f"marker_36_starts_{lab}_slowest_00_completion_s"]) * 1e6
        ad.plot([t10, t00], [j, j], color=PS.INK, lw=PS.LW["thin"], zorder=5)
        ad.plot([t10, t00], [j, j], marker="|", ms=5, mew=0.9, color=PS.INK, ls="none", zorder=6)
    j26 = int(np.argmin(abs(wc["loads_ohm"] - 26000.0)))
    iv = wb["row_36_starts_26k_formal"][0] * 1e6
    ad.add_patch(Rectangle((iv[0], j26 - 0.36), iv[1] - iv[0], 0.72, fill=False, ec=PS.INK, lw=0.9,
                           ls=PS.ls("second"), zorder=6))
    js = int(np.argmin(abs(wc["loads_ohm"] - float(wc["star_load_ohm"]))))
    ad.plot(float(wc["star_tau_s"]) * 1e6, js, "*", ms=8, color=PS.INK, mec=PS.WHITE, mew=0.5, zorder=7)
    yi = np.arange(loads.size)
    ad.set_yticks(yi); ad.set_yticklabels([f"{v:g}" for v in loads])
    ad.set_ylim(-0.6, yi[-1] + 0.6); ad.set_xlim(0, 260)
    ad.set_xlabel(r"operation duration $\tau$ ($\mu$s)"); ad.set_ylabel(r"load $R_G$ (k$\Omega$)")
    h = [Rectangle((0, 0), 1, 1, fc=PS.AMBER, ec=PS.INK, lw=0.6), Rectangle((0, 0), 1, 1, fc=PS.LIGHT, ec=PS.MUTE, lw=0.5),
         plt.Line2D([], [], color=PS.INK, lw=PS.LW["thin"], marker="|", ms=5),
         Rectangle((0, 0), 1, 1, fill=False, ec=PS.INK, lw=0.9, ls=PS.ls("second"))]
    ad.legend(h, ["correct, passes screens", "correct, screened out", "spread of 36 starts", "36-start window"],
              loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
    PS.panel_tag(ad, "d")
    PS.save_pdf(fig, OUT / "imply_v6.pdf", sources=[IM / "panel_a.npz", IM / "panel_b.npz", WI / "panel_b.npz",
                                                     WI / "panel_c.npz", DAT / "imply_pulsemap.npz"])
    print("wrote imply_v6.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["crs", "imply"]
    if "crs" in which:
        crs()
    if "imply" in which:
        imply()
