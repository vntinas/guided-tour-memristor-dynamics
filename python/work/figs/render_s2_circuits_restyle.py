"""Section 2 circuit figures restyled to the visual language of s2_dilemma (5 Dec 2026).

loaded_routes_v5.pdf        same canvas (W2 x 3.0 in) and the same empty slot for the TikZ panel (a), so the
                            TikZ overlay in section02.tex only needs its line samples recoloured
operational_settling_v5.pdf (a) loaded and isolated rate profiles with the eps_f criterion, (b),(c) rate maps
Colours: isolated teal, series resistor blue, 1T1R violet, each also with its own dash pattern (print safe).
Data (read only): PartII_sims FIG-S2-LOAD / FIG-S2-SETTLE arrays, leadmaps/data/s2r.npz, s2g.npz, and the frozen
isolated profile fig_s2story/data/analysis.npz. Plotting only; nothing is simulated.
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
from matplotlib import patheffects as pe, colors  # noqa: E402

HERE = Path(__file__).resolve().parent
LOAD = SIMS / "data/s2s4/s2a/primary/fig/FIG-S2-LOAD"
SETTLE = SIMS / "data/s2s4/s2b/primary/fig/FIG-S2-SETTLE"
MAPS = HERE.parent / "leadmaps" / "data"
ISO = np.load(HERE / "data" / "analysis.npz")

INK, TEAL, BLUE, VIOLET, AMBER, GRAY, MUTE = '#14213D', '#0E7C7B', '#3D669B', '#7663A5', '#A66B24', '#758092', '#A3ACB9'
FACE = '#FCFDFE'
STY = {  # colour, dash, label
    'isolated': (TEAL, None, 'isolated'),
    'resistor': (BLUE, (5, 2), r'$R_{\mathrm{s}}$'),
    '1t1r': (VIOLET, (3, 1.5, 1, 1.5), '1T1R'),
}
shadow = [pe.SimpleLineShadow(offset=(0.9, -0.9), shadow_color='#0b1530', alpha=.20, rho=1), pe.Normal()]
RATE_CMAP = colors.LinearSegmentedColormap.from_list(
    'rate', ['#FBFCFD', '#D6ECE8', '#8CCABF', '#3E9C93', '#0E6A6A', '#14213D'])


def curve(ax, x, y, key, lw=1.5, **kw):
    col, dash, lab = STY[key]
    k = dict(color=col, lw=lw, path_effects=shadow, label=lab, zorder=4) | kw
    if dash:
        k['dashes'] = dash
    return ax.plot(x, y, **k)


def dot(ax, x, y, col, ms=4.6):
    ax.plot(x, y, 'o', ms=ms, mfc='white', mec=col, mew=1.2, zorder=7,
            path_effects=[pe.SimplePatchShadow(offset=(.7, -.7), alpha=.3), pe.Normal()])


def style_axes(ax):
    ax.set_facecolor(FACE)
    ax.grid(axis='y', color='#DEE4EA', lw=.45, alpha=.7, zorder=0)


# ------------------------------------------------------------------ loaded routes
def loaded_routes():
    A = np.load(LOAD / "panel_abc_routes.npz", allow_pickle=False)
    D = np.load(LOAD / "panel_def_traces.npz", allow_pickle=False)
    x = A["x"]; inside = (x > 0) & (x < 1)
    fig = plt.figure(figsize=(PS.W2_IN, 3.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.75, 1.55])
    slot = fig.add_subplot(gs[0, :]); slot.axis("off"); PS.panel_tag(slot, "a")
    axs = [fig.add_subplot(gs[1, k]) for k in range(4)]
    for a in axs:
        style_axes(a)
    for key in ('isolated', 'resistor', '1t1r'):
        curve(axs[0], x, A[f"vm_{key}_V"], key)
        curve(axs[1], x, A[f"i_{key}_A"] * 1e6, key)
        curve(axs[2], x[inside], A[f"rate_{key}_per_s"][inside], key)
        tkey = {"1t1r": "transistor"}.get(key, key)
        t, s = D[f"{tkey}_t"], D[f"{tkey}_state"]
        ok = t > 0
        curve(axs[3], t[ok] * 1e6, s[ok], key)
    # 1T1R current ceiling as a soft band edge
    isat = float(A["I_sat_1t1r_A"]) * 1e6
    axs[1].axhline(isat, color=VIOLET, lw=.7, dashes=(1, 2), zorder=2)
    axs[2].set_yscale("log")
    for a in axs[:3]:
        a.axvline(0.5, color=MUTE, dashes=(1, 2), lw=.6, zorder=1)
        a.set_xlim(0, 1); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"])
        a.set_xlabel(r"state $x$")
    axs[0].set_ylabel(r"$v_{\mathrm{m}}$ (V)"); axs[0].set_ylim(0, 0.77)
    axs[1].set_ylabel(r"$i_{\mathrm{m}}$ ($\mu$A)"); axs[1].set_ylim(0, 475)
    axs[2].set_ylabel(r"$\dot x$ (s$^{-1}$)"); axs[2].set_ylim(1e-13, 1e11)
    axs[2].set_yticks([1e-12, 1e-6, 1e0, 1e6])
    axs[3].set_xscale("log"); axs[3].set_xlim(0.1, 1e4); axs[3].set_xticks([1e-1, 1e1, 1e3])
    axs[3].set_xlabel(r"time $t$ ($\mu$s)"); axs[3].set_ylabel(r"state $x(t)$"); axs[3].set_ylim(0.06, 1.08)
    axs[3].axhline(0.3, color=MUTE, dashes=(1, 2), lw=.6, zorder=1)
    for tt, key in zip(np.asarray(D["event_t_0p3"], dtype=float), ('isolated', 'resistor', '1t1r')):
        dot(axs[3], tt * 1e6, 0.3, STY[key][0], ms=4.0)
    axs[3].legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=2.4, fontsize=PS.FS["small"])
    for a, l in zip(axs, "bcde"):
        PS.panel_tag(a, l)
    fig.canvas.draw(); pos = slot.get_position()
    print('slot', round(pos.x0, 3), round(pos.y0, 3), round(pos.width, 3), round(pos.height, 3))
    fig.savefig(HERE / "loaded_routes_v5.pdf", dpi=400)
    fig.savefig(HERE / "loaded_routes_v5.png", dpi=220)
    plt.close(fig)
    print('event order check', D["event_t_0p3"])


# ------------------------------------------------------------------ operational settling
def settling():
    a = np.load(SETTLE / "panel_a_rate_profiles.npz", allow_pickle=False)
    s = np.load(SETTLE / "panel_cde_control_sweeps.npz", allow_pickle=False)
    f = np.load(SETTLE / "panel_f_observation_scan.npz", allow_pickle=False)
    R, G = np.load(MAPS / "s2r.npz"), np.load(MAPS / "s2g.npz")
    eps = float(a["eps_f_nominal"])
    fig, axs = plt.subplots(1, 3, figsize=(PS.W2_IN, 2.4), layout="constrained")
    ax = axs[0]; style_axes(ax)
    xi = ISO["x"]; ri = np.abs(ISO["mechanism_0_rate"]); oi = (xi > 0) & (xi < 1)
    curve(ax, xi[oi], ri[oi], 'isolated')
    x = a["profile_x"]; ok = (x > 0) & (x < 1)
    for key, k2 in (("resistor", "resistor"), ("transistor", "1t1r")):
        curve(ax, x[ok], a[f"{key}_profile_rate"][ok], k2)
    ax.axhspan(1e-12, eps, color=AMBER, alpha=.07, lw=0, zorder=0)
    ax.axhline(eps, color=AMBER, lw=.9, zorder=3)
    for key, k2, xyt, ha in (("resistor", "resistor", None, "left"), ("transistor", "1t1r", None, "right")):
        xs = float(f[f"{key}_nominal_x_s"])
        dot(ax, xs, eps, STY[k2][0])
        txt = (xs + 0.04, eps * 1e5) if key == "resistor" else (0.40, eps * 1e-3)
        ax.annotate(rf"$x_{{\mathrm{{s}}}}$ = {xs:.3f}", (xs, eps), xytext=txt, ha=ha, va="center",
                    color=STY[k2][0], fontsize=PS.FS["small"],
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=.5))
    ax.text(0.02, eps * 3, r"$\epsilon_{\mathrm{f}} = 10^{-3}$ s$^{-1}$", ha="left", va="bottom", color=AMBER,
            fontsize=PS.FS["small"])
    ax.set(yscale="log", xlim=(0, 1), ylim=(1e-12, 1e11), xlabel=r"state $x$",
           ylabel=r"$F_{\theta}(x)$ (s$^{-1}$)")
    ax.set_yticks([1e-12, 1e-6, 1e0, 1e6])
    ax.legend(loc="lower left", handlelength=2.4, fontsize=PS.FS["small"])
    lo, hi = -9.0, 6.0
    norm = colors.Normalize(lo, hi)
    for ax, M, fam, xl, logx, nom in [(axs[1], R, "resistance", r"$R_{\mathrm{s}}$ (k$\Omega$)", True, 5.0),
                                      (axs[2], G, "gate", r"$V_{\mathrm{g}}$ (V)", False, 0.6)]:
        par = M["par"] * (1e-3 if logx else 1.0)
        Z = np.log10(np.where(M["rate"] > 0, M["rate"], np.nan))
        m = ax.pcolormesh(par, M["x"], np.clip(Z, lo, hi), cmap=RATE_CMAP, norm=norm, shading="gouraud",
                          rasterized=True, zorder=0)
        cs = ax.contour(par, M["x"], Z, levels=[-6, 0, 3], colors=['white'], linewidths=.45, alpha=.8)
        ax.clabel(cs, fmt={lv: r"$10^{%d}$" % lv for lv in (-6, 0, 3)}, fontsize=PS.FS["small"], inline=True,
                  inline_spacing=2, colors='white')
        ax.contour(par, M["x"], Z, levels=[np.log10(eps)], colors=[AMBER], linewidths=2.6, alpha=.85)
        ctl = s[f"{fam}_control"] * (1e-3 if logx else 1.0)
        col = BLUE if fam == "resistance" else VIOLET
        for j, lab, lw, dash in [(0, "1 ms", .8, (2, 1.5)), (1, "10 ms", 1.5, None), (2, "100 ms", .8, (5, 2))]:
            k = dict(color=INK, lw=lw, label=lab, zorder=4)
            if dash:
                k['dashes'] = dash
            else:
                k['path_effects'] = [pe.SimpleLineShadow(offset=(.8, -.8), shadow_color='white', alpha=.6, rho=1),
                                     pe.Normal()]
            ax.plot(ctl, s[f"{fam}_{j}_state"], **k)
        ax.axvline(nom, color=col, lw=.9, dashes=(2, 2), zorder=3)
        if logx:
            ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 50]); ax.set_xticklabels(["1", "5", "10", "50"])
        ax.set(xlabel=xl, ylim=(0, 1), xlim=(par[0], par[-1]))
    axs[1].set_ylabel(r"state $x$, $x_{\mathrm{s}}$")
    axs[2].set_yticklabels([])
    leg = axs[2].legend(loc="upper left", handlelength=2.4, frameon=True, framealpha=.9, facecolor='white',
                        edgecolor="none", fontsize=PS.FS["small"])
    leg.set_zorder(10)
    cb = fig.colorbar(m, ax=[axs[1], axs[2]], fraction=.05, pad=.02, aspect=26)
    cb.outline.set_visible(False)
    ks = list(range(-9, 7, 3)); cb.set_ticks(ks); cb.set_ticklabels([r"$10^{%d}$" % k for k in ks])
    cb.ax.tick_params(labelsize=PS.FS["tick"], length=2, width=.5)
    cb.set_label(r"$F_{\theta}$ (s$^{-1}$)", fontsize=PS.FS["label"], labelpad=2)
    for ax_, l in zip(axs, "abc"):
        PS.panel_tag(ax_, l)
    fig.savefig(HERE / "operational_settling_v5.pdf", dpi=400)
    fig.savefig(HERE / "operational_settling_v5.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    loaded_routes()
    settling()
    print("ok")
