"""Lead maps folded into existing figures (page-neutral variant), style v3.

settling  : operational_settling_v4.pdf with (a) unchanged and (b), (c) now Part I-style maps of the loaded rate over
            (R_s, x) and (V_g, x), with the eps_f contour and the x_s curves of the three observation intervals
pulse     : pulse_maps_v4.pdf with a new (a) map of the 1T1R write rate over (V_g, x) carrying the programming
            sequences; old (a), (b), (c) become (b), (c), (d)
b5        : fig_b5_maps_v4.pdf with a new (a) drift map over (1/T, x_n); old (a), (b) become (b), (c)
Writes leadmaps/out/*.pdf with the original file names.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
SIMS = Path(_REPO + "/sims")
sys.path.insert(0, str(SIMS / "figures" / "style"))
import partii_style as PS  # noqa: E402

PS.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE / "data"
OUT = HERE / "out"
SETTLE = SIMS / "data/s2s4/s2b/primary/fig/FIG-S2-SETTLE"
MAPS3 = SIMS / "data/s2s4/s3/primary/fig/FIG-S3-MAPS"
S3ARR = SIMS / "data/s2s4/s3/primary/arrays"
RB2 = SIMS / "data/b5/rb2/primary"
RB6P = SIMS / "data/b5/rb6p/primary"
TAUS = [(0, "1 ms", 0.8, (2, 1.5)), (1, "10 ms", 1.4, None), (2, "100 ms", 0.8, (5, 2))]


def line(ax, x, y, dash, lw=None, color=None, **kw):
    k = dict(color=color or PS.INK, lw=lw or PS.LW["data"]) | kw
    if dash:
        k["dashes"] = dash
    return ax.plot(x, y, **k)


def tag(ax, x, y, text, color=None, **kw):
    k = dict(fontsize=PS.FS["small"], color=color or PS.INK, ha="left", va="center", zorder=9,
             bbox=dict(boxstyle="round,pad=0.12", fc=PS.WHITE, ec="none", alpha=0.85))
    k.update(kw)
    ax.text(x, y, text, **k)


def speedmap(ax, P, X, Z, lo, hi, levels):
    m = ax.pcolormesh(P, X, np.clip(Z, lo, hi), cmap=PS.CMAP_SPEED, norm=Normalize(lo, hi), shading="gouraud",
                      rasterized=True, zorder=0)
    cs = ax.contour(P, X, Z, levels=levels, colors=[PS.WHITE], linewidths=0.45, alpha=0.75, linestyles="solid")
    ax.clabel(cs, fmt={lv: r"$10^{%d}$" % lv for lv in levels}, fontsize=PS.FS["small"], inline=True,
              inline_spacing=2, colors=PS.WHITE)
    return m


def cbar(fig, m, axs, label, lo, hi, step, **kw):
    cb = fig.colorbar(m, ax=axs, fraction=0.05, pad=0.02, aspect=26, **kw)
    cb.outline.set_visible(False)
    ks = list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1, step))
    cb.set_ticks(ks)
    cb.set_ticklabels([r"$10^{%d}$" % k for k in ks])
    cb.ax.tick_params(labelsize=PS.FS["tick"], length=2, width=0.5)
    cb.set_label(label, fontsize=PS.FS["label"], labelpad=2)
    return cb


# ------------------------------------------------------------------------------------------------ S2
def settling():
    a = np.load(SETTLE / "panel_a_rate_profiles.npz", allow_pickle=False)
    s = np.load(SETTLE / "panel_cde_control_sweeps.npz", allow_pickle=False)
    f = np.load(SETTLE / "panel_f_observation_scan.npz", allow_pickle=False)
    R, G = np.load(D / "s2r.npz"), np.load(D / "s2g.npz")
    eps = float(a["eps_f_nominal"])
    fig, axs = plt.subplots(1, 3, figsize=(PS.W2_IN, 2.4), layout="constrained")
    ax = axs[0]
    x = a["profile_x"]; ok = (x > 0) & (x < 1)
    for key, lab, dash in [("resistor", r"$R_{\mathrm{s}}$", None), ("transistor", "1T1R", (5, 2))]:
        line(ax, x[ok], a[f"{key}_profile_rate"][ok], dash, label=lab)
        xs = float(f[f"{key}_nominal_x_s"])
        ax.plot(xs, eps, "o", ms=4, mfc=PS.WHITE, mec=PS.INK, mew=1.0, zorder=5)
        ax.annotate(rf"$x_{{\mathrm{{s}}}}$ = {xs:.3f}", (xs, eps),
                    xytext=(xs + 0.04, eps * 1e3) if key == "resistor" else (0.40, eps * 1e-3),
                    ha="left" if key == "resistor" else "right", va="center",
                    arrowprops=dict(arrowstyle="-", color=PS.GRAY, lw=PS.LW["leader"]), color=PS.INK)
    ax.axhline(eps, color=PS.AMBER, lw=PS.LW["thin"])
    ax.text(0.02, eps * 0.3, r"$\epsilon_{\mathrm{f}} = 10^{-3}$ s$^{-1}$", ha="left", va="top", color=PS.GRAY)
    ax.set(yscale="log", xlim=(0, 1), ylim=(1e-12, 1e5), xlabel=r"state $x$", ylabel=r"$F_{\theta}(x)$ (s$^{-1}$)")
    ax.set_yticks([1e-12, 1e-7, 1e-2, 1e3])
    ax.legend(loc="lower left", handlelength=2.4)
    lo, hi = -9.0, 6.0
    for ax, M, fam, xl, logx, nom in [(axs[1], R, "resistance", r"$R_{\mathrm{s}}$ (k$\Omega$)", True, 5.0),
                                      (axs[2], G, "gate", r"$V_{\mathrm{g}}$ (V)", False, 0.6)]:
        par = M["par"] * (1e-3 if logx else 1.0)
        Z = np.log10(np.where(M["rate"] > 0, M["rate"], np.nan))
        m = speedmap(ax, par, M["x"], Z, lo, hi, levels=[-6, 0, 3])
        ax.contour(par, M["x"], Z, levels=[np.log10(eps)], colors=[PS.AMBER], linewidths=2.6, alpha=0.9)
        ctl = s[f"{fam}_control"] * (1e-3 if logx else 1.0)
        for j, lab, lw, dash in TAUS:
            line(ax, ctl, s[f"{fam}_{j}_state"], dash, lw=lw, label=lab)
        ax.axvline(nom, color=PS.INK, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
        if logx:
            ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 50]); ax.set_xticklabels(["1", "5", "10", "50"])
        ax.set(xlabel=xl, ylim=(0, 1), xlim=(par[0], par[-1]))
    axs[1].set_ylabel(r"state $x$, $x_{\mathrm{s}}$")
    axs[2].set_yticklabels([])
    leg = axs[2].legend(loc="upper left", handlelength=2.4, frameon=True, framealpha=0.9, facecolor=PS.WHITE,
                        edgecolor="none")
    leg.set_zorder(10)
    cbar(fig, m, [axs[1], axs[2]], r"$F_{\theta}$ (s$^{-1}$)", lo, hi, 3)
    for ax_, l in zip(axs, "abc"):
        PS.panel_tag(ax_, l)
    fig.savefig(OUT / "operational_settling_v4.pdf", dpi=300)
    fig.savefig(OUT / "operational_settling_v4.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ S3
def s3_map(ax, fig):
    M = np.load(D / "s3.npz")
    lo, hi = -2.0, 6.0
    m = speedmap(ax, M["par"], M["x"], np.log10(M["rate"]), lo, hi, levels=[0, 2, 4])
    for key, dash, lab in (("st_0.10", None, "stepped"), ("id_0.10", PS.DASH["second"], "identical")):
        a = np.load(S3ARR / f"ctrl_{key}_DOP853.npz")
        xb, xa, vg = a["x_before"], a["x_after_write"], a["vg_write"]
        px, py = [], []
        for k in range(len(vg)):
            px += [vg[k], vg[k]]; py += [xb[k], xa[k]]
        line(ax, px, py, dash, lw=1.0)
        ax.plot(vg, xa, "o", ms=2.2, mfc=PS.WHITE, mec=PS.INK, mew=0.6, ls="none")
    ax.axhline(float(M["x_target"]), color=PS.TEAL, lw=PS.LW["guide"], dashes=PS.DASH["guide"])
    tag(ax, 0.612, 0.362, "$x$ = 0.35", color=PS.TEAL_T)
    tag(ax, 0.497, 0.075, "stepped")
    tag(ax, 0.603, 0.075, "identical")
    ax.set_xlim(M["par"][0], M["par"][-1]); ax.set_ylim(M["x"][0], M["x"][-1])
    ax.set_xlabel(r"write gate voltage $V_{\mathrm{g}}$ (V)"); ax.set_ylabel("state $x$")
    cb = inset_cbar(ax, m, r"$g_{\theta}$ (s$^{-1}$)", [-2, 0, 2, 4, 6], [0.05, 0.68, 0.40, 0.03])
    return cb


def pulse():
    a = np.load(MAPS3 / "panel_a_clock.npz", allow_pickle=False)
    b = np.load(MAPS3 / "panel_b_map.npz", allow_pickle=False)
    c = np.load(MAPS3 / "panel_c_sensitivity.npz", allow_pickle=False)
    fig = plt.figure(figsize=(PS.W2_IN, 3.0), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 0.95, 1.1])
    am = fig.add_subplot(gs[:, 0]); s3_map(am, fig); PS.panel_tag(am, "a")
    aa = fig.add_subplot(gs[:, 1])
    xm, xf, xc = float(a["x_m"]), float(a["x_f"]), float(b["x_c"])
    aa.semilogy(a["clock_x"], a["clock_t_s"] * 1e6, color=PS.INK, lw=PS.LW["data"])
    aa.axhline(float(a["tau_budget_s"]) * 1e6, color=PS.TEAL, dashes=(5, 2), lw=PS.LW["thin"])
    aa.axvline(xf, color=PS.TEAL, dashes=(1, 2), lw=PS.LW["thin"])
    aa.axvline(xm, color=PS.ROSE, dashes=(4, 1.5, 1, 1.5), lw=PS.LW["thin"])
    aa.plot(xf, float(a["tau_budget_s"]) * 1e6, "o", ms=4, color=PS.TEAL, mec=PS.WHITE, mew=0.6, zorder=5)
    PS.note(aa, rf"5 $\mu$s budget, $x_{{\mathrm{{f}}}}$ = {xf:.4f}", (xf, 5), xytext=(0.235, 60), ha="left", color=PS.TEAL)
    PS.note(aa, "loaded-rate maximum", (xm, 0.3), xytext=(0.235, 0.03), ha="left", color=PS.ROSE)
    aa.set(xlim=(0.2, 0.38), ylim=(1e-2, 1e4), xlabel=r"arrival state $x$", ylabel=r"travel time from $x$ = 0.2 ($\mu$s)")
    aa.set_yticks([1e-2, 1e0, 1e2, 1e4])
    PS.panel_tag(aa, "b")
    ab = fig.add_subplot(gs[0, 2]); ac = fig.add_subplot(gs[1, 2], sharex=ab)
    x0 = b["initial_states"]
    ab.plot([0.06, 0.5], [0.06, 0.5], color=PS.GHOST, lw=PS.LW["ref"], solid_capstyle="butt")
    ab.plot(x0, b["final_states"], color=PS.INK, lw=PS.LW["data"])
    ab.plot(float(b["example_x0"]), float(b["example_x_f"]), "o", ms=4, color=PS.TEAL, mec=PS.WHITE, mew=0.6, zorder=5)
    PS.note(ab, rf"0.2 $\rightarrow$ {float(b['example_x_f']):.4f}", (0.2, float(b["example_x_f"])), xytext=(0.30, 0.17), ha="left",
            color=PS.TEAL)
    ab.set(ylabel=r"post-write state $\Phi_{\theta}^{\tau}(x)$", ylim=(0.05, 0.52))
    ac.semilogy(c["initial_states"], c["map_derivative"], color=PS.INK, lw=PS.LW["data"])
    ac.axhline(1.0, color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"])
    ac.plot(xc, 1.0, "o", ms=4, color=PS.TEAL, mec=PS.WHITE, mew=0.6, zorder=5)
    PS.note(ac, rf"unit sensitivity, $x$ = {xc:.4f}", (xc, 1.0), xytext=(0.30, 4), ha="left", color=PS.TEAL)
    ac.text(0.065, 0.06, "expansion", color=PS.ROSE); ac.text(0.36, 0.06, "contraction", color=PS.TEAL)
    ac.set(xlabel=r"initial state $x$", ylabel=r"$d\Phi_{\theta}^{\tau}/dx$", xlim=(0.06, 0.5), ylim=(0.04, 30))
    for a_ in (ab, ac):
        a_.axvline(xc, color=PS.TEAL, dashes=(5, 2), lw=PS.LW["thin"], zorder=0)
        a_.axvline(xm, color=PS.ROSE, dashes=(4, 1.5, 1, 1.5), lw=PS.LW["thin"], zorder=0)
    PS.shared_x([ab, ac])
    PS.panel_tag(ab, "c"); PS.panel_tag(ac, "d")
    fig.savefig(OUT / "pulse_maps_v4.pdf", dpi=300); fig.savefig(OUT / "pulse_maps_v4.png", dpi=150)
    plt.close(fig)




# ------------------------------------------------------------------------------------------------ B5
def b5_map(ax, fig):
    M = np.load(D / "b5.npz")
    summ = json.load(open(RB2 / "summary.json"))
    lo, hi = -5.0, 0.0
    dr = M["drift"]
    m = speedmap(ax, M["par"], M["x"], np.log10(np.abs(dr) + 1e-300), lo, hi, levels=[-4, -2, -1])
    ax.contour(M["par"], M["x"], dr, levels=[0.0], colors=[PS.TEAL], linewidths=1.4)
    for T in ("0.002", "0.01", "0.05"):
        f = 1.0 / float(T)
        ax.axvline(f, color=PS.INK, lw=PS.LW["guide"], dashes=PS.DASH["guide"])
        PS.eq_marker(ax, f, summ["per_T"][T]["w_star_root"], "stable")
    tag(ax, 200, 0.50, r"$x^{*}$", color=PS.TEAL_T)
    for f0, w0, up in ((14, 0.62, False), (330, 0.22, True)):
        ax.annotate("", xy=(f0, w0 + (0.09 if up else -0.09)), xytext=(f0, w0),
                    arrowprops=dict(arrowstyle="-|>", color=PS.WHITE, lw=1.0, mutation_scale=7))
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200, 500])
    ax.set_xticklabels(["10", "20", "50", "100", "200", "500"])
    ax.set_xlabel("input rate $1/T$ (Hz)"); ax.set_ylabel(r"state before a write, $x_n$")
    ax.set_ylim(0.1, 1.0)
    return inset_cbar(ax, m, r"drift per period $|P_T(x_n)-x_n|$", [-5, -3, -1], [0.06, 0.86, 0.42, 0.03], backdrop=True)


def inset_cbar(ax, m, label, ticks, rect, backdrop=False):
    if backdrop:
        from matplotlib.patches import FancyBboxPatch
        x0, y0, w, h = rect
        ax.add_patch(FancyBboxPatch((x0 - 0.03, y0 - 0.10), w + 0.08, h + 0.20, boxstyle="round,pad=0.0,rounding_size=0.02",
                                    transform=ax.transAxes, fc=PS.WHITE, ec="none", alpha=0.9, zorder=8))
    cax = ax.inset_axes(rect)
    cax.set_zorder(9)
    cb = ax.figure.colorbar(m, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.set_ticklabels([r"$10^{%d}$" % k for k in ticks])
    cb.ax.tick_params(labelsize=PS.FS["small"], length=2, width=0.5, pad=1, colors=PS.INK)
    cb.ax.set_title(label, fontsize=PS.FS["small"], pad=2, loc="left", color=PS.INK)
    return cb


if __name__ == "__main__":
    for k in sys.argv[1:]:
        globals()[k]()
        print("ok", k)
