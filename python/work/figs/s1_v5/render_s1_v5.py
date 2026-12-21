"""Supplement S1 figures in the v5 visual language of Fig. 4 and Fig. 5 (6 Dec 2026).

jart_device_physics_v5.pdf    fig:s2_jart_physics   (from render_fig_s2_phys.py, id tag dropped, inset in N_d)
loaded_routes_app_v5.pdf      fig:a_loaded_time
compliance_v5.pdf             fig:s2_compliance
operational_settling_app_v5   fig:a_settling
Data are read only from PartII_sims (FIG-S2-PHYS, FIG-S2-LOAD, FIG-S2-COMP, FIG-S2-SETTLE). Plotting only.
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
from matplotlib import ticker, patheffects as pe  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = SIMS / "data/s2s4/s2a/primary/fig"
SET = SIMS / "data/s2s4/s2b/primary/fig/FIG-S2-SETTLE"

INK, TEAL, BLUE, VIOLET, GRAY, MUTE = '#14213D', '#0E7C7B', '#3D669B', '#7663A5', '#758092', '#A3ACB9'
VIOLET_L, VIOLET_D = '#9C8FC9', '#3F3270'
FACE = '#FCFDFE'
STY = {'isolated': (TEAL, None, 'isolated'),
       'resistor': (BLUE, (5, 2), r'$R_{\mathrm{s}}=5\,\mathrm{k}\Omega$'),
       'transistor': (VIOLET, (3, 1.5, 1, 1.5), '1T1R')}
shadow = [pe.SimpleLineShadow(offset=(0.9, -0.9), shadow_color='#0b1530', alpha=.20, rho=1), pe.Normal()]


def style_axes(ax):
    ax.set_facecolor(FACE)
    ax.grid(axis='y', color='#DEE4EA', lw=.45, alpha=.7, zorder=0)


def line(ax, x, y, col, dash=None, lw=1.5, **kw):
    k = dict(color=col, lw=lw, path_effects=shadow, zorder=4) | kw
    if dash:
        k['dashes'] = dash
    return ax.plot(x, y, **k)


def state_ticks(ax):
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches=None)
    plt.close(fig)
    print('wrote', name)


# ------------------------------------------------------------------ physics (S1a)
def physics():
    D = FIG / "FIG-S2-PHYS"
    A, N, B, C, T, E = (np.load(D / f"{k}.npz", allow_pickle=False) for k in (
        "panel_a_read_resistance", "panel_a_inset_concentration", "panel_b_iv",
        "panel_c_field", "panel_d_temperature", "panel_e_rate"))
    fig = plt.figure(figsize=(PS.W2_IN, 5.5))
    gs = fig.add_gridspec(1, 2)
    left = gs[0, 0].subgridspec(2, 1, height_ratios=[1.25, 1])
    right = gs[0, 1].subgridspec(3, 1)
    ar = fig.add_subplot(left[0]); ai = fig.add_subplot(left[1])
    ae = fig.add_subplot(right[0]); at = fig.add_subplot(right[1], sharex=ae); af = fig.add_subplot(right[2], sharex=ae)
    for a in (ar, ai, ae, at, af):
        style_axes(a)
    x = A["x"]
    rp, rn = A["R_read_plus_0p1V_ohm"] / 1e3, A["R_read_minus_0p1V_ohm"] / 1e3
    ar.fill_between(x, rp, rn, color=PS.TEAL_L, lw=0, zorder=1)
    line(ar, x, rp, TEAL)
    line(ar, x, rn, PS.ROSE, PS.DASH["second"])
    ar.set_yscale('log')
    ar.set(xlabel=r"state $x$", ylabel=r"$R_{\mathrm{r}}$ (k$\Omega$)", ylim=(1, 230))
    ar.yaxis.set_major_locator(ticker.FixedLocator([1, 10, 100]))
    ar.yaxis.set_major_formatter(ticker.FixedFormatter(["1", "10", "100"]))
    state_ticks(ar)
    PS.note(ar, r"$v_{\mathrm{r}}$ = +0.1 V", (0.08, float(np.interp(0.08, x, rp))), xytext=(0.14, 45), ha="left", color=TEAL)
    PS.note(ar, r"$v_{\mathrm{r}}$ = −0.1 V", (0.20, float(np.interp(0.20, x, rn))), xytext=(0.03, 8), ha="left", color=PS.ROSE)
    PS.note(ar, f"{rp[0]:.1f} / {rn[0]:.1f}", (0, rp[0]), xytext=(0.07, 190), ha="left")
    PS.note(ar, f"{rp[-1]:.2f} / {rn[-1]:.2f}", (1, rp[-1]), xytext=(0.66, 3.2), ha="left")
    ar.text(0.005, 0.03, "HRS", transform=ar.transAxes, color=GRAY)
    ar.text(0.995, 0.03, "LRS", transform=ar.transAxes, color=GRAY, ha="right")
    an = ar.inset_axes([0.56, 0.50, 0.40, 0.36])
    an.semilogy(N["x"], N["N_m3"], color=INK, lw=PS.LW["thin"])
    an.plot([0, 1], [N["N_m3"][0], N["N_m3"][-1]], "o", color=INK, ms=2.4, clip_on=False)
    an.set(xlim=(0, 1), ylim=(5e23, 5e27), xticks=[0, 1], yticks=[1e24, 1e27])
    an.set_xticklabels(["0", "1"])
    an.yaxis.set_minor_locator(ticker.NullLocator())
    an.set_xlabel(r"$x$", labelpad=0); an.set_ylabel(r"$N_d$ (m$^{-3}$)", labelpad=1)
    for s in an.spines.values():
        s.set_visible(True); s.set_color(MUTE); s.set_linewidth(PS.LW["spine"])
    PS.panel_tag(ar, "a")

    v = B["voltage_V"]
    ai.axvspan(-1.2, 0, color=PS.ROSE_L, alpha=.35, lw=0, zorder=0)
    ai.axvspan(0, 0.7, color=PS.TEAL_L, alpha=.35, lw=0, zorder=0)
    cols = PS.ramp("ord", len(B["states"]))
    styles = [None, (5, 2), (3, 1.5, 1, 1.5), (1.2, 1.2), (7, 1.5)]
    for j, (s, c, st) in enumerate(zip(B["states"], cols, styles)):
        line(ai, v, B["current_A"][j] * 1e3, c, st, label=rf"$x$ = {s:g}")
    PS.zero_lines(ai)
    ai.set(xlabel=r"device voltage $v_{\mathrm{m}}$ (V)", ylabel=r"$i_{\mathrm{m}}$ (mA)", xlim=(-1.2, 0.7), ylim=(-0.76, 0.51))
    ai.legend(loc="upper left", ncol=2, columnspacing=1.0)
    PS.panel_tag(ai, "b")

    xi = E["x_interior"]
    rows = [("SET, +0.7 V", TEAL, None, C["absE_set_0p7V_Vpm"], T["T_set_0p7V_K"], E["abs_rate_set_0p7V_per_s"], E["peak_set"]),
            ("RESET, −1 V", PS.ROSE, PS.DASH["second"], C["absE_reset_m1p0V_Vpm"], T["T_reset_m1p0V_K"],
             E["abs_rate_reset_m1p0V_per_s"], E["peak_reset"])]
    for lab, c, dash, Ef, Tf, rf, pk in rows:
        line(ae, x, Ef / 1e6, c, dash, label=lab)
        line(at, x, Tf, c, dash)
        line(af, xi, rf, c, dash)
        xp = float(pk[0])
        for ax in (ae, at, af):
            ax.axvline(xp, color=c, lw=PS.LW["thin"] * 0.7, dashes=(2, 3), zorder=1)
        for ax, yv in ((ae, float(np.interp(xp, x, Ef)) / 1e6), (at, float(np.interp(xp, x, Tf))), (af, float(pk[1]))):
            ax.plot(xp, yv, "o", ms=3.6, mfc='white', mec=c, mew=1.1, zorder=6)
    ae.set_yscale('log'); af.set_yscale('log')
    ae.set(ylabel=r"$|E|$ (MV m$^{-1}$)", ylim=(18, 2000))
    ae.yaxis.set_major_locator(ticker.FixedLocator([1e2, 1e3]))
    ae.legend(loc="upper right")
    at.set(ylabel=r"$T$ (K)", ylim=(220, 1810))
    at.set_yticks([293, 800, 1400])
    at.axhline(float(T["T0_K"]), color=MUTE, dashes=(1, 2), lw=PS.LW["thin"])
    at.text(0.97, 0.075, r"$T_0$ = 293 K", ha="right", transform=at.transAxes, color=GRAY)
    af.set(xlabel=r"state $x$", ylabel=r"$|\dot{x}|$ (s$^{-1}$)", ylim=(1e-6, 1e11))
    af.yaxis.set_major_locator(ticker.FixedLocator([1e-6, 1e-2, 1e2, 1e6, 1e10]))
    af.text(float(E['peak_set'][0]) + 0.03, 3e10, rf"$x$ = {float(E['peak_set'][0]):.3f}", color=TEAL)
    af.text(float(E['peak_reset'][0]) + 0.03, 1e2, rf"$x$ = {float(E['peak_reset'][0]):.3f}", color=PS.ROSE)
    state_ticks(af)
    PS.shared_x([ae, at, af])
    for ax, l in zip((ae, at, af), "cde"):
        PS.panel_tag(ax, l)
    save(fig, "jart_device_physics_v5.pdf")


# ------------------------------------------------------------------ loaded time traces (S1b)
def loaded_time():
    D = np.load(FIG / "FIG-S2-LOAD" / "panel_def_traces.npz", allow_pickle=False)
    fig, axs = plt.subplots(1, 2, figsize=(PS.W2_IN, 2.45))
    for a in axs:
        style_axes(a)
    for key in ('isolated', 'resistor', 'transistor'):
        col, dash, lab = STY[key]
        t, ok = D[f"{key}_t"], D[f"{key}_t"] > 0
        line(axs[0], t[ok] * 1e6, D[f"{key}_trace_voltage"][ok], col, dash, label=lab)
        line(axs[1], t[ok] * 1e6, D[f"{key}_trace_current"][ok] * 1e6, col, dash)
    for a in axs:
        a.set_xscale('log'); a.set_xlim(1e-1, 1e4)
        a.set_xlabel(r"time $t$ ($\mu$s)")
    axs[0].set(ylabel=r"device voltage $v_{\mathrm{m}}$ (V)", ylim=(0, 0.78))
    axs[1].set(ylabel=r"device current $i_{\mathrm{m}}$ ($\mu$A)", ylim=(0, 470))
    axs[0].legend(loc="lower left")
    PS.panel_tag(axs[0], "a"); PS.panel_tag(axs[1], "b")
    fig.tight_layout()
    save(fig, "loaded_routes_app_v5.pdf")


# ------------------------------------------------------------------ gate control (S1c)
def compliance():
    D = FIG / "FIG-S2-COMP"
    A = np.load(D / "panel_abc_routes.npz", allow_pickle=False)
    T = np.load(D / "panel_d_trajectories.npz", allow_pickle=False)
    vgs = [0.5, 0.6, 0.8]
    cols = {0.5: VIOLET_L, 0.6: VIOLET, 0.8: VIOLET_D}
    dash = {0.5: (1.2, 1.2), 0.6: (3, 1.5, 1, 1.5), 0.8: None}
    fig = plt.figure(figsize=(PS.W2_IN, 4.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1], hspace=0.08, wspace=0.28)
    ai = fig.add_subplot(gs[0, 0]); av = fig.add_subplot(gs[1, 0], sharex=ai); ar = fig.add_subplot(gs[2, 0], sharex=ai)
    ad = fig.add_subplot(gs[:, 1])
    for a in (ai, av, ar, ad):
        style_axes(a)
    x = A["x"]; inside = (x > 0) & (x < 1)
    for k, vg in enumerate(vgs):
        tag = f"Vg{vg}"
        c, d = cols[vg], dash[vg]
        lab = rf"$V_g$ = {vg} V"
        line(ai, x, A[f"i_{tag}_A"] * 1e6, c, d, label=lab)
        line(av, x, A[f"vm_{tag}_V"], c, d)
        line(ar, x[inside], A[f"rate_{tag}_per_s"][inside], c, d)
        ai.axhline(A["I_sat_levels_A"][k] * 1e6, color=c, lw=.7, dashes=(1, 2), zorder=2)
        j = int(A["onset_grid_index"][k])
        if j >= 0:
            for ax, y in ((ai, A[f"i_{tag}_A"][j] * 1e6), (av, A[f"vm_{tag}_V"][j]), (ar, A[f"rate_{tag}_per_s"][j])):
                ax.plot(x[j], y, 's', ms=4, mfc='white', mec=c, mew=1.1, zorder=6)
        t, xs = T[f"t_{tag}_s"], T[f"x_{tag}"]
        ok = t > 0
        line(ad, t[ok] * 1e6, xs[ok], c, d)
        ad.plot(t[ok][-1] * 1e6, xs[ok][-1], 'o', ms=4, mfc='white', mec=c, mew=1.1, zorder=6, clip_on=False)
        ad.text(1.3e4, xs[ok][-1], f"{float(T['end_states'][k]):.3f}", color=c, va='center')
    ai.set(ylabel=r"$i_{\mathrm{m}}$ ($\mu$A)", ylim=(0, 150))
    av.set(ylabel=r"$v_{\mathrm{m}}$ (V)", ylim=(0, 0.72))
    ar.set_yscale('log')
    ar.set(ylabel=r"$\dot{x}$ (s$^{-1}$)", xlabel=r"state $x$", ylim=(1e-13, 1e7))
    ar.yaxis.set_major_locator(ticker.FixedLocator([1e-12, 1e-8, 1e-4, 1, 1e4]))
    state_ticks(ar)
    PS.shared_x([ai, av, ar])
    ai.legend(loc='upper left')
    ad.set_xscale('log'); ad.set(xlim=(1e-1, 1e4), ylim=(0.08, 0.65), xlabel=r"time $t$ ($\mu$s)", ylabel=r"state $x$")
    for a, l in zip((ai, av, ar, ad), "abcd"):
        PS.panel_tag(a, l)
    save(fig, "compliance_v5.pdf")


# ------------------------------------------------------------------ settling detail (S1d)
def settling():
    W = np.load(SET / "panel_b_window_increments.npz", allow_pickle=False)
    S = np.load(SET / "panel_cde_control_sweeps.npz", allow_pickle=False)
    F = np.load(SET / "panel_f_observation_scan.npz", allow_pickle=False)
    taus = S["tau_s"]
    tdash = {0: (1.2, 1.2), 1: None, 2: (5, 2)}
    tlab = {0: "1 ms", 1: "10 ms", 2: "100 ms"}
    tlw = {0: 1.1, 1: 1.6, 2: 1.1}
    fig = plt.figure(figsize=(PS.W2_IN, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.38)
    top = gs[0].subgridspec(1, 3, wspace=0.32)
    bot = gs[1].subgridspec(2, 2, wspace=0.25, hspace=0.08, width_ratios=[1, 1.35])
    aa, ab, ac = (fig.add_subplot(top[k]) for k in range(3))
    ad1 = fig.add_subplot(bot[0, 0]); ad2 = fig.add_subplot(bot[1, 0], sharex=ad1)
    ae1 = fig.add_subplot(bot[0, 1]); ae2 = fig.add_subplot(bot[1, 1], sharex=ae1)
    for a in (aa, ab, ac, ad1, ad2, ae1, ae2):
        style_axes(a)
    # (a) window increments
    f = W["window_fraction"]
    for key, nm in (('resistor', 'resistor'), ('transistor', 'transistor')):
        col, dsh, lab = STY[key]
        line(aa, f, W[f"{nm}_qualified_window_change_over_delta_x"], col, dsh, label=f"{lab}, from $x_s$")
        line(aa, f, W[f"{nm}_earlier_window_change_over_delta_x"], col, dsh, lw=0.9, alpha=.55,
             label=f"{lab}, from $x_s-0.01$")
    aa.axhline(1, color=GRAY, lw=.8, dashes=(1, 2))
    aa.set(xlim=(0, 1), ylim=(0, 2.6), xlabel=r"elapsed time / $\tau_{\mathrm{obs}}$", ylabel=r"$\Delta x/\delta_x$")
    aa.legend(loc="upper left", fontsize=PS.SIZES.get("small", 7) if hasattr(PS, 'SIZES') else 7)
    # (b),(c) access time over tau
    for k in range(3):
        line(ab, S["resistance_control"] / 1e3, S[f"resistance_{k}_arrival_over_tau"], BLUE, tdash[k], lw=tlw[k], label=tlab[k])
        line(ac, S["gate_control"], S[f"gate_{k}_arrival_over_tau"], VIOLET, tdash[k], lw=tlw[k], label=tlab[k])
        line(ad1, S["aspect_control"], S[f"aspect_{k}_state"], VIOLET, tdash[k], lw=tlw[k])
        line(ad2, S["aspect_control"], S[f"aspect_{k}_arrival_over_tau"], VIOLET, tdash[k], lw=tlw[k])
    ab.set_xscale('log'); ab.set(xlim=(1, 50), xlabel=r"$R_{\mathrm{s}}$ (k$\Omega$)", ylabel=r"$t_s/\tau_{\mathrm{obs}}$", ylim=(0, None))
    ab.set_xticks([1, 10, 50]); ab.set_xticklabels(["1", "10", "50"])
    ac.set(xlim=(0.2, 1.0), xlabel=r"$V_g$ (V)", ylabel=r"$t_s/\tau_{\mathrm{obs}}$", ylim=(0, None))
    ac.legend(loc="upper left", title=r"$\tau_{\mathrm{obs}}$")
    ad1.set_xscale('log')
    ad1.set(ylabel=r"$x_s$")
    ad2.set(xlabel=r"$\rho=(W/L)/(W/L)_0$", ylabel=r"$t_s/\tau_{\mathrm{obs}}$")
    ad2.set_xticks([0.25, 1, 4]); ad2.set_xticklabels(["0.25", "1", "4"])
    # (e) observation scan
    tau = F["observation_scan"] * 1e3
    for key in ('resistor', 'transistor'):
        col, dsh, lab = STY[key]
        line(ae1, tau, F[f"{key}_scan_state"], col, dsh, label=lab)
        line(ae2, tau, F[f"{key}_scan_arrival_time"], col, dsh)
        ae1.plot(10, float(F[f"{key}_nominal_x_s"]), 'o', ms=4, mfc='white', mec=col, mew=1.1, zorder=6)
        ae2.plot(10, float(F[f"{key}_nominal_t_s"]), 'o', ms=4, mfc='white', mec=col, mew=1.1, zorder=6)
    ae2.plot(tau, tau / 1e3, color=GRAY, lw=.8, dashes=(1, 2))
    ae2.text(1.15, 2.2e-3, r"$t_s=\tau_{\mathrm{obs}}$", color=GRAY)
    ae1.set_xscale('log'); ae2.set_yscale('log')
    ae1.set(xlim=(1, 100), ylabel=r"$x_s$", ylim=(0.38, 0.7))
    ae2.set(xlabel=r"$\tau_{\mathrm{obs}}$ (ms)", ylabel=r"$t_s$ (s)", ylim=(1e-3, 1e3))
    ae2.set_xticks([1, 10, 100]); ae2.set_xticklabels(["1", "10", "100"])
    ae1.legend(loc="upper left", ncol=2)
    for a, xv in ((ab, 5), (ac, 0.6), (ad1, 1), (ad2, 1), (ae1, 10), (ae2, 10)):
        a.axvline(xv, color=MUTE, lw=.7, dashes=(1, 2), zorder=1)
    for a in (ad1, ae1):
        plt.setp(a.get_xticklabels(), visible=False)
    for a, l in zip((aa, ab, ac, ad1, ae1), "abcde"):
        PS.panel_tag(a, l)
    save(fig, "operational_settling_app_v5.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ['physics', 'loaded_time', 'compliance', 'settling']
    for w in which:
        globals()[w]()
