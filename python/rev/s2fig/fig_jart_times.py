"""Supplementary S1, isolated JART device: SET and RESET trajectories and arrival times (13 Dec 2026, scratch).
Data-only redraw of panels (c) to (f) of the former isolated-device figure from the stored arrays of PartII_sims
(data/s2s4/s2b/primary/fig/FIG-S2-DYN). No simulation is run here."""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from matplotlib import ticker
HERE = Path(__file__).resolve().parent
SIMS = Path(_REPO + "/sims")
sys.path.insert(0, str(SIMS / "figures" / "style"))
import partii_style as PS  # noqa: E402
D = SIMS / "data" / "s2s4" / "s2b" / "primary" / "fig" / "FIG-S2-DYN"
STY = ["-", "--", "-."]; DUR = {1e-3: "1 ms", 0.1: "0.1 s", 10.0: "10 s"}

def main():
    PS.apply()
    import matplotlib.pyplot as plt
    Dc, Dd, De, Df = (np.load(D / (k + ".npz"), allow_pickle=False) for k in ("panel_c_set_trajectories", "panel_d_reset_trajectories", "panel_e_set_arrival", "panel_f_reset_arrival"))
    fam = [PS.INK, PS.TEAL, PS.AMBER]; fig = plt.figure(figsize=(PS.W2_IN, 3.9)); gs = fig.add_gridspec(2, 2)
    ac = fig.add_subplot(gs[0, 0]); ad = fig.add_subplot(gs[1, 0], sharex=ac); ae = fig.add_subplot(gs[0, 1]); af = fig.add_subplot(gs[1, 1])
    for ax, Dx, pol, tgt, lab in [(ac, Dc, "set", 0.9, "a"), (ad, Dd, "reset", 0.1, "b")]:
        for j, (V, c, st) in enumerate(zip(Dx[f"{pol}_voltages_V"], fam, STY)):
            t, x = Dx[f"{pol}_{j}_t_s"], Dx[f"{pol}_{j}_x"]
            ax.semilogx(t[1:], x[1:], color=c, ls=st, lw=PS.LW["data"], label=f"{V:+g} V".replace("-", "\u2212")); ax.plot(t[-1], x[-1], "o", ms=3.6, color=c, mec=PS.WHITE, mew=0.4)
        ax.axhline(tgt, color=PS.MUTE, dashes=(1, 2), lw=0.7)
        ax.set(ylabel=r"State $x$", ylim=(0.045, 0.955), xlim=(1e-9, 10), yticks=[0.1, 0.5, 0.9]); ax.legend(loc="center left", ncol=1, handlelength=1.6)
        ax.xaxis.set_major_locator(ticker.FixedLocator([1e-9, 1e-6, 1e-3, 1])); PS.panel_tag(ax, lab)
    PS.shared_x([ac, ad]); ad.set_xlabel(r"Elapsed time $t$ (s)")
    for ax, Dx, pol, akey, tg, lab in [(ae, De, "set", "amplitude_V", (0.5, 0.7, 0.9), "c"), (af, Df, "reset", "amplitude_magnitude_V", (0.5, 0.3, 0.1), "d")]:
        a = Dx[akey]
        for target, c, st in zip(tg, fam, STY):
            ax.semilogy(a, Dx["t_target_" + f"{target:g}".replace(".", "p") + "_s"], color=c, ls=st, lw=PS.LW["data"], label=rf"$x_f$ = {target:g}")
        aeff = Dx["a_eff_V"] if pol == "set" else Dx["a_eff_magnitude_V"]
        for av, dur in zip(aeff, Dx["a_eff_tau_s"]):
            av, dur = float(av), float(dur); ax.axhline(dur, color=PS.MUTE, dashes=(1, 2), lw=0.65); ax.plot(av, dur, "o", color=PS.ROSE, ms=3.5, mec=PS.WHITE, mew=0.4, zorder=5)
            right = av > 1.1; ax.annotate(f"{av:.3f} V", xy=(av, dur), xytext=(-4, 4) if right else (4, 4), ha="right" if right else "left", textcoords="offset points", color=PS.ROSE)
            ax.text(0.98, (np.log10(dur) + 8) / 12, DUR[dur], transform=ax.transAxes, ha="right", va="bottom", color=PS.GRAY)
        ax.set(xlabel=r"Device voltage $v_m$ (V)" if pol == "set" else r"Magnitude of the device voltage $|v_m|$ (V)", ylabel=r"Arrival time $t_f$ (s)", xlim=(float(a[0]), float(a[-1])), ylim=(1e-8, 1e4))
        ax.yaxis.set_major_locator(ticker.FixedLocator([1e-8, 1e-4, 1, 1e4])); ax.legend(loc="lower left", ncol=3, handlelength=1.7, columnspacing=0.65); PS.panel_tag(ax, lab)
    print("LINT:", PS.lint_figure(fig)); fig.savefig(HERE / "fig_s2_jart_times_v1.pdf"); fig.savefig(HERE / "fig_s2_jart_times_v1.png", dpi=140)

if __name__ == "__main__":
    main()
