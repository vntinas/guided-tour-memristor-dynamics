"""Supplement S2 figures, v6 (6 Dec 2026): necessary panels only, no in-panel titles or notes.

s3_travel_time_v6.pdf   fig:s3_travel        travel time from x=0.2, markers only, explanations in the caption
s3_stepped_v6.pdf       fig:s3_stepped       one panel, no panel tag, no in-panel name
s3_pulse_family_v6.pdf  fig:s3_pulse_family  2x2: pulse maps and sensitivity (state-in-time panels dropped,
                                             Fig. 6(b) of the main text already shows them)
Plotting only, data as render_s3_v5.py, render_prog_v5.py and render_s3_family.py.
"""
import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import render_folded as RF
from render_folded import PS, plt, MAPS3, OUT, SIMS

PROG = SIMS / "data/s2s4/s3/primary/fig/FIG-S3-PROG"
X0 = [("0.06", "o", None), ("0.10", "s", (5, 2)), ("0.14", "^", (3, 1.5, 1, 1.5))]


def travel():
    a = np.load(MAPS3 / "panel_a_clock.npz", allow_pickle=False)
    xm, xf, tb = float(a["x_m"]), float(a["x_f"]), float(a["tau_budget_s"]) * 1e6
    fig, aa = plt.subplots(figsize=(PS.W1_IN, 2.2), layout="constrained")
    aa.semilogy(a["clock_x"], a["clock_t_s"] * 1e6, color=PS.INK, lw=PS.LW["data"])
    aa.axhline(tb, color=PS.TEAL, dashes=(5, 2), lw=PS.LW["thin"])
    aa.axvline(xf, color=PS.TEAL, dashes=(1, 2), lw=PS.LW["thin"])
    aa.axvline(xm, color=PS.ROSE, dashes=(4, 1.5, 1, 1.5), lw=PS.LW["thin"])
    aa.plot(xf, tb, "o", ms=4, color=PS.TEAL, mec=PS.WHITE, mew=0.6, zorder=5)
    aa.set(xlim=(0.2, 0.38), ylim=(1e-2, 1e4), xlabel=r"arrival state $x$",
           ylabel=r"travel time from $x$ = 0.2 ($\mu$s)")
    aa.set_yticks([1e-2, 1e0, 1e2, 1e4])
    fig.savefig(OUT / "s3_travel_time_v6.pdf", dpi=300); fig.savefig(OUT / "s3_travel_time_v6.png", dpi=150)
    plt.close(fig)


def stepped():
    d = np.load(PROG / "panel_b_stepped.npz", allow_pickle=False)
    fig, ax = plt.subplots(figsize=(PS.W1_IN, 1.9), layout="constrained")
    lo, hi = d["band_A"] * 1e6
    target = float(d["target_A"]) * 1e6
    ax.axhspan(lo, hi, color=PS.TEAL_L, zorder=0)
    ax.axhline(target, color=PS.TEAL, dashes=(1, 2), lw=PS.LW["thin"], zorder=1)
    for x0, mk, dash in X0:
        n, y = d[f"n_x0_{x0}"], d[f"y_A_x0_{x0}"] * 1e6
        kw = dict(color=PS.INK, lw=PS.LW["data"], marker=mk, ms=3, mfc=PS.WHITE, mec=PS.INK, markevery=4)
        if dash:
            kw["dashes"] = dash
        ax.plot(n, y, label=rf"$x_0$ = {x0}", **kw)
        ax.plot(n[-1], y[-1], marker=mk, ms=4.5, mfc=PS.INK, mec=PS.INK, ls="none", zorder=6)
    ax.set(xlim=(0, 30), xlabel=r"write count $n$", ylabel=r"read current $y_n$ ($\mu$A)", ylim=(2, 27), yticks=[4, 12, 20])
    ax.legend(loc="center right", handlelength=2.6, bbox_to_anchor=(1.0, 0.45))
    fig.savefig(OUT / "s3_stepped_v6.pdf", dpi=300); fig.savefig(OUT / "s3_stepped_v6.png", dpi=150)
    plt.close(fig)


def family():
    D = np.load(RF.HERE / "data/s3_family.npz")
    xg = D["xg"]
    cols = [PS.AMBER, PS.TEAL, PS.INK]
    rows = [[("vg_0.55_5", r"$V_g$ = 0.55 V"), ("vg_0.60_5", r"$V_g$ = 0.60 V"), ("vg_0.65_5", r"$V_g$ = 0.65 V")],
            [("tau_0.60_1", r"$\tau$ = 1 $\mu$s"), ("tau_0.60_5", r"$\tau$ = 5 $\mu$s"), ("tau_0.60_20", r"$\tau$ = 20 $\mu$s")]]
    fig, axs = plt.subplots(2, 2, figsize=(PS.W2_IN, 4.2), layout="constrained")
    tags = iter("abcd")
    for r, cases in enumerate(rows):
        ab, ac = axs[r]
        for (key, lab), col in zip(cases, cols):
            ab.plot(xg, D[f"{key}|phi"], color=col, lw=PS.LW["data"], label=lab)
            ac.semilogy(xg, D[f"{key}|eta"], color=col, lw=PS.LW["data"])
        ab.plot([0.06, 0.5], [0.06, 0.5], color=PS.GHOST, lw=PS.LW["ref"], solid_capstyle="butt", zorder=0)
        ac.axhline(1.0, color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"])
        ac.axhspan(1.0, 60, color=PS.ROSE, alpha=0.06, lw=0, zorder=0)
        ac.axhspan(0.01, 1.0, color=PS.TEAL, alpha=0.06, lw=0, zorder=0)
        ab.set(xlabel=r"initial state $x$", ylabel=r"state after the pulse", xlim=(0.06, 0.5), ylim=(0.05, 0.52))
        ac.set(xlabel=r"initial state $x$", ylabel=r"sensitivity $d\Phi_{\theta}^{\tau}/dx$", xlim=(0.06, 0.5), ylim=(0.01, 60))
        ab.legend(loc="lower right", handlelength=1.6)
        for a_ in (ab, ac):
            PS.panel_tag(a_, next(tags))
    fig.savefig(OUT / "s3_pulse_family_v6.pdf", dpi=300); fig.savefig(OUT / "s3_pulse_family_v6.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    travel(); stepped(); family()
    print("ok", OUT)
