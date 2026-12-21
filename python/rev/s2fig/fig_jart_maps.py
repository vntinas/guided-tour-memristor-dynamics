"""Section 2, isolated JART device under a voltage input: dynamic route map, dynamics map, memristance profiles and
memristance map, in the layout of the Part I model figures and the Part II style (13 Dec 2026, scratch).
Algebraic evaluation of the model functions f(v_m, x) and i_m(v_m, x) of PartII_sims (read-only import). No time integration."""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIMS = _REPO + "/sims"
sys.path.insert(0, SIMS + "/models/primary"); sys.path.insert(0, SIMS + "/figures/style")
from partii_models import jart  # noqa: E402
import partii_style as PS  # noqa: E402

def main():
    PS.apply()
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm, LogNorm
    from matplotlib import ticker
    x = np.linspace(0, 1, 401); v = np.linspace(-1.2, 0.7, 760); VV, XX = np.meshgrid(v, x)
    F = np.array(jart.f(VV, XX, check=False), float); M = VV / np.array(jart.i_m(VV, XX), float)
    fig = plt.figure(figsize=(PS.W2_IN, 4.7)); gs = fig.add_gridspec(2, 2)
    # (a) dynamic route map
    a = fig.add_subplot(gs[0, 0]); xs = np.linspace(0.002, 0.998, 500)
    sets = ((0.45, 0.55, 0.70), PS.ramp("set", 3, hi=62, lo=30) if hasattr(PS, "ramp") else [PS.TEAL] * 3)
    rsts = ((-0.8, -1.0, -1.2), PS.ramp("reset", 3, hi=62, lo=30) if hasattr(PS, "ramp") else [PS.ROSE] * 3)
    for (vs, cols) in (sets, rsts):
        for vv, c in zip(vs, cols):
            y = np.array(jart.f(np.full_like(xs, vv), xs, check=False), float); a.plot(xs, y, color=c, lw=PS.LW["data"])
            a.annotate(("%+.2f V" % vv).replace("-", "\u2212"), xy=(xs[-1], y[-1]), xytext=(4, 0), textcoords="offset points", ha="left", va="center", color=c, annotation_clip=False)
    a.axhline(0, color=PS.INK, lw=PS.LW["zero"]); a.set_yscale("symlog", linthresh=1e-3, linscale=0.6)
    a.set(xlabel=r"State $x$", ylabel=r"State velocity $\dot{x}$ (s$^{-1}$)", xlim=(0, 1), ylim=(-3e11, 3e11))
    a.yaxis.set_major_locator(ticker.FixedLocator([-1e9, -1e3, 0, 1e3, 1e9])); a.minorticks_off(); PS.panel_tag(a, "a")
    # (b) dynamics map
    b = fig.add_subplot(gs[0, 1]); L = 1e10
    pm = b.pcolormesh(v, x, F, cmap=PS.CMAP_SIGNED.reversed(), norm=SymLogNorm(linthresh=1e-9, linscale=0.5, vmin=-L, vmax=L, base=10), shading="nearest", rasterized=True)
    lev = [1e-6, 1e0, 1e6]
    # The RESET side (v_m < 0) has a negative state velocity, so its contours carry a minus sign.
    # The labels are placed inside the axes, so that the 10^-6 labels are not cut at the frame.
    spots = {"": [(0.17, 0.70), (0.37, 0.83), (0.55, 0.70)], "-": [(-0.35, 0.70), (-0.74, 0.83), (-1.03, 0.30)]}
    for side, col, sgn in ((VV > 0.02, PS.INK, ""), (VV < -0.02, PS.INK, "-")):
        cs = b.contour(v, x, np.where(side, np.abs(F), np.nan), levels=lev, colors=[col], linewidths=0.6)
        b.clabel(cs, fmt=lambda q, sgn=sgn: r"$%s10^{%d}$" % (sgn, round(np.log10(q))), fontsize=6.5, inline_spacing=2, manual=spots[sgn])
    b.axvline(0, color=PS.INK, lw=PS.LW["zero"])
    b.set(xlabel=r"Device voltage $v_m$ (V)", ylabel=r"State $x$", xlim=(-1.2, 0.7), ylim=(0, 1))
    cb = fig.colorbar(pm, ax=b, pad=0.02, ticks=[-1e9, -1e3, -1e-3, 0, 1e-3, 1e3, 1e9]); cb.set_label(r"State velocity $\dot{x}$ (s$^{-1}$)"); cb.outline.set_visible(False)
    cb.ax.set_yticklabels([r"$-10^{9}$", r"$-10^{3}$", r"$-10^{-3}$", "0", r"$10^{-3}$", r"$10^{3}$", r"$10^{9}$"]); PS.panel_tag(b, "b")
    # (c) memristance profiles
    c = fig.add_subplot(gs[1, 0]); vq = np.linspace(-1.2, 0.7, 380)
    for xq, col, ls in ((0.0, PS.INK, "-"), (0.1, PS.SLATE, "-"), (0.5, PS.TEAL, "-"), (0.9, PS.AMBER, "-")):
        m = vq / np.array(jart.i_m(vq, np.full_like(vq, xq)), float); c.semilogy(vq, m / 1e3, color=col, lw=PS.LW["data"], ls=ls)
        c.annotate(r"$x=%g$" % xq, xy=(vq[-1], m[-1] / 1e3), xytext=(3, 0), textcoords="offset points", ha="left", va="center", color=col, annotation_clip=False)
    c.set(xlabel=r"Device voltage $v_m$ (V)", ylabel=r"Memristance (k$\Omega$)", xlim=(-1.2, 0.7), ylim=(1, 200)); PS.panel_tag(c, "c")
    # (d) memristance map
    d = fig.add_subplot(gs[1, 1]); pm2 = d.pcolormesh(v, x, M / 1e3, cmap=PS.CMAP_SPEED, norm=LogNorm(vmin=1.5, vmax=120), shading="nearest", rasterized=True)
    cs = d.contour(v, x, M / 1e3, levels=[2, 3, 5, 10, 20, 50], colors=[PS.WHITE], linewidths=0.6); d.clabel(cs, fmt="%g", fontsize=6.5, inline_spacing=2)
    d.set(xlabel=r"Device voltage $v_m$ (V)", ylabel=r"State $x$", xlim=(-1.2, 0.7), ylim=(0, 1))
    cb2 = fig.colorbar(pm2, ax=d, pad=0.02, ticks=[2, 5, 10, 20, 50, 100]); cb2.ax.set_yticklabels(["2", "5", "10", "20", "50", "100"]); cb2.set_label(r"Memristance (k$\Omega$)"); cb2.outline.set_visible(False)
    PS.panel_tag(d, "d")
    print("LINT:", PS.lint_figure(fig)); fig.savefig(HERE / "fig_s2_jart_maps_v2.pdf"); fig.savefig(HERE / "fig_s2_jart_maps_v2.png", dpi=140)
    print("M range kOhm", np.nanmin(M) / 1e3, np.nanmax(M) / 1e3, "F range", np.nanmin(F), np.nanmax(F))

if __name__ == "__main__":
    main()
