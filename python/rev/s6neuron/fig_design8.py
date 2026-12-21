"""Section 6, design map v2 for reading (11 Dec 2026): one map with named regions and one example trace per region.
Map: algebra of eig.py. Traces: four single runs of the printed model (resistance floored at Ron)."""
import sys, json
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phasered"))
import fig_reduction2 as FR  # noqa: E402
PS = FR.PS
from nmodel import P, run  # noqa: E402

PTS = [("1", "4", 1e9, 0.03), ("2", "2", 1e9, 0.15), ("3", "3", 1e9, 0.7), ("4", "1", 60e6, 0.06)]

def traces():
    f = HERE / "design_traces6.npz"
    if f.exists(): return np.load(f)
    out = dict(np.load(HERE / "design_traces.npz"))
    for tag, Rc, V in [("4", 1e9, 0.03)]:
        p = dict(P["T7"], Rc=Rc)
        starts = [("a", (0, 0, 0))] + ([("b", (0.2, 0.79, 0.98 * V))] if tag == "1" else [])
        for s_, y0 in starts:
            s = run(p, V, 1.2, y0=y0, max_step=5e-4); out["t" + tag + s_] = s.t; out["v" + tag + s_] = s.y[2]; out["x" + tag + s_] = s.y[0] + s.y[1]
            print(tag, s_, "end vg %.4f x %.4f" % (s.y[2, -1], s.y[0, -1] + s.y[1, -1]), "vg range last 0.2 s", s.y[2][s.t > 1.0].min(), s.y[2][s.t > 1.0].max())
    np.savez(f, **out); return np.load(f)

def main(variant):
    PS.apply()
    import matplotlib.pyplot as plt
    M = json.load(open(HERE / "eig_maps.json"))["Rc"]; D = traces()
    v = np.array([r["val"] / 1e6 for r in M]); up = np.array([r["folds"][0] if r["folds"] else np.nan for r in M])
    lo = np.array([r["folds"][-1] if len(r["folds"]) > 1 else np.nan for r in M]); hp = np.array([r.get("hopf", np.nan) for r in M]); ok = np.isfinite(hp) & np.isfinite(lo) & (v <= 5000)
    fig = plt.figure(figsize=(PS.W2_IN, 3.9)); gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1])
    a = fig.add_subplot(gs[:, 0]); X0, X1 = 0.004, 2.0
    a.fill_betweenx(v[ok], X0, np.minimum(up, hp)[ok], color=PS.LIGHT, lw=0)
    a.fill_betweenx(v[ok], up[ok], hp[ok], where=hp[ok] > up[ok], color=PS.TEAL_L, lw=0)
    a.fill_betweenx(v[ok], hp[ok], up[ok], where=hp[ok] < up[ok], color=PS.AMBER_L, lw=0)
    a.fill_betweenx(v[ok], np.maximum(up, hp)[ok], X1, color=PS.ROSE_L, lw=0)
    a.plot(up[ok], v[ok], color=PS.INK, lw=PS.LW["data"]); a.plot(hp[ok], v[ok], color=PS.ROSE, lw=PS.LW["data"])
    a.set_xscale("log"); a.set_yscale("log"); a.set(xlim=(X0, X1), ylim=(v[ok].min(), 5000), xlabel=r"Constant input $V_{\mathrm{in}}$ (V)", ylabel=r"Control resistance $R_c$ (M$\Omega$)")
    for txt, xy in (("open channel", (0.018, 2200)), ("oscillation", (0.22, 1900)), ("conducting", (0.7, 80)), ("open channel\nor conducting", (0.04, 22))):
        a.text(*xy, txt, ha="center", va="center", color=PS.INK)
    a.text(0.118, 42, "saddle-node bifurcation", rotation=90, ha="left", va="center", color=PS.INK); a.text(0.0125, 36, "Hopf bifurcation", rotation=33, ha="center", va="bottom", color=PS.ROSE)
    for lab, tag, Rc, V in PTS:
        a.plot(V, Rc / 1e6, "o", ms=9, mfc=PS.WHITE, mec=PS.INK, mew=0.8); a.text(V, Rc / 1e6, lab, ha="center", va="center", color=PS.INK, fontsize=PS.SIZES["tick"] if "tick" in PS.SIZES else 7)
    PS.panel_tag(a, "a")
    axs = []
    for k, (lab, tag, Rc, V) in enumerate(PTS):
        b = fig.add_subplot(gs[k, 1]); axs.append(b)
        fillc = (PS.LIGHT, PS.TEAL_L, PS.ROSE_L, PS.AMBER_L)[k]; linec = PS.INK
        if variant == "A": b.set_facecolor(fillc)
        b.plot(D["t" + tag + "a"], D["v" + tag + "a"] * 1e3, color=linec, lw=PS.LW["thin"])
        if tag == "1": b.plot(D["t1b"], D["v1b"] * 1e3, color=linec, lw=PS.LW["thin"], ls=(0, (4, 2)))
        b.set_xlim(0, 1.2)
        if lab in "14": b.set_ylim(-5, 62)
        if lab == "3": b.set_ylim(0, 760)
        b.set_ylabel(r"$v_g$ (mV)"); PS.panel_tag(b, "bcde"[k])
        b.text(1.0, 1.02, "point " + lab, transform=b.transAxes, ha="right", va="bottom", color=PS.GRAY)
    axs[-1].set_xlabel("Time (s)"); PS.shared_x(axs); fig.align_ylabels(axs)
    print("LINT:", PS.lint_figure(fig)); fig.savefig(HERE / ("fig_s6_design_v8.pdf")); fig.savefig(HERE / ("fig_s6_design_v8.png"), dpi=140)

if __name__ == "__main__":
    main("A")
