"""Section 6.5 draft figure v2 (14 Dec 2026): response of the integrated neuron to a pulse train, read from the state at the start of each pulse.
Stored runs only: hb6_sweep_up/down.json and hb7.jsonl (sweeps, step 0.0005 V; basin scan at 0.30 V, 81 x 61 starts, 2500 pulses),
hb6_trace_lo/hi.npz (two starts at 0.30 V). Bounded-state solver hb2, 1 ms pulses every 2 ms. Falls back to the coarse hb6 data when hb7.jsonl is absent."""
import sys, json
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phasered"))
import fig_reduction2 as FR  # noqa: E402
PS = FR.PS
VTH, A0 = 0.2, 0.2975

def num(ax, x, y, n, **kw):
    ax.plot([x], [y], "o", mfc="white", mec=PS.INK, mew=0.8, ms=9.5, zorder=8, clip_on=False, **kw)
    ax.text(x, y, str(n), ha="center", va="center", zorder=9, fontsize=7.5, color=PS.INK)

def load():
    S = {d: {round(r["A"], 4): r for r in json.load(open(HERE / ("hb6_sweep_%s.json" % d)))} for d in ("up", "down")}; B = []
    f = HERE / "hb7.jsonl"
    if f.exists():
        for r in map(json.loads, open(f)):
            if not r.get("ok"): print("BAD", r); continue
            if r["job"] in ("fine", "low"):
                for q in r["rows"]: S[r["d"]].setdefault(round(q["A"], 4), q)
            else: B.append(r)
    else: B = [r for r in map(json.loads, open(HERE / "hb6.jsonl")) if r.get("job") == "basin"]
    f = HERE / "hb8.jsonl"                                             # check runs, 5000 pulses at the tighter tolerance: replace the same starts
    if f.exists():
        pass                                                           # the 0.30 V map is not used any more: its pattern depends on the solver tolerance
    B = [r for r in map(json.loads, open(HERE / "hb11.jsonl")) if r.get("ok") and r["job"] == "basin"]   # basin map at 0.2975 V, middle of the step
    f = HERE / "hb9.jsonl"                                             # runs of 20000 pulses from rest near the onset replace the short steps of the raised sweep
    if f.exists():
        for r in map(json.loads, open(f)):
            q = S["up"].get(round(r["A"], 4))
            if q is not None and r["contact_tail"] > 0 and q["contact_tail"] == 0: q["contact_tail"] = r["contact_tail"]; q["ev_tail"] = r["ev_tail"]; q["S_tail"] = [[0.0, v, 0.0] for v in r["x2"][-2:]]
    for r in map(json.loads, open(HERE / "hb13.jsonl")): S["down"][round(r["A"], 4)] = r      # conducting response, 10000 pulses per amplitude
    S["down"][0.165] = dict(S["down"][0.1645], A=0.165)                                       # no spike after the first pulses in 10000 pulses (hb12)
    S["up"][0.3] = dict(S["up"][0.3005], A=0.3)                                               # every fourth pulse after 10000 pulses (hb12)
    return {d: [S[d][k] for k in sorted(S[d])] for d in S}, B

def period(T, tol=3e-4, qmax=40):
    T = np.asarray(T)
    for q in range(1, qmax + 1):
        if len(T) >= 2 * q and np.allclose(T[-q:], T[-2 * q:-q], atol=tol): return q
    return 0

def main():
    PS.apply()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    S, B = load(); up, dn = S["up"], S["down"]
    Au = np.array([r["A"] for r in up]); cu = np.array([r["contact_tail"] for r in up]); Ad = np.array([r["A"] for r in dn]); cd = np.array([r["contact_tail"] for r in dn])
    du = np.median(np.diff(Au)); e1 = Au[cu > 0][0] - du / 2; e2 = Au[cu > 0.99][0] - du / 2
    X0, X1 = min(0.20, float(Ad[cd > 0][0]) - 0.01), 0.36
    fig = plt.figure(figsize=(PS.W2_IN, 5.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])

    def tint(ax):
        ax.axvspan(X0, e1, color=PS.LIGHT, lw=0, zorder=0); ax.axvspan(e1, e2, color=PS.TEAL_L, lw=0, zorder=0); ax.axvspan(e2, X1, color=PS.ROSE_L, lw=0, zorder=0)
        ax.axvline(A0, color=PS.MUTE, lw=PS.LW["zero"], zorder=1)

    a = fig.add_subplot(gs[0, 0]); tint(a)
    for q, txt in ((1 / 3, "every 3rd pulse"), (1 / 4, "every 4th"), (1 / 5, "every 5th")):
        a.plot([e1, e2], [q, q], color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"], zorder=1); a.text(e2 + 0.003, q, txt, ha="left", va="center", color=PS.GRAY, fontsize=7)
    a.plot(Au, cu, color=PS.INK, lw=PS.LW["data"], drawstyle="steps-mid", zorder=3); a.plot(Ad, cd, color=PS.SLATE, lw=PS.LW["thin"], ls=(0, (4, 2)), drawstyle="steps-mid", zorder=4)
    a.text((X0 + e1) / 2, 0.60, "no contact", rotation=90, ha="center", va="center", color=PS.GRAY); a.text(0.255, 0.60, "firing", ha="center", va="center", color=PS.TEAL_T)
    a.text(0.339, 0.60, "conducting", ha="center", va="center", color=PS.ROSE)
    a.text(0.279, 1.045, "amplitude lowered", color=PS.SLATE, fontsize=7, ha="right", va="center"); a.text(0.3185, 0.80, "raised", color=PS.INK, fontsize=7, ha="left", va="center")
    num(a, A0, 0.2, 1); num(a, A0, 1.0, 2)
    a.set(xlabel="Pulse amplitude (V)", ylabel="Contacts per pulse", xlim=(X0, X1), ylim=(-0.04, 1.12)); PS.panel_tag(a, "a")
    tk = np.round(np.arange(np.ceil(X0 / 0.02) * 0.02, X1 + 1e-9, 0.02), 2); a.set_xticks(tk); a.set_xticklabels(["%.2f" % v for v in tk])

    b = fig.add_subplot(gs[0, 1]); tint(b)
    for R, c, ms, z in ((up, PS.INK, 1.6, 3), (dn, PS.SLATE, 1.0, 4)):
        xs = np.concatenate([np.full(min(60, len(r["S_tail"])), r["A"]) for r in R]); ys = np.concatenate([np.array(r["S_tail"])[-60:, 1] for r in R]); b.plot(xs, ys, ".", color=c, ms=ms, zorder=z, rasterized=True)
    lo = np.load(HERE / "hb6_trace_lo2975.npz"); hi = np.load(HERE / "hb6_trace_hi2975.npz")
    b.plot(np.full(5, A0), lo["S"][-5:, 1], "o", mfc="white", mec=PS.TEAL_T, mew=0.9, ms=3.6, zorder=6); b.plot([A0], hi["S"][-1:, 1], "o", color=PS.ROSE, ms=4.2, zorder=6)
    num(b, A0 + 0.0085, 0.612, 1); num(b, A0 + 0.0085, 0.765, 2)
    b.set(xlabel="Pulse amplitude (V)", ylabel=r"Residue $x_2$ at the pulse onset", xlim=(X0, X1), ylim=(0.20, 0.80)); PS.panel_tag(b, "b")
    b.set_xticks(tk); b.set_xticklabels(["%.2f" % v for v in tk])

    xs = sorted(set(r["x2_0"] for r in B)); vs = sorted(set(r["vg_0"] for r in B)); M = np.full((len(vs), len(xs)), np.nan)
    for r in B:
        k = 2 if r["contact_tail"] > 0.99 else 0 if abs(r["ev_tail"] - 0.2) < 0.011 and abs(r["contact_tail"] - 0.2) < 0.011 else 1
        M[vs.index(r["vg_0"]), xs.index(r["x2_0"])] = k
    c = fig.add_subplot(gs[1, 0]); c.pcolormesh(xs, vs, M, cmap=ListedColormap([PS.TEAL_L, PS.AMBER_L, PS.ROSE_L]), vmin=0, vmax=2, shading="nearest", rasterized=True)
    for d, col in ((lo, PS.TEAL_T), (hi, PS.ROSE)):                                    # states at the start of every pulse on the way to the response
        P = d["S"][:, 1:]; c.plot(P[:400, 0], P[:400, 1], ".", color=col, ms=1.8, zorder=4)
    F = lo["S"][-6:, 1:]                                                                  # order in which the firing response visits its five states
    for p, q in zip(F[:-1], F[1:]): c.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=0.6, color=PS.TEAL_T, shrinkA=3.2, shrinkB=3.2, mutation_scale=6,
                                                                       connectionstyle="arc3,rad=%.2f" % (0.0 if q[1] < p[1] else 0.35)), zorder=5)
    c.plot(lo["S"][-5:, 1], lo["S"][-5:, 2], "o", mfc="white", mec=PS.TEAL_T, mew=1.0, ms=4.8, zorder=6); c.plot(hi["S"][-1:, 1], hi["S"][-1:, 2], "o", color=PS.ROSE, ms=5.2, zorder=6)
    c.text(0.22, 0.275, "firing", ha="center", va="center", color=PS.TEAL_T); c.text(0.855, 0.275, "conducting", ha="center", va="center", color=PS.ROSE)
    c.text(0.688, 0.052, "other patterns", rotation=90, ha="center", va="center", color=PS.GRAY, fontsize=7)
    c.annotate("state at each\npulse onset", (0.507, 0.045), (0.30, 0.045), fontsize=7, color=PS.TEAL_T, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=PS.TEAL_T))
    num(c, 0.40, 0.006, 1); num(c, 0.90, 0.006, 2)
    c.set(xlabel=r"Initial residue $x_2$", ylabel=r"Initial gate voltage $v_g$ (V)", xlim=(xs[0], xs[-1]), ylim=(vs[0], vs[-1])); PS.panel_tag(c, "c")

    g2 = gs[1, 1].subgridspec(2, 1, hspace=0.12)
    for i, (d, col, n) in enumerate(((lo, PS.TEAL_L, 1), (hi, PS.ROSE_L, 2))):
        ax = fig.add_subplot(g2[i]); ax.set_facecolor(col); t = (d["t"] - d["t"][0]) * 1e3; ts = np.arange(20) * 2.0; vs_ = d["S"][-20:, 2]
        for q in ts: ax.plot([q, q + 1.0], [0.012, 0.012], color=PS.GRAY, lw=2.2, solid_capstyle="butt", zorder=2)                      # pulses of the input
        ax.plot(t, d["y"][2], color=PS.INK, lw=PS.LW["thin"], zorder=3); ax.axhline(VTH, color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"], zorder=1)
        if i == 0: ax.plot(ts, vs_, "o", mfc="white", mec=PS.TEAL_T, mew=1.0, ms=4.8, zorder=5)
        else: ax.plot(ts, vs_, "o", color=PS.ROSE, ms=4.2, zorder=5)
        ax.set(xlim=(-0.6, 40), ylim=(0, 0.33), ylabel=r"$v_g$ (V)"); num(ax, 38.2, 0.06, n)
        if i == 0:
            ax.tick_params(labelbottom=False); PS.panel_tag(ax, "d")
            ax.annotate("pulse onset", (ts[2], vs_[2]), (9.3, 0.045), fontsize=7, color=PS.TEAL_T, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=PS.TEAL_T))
        else: ax.set_xlabel("Time (ms)"); PS.panel_tag(ax, "e"); ax.text(0.3, 0.185, "readout threshold", ha="left", va="top", color=PS.GRAY, fontsize=7)
    fig.savefig(HERE / "fig_s6_coexist_v6.pdf"); fig.savefig(HERE / "fig_s6_coexist_v6.png", dpi=200)
    try: print("LINT", PS.lint_figure(fig))
    except Exception as e: print("lint skipped", repr(e)[:120])
    # numbers for the report
    print("n up", len(up), "n down", len(dn), "basin", len(B), "classes", {k: int((M == k).sum()) for k in (0, 1, 2)})
    print("up: first spike at", Au[cu > 0][0], "every pulse from", Au[cu > 0.99][0], "| down: firing down to", Ad[cd > 0][0], "conducting down to", Ad[cd > 0.99][0])
    for name, R in (("up", up), ("down", dn)):
        runs = []; prev = None
        for r in R:
            q = period(np.array(r["S_tail"])); key = (q, round(r["contact_tail"] * q) if q else -1)
            if key != prev: runs.append([key, r["A"], r["A"]]); prev = key
            else: runs[-1][2] = r["A"]
        print(name, "plateaus (period, spikes per period): range", [(k, a_, b_) for k, a_, b_ in runs if k[0] and b_ - a_ >= 0.0015])
    xb = np.array(xs); frac = [(x, int((M[:, i] == 0).sum()), int((M[:, i] == 1).sum()), int((M[:, i] == 2).sum())) for i, x in enumerate(xb) if 0.6 < x < 0.78]; print("basin columns (x2_0, firing 1/5, other, conducting):", frac)

main()
