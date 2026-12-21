"""Section 6 figures of the revision (20 Dec 2026). Plotting of stored runs (s6neuron/, 10 to 16 Dec) and of the own calculations of 20 Dec
(review/verify/s6_*.npz, s6_branch.npz). Args: spike input slow pulses"""
import sys, json
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
SP = Path(__file__).resolve().parents[2]; HERE = SP / "s6neuron"; VF = SP / "review" / "verify"
sys.path[:0] = [str(SP / "phasered"), str(HERE), str(VF)]
import fig_reduction2 as FR
from nmodel import P, Rd, eq_of_x, jac
PS = FR.PS; PS.apply()
import matplotlib.pyplot as plt
plt.rcParams['figure.constrained_layout.use'] = False
OUT = SP / "figures"; PNG = SP / "revtext" / "rev" / "s6"; FS = PS.FS["annot"]; BB = dict(boxstyle="square,pad=0.12", fc=PS.WHITE, ec="none")
p = P["T7"]; VSN, VHO = 0.10688, 0.4869


def save(fig, name):
    fig.set_layout_engine('none'); print("LINT", name, PS.lint_figure(fig)); PS.save_pdf(fig, OUT / f"{name}.pdf", close=False); fig.savefig(PNG / f"{name}.png", dpi=170); plt.close(fig)


def stage(ax, x, y, n):
    ax.text(x, y, str(n), ha="center", va="center", fontsize=FS, color=PS.INK, zorder=9, bbox=dict(boxstyle="circle,pad=0.18", fc=PS.WHITE, ec=PS.INK, lw=0.7))


def spike():
    d = np.load(HERE / "hb_trace_T7_150.npz"); t, y = d["t"], d["y"]; m = t > 2.95; tm = (t[m] - 2.95) * 1e3; r0 = float(y[1][m].mean()); x = (y[0] + y[1])[m]; vg = y[2][m] * 1e3
    f = plt.figure(figsize=(PS.W2_IN, 2.75)); aa = f.add_axes([0, 0.05, 0.27, 0.88]); aa.axis("off"); PS.panel_tag(aa, "a")
    b1 = f.add_axes([0.345, 0.565, 0.275, 0.365]); b2 = f.add_axes([0.345, 0.15, 0.275, 0.365]); c = f.add_axes([0.705, 0.15, 0.28, 0.78])
    b1.plot(tm, vg, color=PS.INK, lw=PS.LW["data"]); b2.plot(tm, x, color=PS.INK, lw=PS.LW["data"]); b2.plot(tm, y[1][m], color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"])
    b2.axhline(1, color=PS.MUTE, dashes=PS.DASH["guide"], lw=PS.LW["guide"], zorder=1)
    for a in (b1, b2): a.set_xlim(0, 25)
    b1.set_ylim(45, 160); b1.set_yticks([50, 100, 150]); b2.set_ylim(0.58, 1.06); b2.set_yticks([0.6, 0.8, 1.0]); b1.set_ylabel(r"$v_g$ (mV)"); b2.set_ylabel("Length"); b2.set_xlabel("Time (ms)"); PS.shared_x([b1, b2]); PS.panel_tag(b1, "b")
    b2.text(0.6, 0.845, r"$x$", fontsize=FS, ha="left", va="bottom", color=PS.INK, bbox=BB); b2.text(0.6, 0.685, r"$x_2$", fontsize=FS, ha="left", va="bottom", color=PS.SLATE)
    k = np.nonzero(np.diff(vg) > 20)[0]; tc = [float(tm[i]) for i in np.nonzero((x[:-1] < 1 - 1e-9) & (x[1:] >= 1 - 1e-9))[0]]; print("contacts at", tc, "r0", r0, "vg", vg.min(), vg.max())
    T = tc[0]; Pp = np.diff(tc).mean()
    stage(b1, T + 0.5, 152, 1); stage(b1, T + 3.4, 122, 2); stage(b1, T + 8.1, 82, 3)
    # state plane at the frozen residue
    L0, L1 = 45., 160.; xb = 1 - r0; A, G = np.meshgrid(np.linspace(0.07, xb - 0.015, 9), np.linspace(54, 154, 9), indexing="ij"); X = A + r0; g = G * 1e-3
    E = np.where(0.15 > g, (0.15 - g) / (p["al"] + np.abs(1 - X)), 0.0); dA = -(p["g1"] + p["be"]) * A + p["mu"] * E; dG = ((0.15 - g) / Rd(X, p) - g / p["Rc"]) / p["Cg"] * 1e3
    c.set_xlim(0.05, 0.37); c.set_ylim(L0, L1); PS.direction_field(c, A, G, dA, dG, color=PS.MUTE, length=6.0)
    a1 = np.linspace(0.02, xb, 4000); xx = a1 + r0
    c.plot(a1, 150 * p["Rc"] / (p["Rc"] + Rd(xx, p)), color=PS.TEAL, lw=PS.LW["data"], zorder=3); c.plot(a1, 1e3 * (0.15 - (p["g1"] + p["be"]) * a1 * (p["al"] + abs(1 - xx)) / p["mu"]), color=PS.AMBER, lw=PS.LW["data"], dashes=PS.DASH["second"], zorder=3)
    w = (tm >= tc[0]) & (tm <= tc[1]); c.plot(y[0][m][w], vg[w], color=PS.INK, lw=1.7, zorder=4)
    def arr(i, n):
        X_, Y_ = y[0][m][w], vg[w]; c.annotate("", xy=(X_[n], Y_[n]), xytext=(X_[i], Y_[i]), arrowprops=dict(arrowstyle="-|>", color=PS.INK, lw=1.2, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=6)
    c.annotate("", xy=(xb, 112), xytext=(xb, 90), arrowprops=dict(arrowstyle="-|>", color=PS.INK, lw=1.2, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=6)
    X_, Y_, T_ = y[0][m][w], vg[w], tm[w] - tc[0]; i = np.searchsorted(T_, 1.4); arr(i - 3, i); i = np.searchsorted(T_, 8.2); arr(i - 3, i)
    from fast import eqs
    for e in eqs(p, 0.15, r0): PS.eq_marker(c, e[0], e[1] * 1e3, "stable" if e[2] < 0 else "unstable"); print("eq", e)
    c.axvspan(xb, 0.4, color=PS.LIGHT, lw=0, zorder=0); c.axvline(xb, color=PS.GRAY, lw=PS.LW["thin"], zorder=2); c.text(xb + 0.012, 60, r"$x=1$", rotation=90, ha="center", va="bottom", fontsize=FS, color=PS.GRAY)
    stage(c, 0.315, 101, 1); stage(c, 0.215, 136, 2); stage(c, 0.235, 60, 3)
    c.text(0.262, 78, r"$\dot v_g=0$", color=PS.TEAL_T, fontsize=FS, ha="right", va="center", bbox=BB, zorder=8); c.text(0.075, 141, r"$\dot x_1=0$", color="#8A5A12", fontsize=FS, ha="left", va="center", bbox=BB, zorder=8)
    c.set_xlabel(r"Filament $x_1$"); c.set_ylabel(r"Gate voltage $v_g$ (mV)"); c.set_xticks([0.1, 0.2, 0.3]); c.set_yticks([50, 100, 150]); PS.panel_tag(c, "c"); save(f, "fig_s6_spike_v1")


def inputs():
    B = np.load(VF / "s6_branch.npz"); S, U, Q = B["spike"], B["unstable"], B["small"]; D = np.load(VF / "s6_figdata.npz")
    f = plt.figure(figsize=(PS.W2_IN, 2.7)); w = 0.255; a, b = (f.add_axes([x, 0.155, w, 0.765]) for x in (0.065, 0.395)); c1 = f.add_axes([0.735, 0.575, w, 0.345]); c2 = f.add_axes([0.735, 0.155, w, 0.345])
    xs = np.concatenate([np.linspace(1e-5, 0.98, 3000), 1 - np.logspace(-1.7, -6, 1500)]); V, x1, x2, vg = eq_of_x(xs, p)
    st = np.array([np.linalg.eigvals(jac(np.array([q1, q2, q3]), p, v)).real.max() < 0 for q1, q2, q3, v in zip(x1, x2, vg, V)]); brk = np.nonzero(np.diff(st.astype(int)))[0] + 1
    for seg, s in zip(np.split(np.arange(len(xs)), brk), np.split(st, brk)):
        m = V[seg] <= 0.62; a.semilogy(V[seg][m], vg[seg][m], color=PS.INK if s[0] else PS.ROSE, lw=PS.LW["data"], dashes=(None, None) if s[0] else PS.DASH["second"], zorder=3)
    HV = np.array([0.475, 0.481, 0.483, 0.485, 0.486, VHO]); HS = np.array([2.10, 1.90, 1.555, 1.089, 0.756, 0.0]) * 1e-3   # settled swings above the loss of contact (s6hopf.py)
    for R, col, lt in ((S, PS.SLATE, PS.SLATE_L), (Q, PS.TEAL, PS.TEAL_L)):
        a.fill_between(R[:, 0], R[:, 3], R[:, 4], color=lt, lw=0, zorder=1)
        for k in (3, 4): a.plot(R[:, 0], R[:, k], color=col, lw=PS.LW["thin"], zorder=2)
    i = np.nonzero(np.diff(np.sign(np.diff(V))))[0] + 1
    for k in i[:2]: a.plot(V[k], vg[k], "s", ms=5, mfc=PS.WHITE, mec=PS.AMBER, mew=1.3, zorder=7)
    kh = brk[-1]; a.plot(V[kh], vg[kh], "D", ms=4.6, mfc=PS.WHITE, mec=PS.AMBER, mew=1.3, zorder=7); print("saddle-nodes", V[i[:2]], "Hopf", V[kh])
    a.text(0.135, vg[i[0]], "0.107 V", fontsize=FS, color="#8A5A12", ha="left", va="center"); a.text(0.487, 0.75, "0.487 V", fontsize=FS, color="#8A5A12", ha="center", va="bottom")
    PS.note(a, "spiking", (0.125, 0.045), xytext=(0.21, 0.022), ha="left", color=PS.SLATE, fontsize=FS); a.text(0.30, 0.95, "small-amplitude\noscillation", fontsize=FS, ha="right", va="center", color=PS.TEAL_T)
    a.set(xlabel=r"Input $V_{\mathrm{in}}$ (V)", ylabel=r"Gate voltage $v_g$ (V)", xlim=(0, 0.6), ylim=(1e-5, 2)); a.set_xticks([0, 0.2, 0.4, 0.6]); PS.panel_tag(a, "a")
    b.axvspan(0.08237, VSN, color=PS.LIGHT, lw=0, zorder=0); b.axvspan(0.14889, 0.15887, color=PS.AMBER_L, lw=0, zorder=0)
    Vs = np.r_[0.08237 + 1e-7, S[:, 0]]; rs = np.r_[1.0, 1 / S[:, 2]]; b.semilogy(Vs, rs, color=PS.SLATE, lw=PS.LW["data"], zorder=3); b.semilogy(np.r_[Q[0, 0], U[:, 0], S[-1, 0]], 1 / np.r_[Q[0, 2], U[:, 2], S[-1, 2]], color=PS.ROSE, lw=PS.LW["data"], dashes=PS.DASH["second"], zorder=3); b.semilogy(Q[:, 0], 1 / Q[:, 2], color=PS.TEAL, lw=PS.LW["data"], zorder=3)
    b.text(0.118, 25, "spiking", color=PS.SLATE, fontsize=FS, ha="left", va="center"); b.text(0.178, 900, "small-amplitude\noscillation", color=PS.TEAL_T, fontsize=FS, ha="left", va="center")
    b.set(xlabel=r"Input $V_{\mathrm{in}}$ (V)", ylabel="Rate (Hz)", xlim=(0.075, 0.25), ylim=(2.5, 6e3)); b.set_xticks([0.1, 0.15, 0.2, 0.25]); PS.panel_tag(b, "b")
    for ax, k, col in ((c1, "spike", PS.SLATE), (c2, "small", PS.TEAL)):
        ax.plot(D["t_" + k] * 1e3, D["y_" + k][2] * 1e3, color=col, lw=PS.LW["thin"] * 1.2); ax.set_xlim(0, 30); ax.set_ylim(60, 165); ax.set_yticks([80, 120, 160]); ax.set_ylabel(r"$v_g$ (mV)")
    c2.set_xlabel("Time (ms)"); PS.shared_x([c1, c2]); PS.panel_tag(c1, "c"); save(f, "fig_s6_input_v1")


def slow():
    f = plt.figure(figsize=(PS.W2_IN, 2.75)); w = 0.255; a1 = f.add_axes([0.065, 0.575, w, 0.345]); a2 = f.add_axes([0.065, 0.155, w, 0.345]); b, c = (f.add_axes([x, 0.155, w, 0.765]) for x in (0.395, 0.735))
    d = np.load(VF / "s6_build150.npz"); t, y = d["t"], d["y"]; t1 = float(d["c"][0]); D = np.load(VF / "s6_figdata.npz")
    a1.plot(t, y[2] * 1e3, color=PS.INK, lw=0.6); a2.plot(t, y[1], color=PS.SLATE, lw=PS.LW["data"]); a1.set_ylabel(r"$v_g$ (mV)"); a2.set_ylabel(r"Residue $x_2$"); a2.set_xlabel("Time (s)")
    for a in (a1, a2): a.set_xlim(0, 1.2); a.axvline(t1, color=PS.MUTE, dashes=PS.DASH["guide"], lw=PS.LW["guide"], zorder=0)
    a1.set_ylim(0, 165); a1.set_yticks([0, 75, 150]); a2.set_ylim(0, 0.8); a2.set_yticks([0, 0.4, 0.8]); a2.set_xticks([0, 0.4, 0.8, 1.2]); PS.shared_x([a1, a2]); PS.panel_tag(a1, "a"); a1.text(t1 - 0.02, 120, "first\nspike", ha="right", va="center", fontsize=FS, color=PS.GRAY)
    q = np.load(HERE / "fast_eqcurve.npz"); qx, q2, ql = q["x"], q["x2"], q["lead"]; k = np.nonzero(np.diff(np.sign(np.diff(q2))))[0] + 1; kf = k[0]; kh = np.nonzero(np.diff(np.sign(ql)))[0][-1]; x2f, x2h = q2[kf], q2[kh]; print("frozen residue: saddle-node", x2f, "Hopf", x2h)
    for lo, hi, col, nm in ((0, x2f, PS.LIGHT, "open"), (x2f, x2h, PS.SLATE_L, "spiking"), (x2h, 1.0, PS.ROSE_L, "conducting")):
        b.axvspan(lo, hi, color=col, lw=0, zorder=0)
        if nm == "conducting": b.text(0.5 * (lo + hi), 0.42, nm, ha="center", va="center", color=PS.ROSE, rotation=90, fontsize=FS)
        else: b.text(0.5 * (lo + hi), 1.12, nm, ha="center", va="center", color=PS.INK if nm == "open" else PS.SLATE, fontsize=FS)
    mm = (q2 >= 0) & (q2 <= 0.98)
    for seg, s in ((slice(0, kf + 1), 1), (slice(kf, kh + 1), 0), (slice(kh, len(qx)), 1)):
        m_ = mm[seg]; b.plot(q2[seg][m_], qx[seg][m_], color=PS.INK if s else PS.ROSE, lw=PS.LW["data"], dashes=(None, None) if s else PS.DASH["second"], zorder=3)
    F = D["frozen150"]; b.plot(F[:, 0], F[:, 5], color=PS.SLATE, lw=PS.LW["data"], zorder=3); b.plot(F[:, 0], np.ones(len(F)), color=PS.SLATE, lw=PS.LW["data"], zorder=4)
    g = np.linspace(0, 0.95, 50); b.plot(g, g * 1.25, color="#8A5A12", lw=PS.LW["thin"], ls=(0, (5, 1.5, 1, 1.5)), zorder=3); b.text(0.235, 0.215, r"$\dot x_2=0$", color="#8A5A12", fontsize=FS, rotation=0, ha="left", va="center")
    xs = float(np.mean(y[1][t > 1.1])); Pp = t > 1.1; X = (y[0] + y[1]); lo = X[Pp].min()
    b.plot([0.6626, 0.6626], [0.7737, 1.0], color=PS.INK, lw=PS.LW["thin"], zorder=5); b.plot([0.6626, 0.6626], [0.7737, 1.0], "o", ms=3.8, mfc=PS.WHITE, mec=PS.INK, mew=0.9, zorder=6)
    b.annotate("", xy=(0.36, 0.36 * 0 + float(np.interp(0.36, q2[:kf], qx[:kf])) + 0.06), xytext=(0.16, float(np.interp(0.16, q2[:kf], qx[:kf])) + 0.06), arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=0.9, mutation_scale=8), zorder=5)
    b.set(xlabel=r"Residue $x_2$ as a parameter", ylabel=r"Channel length $x$", xlim=(0, 0.95), ylim=(0, 1.2)); b.set_yticks([0, 0.5, 1.0]); b.set_xticks([0, 0.3, 0.6, 0.9]); PS.panel_tag(b, "b")
    c.axhline(0, color=PS.INK, lw=PS.LW["thin"], zorder=1)
    for V, col, dy, lab in ((0.14, PS.SLATE, 0, "0.14 V"), (0.155, PS.INK, 0, "0.155 V"), (0.17, PS.TEAL, 0, "0.17 V")):
        R = D["drift_%g" % V]; c.plot(R[:, 0], R[:, 1], color=col, lw=PS.LW["data"], zorder=3)
        for j, z in enumerate(D["zero_%g" % V]): PS.eq_marker(c, z, 0, "unstable" if j == 1 else "stable"); print(V, z)
    c.text(0.655, -0.12, "0.14 V", color=PS.SLATE, fontsize=FS, ha="right", va="center"); c.text(0.70, 0.205, "0.17 V", color=PS.TEAL_T, fontsize=FS, ha="center", va="center"); c.text(0.719, -0.105, "0.155 V", color=PS.INK, fontsize=FS, ha="center", va="center", bbox=BB, zorder=2)
    c.set(xlabel=r"Residue $x_2$", ylabel=r"Mean drift of $x_2$ (s$^{-1}$)", xlim=(0.6, 0.82), ylim=(-0.16, 0.25)); c.set_xticks([0.6, 0.7, 0.8]); c.set_yticks([-0.1, 0, 0.1, 0.2]); PS.panel_tag(c, "c"); save(f, "fig_s6_slow_v1")


def pulses():
    S = {round(r["A"], 4): r for r in json.load(open(HERE / "hb6_sweep_up.json"))}
    for r in map(json.loads, open(HERE / "hb7.jsonl")):
        if r.get("ok") and r["job"] == "fine" and r["d"] == "up":
            for q in r["rows"]: S.setdefault(round(q["A"], 4), q)
    for r in map(json.loads, open(HERE / "hb9.jsonl")): S[round(r["A"], 4)] = r
    S[0.3] = S[0.3005]; A = np.array(sorted(S)); rx = np.array([S[k]["contact_tail"] for k in sorted(S)]); rv = np.array([S[k]["ev_tail"] for k in sorted(S)])
    f = plt.figure(figsize=(PS.W2_IN, 2.5)); w = 0.25; a, b, c = (f.add_axes([x, 0.17, w, 0.74]) for x in (0.065, 0.395, 0.73))
    R = {r["A"]: r for r in map(json.loads, open(HERE / "hb2_train.jsonl")) if r["key"] == "T7" and r["Tp"] == 0.002 and r["n"] == 1500 and r["A"] in (0.21, 0.24, 0.30, 0.40)}
    for V, col in ((0.21, PS.GRAY), (0.24, PS.SLATE), (0.30, PS.TEAL), (0.40, PS.ROSE)):
        r = R[V]; z = np.array(r["x2_start"]); n = np.arange(1, len(z) + 1); k = np.nonzero(np.array(r["nc"]) > 0)[0]; e = k[0] if len(k) else 700
        a.plot(n[:e + 1], z[:e + 1], color=col, lw=PS.LW["data"])
        if len(k): a.plot(n[e], z[e], "o", ms=4.2, mfc=PS.WHITE, mec=col, mew=1.1, zorder=5)
        print(V, "first contact pulse", e + 1 if len(k) else None, "x2", z[e], "nc", r["nc"][:3])
        xy = {0.21: (560, 0.285, "right"), 0.24: (430, 0.47, "right"), 0.30: (205, 0.555, "center"), 0.40: (70, 0.60, "center")}[V]; a.text(xy[0], xy[1], f"{V:.2f} V", color=col, fontsize=FS, ha=xy[2], va="center")
    a.set(xlabel="Pulse number", ylabel=r"Residue $x_2$ at the pulse onset", xlim=(0, 600), ylim=(0, 0.65)); a.set_xticks([0, 200, 400, 600]); a.set_yticks([0, 0.2, 0.4, 0.6]); PS.panel_tag(a, "a")
    d = np.load(HERE / "hb_train_T7_02975_rest.npz"); t, y = d["t"] * 1e3 - 2000, d["y"][2]; m = (t >= -0.5) & (t <= 32); b.plot(t[m], y[m], color=PS.INK, lw=PS.LW["data"], zorder=3); b.axhline(0.2, color=PS.MUTE, dashes=PS.DASH["guide"], lw=PS.LW["guide"], zorder=1)
    for q in np.arange(0, 32, 2.0): b.plot([q, q + 1], [0.012, 0.012], color=PS.GRAY, lw=2.2, solid_capstyle="butt", zorder=2)
    up = np.nonzero((y[:-1] < 0.2) & (y[1:] >= 0.2) & (t[1:] > 0) & (t[1:] < 30))[0]
    for i in up: b.plot(t[i], 0.2, "^", ms=5, mfc=PS.ROSE, mec=PS.ROSE, zorder=6)
    print("readout events at", t[up]); b.text(29.6, 0.206, r"$V_{\mathrm{th}}$", fontsize=FS, ha="right", va="bottom", color=PS.GRAY, bbox=BB, zorder=2)
    b.set(xlabel="Time (ms)", ylabel=r"Gate voltage $v_g$ (V)", xlim=(0, 30), ylim=(0, 0.33)); b.set_xticks([0, 10, 20, 30]); b.set_yticks([0, 0.1, 0.2, 0.3]); PS.panel_tag(b, "b")
    c.axvspan(0.2115, 0.3165, color=PS.SLATE_L, lw=0, zorder=0); c.plot(A, rx, color=PS.INK, lw=PS.LW["data"], drawstyle="steps-mid", zorder=3); c.plot(A, rv, color=PS.ROSE, lw=PS.LW["data"], dashes=PS.DASH["second"], drawstyle="steps-mid", zorder=4)
    c.text(0.314, 0.93, "channel\ncontacts", color=PS.INK, fontsize=FS, ha="right", va="center"); c.text(0.3575, 0.075, "readout\nevents", color=PS.ROSE, fontsize=FS, ha="right", va="bottom")
    c.set(xlabel="Pulse amplitude (V)", ylabel="Events per pulse", xlim=(0.2, 0.36), ylim=(-0.03, 1.12)); c.set_xticks([0.20, 0.24, 0.28, 0.32, 0.36]); c.set_yticks([0, 0.5, 1.0]); PS.panel_tag(c, "c"); save(f, "fig_s6_pulses_v5")


if __name__ == "__main__":
    for k in sys.argv[1:]: dict(spike=spike, input=inputs, slow=slow, pulses=pulses)[k]()
