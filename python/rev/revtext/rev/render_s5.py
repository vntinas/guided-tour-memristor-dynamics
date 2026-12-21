"""Section 5 figures of the revision (20 Dec 2026). Plotting only. Data: review/verify/s5_cycle.npz (own run, step law, 1.2 V),
PartII_sims/data/s6 (stored runs, read only), codex_codes_2026-12-16/phase_reduction (phase reduction). Args: cycle bias pair plane offsets"""
import sys, json, glob
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
SP = Path(__file__).resolve().parents[2]
PR = SP / "codex_codes_2026-12-16" / "phase_reduction"
sys.path[:0] = [str(SP / "leadmaps" / "names"), str(SP / "review" / "verify")]
import render_s6_coupled as R1
import render_s6_coupled3 as R3
from v_nbo2 import G, Re, RL, C, Cth, Tc, Ta, Ri, Rm, eq_T
PS = R1.PS; PS.apply()
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import importlib.util
spec = importlib.util.spec_from_file_location("FR", PR / "fig_reduction2.py"); src = (PR / "fig_reduction2.py").read_text(encoding="utf8").replace("\nmain()\n", "\n")
FR = type(sys)("FR"); FR.__file__ = str(PR / "fig_reduction2.py"); sys.path.insert(0, str(PR)); exec(compile(src.replace('HERE.parent / "leadmaps"', 'Path(r"%s") / "leadmaps"' % SP), "FR", "exec"), FR.__dict__)
OUT = SP / "figures"; PNG = SP / "revtext" / "rev" / "s5"
plt.rcParams['figure.constrained_layout.use'] = False
FS = PS.FS["annot"]; BB = dict(boxstyle="square,pad=0.12", fc=PS.WHITE, ec="none")
S6 = R1.S6


def save(fig, name):
    fig.set_layout_engine('none'); print("LINT", name, PS.lint_figure(fig))
    PS.save_pdf(fig, OUT / f"{name}.pdf", close=False); fig.savefig(PNG / f"{name}.png", dpi=170); plt.close(fig)


def eq2(T):
    T = np.asarray(T, float); g = G(T); gs = g / (1 + Re * g); V = NT(T, np.where(T > Tc, Rm, Ri)); return V, V * (1 + RL * gs)
def NT(T, Rt): g = G(T); return (1 + Re * g) * np.sqrt((T - Ta) / (Rt * g))
def NV(T, V): g = G(T); return V / (1 + RL * g / (1 + Re * g))
TI, TM = np.linspace(300.02, Tc, 4000), np.linspace(Tc, 2100, 1500)


def stage(ax, x, y, n):
    ax.text(x, y, str(n), ha="center", va="center", fontsize=FS, color=PS.INK, zorder=9, bbox=dict(boxstyle="circle,pad=0.18", fc=PS.WHITE, ec=PS.INK, lw=0.7))


def cycle():
    d = np.load(SP / "review/verify/s5_cycle.npz"); P = float(d["P"]) * 1e9; t = d["t"] * 1e9; V, T = d["V"], d["T"]
    f = plt.figure(figsize=(PS.W2_IN, 2.75))
    aa = f.add_axes([0.0, 0.05, 0.25, 0.88]); aa.axis("off"); PS.panel_tag(aa, "a")
    b1 = f.add_axes([0.325, 0.565, 0.295, 0.365]); b2 = f.add_axes([0.325, 0.15, 0.295, 0.365]); c = f.add_axes([0.70, 0.15, 0.285, 0.78])
    sh = 40.0; tt = np.r_[t, t + P, t + 2 * P] + sh - P; VV, TT = np.tile(V, 3), np.tile(T, 3)
    hot = t[np.where(T > Tc)[0][-1]]
    for a in (b1, b2):
        for k in (0, 1): a.axvspan(sh + k * P, sh + k * P + hot, color=PS.ROSE_L, lw=0, zorder=0)
    b1.plot(tt, VV, color=PS.INK, lw=PS.LW["data"]); b2.plot(tt, TT, color=PS.INK, lw=PS.LW["data"])
    b2.axhline(Tc, color=PS.MUTE, dashes=PS.DASH["guide"], lw=PS.LW["guide"], zorder=1); b2.text(118, Tc + 40, r"$T_C$", color=PS.GRAY, fontsize=FS, va="bottom", ha="center")
    for a in (b1, b2): a.set_xlim(0, 230)
    b1.set_ylim(0.74, 1.10); b1.set_yticks([0.8, 1.0]); b2.set_ylim(200, 2100); b2.set_yticks([500, 1000, 1500, 2000])
    b1.set_ylabel(r"$V$ (V)"); b2.set_ylabel(r"$T$ (K)"); b2.set_xlabel("Time (ns)"); PS.shared_x([b1, b2]); PS.panel_tag(b1, "b")
    stage(b1, 122, 0.975, 1); stage(b1, sh + P, 1.065, 2); stage(b1, sh + P + 22, 0.975, 3); stage(b1, sh + P + hot + 2, 0.765, 4)
    b1.text(sh + hot / 2, 1.075, "metallic", ha="center", va="center", fontsize=PS.FS["small"], color=PS.ROSE)
    # state plane
    Vg, Tg = np.meshgrid(np.linspace(0.72, 1.18, 9), np.linspace(390, 1990, 9), indexing="ij")
    met = Tg > Tc; g = G(Tg); i = g * Vg / (1 + Re * g); dV = ((1.2 - Vg) / RL - i) / C; dT = (i * i / g - (Tg - Ta) / np.where(met, Rm, Ri)) / Cth
    c.set_xlim(0.7, 1.2); c.set_ylim(250, 2100)
    PS.direction_field(c, Vg, Tg, dV, dT, color=PS.MUTE, length=6.0)
    c.plot(NT(TI, Ri), TI, color=PS.TEAL, lw=PS.LW["data"], zorder=3); c.plot(NT(TM, Rm), TM, color=PS.TEAL, lw=PS.LW["data"], zorder=3)
    c.plot([NT(Tc, Ri), NT(Tc, Rm)], [Tc, Tc], color=PS.TEAL, lw=PS.LW["thin"], dashes=(1, 1.4), zorder=3)
    TA = np.r_[TI, TM]; c.plot(NV(TA, 1.2), TA, color=PS.AMBER, lw=PS.LW["data"], dashes=PS.DASH["second"], zorder=3)
    c.plot(np.r_[V, V[0]], np.r_[T, T[0]], color=PS.INK, lw=1.7, zorder=4)
    def arr(k, n):
        c.annotate("", xy=(V[n], T[n]), xytext=(V[k], T[k]), arrowprops=dict(arrowstyle="-|>", color=PS.INK, lw=1.2, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=6)
    up = (T > 1150) & (np.arange(len(T)) < T.argmax()); ks = np.where(up)[0]; arr(ks[0], ks[-1] - max(1, len(ks) // 3))
    k = np.where((V < 0.905) & (T > Tc))[0][0]; arr(k - 6, k)
    k = np.where((T < 700) & (t > hot))[0][0]; arr(k - 4, k)
    q = np.where((V > 0.9) & (t > hot + 5))[0][0]; arr(q - 8, q)
    Te = 601.513; PS.eq_marker(c, NT(Te, Ri), Te, "unstable")
    stage(c, 0.865, 420, 1); stage(c, 1.055, 1300, 2); stage(c, 0.865, 1530, 3); stage(c, 0.745, 820, 4)
    c.text(1.09, 1960, r"$\dot T=0$", color=PS.TEAL_T, fontsize=FS, ha="left", va="center", bbox=BB, zorder=8); c.text(1.075, 560, r"$\dot V=0$", color="#8A5A12", fontsize=FS, ha="left", va="center", bbox=BB, zorder=8)
    c.set_xlabel(r"Terminal voltage $V$ (V)"); c.set_ylabel(r"Core temperature $T$ (K)"); c.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2]); PS.panel_tag(c, "c")
    save(f, "fig_s5_cycle_v1")


def bias():
    import csv
    f = plt.figure(figsize=(PS.W2_IN, 2.7)); w = 0.255
    a, b, c = (f.add_axes([x, 0.155, w, 0.765]) for x in (0.065, 0.395, 0.735))
    port = np.load(S6 / "R04_V2/primary/e604v2_dc_curve_local_activity.npz")
    for T, Rt, br in ((TI, Ri, "ins"), (TM, Rm, "met")):
        g = G(T); V = NT(T, Rt); I = g * V / (1 + Re * g) * 1e3
        la = np.interp(T, port[f"A_{br}_V2_Mstar_port_T_K"], port[f"A_{br}_V2_Mstar_port_minReZ_closed_ohm"]) < 0
        print(br, "active T range", T[la].min() if la.any() else None, T[la].max() if la.any() else None)
        a.plot(np.where(la, V, np.nan), np.where(la, I, np.nan), color="#F0B9C3", lw=6.0, solid_capstyle="butt", zorder=2); a.plot(V, I, color=PS.INK, lw=PS.LW["data"], zorder=3)
    g = G(Tc); Vs = np.array([NT(Tc, Ri), NT(Tc, Rm)]); a.plot(Vs, g * Vs / (1 + Re * g) * 1e3, color=PS.INK, lw=PS.LW["thin"], dashes=(1, 1.4), zorder=3)
    vg = np.array([0, 1.6])
    for v in (1.0, 1.2, 1.4, 1.5):
        a.plot(vg, (v - vg) / RL * 1e3, color=PS.SLATE, lw=PS.LW["thin"], zorder=1); xl = {1.0: .12, 1.2: .12, 1.4: .12, 1.5: .40}[v]
        a.text(xl, v - xl, f"{v:g} V", color=PS.SLATE, ha="center", va="center", fontsize=FS, bbox=BB, zorder=2)
        for lo, hi in ((301, Tc - 1e-6), (Tc + 1e-6, 2000)):
            tt = np.linspace(lo, hi, 20001); F = eq2(tt)[1] - v; s = np.where(np.sign(F[:-1]) != np.sign(F[1:]))[0]
            for k in s:
                Ve = eq2(tt[k])[0]; PS.eq_marker(a, Ve, v - Ve, "unstable" if v == 1.2 else "stable")
    a.set(xlim=(0, 1.5), ylim=(0, 1.5)); a.set_xticks([0, 0.5, 1.0, 1.5]); a.set_yticks([0, 0.5, 1.0, 1.5]); a.set_xlabel(r"Terminal voltage $V$ (V)"); a.set_ylabel("Device current (mA)")
    PS.note(a, "locally\nactive", (0.915, 0.27), xytext=(1.2, 0.60), ha="left", color=PS.ROSE, fontsize=FS); PS.panel_tag(a, "a")
    # bifurcation diagram
    H1, H2 = 1.0798221, 1.3236599
    for T, st in ((np.linspace(301, Tc, 6000), "c"), (np.linspace(Tc + 1e-6, 1500, 2000), "h")):
        V, Vi = eq2(T)
        un = (Vi > H1) & (Vi < H2) & (st == "c")
        b.plot(np.where(un, np.nan, Vi), V, color=PS.INK, lw=PS.LW["data"], zorder=3); b.plot(np.where(un, Vi, np.nan), V, color=PS.ROSE, lw=PS.LW["data"], dashes=PS.DASH["second"], zorder=3)
    r = [x for x in csv.DictReader(open(S6 / "R06_V2/primary/r06v2_summary.csv")) if x["form"] == "A" and x["IC"] == "IC1" and x["label"] == "cycle"]
    v = np.array([float(x["Vin_V"]) for x in r]); lo = np.array([float(x["V_min_V"]) for x in r]); hi = np.array([float(x["V_max_V"]) for x in r])
    b.fill_between(v, lo, hi, color=PS.SLATE_L, lw=0, zorder=0)
    for y in (lo, hi): b.plot(v, y, "-o", color=PS.SLATE, lw=PS.LW["thin"], ms=2.4, zorder=4)
    for h, n, dx in ((H1, "$H_1$", -0.018), (H2, "$H_2$", 0.0)):
        Te = np.linspace(301, Tc, 200001); k = np.argmin(abs(eq2(Te)[1] - h)); Ve = eq2(Te[k])[0]; b.plot([h], [Ve], "s", ms=5, mfc=PS.WHITE, mec=PS.AMBER, mew=1.3, zorder=7)
        b.text(h + dx, Ve + (0.018 if n == "$H_2$" else 0.012), n, color="#8A5A12", fontsize=FS, ha="center" if n == "$H_2$" else "right", va="bottom", zorder=8)
    b.text(1.20, 0.82, "oscillation", color=PS.SLATE, fontsize=FS, ha="center"); b.text(1.66, 0.955, "cold", fontsize=FS, ha="center"); b.text(1.74, 0.79, "hot", fontsize=FS, ha="center")
    b.axvline(1.5, color=PS.MUTE, dashes=PS.DASH["guide"], lw=PS.LW["guide"], zorder=0.5)
    b.set(xlim=(0.98, 1.85), ylim=(0.75, 1.05)); b.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8]); b.set_yticks([0.8, 0.9, 1.0]); b.set_xlabel(r"Bias $V_{\mathrm{in}}$ (V)"); b.set_ylabel(r"Terminal voltage $V$ (V)"); PS.panel_tag(b, "b")
    # basins at 1.5 V
    L = np.load(S6 / "R07/primary/labels_A.npz"); M = (L["labels"] == "cold").astype(int)
    s = np.load(S6 / "R07/primary/sep/sep_A.npz"); Vb, Tb = s["constructed_V_V"], s["constructed_T_K"]; js = json.loads((S6 / "R07/primary/sep/sep_A.json").read_text())
    k = Tb <= Tc + 1e-6
    Vc, Tcc = s["ins_from_NT_TCminus__V_V"], s["ins_from_NT_TCminus__T_K"]
    print("ins branch", Vc[0], Tcc[0], Vc[-1], Tcc[-1], "landmarks", js["landmarks"].keys() if isinstance(js["landmarks"], dict) else "")
    c.fill(np.r_[Vc, Vc[0]], np.r_[Tcc, Tcc[0]], color=PS.TEAL_L, lw=0, zorder=1); c.plot(np.r_[Vc, Vc[0]], np.r_[Tcc, Tcc[0]], color=PS.TEAL, lw=PS.LW["data"], zorder=3)
    for p in sorted(glob.glob(str(S6 / "R07/primary/traces/trace_A_*.npz"))):
        q = np.load(p)["accepted_states"]; print(Path(p).name, q[0][0], q[1][0], "->", q[0][-1], q[1][-1])
        if (0.5 < q[0][0] < 1.3): c.plot(q[0], q[1], color=PS.MUTE, lw=PS.LW["thin"], zorder=2); c.plot(q[0][0], q[1][0], "o", ms=2.8, color=PS.GRAY, zorder=4)
    for e in js["equilibria"]: PS.eq_marker(c, e["V_V"], e["T_K"], "stable")
    PS.eq_marker(c, js["landmarks"]["V_ps_V"], Tc, "saddle"); c.axhline(Tc, color=PS.MUTE, dashes=PS.DASH["guide"], lw=PS.LW["guide"], zorder=0.5); c.text(1.185, Tc + 15, r"$T_C$", ha="right", va="bottom", fontsize=FS, color=PS.GRAY)
    c.set(xlim=(0.7, 1.2), ylim=(300, 2000)); c.set_yticks([500, 1000, 1500, 2000]); c.set_xlabel(r"Initial voltage $V(0)$ (V)"); c.set_ylabel(r"Initial temperature $T(0)$ (K)")
    PS.note(c, "cold\nbasin", (0.945, 760), xytext=(1.06, 700), ha="left", color=PS.TEAL_T, fontsize=FS); PS.note(c, "hot\nequilibrium\nand saddle", (0.795, 1062), xytext=(0.715, 830), ha="left", fontsize=FS); PS.panel_tag(c, "c")
    save(f, "fig_s5_bias_v1")


def pair():
    F, R08 = R1.F, R1.R08
    f = plt.figure(figsize=(PS.W2_IN, 4.15))
    aa = f.add_axes([0.0, 0.55, 0.30, 0.41]); aa.axis("off"); PS.panel_tag(aa, "a")
    d = np.load(F["anti"], allow_pickle=False); t0 = d["time_s"][0]; t = (d["time_s"] - t0) * 1e9; V1, V2 = d["states"][:2]
    ab = f.add_axes([0.385, 0.61, 0.605, 0.35])
    ab.plot(t, V1, color=PS.INK, lw=PS.LW["data"], label="cell 1"); ab.plot(t, V2, color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"], label="cell 2")
    e1 = (d["ETup1_s"] - t0) * 1e9; e2 = (d["ETup2_s"] - t0) * 1e9; e1 = e1[(e1 >= 0) & (e1 <= t[-1])]; e2 = e2[(e2 >= 0) & (e2 <= t[-1])]
    ab.plot(e1, np.interp(e1, t, V1), "o", ms=4.6, mfc=PS.INK, mec=PS.WHITE, mew=0.6, zorder=6); ab.plot(e2, np.interp(e2, t, V2), "s", ms=4.4, mfc=PS.SLATE, mec=PS.WHITE, mew=0.6, zorder=6)
    vmax, vmin = max(V1.max(), V2.max()), min(V1.min(), V2.min()); dv = vmax - vmin; k = 1; m = int(np.searchsorted(e2, e1[k], side="right"))
    
    for x1, y, n in ((e1[k + 1], vmax + 0.40 * dv, "one period"), (e2[m], vmax + 0.10 * dv, "lag")):
        R1.span(ab, e1[k], x1, y, ""); ab.text(0.5 * (e1[k] + x1), y + 0.03 * dv, n, ha="center", va="bottom", fontsize=FS, color=PS.INK)
    for x in (e1[k], e1[k + 1], e2[m]): ab.plot([x, x], [vmin, vmax + 0.46 * dv], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    ab.set(xlabel="Time (ns)", ylabel="Terminal voltage (V)", xlim=(0, t[-1]), ylim=(vmin - 0.08 * dv, vmax + 0.72 * dv)); ab.set_yticks([0.8, 0.9, 1.0])
    ab.legend(loc="upper right", ncol=2, borderaxespad=0.0, columnspacing=1.2); PS.panel_tag(ab, "b")
    runs = []
    for p in sorted(glob.glob(str(R08 / "runs/t4/T4_r0.10_Phi*_H300.json"))):
        ev = json.loads(Path(p).read_text())["events"]["ETup"]; tt, ph = R1.lags(ev[0], ev[1]); runs.append((Path(p), ev, tt, ph))
    pick = min(range(len(runs)), key=lambda i: abs(runs[i][3][0] - 0.1)); ev = [np.asarray(e, float) for e in runs[pick][1]]
    print("n runs", len(runs), "first lags", [round(float(r[3][0]), 3) for r in runs])
    tf, tl = min(e[0] for e in ev), max(e[-1] for e in ev); span = 0.75e-6
    for j, (w0, w1) in enumerate(((tf - 0.04e-6, tf - 0.04e-6 + span), (tl + 0.02e-6 - span, tl + 0.02e-6))):
        ax = f.add_axes([0.055 + 0.185 * j, 0.125, 0.17, 0.335]); e = ev[0][(ev[0] >= w0) & (ev[0] <= w1)]
        ax.vlines(e * 1e6, -0.5, 1.5, color=PS.MUTE, lw=PS.LW["guide"], linestyles=[(0, PS.DASH["guide"])], zorder=1)
        for q, col in ((0, PS.INK), (1, PS.SLATE)):
            e = ev[q][(ev[q] >= w0) & (ev[q] <= w1)]; ax.vlines(e * 1e6, q - 0.32, q + 0.32, color=col, lw=1.8, zorder=3)
        ax.set(xlim=(w0 * 1e6, w1 * 1e6), ylim=(1.6, -0.6)); ax.set_yticks([0, 1]); ax.set_yticklabels(["cell 1", "cell 2"] if j == 0 else []); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.set_xlabel("Time (µs)"); ax.text(0.5, 1.02, ("first cycles", "after locking")[j], transform=ax.transAxes, ha="center", va="bottom", fontsize=FS, color=PS.INK)
        if j == 0: PS.panel_tag(ax, "c")
    ad = f.add_axes([0.475, 0.125, 0.195, 0.335]); tmax = 2.6; ad.plot([0, tmax], [0.5, 0.5], color=PS.MUTE, lw=PS.LW["guide"], dashes=PS.DASH["guide"], zorder=1)
    for i, (_, _, tt, ph) in enumerate(runs):
        if i != pick: ad.plot(tt * 1e6, ph, "-", color=PS.GRAY, lw=PS.LW["thin"], zorder=3)
    ad.plot(runs[pick][2] * 1e6, runs[pick][3], "-o", color=PS.INK, lw=PS.LW["data"], ms=2.8, mec="none", zorder=4)
    ad.set(xlim=(0, tmax), ylim=(0, 1), xlabel="Time (µs)", ylabel=r"Lag $\varphi$"); ad.set_yticks([0, 0.5, 1]); ad.set_yticklabels(["0", "0.5", "1"]); PS.panel_tag(ad, "d")
    for y, n in ((0.56, "anti-phase"), (0.03, "in phase")): ad.text(tmax * 0.97, y, n, ha="right", va="bottom", fontsize=FS, color=PS.INK if y > 0.5 else PS.GRAY)
    ae = f.add_axes([0.785, 0.125, 0.205, 0.335]); z = np.load(PR / "pair_reduction.npz"); x, g, emp = z["x"], z["G"], z["emp"]
    lag = 1 - x; o = np.argsort(lag); lag, rt = lag[o], -g[o]; ae.axhline(0, color=PS.MUTE, lw=PS.LW["zero"])
    ae.plot(np.r_[lag, 1], np.r_[rt, rt[0]], color=PS.INK, lw=PS.LW["data"], zorder=3); q = np.argsort(emp[:, 0])[::1]
    sel = []; last = -1
    for i in q:
        if emp[i, 0] - last > 0.012: sel.append(i); last = emp[i, 0]
    ae.plot(emp[sel, 0], emp[sel, 1], "o", ms=3.0, mfc=PS.WHITE, mec=PS.SLATE, mew=0.8, zorder=4); PS.eq_marker(ae, 0.5, 0, "stable")
    for u in (0, 1): PS.eq_marker(ae, u, 0, "unstable")
    for u, s in ((0.2, 1), (0.35, 1), (0.65, -1), (0.8, -1)): ae.annotate("", xy=(u + 0.035 * s, 0), xytext=(u - 0.035 * s, 0), arrowprops=dict(arrowstyle="-|>", color=PS.GRAY, lw=1.0, mutation_scale=8), zorder=5)
    ae.set(xlim=(0, 1), xlabel=r"Lag $\varphi$", ylabel="Change of lag per cycle"); ae.set_xticks([0, 0.5, 1]); ae.set_xticklabels(["0", "0.5", "1"]); ae.set_ylim(-0.16, 0.16); ae.set_yticks([-0.1, 0, 0.1]); PS.panel_tag(ae, "e")
    print("rate max", rt.max(), "emp", emp[:, 1].min(), emp[:, 1].max())
    save(f, "fig_s5_pair_v1")


def plane():
    f = plt.figure(figsize=(PS.W2_IN, 3.35)); h = 0.80; w = h * 3.35 / PS.W2_IN
    a = f.add_axes([0.065, 0.13, w, h]); FR.plane(a, "A", paths=True); PS.panel_tag(a, "a", pad=7.0)
    b = f.add_axes([0.565, 0.13, 0.42, h]); d = np.load(PR / "line_stability.npz")
    b.axhspan(1, 2.2, color=PS.ROSE_L, lw=0, zorder=0); b.axhline(1, color=PS.GRAY, lw=PS.LW["thin"], zorder=1)
    b.plot(d["lag"], d["theo"], color=PS.SLATE, lw=PS.LW["data"], dashes=PS.DASH["second"], zorder=3, label="phase reduction")
    b.plot(d["pos"], d["mult"], "o", ms=3.2, mfc=PS.WHITE, mec=PS.INK, mew=0.8, zorder=4, label="complete model")
    fr = float(np.interp(0.2805, d["lag"], d["theo"])); k = abs(d["pos"] - 0.3069) < 0.002; fc = float(np.median(d["mult"][k])); print("factor reduction at .2805", fr, "complete at .3069", fc, k.sum(), "crossing", d["lag"][np.where(np.diff(np.sign(d["theo"] - 1)))[0]])
    b.plot([0.2805], [fr], "D", ms=6.5, mfc=PS.WHITE, mec=PS.ROSE, mew=1.4, zorder=7); PS.eq_marker(b, 0.3069, fc, "stable", size=8)
    PS.note(b, "equilibrium of the\nreduction (lag 0.281)", (0.2805, fr), xytext=(0.335, 1.33), ha="left", fontsize=FS); PS.note(b, "locked state of the\ncomplete model (lag 0.307)", (0.3069, fc), xytext=(0.145, 0.72), ha="left", fontsize=FS)
    b.text(0.545, 1.04, "offset grows", ha="right", va="bottom", fontsize=FS, color=PS.ROSE); b.text(0.545, 0.965, "offset decays", ha="right", va="top", fontsize=FS, color=PS.TEAL_T)
    b.set(xlim=(0.14, 0.55), ylim=(0.6, 1.9), xlabel="Lag of the synchronous pair (cycles)", ylabel="Factor of the offset per cycle"); b.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]); b.set_xticks([0.2, 0.3, 0.4, 0.5]); b.legend(loc="upper right"); PS.panel_tag(b, "b", pad=7.0)
    save(f, "fig_s5_plane_v1")


def offsets():
    d = np.load(PR / "pair_runs.npz"); print(d["tags"][:8], d["ups"].shape)
    f = plt.figure(figsize=(PS.W1_IN * 1.0, 2.2)); a = f.add_axes([0.13, 0.17, 0.33, 0.73]); b = f.add_axes([0.65, 0.17, 0.33, 0.73])
    for i, u in enumerate(d["ups"][:16]):
        t1, t2 = (w[np.isfinite(w)] for w in u); L = []
        for k in range(len(t1) - 1):
            j = np.searchsorted(t2, t1[k] - 1e-15)
            if j < len(t2): L.append((t2[j] - t1[k]) / (t1[k + 1] - t1[k]))
        L = np.array(L)
        if L[0] > 0.5: continue
        Lw = np.where(L > 0.9, L - 1, L); inp = abs(Lw[-1]) < 0.1; st = dict(color=PS.INK if inp else PS.SLATE, lw=PS.LW["data"], dashes=() if inp else PS.DASH["second"])
        print(d["tags"][i], "first lag", round(float(L[0]), 5), "last", round(float(Lw[-1]), 5)); n = np.arange(1, len(L) + 1)
        a.plot(n, Lw, **st); b.semilogy(n, np.clip(abs(Lw - (0 if inp else 0.5)), 1e-9, None), **st)
    a.set(xlim=(1, 40), ylim=(0, 0.52), xlabel="Cycle", ylabel=r"Lag $\varphi$"); a.set_yticks([0, 0.25, 0.5]); a.set_yticklabels(["0", "0.25", "0.5"]); b.set(xlim=(1, 40), ylim=(1e-5, 1), xlabel="Cycle", ylabel="Distance from final lag"); b.set_yticks([1e-5, 1e-3, 1e-1])
    for x in (a, b): x.set_xticks([1, 20, 40])
    a.text(38, 0.43, "anti-phase", ha="right", va="top", fontsize=FS, color=PS.SLATE); a.text(38, 0.02, "in phase", ha="right", va="bottom", fontsize=FS); PS.panel_tag(a, "a"); PS.panel_tag(b, "b")
    save(f, "fig_s5_offsets_supp_v2")


if __name__ == "__main__":
    for a in sys.argv[1:]: globals()[a]()
