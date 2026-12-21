#!/usr/bin/env python3
"""render_s4_v4.py -- shortening revision (2 Dec 2026, FIG_SPEC.md): Section 4 figures in style v3.

Data: the verified PartII_sims arrays (MILESTONE_s2s4-v1): data/s2s4/s4crs/primary/fig/FIG-S4-CRSW, FIG-S4-CRSR,
data/s2s4/s4imp/primary/fig/FIG-S4-IMPLY, FIG-S4-WIN. The manuscript's current crs_coordination.pdf,
crs_read_protocol.pdf, imply_coupled_dynamics.pdf and imply_operating_windows.pdf use the PartII_work arrays; the
PartII_sims arrays carry the milestone's data-only replacements (CRS W+0 rapid-mask end 3.2067e-10 s, IMPLY t_op
full-precision values), with no printed number changed. Plotting only; nothing is run.

Writes figures/v4/ :
  crs_v4.pdf    (a) joint state portrait, (b) device states, (c) device voltages against time, (d) interrogation
                current, (e) device states at the protocol stages; hatched rapid-formal interval kept; no text block
  crs_app.pdf   (a) temperature, (b) cell current (old 10 d, e), (c) weak-read currents, (d) weak current at the stages
  imply_v4.pdf  (a) joint state portrait, (b) x_Q, (c) post-read Q current, (d) Delta x_P against duration (shared log
                axis), (e) input classification, (f) interval rows incl. the 36-start rows, (g) load map (shared linear
                axis)
  imply_app.pdf (a) device voltages, (b) temperature, (c) P current, (d) local rate and finite bin, (e) read margins,
                (f) offset grid
Inputs (P, Q) are told apart by marker and the ordinal ramp (encoded twice).

    python -B figures/v4/render_s4_v4.py     (from PartII_sims/)
"""
from __future__ import annotations
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(_REPO + r"/rev\s4figs")
SIMS = Path(_REPO + "/sims")
NEW = HERE.parent / "prod_s4imp" / "root"
sys.path.insert(0, str(SIMS / "figures" / "style"))
import partii_style as PS  # noqa: E402

CW = SIMS / "data/s2s4/s4crs/primary/fig/FIG-S4-CRSW"
CR = SIMS / "data/s2s4/s4crs/primary/fig/FIG-S4-CRSR"
IM = NEW / "data/s2s4/s4imp/primary/fig/FIG-S4-IMPLY"
WI = NEW / "data/s2s4/s4imp/primary/fig/FIG-S4-WIN"
BITSTYLE = {0: "-", 1: "--"}
INPUTS = ["00", "01", "10", "11"]
MK = {"00": "o", "01": "s", "10": "^", "11": "D"}


def save(fig, name, paths):
    out = HERE / name
    PS.save_pdf(fig, out, sources=[str(p) for p in paths])
    with open(out.with_suffix(".sources.sha256"), "w", newline="\n") as fh:
        for p in paths:
            fh.write(f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {Path(p).as_posix()}\n")


def light_cmap():
    return PS._lab_cmap("speed_light", PS.ramp("ord", 9, hi=97, lo=58))


def formal_line(ax, x, y, rapid, color, ls, lw=None):
    lw = lw or PS.LW["data"]
    rapid = np.asarray(rapid, bool)
    edge = rapid.copy(); edge[1:] |= rapid[:-1]; edge[:-1] |= rapid[1:]
    ax.plot(x, np.ma.masked_where(edge, y), color=color, ls=ls, lw=lw)
    ax.plot(x, np.ma.masked_where(~edge, y), color=PS.GRAY, ls=(0, (1, 1)), lw=lw)


def shade_rapid(ax, t, rapid):
    idx = np.flatnonzero(np.asarray(rapid, bool))
    if not len(idx):
        return
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        lo = max(float(t[max(0, g[0] - 1)]), 1e-16); hi = float(t[min(len(t) - 1, g[-1] + 1)])
        ax.axvspan(lo, hi, facecolor=PS.LIGHT, edgecolor=PS.MUTE, hatch="////", lw=0, zorder=0)


def pow10(ax, which="x"):
    from matplotlib.ticker import LogFormatterMathtext
    (ax.xaxis if which == "x" else ax.yaxis).set_major_formatter(LogFormatterMathtext())


# ============================================================================================ CRS
def code_runs(row):
    out, i0 = [], 0
    for i in range(1, len(row) + 1):
        if i == len(row) or row[i] != row[i0]:
            out.append((i0, i - 1, int(row[i0]))); i0 = i
    return out


def imply(plt):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    a = np.load(IM / "panel_a.npz", allow_pickle=False); b = np.load(IM / "panel_b.npz", allow_pickle=False)
    c = np.load(IM / "panel_c.npz", allow_pickle=False); f = np.load(IM / "panel_f.npz", allow_pickle=False)
    wa = np.load(WI / "panel_a.npz", allow_pickle=False); wb = np.load(WI / "panel_b.npz", allow_pickle=False)
    wc = np.load(WI / "panel_c.npz", allow_pickle=False)
    cols = dict(zip(INPUTS, PS.ramp("ord", 4)))
    tau = float(a["tau_sel_s"]) * 1e6
    style = {0: dict(facecolor=PS.TEAL, hatch=None), 1: dict(facecolor=PS.WHITE, hatch="//"),
             2: dict(facecolor=PS.LIGHT, hatch=".."), 3: dict(facecolor=PS.GRAY, hatch=None)}
    # appendix
    d = np.load(IM / "panel_d.npz", allow_pickle=False); e = np.load(IM / "panel_e.npz", allow_pickle=False)
    gg = np.load(IM / "panel_g.npz", allow_pickle=False)
    wd = np.load(WI / "panel_d.npz", allow_pickle=False); we = np.load(WI / "panel_e.npz", allow_pickle=False)
    wf = np.load(WI / "panel_f.npz", allow_pickle=False)
    fig = plt.figure(figsize=(PS.W2_IN, 4.4)); gs = fig.add_gridspec(2, 6)
    axs = {(0, k): fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(3)}
    axs[1, 0] = fig.add_subplot(gs[1, 0:3]); axs[1, 1] = fig.add_subplot(gs[1, 3:6])
    t = d["time_s"] * 1e6; ok = t > 0
    for inp in INPUTS:
        kw = dict(color=cols[inp], lw=PS.LW["data"], marker=MK[inp], ms=3, markevery=0.15, mec=PS.WHITE, mew=0.4)
        axs[0, 0].plot(t[ok], d[f"nominal_{inp}_vQ_V"][ok], label=inp, **kw)
        axs[0, 0].plot(t[ok], d[f"nominal_{inp}_vP_V"][ok], ls="--", **kw)
        axs[0, 1].plot(t[ok], e[f"nominal_{inp}_TQ_K"][ok], **kw)
        axs[0, 1].plot(t[ok], e[f"nominal_{inp}_TP_K"][ok], ls="--", **kw)
        axs[0, 2].plot(t[ok], gg[f"nominal_{inp}_IP_A"][ok] * 1e6, **kw)
    for a_ in (axs[0, 0], axs[0, 1], axs[0, 2]):
        a_.set_xscale("log"); a_.set_xlim(1e-3, 1e3); pow10(a_); a_.set_xlabel(r"time ($\mu$s)")
        a_.axvline(tau, color=PS.INK, dashes=(1, 1.5), lw=PS.LW["thin"])
    axs[0, 0].set(ylabel="device voltage (V)", ylim=(-1.3, 1.2)); axs[0, 0].legend(loc="lower left", ncol=2, title="Q solid, P dashed")
    axs[0, 1].set(ylabel=r"temperature $T$ (K)"); axs[0, 2].set(ylabel=r"current of P ($\mu$A)", ylim=(-120, 100))
    sp = axs[1, 0].get_subplotspec(); axs[1, 0].remove()
    sd = sp.subgridspec(2, 1, height_ratios=[0.6, 1], hspace=0.08)
    av = fig.add_subplot(sd[0]); al = fig.add_subplot(sd[1], sharex=av); lk = wd["loads_ohm"] / 1e3
    av.plot(lk, wd["max_vQ_V"], color=PS.INK, lw=PS.LW["data"], marker="o", ms=3)
    av.axvline(17.5, color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"])
    av.set(ylabel=r"max $v_{\mathrm{Q}}$ (V)", ylim=(0.8, 1.0), yticks=[0.8, 0.9, 1.0])
    al.axhspan(1e-3, 1.0, facecolor=PS.LIGHT, edgecolor=PS.MUTE, hatch="..", lw=0, zorder=0)
    al.semilogy(lk, wd["min_local_time_ns"], color=PS.INK, lw=PS.LW["data"], marker="o", ms=3, label="local time")
    al.semilogy(lk, wd["min_fixed_bin_transit_ns"], color=PS.GRAY, lw=PS.LW["data"], dashes=(5, 2), marker="D", ms=3,
                label="passage between levels")
    al.axhline(1.0, color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"]); al.axvline(17.5, color=PS.MUTE, dashes=(1, 2), lw=PS.LW["thin"])
    al.set(xlabel=r"load (k$\Omega$)", ylabel="time (ns)", ylim=(0.2, 300)); al.legend(loc="upper left"); pow10(al, "y")
    PS.shared_x([av, al])
    am = axs[1, 1]
    for k, inp in enumerate(INPUTS):
        sel = [i for i, n in enumerate(we["case_names"]) if str(n).split("_")[1] == inp]
        m = we["margin_uA"][sel]; nom = np.asarray(we["nominal"])[sel]; xx = np.full(len(sel), k) + np.linspace(-0.3, 0.3, len(sel))
        am.plot(xx[~nom], m[~nom], MK[inp], ms=3.5, mfc=PS.WHITE, mec=cols[inp], mew=0.8, ls="none")
        am.plot(xx[nom], m[nom], MK[inp], ms=4.5, color=cols[inp], mec=PS.INK, mew=0.5, ls="none", zorder=5)
    am.axhline(0, color=PS.INK, lw=PS.LW["thin"]); am.axhspan(-50, 0, facecolor=PS.LIGHT, hatch="..", edgecolor=PS.MUTE, lw=0, zorder=0)
    am.set_yscale("symlog", linthresh=1.0); am.set_yticks([-30, -3, 0, 3, 30]); am.set_yticklabels(["−30", "−3", "0", "3", "30"])
    am.minorticks_off(); am.set(ylim=(-60, 60), xticks=range(4), xlabel="input (P, Q)",
                                                   ylabel=r"read margin ($\mu$A)")
    am.set_xticklabels(INPUTS)
    am.legend(handles=[Line2D([], [], ls="none", marker="o", color=PS.GRAY, mec=PS.INK, label="prepared"),
                       Line2D([], [], ls="none", marker="o", mfc=PS.WHITE, mec=PS.GRAY, label="shifted")],
              loc="lower center", bbox_to_anchor=(0.5, 0.51), ncol=2)
    for a_, l in zip((axs[0, 0], axs[0, 1], axs[0, 2], av, am), "abcde"):
        PS.panel_tag(a_, l)
    save(fig, "imply_app_v3.pdf", [IM / f"panel_{x}.npz" for x in "deg"] + [WI / f"panel_{x}.npz" for x in "de"])


if __name__ == "__main__":
    PS.apply()
    import matplotlib.pyplot as plt
    imply(plt)
