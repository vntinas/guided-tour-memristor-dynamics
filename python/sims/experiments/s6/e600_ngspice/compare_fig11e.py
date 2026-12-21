"""E6.00 ngspice lineage: compare the ngspice F11 and F11-V1 waveforms with the printed Fig. 11(e).

Usage: python3 -I compare_fig11e.py <data_dir> <readoff_json> <page_png_600dpi> <out_json> <out_png>

Reads the declared runs R00a_ngB and R00b_ngB (accepted points over t in [0, 1] us, start (0 V, 300 K))
and the Fig. 11(e) read-off of digitize_fig11e.py. Compares the quantities the read-off resolves:
first-ramp slope, the times at which i_m rises above and falls below 1 mA, the spike spacing, the
peak i_m, and the v_m peaks and troughs. v_m is the terminal voltage of the device in the schematic,
which is the node voltage V(vc) in both cells (F11: across M; F11-V1: across M* = Re + M).
Nothing is fitted or tuned; differences are reported against the read-off uncertainty.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e600_lib as L  # noqa: E402

DATA, RO, PNG, OUTJ, OUTP = (Path(a) for a in sys.argv[1:6])
ro = json.loads(RO.read_text())
cal = ro["calibration"]
pt = np.polyfit(cal["t_ticks_px"], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
pi = np.polyfit(cal["i_ticks_px(top..bottom)"], [4.0, 2.0, 0.0], 1)
pv = np.polyfit(cal["v_ticks_px(top..bottom)"], [1.0, 0.5, 0.0], 1)
unc = ro["uncertainty_estimate"]
half_w_us = 0.5 * ro["line_width_px"]["blue"] * ro["one_pixel_equals"]["t_us"]


def cross(t, y, lev, d):
    k = np.where((y[:-1] <= lev) & (y[1:] > lev))[0] if d > 0 else np.where((y[:-1] > lev) & (y[1:] <= lev))[0]
    return t[k] + (lev - y[k]) / (y[k + 1] - y[k]) * (t[k + 1] - t[k])


def sim_quantities(run):
    meta = json.loads((DATA / f"{run}_run.json").read_text())
    z = np.load(meta.get("traj_path", str(DATA / f"{run}_traj.npz")))
    t, V, T = z["time_s"], z["V_state_V"], z["T_K"]
    m = t <= 1.0e-6 + 1e-12
    t, V, T = t[m], V[m], T[m]
    i, _ = L.device(meta["cell"], V, T)
    tu = t * 1e6
    sel = (tu > 0.05) & (tu < 0.25)
    slope = np.polyfit(tu[sel], V[sel], 1)
    rise = cross(tu, i * 1e3, 1.0, +1)
    fall = cross(tu, i * 1e3, 1.0, -1)
    spikes = []
    for a in rise:
        b = fall[fall > a][0] if np.any(fall > a) else 1.0
        mm = (tu >= a) & (tu <= b)
        k = np.argmax(i[mm])
        spikes.append({"t_rise_us": float(a), "t_fall_us": float(b), "t_peak_us": float(tu[mm][k]),
                       "i_peak_mA": float(i[mm][k] * 1e3)})
    # v_m peaks (max before each spike) and troughs (min after each spike)
    edges = [0.0] + [s["t_peak_us"] for s in spikes] + [1.0]
    peaks, troughs = [], []
    for k, s in enumerate(spikes):
        mm = (tu >= edges[k]) & (tu <= s["t_peak_us"] + 0.01)
        j = np.argmax(V[mm])
        peaks.append({"t_us": float(tu[mm][j]), "v_V": float(V[mm][j])})
        mm = (tu >= s["t_peak_us"]) & (tu <= edges[k + 2])
        j = np.argmin(V[mm])
        if tu[mm][j] < edges[k + 2] - 1e-6:   # a trough inside the window, not the window end
            troughs.append({"t_us": float(tu[mm][j]), "v_V": float(V[mm][j])})
    return {"cell": meta["cell"], "first_ramp_slope_V_per_us": float(slope[0]),
            "first_ramp_intercept_V": float(slope[1]), "spikes": spikes,
            "spike_rise_spacing_us": np.diff([s["t_rise_us"] for s in spikes]).tolist(),
            "v_m_peaks": peaks, "v_m_troughs": troughs,
            "traj_sha256": meta["sha256"]["traj_npz"]}, (tu, V, i * 1e3)


printed = {
    "first_ramp_slope_V_per_us": ro["first_ramp_slope_V_per_us"],
    "spike_t_rise_us": [s["t_rise_us"] for s in ro["spikes_i_m"]],
    "spike_t_fall_us": [s["t_fall_us"] for s in ro["spikes_i_m"]],
    "spike_t_peak_us": [s["t_peak_us"] for s in ro["spikes_i_m"]],
    "i_peak_centre_mA": [s["i_peak_centre_mA"] for s in ro["spikes_i_m"]],
    "i_peak_top_edge_mA": [s["i_peak_top_edge_mA"] for s in ro["spikes_i_m"]],
    "mean_spike_spacing_us": ro["mean_spike_spacing_us"],
    "v_m_peaks_centre_V": [p["v_centre_V"] for p in ro["v_m_peaks"]],
    "v_m_troughs_centre_V": [p["v_centre_V"] for p in ro["v_m_troughs"]],
    "v_m_peak_times_us": [p["t_us"] for p in ro["v_m_peaks"]],
    "v_m_trough_times_us": [p["t_us"] for p in ro["v_m_troughs"]],
}
out = {"what": "E6.00 Fig. 11(e) comparison (printed waveform vs ngspice Form B, declared runs)",
       "readoff_sha256": hashlib.sha256(RO.read_bytes()).hexdigest(),
       "readoff_uncertainty": unc, "printed": printed, "blue_half_line_width_us": half_w_us,
       "printed_mean_spacing_resolution_us": (2 ** 0.5) * ro["one_pixel_equals"]["t_us"] / 4,
       "cells": {}}
curves = {}
for run in ("R00a_ngB", "R00b_ngB"):
    q, cv = sim_quantities(run)
    curves[q["cell"]] = cv
    n = min(len(q["spikes"]), len(printed["spike_t_rise_us"]))
    d = {
        "ramp_slope_diff_V_per_us": q["first_ramp_slope_V_per_us"] - printed["first_ramp_slope_V_per_us"],
        "n_spikes_in_1us_sim": len(q["spikes"]), "n_spikes_in_1us_printed": len(printed["spike_t_rise_us"]),
        "t_rise_diff_us": [q["spikes"][k]["t_rise_us"] - printed["spike_t_rise_us"][k] for k in range(n)],
        # the printed rise is a vertical stroke ro["line_width_px"]["blue"] px wide; its first column above
        # 1 mA is the stroke's left edge, so the stroke centre is half a line width later
        "t_rise_diff_vs_stroke_centre_us": [q["spikes"][k]["t_rise_us"] - (printed["spike_t_rise_us"][k] + half_w_us)
                                            for k in range(n)],
        "t_fall_diff_us": [q["spikes"][k]["t_fall_us"] - printed["spike_t_fall_us"][k] for k in range(n)],
        "spike_width_above_1mA_sim_us": [s["t_fall_us"] - s["t_rise_us"] for s in q["spikes"]],
        "spike_width_above_1mA_printed_us": [b - a for a, b in zip(printed["spike_t_rise_us"], printed["spike_t_fall_us"])],
        "i_peak_diff_vs_centre_mA": [q["spikes"][k]["i_peak_mA"] - printed["i_peak_centre_mA"][k] for k in range(n)],
        "mean_spacing_sim_us": float(np.mean(q["spike_rise_spacing_us"])) if q["spike_rise_spacing_us"] else None,
        "v_peak_diff_V": [q["v_m_peaks"][k]["v_V"] - printed["v_m_peaks_centre_V"][k] for k in range(min(len(q["v_m_peaks"]), len(printed["v_m_peaks_centre_V"])))],
        "v_trough_diff_V": [q["v_m_troughs"][k]["v_V"] - printed["v_m_troughs_centre_V"][k] for k in range(min(len(q["v_m_troughs"]), len(printed["v_m_troughs_centre_V"])))],
    }
    if d["mean_spacing_sim_us"] is not None:
        d["mean_spacing_diff_us"] = d["mean_spacing_sim_us"] - printed["mean_spike_spacing_us"]
        d["mean_spacing_rel_diff"] = d["mean_spacing_diff_us"] / printed["mean_spike_spacing_us"]
        d["mean_spacing_diff_px"] = d["mean_spacing_diff_us"] / ro["one_pixel_equals"]["t_us"]
    out["cells"][q["cell"]] = {"sim": q, "diff_sim_minus_printed": d}

out["note"] = ("Read-off uncertainty (digitize_fig11e.py): t +-%.4f us, v +-%.4f V, i +-%.4f mA. The printed spike "
               "spacing is quantised to whole pixels (1 px = %.5f us)." % (unc["t_us"], unc["v_V"], unc["i_mA"],
                                                                         ro["one_pixel_equals"]["t_us"]))
OUTJ.write_text(json.dumps(out, indent=1))

# ---- overlay figure on the printed panel ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

page = Image.open(PNG).convert("RGB")
crop = np.asarray(page.crop(tuple(ro["crop_px"])))
x_of_t = lambda tu: (tu - pt[1]) / pt[0]
y_of_i = lambda imA: (imA - pi[1]) / pi[0]
y_of_v = lambda vV: (vV - pv[1]) / pv[0]
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), dpi=130)
for ax, cell, title in ((axs[0], "F11", "F11 (C across M), ngspice Form B"),
                        (axs[1], "F11V1", "F11-V1 (C across M* = Re + M), ngspice Form B")):
    ax.imshow(crop, alpha=0.55)
    tu, V, imA = curves[cell]
    ax.plot(x_of_t(tu), y_of_v(V), color="#1b7837", lw=1.0, label="ngspice v_m = V(vc)")
    ax.plot(x_of_t(tu), y_of_i(imA), color="#762a83", lw=1.0, label="ngspice i_m")
    ax.set_xlim(150, 860)
    ax.set_ylim(760, 360)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
fig.suptitle("Messaris et al. 2021 Fig. 11(e) (printed, faded red v_m and blue i_m) with ngspice overlays, "
             "t in [0, 1] us from (0 V, 300 K)", fontsize=10)
fig.tight_layout()
fig.savefig(OUTP)
print(json.dumps({c: out["cells"][c]["diff_sim_minus_printed"] for c in out["cells"]}, indent=1))
