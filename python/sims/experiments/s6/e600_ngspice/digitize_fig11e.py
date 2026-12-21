"""E6.00 ngspice lineage: read-off of Messaris et al. 2021 Fig. 11(e) (printed waveform).

Written before any ngspice run of this lineage. Renders PDF page 13 at 600 dpi with pdftoppm,
crops panel (e), calibrates the three axes from the printed tick marks and extracts the red
(v_m, right axis) and blue (i_m, left axis) curves by colour. Nothing here reads simulation output.

Usage: python3 -I digitize_fig11e.py <pdf> <scratch_dir> <out_json>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PDF, SCR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SCR.mkdir(parents=True, exist_ok=True)
pdf_sha = hashlib.sha256(PDF.read_bytes()).hexdigest()
subprocess.run(["pdftoppm", "-f", "13", "-l", "13", "-r", "600", "-png", str(PDF), str(SCR / "hi")], check=True)
page = Image.open(SCR / "hi-13.png").convert("RGB")
CROP = (3700, 460, 4720, 1360)  # page pixels at 600 dpi, panel (d)+(e)
im = np.asarray(page.crop(CROP)).astype(int)
H, W, _ = im.shape
dark = im.sum(axis=2) < 200
red = (im[:, :, 0] > 180) & (im[:, :, 1] < 90) & (im[:, :, 2] < 90)
blue = (im[:, :, 2] > 180) & (im[:, :, 0] < 90) & (im[:, :, 1] < 90)


def runs(idx):
    out, s, p = [], None, None
    for i in idx:
        if s is None:
            s = p = i
        elif i == p + 1:
            p = i
        else:
            out.append((s + p) / 2.0)
            s = p = i
    if s is not None:
        out.append((s + p) / 2.0)
    return out


# --- axis calibration from tick marks (outward ticks) ---
xt = runs(np.where(dark[716:730, :].sum(axis=0) >= 8)[0])          # bottom axis ticks
yl = runs(np.where(dark[:, 165:183].sum(axis=1) >= 8)[0])          # left axis ticks
yr = runs(np.where(dark[:, 822:840].sum(axis=1) >= 8)[0])          # right axis ticks
xt = [x for x in xt]
assert len(xt) == 6, xt
t_ticks = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
pt = np.polyfit(np.array(xt), t_ticks, 1)                           # t[us] = pt0*x + pt1
yl_plot = [y for y in yl if 380 < y < 715]
assert len(yl_plot) == 3, yl
i_ticks = np.array([4.0, 2.0, 0.0])                                 # mA, top to bottom
pi = np.polyfit(np.array(sorted(yl_plot)), i_ticks, 1)
yr_plot = [y for y in yr if 380 < y < 715]
assert len(yr_plot) == 3, yr
v_ticks = np.array([1.0, 0.5, 0.0])
pv = np.polyfit(np.array(sorted(yr_plot)), v_ticks, 1)
res_t = np.polyval(pt, xt) - t_ticks
res_i = np.polyval(pi, sorted(yl_plot)) - i_ticks
res_v = np.polyval(pv, sorted(yr_plot)) - v_ticks

X0, X1 = 190, 816  # interior of plot frame (left axis ~185-189, right ~817-821)
Y0, Y1 = 386, 710

# --- line widths (vertical extent in flat stretches) ---
def vext(mask, x):
    ys = np.where(mask[Y0:Y1, x])[0]
    return (ys.max() - ys.min() + 1) if ys.size else 0

# blue baseline is flat between spikes; take median vertical extent at columns with only baseline
blue_cols = [x for x in range(X0, X1) if blue[Y0:Y1, x].any()]
bw = [vext(blue, x) for x in blue_cols]
blue_lw = float(np.median([w for w in bw if 0 < w < 15]))

# --- blue spikes ---
i_of_y = lambda y: np.polyval(pi, y)
v_of_y = lambda y: np.polyval(pv, y)
t_of_x = lambda x: np.polyval(pt, x)
thr_y = np.polyval(np.polyfit(i_ticks, sorted(yl_plot)[::-1], 1), 1.0)  # y of 1 mA
spk_cols = [x for x in range(X0, X1) if blue[Y0:Y1, x].any() and (np.where(blue[Y0:Y1, x])[0].min() + Y0) < thr_y]
spikes = []
for grp in np.split(np.array(spk_cols), np.where(np.diff(spk_cols) > 3)[0] + 1):
    if grp.size == 0:
        continue
    tops = [np.where(blue[Y0:Y1, x])[0].min() + Y0 for x in grp]
    k = int(np.argmin(tops))
    top_y = tops[k]
    spikes.append({
        "x_first_above_1mA": int(grp[0]), "x_last_above_1mA": int(grp[-1]), "x_peak": int(grp[k]),
        "t_rise_us": float(t_of_x(grp[0])), "t_fall_us": float(t_of_x(grp[-1])),
        "t_peak_us": float(t_of_x(grp[k])),
        "i_peak_top_edge_mA": float(i_of_y(top_y)),
        "i_peak_centre_mA": float(i_of_y(top_y + blue_lw / 2.0)),
    })

# --- red curve: per-column centre of red pixels where the column has a single red run ---
red_cent = {}
for x in range(X0, X1):
    ys = np.where(red[Y0:Y1, x])[0]
    if ys.size == 0:
        continue
    rr = np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)
    if len(rr) == 1:
        red_cent[x] = (ys.min() + Y0, ys.max() + Y0)
red_x = np.array(sorted(red_cent))
red_top = np.array([red_cent[x][0] for x in red_x])
red_bot = np.array([red_cent[x][1] for x in red_x])
# ramp slope from the first ramp (t in 0.05..0.25 us), using the column centre
sel = (t_of_x(red_x) > 0.05) & (t_of_x(red_x) < 0.25)
ramp = np.polyfit(t_of_x(red_x[sel]), v_of_y((red_top[sel] + red_bot[sel]) / 2.0), 1)
# red line thickness: vertical extent on the ramp times cos(angle)
pix_slope = abs(np.polyfit(red_x[sel], (red_top[sel] + red_bot[sel]) / 2.0, 1)[0])
red_lw = float(np.median(red_bot[sel] - red_top[sel] + 1) / np.sqrt(1 + pix_slope ** 2))

# per-cycle extremes of v_m: peaks (min y) and troughs (max y) between spikes
v_peaks, v_troughs = [], []
edges = [X0] + [s["x_peak"] for s in spikes] + [X1]
for a, b in zip(edges[:-1], edges[1:]):
    m = (red_x > a - 25) & (red_x < b + 3)
    if m.sum() < 5:
        continue
    j = int(np.argmin(red_top[m]))
    pk = {"t_us": float(t_of_x(red_x[m][j])), "v_top_edge_V": float(v_of_y(red_top[m][j])),
          "v_centre_V": float(v_of_y(red_top[m][j] + red_lw / 2.0))}
    if not v_peaks or abs(v_peaks[-1]["t_us"] - pk["t_us"]) > 0.01:  # drop duplicate from overlapping windows
        v_peaks.append(pk)
for s0, s1 in zip(spikes, spikes[1:] + [None]):
    a = s0["x_peak"]
    b = s1["x_peak"] if s1 else X1
    m = (red_x > a) & (red_x < b)
    if m.sum() < 5:
        continue
    j = int(np.argmax(red_bot[m]))
    v_troughs.append({"t_us": float(t_of_x(red_x[m][j])), "v_bottom_edge_V": float(v_of_y(red_bot[m][j])),
                      "v_centre_V": float(v_of_y(red_bot[m][j] - red_lw / 2.0))})

px_t = abs(pt[0]); px_v = abs(pv[0]); px_i = abs(pi[0])
spike_t = np.array([s["t_rise_us"] for s in spikes])
out = {
    "source": "Messaris et al. 2021, IEEE TCAS-I 68(12) 4979-4992, Fig. 11(e), journal p.4991 (PDF p.13)",
    "pdf_path": str(PDF), "pdf_sha256": pdf_sha, "render": "pdftoppm -r 600, page 13", "crop_px": CROP,
    "calibration": {
        "t_ticks_px": xt, "t_us_per_px": float(pt[0]), "t_tick_residual_us": res_t.tolist(),
        "i_ticks_px(top..bottom)": sorted(yl_plot), "i_mA_per_px": float(pi[0]), "i_tick_residual_mA": res_i.tolist(),
        "v_ticks_px(top..bottom)": sorted(yr_plot), "v_V_per_px": float(pv[0]), "v_tick_residual_V": res_v.tolist(),
    },
    "line_width_px": {"blue": blue_lw, "red": red_lw},
    "one_pixel_equals": {"t_us": float(px_t), "v_V": float(px_v), "i_mA": float(px_i)},
    "spikes_i_m": spikes,
    "spike_rise_spacing_us": np.diff(spike_t).tolist(),
    "mean_spike_spacing_us": float(np.mean(np.diff(spike_t))) if spike_t.size > 1 else None,
    "first_ramp_slope_V_per_us": float(ramp[0]), "first_ramp_intercept_V": float(ramp[1]),
    "v_m_peaks": v_peaks, "v_m_troughs": v_troughs,
    "uncertainty_note": ("Read-off uncertainty: tick calibration +-1 px; curve centre +-(half line width) "
                         "+-1 px; times +-2 px, voltages +-3 px, currents +-3 px (blue spikes are a few px wide, "
                         "so the printed peak may be clipped by the plotting resolution)."),
    "uncertainty_estimate": {"t_us": float(2 * px_t), "v_V": float(3 * px_v), "i_mA": float(3 * px_i)},
}
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
