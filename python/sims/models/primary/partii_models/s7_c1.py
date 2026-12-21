"""S7-C1 readout reconciliation against SI Fig. S27 (S07 S7-C1, A07.5), primary lineage.

Spec text used (S07 S7-C1, l.531-548 of the pre-note text, with the A07.5 dated note):

* Method. Extract the embedded raster (``pdfimages -png -f 39 -l 39`` on the SI). Calibrate the
  axes on the tick marks. Digitize the blue curve per pixel column, excluding the inset. Compare
  four laws, ``printed`` and ``halfK`` (M-NEU 3.2), each with Vth 0.20 and 0.22 V, plus the M-MOS
  convention, all at ``K = 3.75e-4``, ``Rl = 47 kOhm``, ``Vdd = 1 V``. Also do a free fit of
  ``(Vth, K Rl)`` under halfK.
* Outputs. Digitized points (csv), per-law rms and max error, count of columns without a solution.
* Acceptance (``verify/s07_tolerances.json`` group ``s07_limits.acceptance.S7-C1``, read, never
  edited): the selected law has rms <= 5 mV and max <= 10 mV; the free fit has ``Vth`` within
  +-0.005 V of the selected value. A07.5: "the selected law" reads halfK and "the selected value"
  reads 0.20 V. Nothing is re-selected. A failure blocks every Section 7 EV-OUT claim and changes
  neither the law nor the threshold.

"Both levels" (task text; A07.5): every law is evaluated at Vth 0.20 V (primary) and at 0.22 V
(the T7P sensitivity row / printed caption value); the M-MOS convention is also run at both.

Conventions of this driver (declared before the first run):

* Pixel ``(row i, column j)`` of the raster has its centre at continuous image coordinates
  ``(i + 0.5, j + 0.5)`` (the convention of S07 C.3's "column 140.5").
* Tick marks: matplotlib draws them outside the frame. The frame spines are the long dark
  pixel runs; x ticks are read in the rows 3-8 px below the bottom spine, y ticks in the columns
  3-8 px left of the left spine. Each tick centre is the darkness-weighted centroid
  (darkness = 255 - mean(RGB)) of its connected group of columns (rows) with mean darkness > 20.
  Six ticks per axis at 0.0, 0.2, ..., 1.0 (the printed tick labels); the calibration is the
  least-squares line through the six (residuals reported).
* Blue curve: pixels inside the frame with ``B - R >= 10`` and ``B >= G`` (matplotlib C0 is
  (31, 119, 180)); weight ``alpha = clip((255 - R)/(255 - 34), 0, 1)`` (antialiased coverage).
  Per column the curve value is the alpha-weighted centroid row. Columns whose centre lies outside
  ``0 <= Vgs <= 1`` are dropped. The inset is the bounding box (padded by 3 px) of the neutral
  dark (black/grey line art) and red pixels inside the frame; blue pixels inside it are excluded
  (their number is reported). (A first attempt used "non-white, non-blue" pixels; it swallowed
  the curve's faint antialiased edge pixels, so the box covered the whole curve and the run
  stopped with zero columns before any law was evaluated. Changed before any result existed.)
* Error per column = law ``Vds(Vgs_col)`` minus digitized ``Vds``. Columns where a law has no
  self-consistent branch (``printed`` only, M-NEU D8) are counted and left out of its rms/max.
* M-MOS convention: the primary's M-MOS channel law ``mosfet.channel_current_scalar`` (saturation
  ``K ov^2``, triode ``K (2 ov - Vds) Vds``) with S8 ``Vdd - Vds = Ids Rl``, solved for ``Vds`` by
  brentq on ``[0, Vdd]`` (unique root: the left side decreases and the right side does not).
* Free fit: ``scipy.optimize.least_squares`` on the halfK residuals over all columns, parameters
  ``(Vth, a = K Rl)`` with ``Vdd = 1 V`` (halfK depends on K and Rl only through ``a``; S07 A.4),
  start ``(0.20, 17.625)``.

Informational rows (no verdict): the S07 C.3 calibration constants
(x: 0.0 at 140.5, 1.0 at 632.5; y: 0.0 at 354.5, 1.0 at 37.5) applied to the same pixels; an
unweighted per-column median of the strict-blue pixels (``B - R > 30``) as a second estimator of
the same pixels; and the digitized ``Vgs`` at ``Vds = Vdd/2`` against the EV-OUT levels
``V_half`` (A07.5). None of these is the verifier's second digitization (S07 S7-C1 independent
verification), which is not done here.

Outputs (``data/s7/c1/primary/``): ``raster/p39-000.png`` (the extracted raster),
``fig_s27_digitized.csv``, ``c1_law_errors.csv``, ``c1_summary.json``, ``SHA256SUMS``.

Run from ``PartII_sims/models/primary``::

    nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 \\
        -B -m partii_models.s7_c1
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from PIL import Image
from scipy.optimize import brentq, least_squares

from . import neuron as nm
from . import mosfet as mos

HERE = Path(__file__).resolve().parent
SIMS = HERE.parents[2]                                   # PartII_sims/
GT = SIMS.parent
TOL_PATH = SIMS / "verify" / "s07_tolerances.json"
OUT = SIMS / "data" / "s7" / "c1" / "primary"
SI_PDF = GT / "New_Literature" / "41928_2025_1488_MOESM1_ESM.pdf"
SI_SHA256 = "634f304a45d0092ee3172e523119f9f57b7d1315c0db4d0d87853663151b0dd7"   # M-NEU 1
PDFIMAGES = "/opt/homebrew/bin/pdfimages"

K = 3.75e-4          # A V^-2 (SI p. 39; S07 S7-C1)
RL = 47e3            # ohm
VDD = 1.0            # V
VTH_LEVELS = (0.20, 0.22)
SELECTED = ("halfK", 0.20)   # A07.5: nothing is re-selected

TICK_VALUES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
C3_CAL = dict(x0=140.5, x1=632.5, y0=354.5, y1=37.5)    # S07 C.3 [ORIENT], informational

TOL = json.loads(TOL_PATH.read_text())
C1 = TOL["s07_limits"]["acceptance"]["S7-C1"]
LIM_RMS = float(C1["selected_law_rms"]["value"])
LIM_MAX = float(C1["selected_law_max"]["value"])
LIM_VTH = float(C1["free_fit_Vth"]["value"])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# raster and calibration
# ---------------------------------------------------------------------------------------------


def extract_raster(out_dir: Path) -> Path:
    """``pdfimages -png -f 39 -l 39 <SI> <prefix>`` into a fresh directory (S07 S7-C1)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    subprocess.run([PDFIMAGES, "-png", "-f", "39", "-l", "39", str(SI_PDF), str(out_dir / "p39")],
                   check=True)
    pngs = sorted(out_dir.glob("p39-*.png"))
    if len(pngs) != 1:
        raise RuntimeError(f"expected one raster on SI PDF p. 39, found {len(pngs)}")
    return pngs[0]


def _groups(profile: np.ndarray, thr: float) -> list[tuple[int, int]]:
    """Connected index runs where ``profile > thr``: list of (start, stop_exclusive)."""
    on = profile > thr
    runs, i, n = [], 0, len(profile)
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def find_frame(dark: np.ndarray) -> dict:
    """Frame spines: columns / rows whose dark-pixel count exceeds half the image extent."""
    H, W = dark.shape
    cols = np.nonzero(dark.sum(axis=0) > 0.5 * H)[0]
    rows = np.nonzero(dark.sum(axis=1) > 0.5 * W)[0]
    cg = _groups(np.isin(np.arange(W), cols).astype(float), 0.5)
    rg = _groups(np.isin(np.arange(H), rows).astype(float), 0.5)
    if len(cg) != 2 or len(rg) != 2:
        raise RuntimeError(f"frame not found: column runs {cg}, row runs {rg}")
    return dict(left=cg[0], right=cg[1], top=rg[0], bottom=rg[1])


def find_ticks(dk: np.ndarray, frame: dict) -> dict:
    """Tick centres (continuous coordinates, pixel centre = index + 0.5)."""
    b0 = frame["bottom"][1]                       # first row below the bottom spine
    l0 = frame["left"][0]                         # first column of the left spine
    xprof = dk[b0 + 2:b0 + 8, :].mean(axis=0)
    yprof = dk[:, l0 - 8:l0 - 2].mean(axis=1)
    out = {}
    for name, prof in (("x", xprof), ("y", yprof)):
        runs = _groups(prof, 20.0)
        cents = []
        for (a, b) in runs:
            idx = np.arange(a, b)
            w = prof[a:b]
            cents.append(dict(run=[int(a), int(b)], centre=float((idx * w).sum() / w.sum() + 0.5),
                              peak_darkness=float(w.max())))
        out[name] = cents
    return out


def calibrate(ticks: dict) -> dict:
    """Least-squares lines through the six ticks per axis; returns pixel positions of 0 and 1."""
    xs = [t["centre"] for t in ticks["x"]]
    ys = [t["centre"] for t in ticks["y"]]
    if len(xs) != 6 or len(ys) != 6:
        raise RuntimeError(f"expected 6 ticks per axis, found x {len(xs)}, y {len(ys)}")
    vx = np.array(TICK_VALUES)
    vy = np.array(TICK_VALUES[::-1])               # y ticks are found top (1.0) to bottom (0.0)
    px = np.polyfit(vx, xs, 1)
    py = np.polyfit(vy, ys, 1)
    resx = np.array(xs) - np.polyval(px, vx)
    resy = np.array(ys) - np.polyval(py, vy)
    return dict(x0=float(np.polyval(px, 0.0)), x1=float(np.polyval(px, 1.0)),
                y0=float(np.polyval(py, 0.0)), y1=float(np.polyval(py, 1.0)),
                x_tick_centres=xs, y_tick_centres=ys,
                x_tick_residual_px_max=float(np.abs(resx).max()),
                y_tick_residual_px_max=float(np.abs(resy).max()),
                px_per_V_x=float(px[0]), px_per_V_y=float(-py[0]))


def find_inset(a: np.ndarray, frame: dict, pad: int = 3) -> dict:
    """Bounding box of the inset strictly inside the frame: its neutral dark (black/grey line art,
    ``max - min of RGB < 20`` and ``R + G + B < 600``) and red (``R - G > 60``, ``R - B > 60``)
    pixels. The blue curve and its light antialiased edge pixels are neither."""
    H, W, _ = a.shape
    r0, r1 = frame["top"][1] + 2, frame["bottom"][0] - 2
    c0, c1 = frame["left"][1] + 2, frame["right"][0] - 2
    R, G, B = (a[..., k] for k in range(3))
    neutral_dark = ((a.max(axis=2) - a.min(axis=2)) < 20) & (a.sum(axis=2) < 600)
    red = (R - G > 60) & (R - B > 60)
    m = np.zeros((H, W), bool)
    m[r0:r1, c0:c1] = True
    sel = (neutral_dark | red) & m
    ys, xs = np.nonzero(sel)
    return dict(r0=int(ys.min()) - pad, r1=int(ys.max()) + pad + 1, c0=int(xs.min()) - pad,
                c1=int(xs.max()) + pad + 1, n_pixels=int(sel.sum()), n_red_pixels=int((red & m).sum()))


def digitize(a: np.ndarray, frame: dict, cal: dict, inset: dict) -> tuple[list[dict], dict]:
    """Per-column alpha-weighted centroid of the blue curve (and the strict-blue median)."""
    R, G, B = (a[..., k].astype(float) for k in range(3))
    blue = (B - R >= 10) & (B >= G)
    strict = (B - R > 30) & (B >= G)
    alpha = np.clip((255.0 - R) / (255.0 - 34.0), 0.0, 1.0)
    H, W = R.shape
    inner = np.zeros((H, W), bool)
    inner[frame["top"][1]:frame["bottom"][0], frame["left"][1]:frame["right"][0]] = True
    inset_m = np.zeros((H, W), bool)
    inset_m[inset["r0"]:inset["r1"], inset["c0"]:inset["c1"]] = True
    n_inset_blue = int((blue & inner & inset_m).sum())
    use = blue & inner & ~inset_m
    use_s = strict & inner & ~inset_m
    rows = np.arange(H, dtype=float)
    pts = []
    n_dropped_range = 0
    for j in range(W):
        col = use[:, j]
        if not col.any():
            continue
        w = alpha[col, j]
        if w.sum() <= 0.0:
            continue
        r_c = float((rows[col] * w).sum() / w.sum()) + 0.5
        x_c = j + 0.5
        vgs = (x_c - cal["x0"]) / (cal["x1"] - cal["x0"])
        if vgs < 0.0 or vgs > 1.0:
            n_dropped_range += 1
            continue
        vds = (cal["y0"] - r_c) / (cal["y0"] - cal["y1"])
        cs = use_s[:, j]
        r_med = float(np.median(rows[cs])) + 0.5 if cs.any() else math.nan
        pts.append(dict(column=j, x_px=x_c, row_centroid_px=r_c, Vgs_V=vgs, Vds_V=vds,
                        n_pixels=int(col.sum()), weight=float(w.sum()),
                        row_median_strict_px=r_med,
                        Vds_median_strict_V=(cal["y0"] - r_med) / (cal["y0"] - cal["y1"]),
                        Vgs_C3cal_V=(x_c - C3_CAL["x0"]) / (C3_CAL["x1"] - C3_CAL["x0"]),
                        Vds_C3cal_V=(C3_CAL["y0"] - r_c) / (C3_CAL["y0"] - C3_CAL["y1"])))
    diag = dict(n_blue_pixels_in_inset_excluded=n_inset_blue, n_columns=len(pts),
                n_columns_dropped_outside_0_1=n_dropped_range,
                n_blue_pixels_used=int(use.sum()))
    return pts, diag


# ---------------------------------------------------------------------------------------------
# laws
# ---------------------------------------------------------------------------------------------


def vds_mmos(vgs: float, vth: float, K_: float = K, Rl: float = RL, Vdd: float = VDD) -> float:
    """M-MOS convention (S07 D-S7-3): Vdd - Vds = Rl T(Vgs, Vds), T = primary M-MOS channel law."""
    if vgs - vth <= 0.0:
        return Vdd
    f = lambda d: Vdd - d - Rl * mos.channel_current_scalar(vgs, d, K=K_, vth=vth)
    return brentq(f, 0.0, Vdd, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200)


def law_value(law: str, vgs: float, vth: float) -> float:
    if law in ("printed", "halfK"):
        return nm.readout_vds(vgs, vth, K, RL, VDD, law)[0]
    if law == "M-MOS":
        return vds_mmos(vgs, vth)
    raise ValueError(law)


def law_stats(pts: list[dict], law: str, vth: float, key_x="Vgs_V", key_y="Vds_V") -> dict:
    errs, nos = [], 0
    for q in pts:
        v = law_value(law, q[key_x], vth)
        if not math.isfinite(v):
            nos += 1
            continue
        errs.append(v - q[key_y])
    e = np.array(errs)
    return dict(law=law, Vth_V=vth, n_columns=len(pts), n_columns_without_solution=nos,
                n_compared=int(e.size), rms_V=float(np.sqrt(np.mean(e * e))),
                max_abs_V=float(np.abs(e).max()), mean_V=float(e.mean()))


def free_fit(pts: list[dict]) -> dict:
    vg = np.array([q["Vgs_V"] for q in pts])
    vd = np.array([q["Vds_V"] for q in pts])

    def res(th):
        vth, a = th
        return np.array([nm.readout_vds(g, vth, a, 1.0, VDD, "halfK")[0] for g in vg]) - vd

    sol = least_squares(res, x0=[0.20, K * RL], x_scale=[0.01, 1.0], xtol=1e-14, ftol=1e-14,
                        gtol=1e-14, method="trf")
    r = sol.fun
    return dict(Vth_V=float(sol.x[0]), K_Rl=float(sol.x[1]), K_Rl_nominal=K * RL,
                rms_V=float(np.sqrt(np.mean(r * r))), max_abs_V=float(np.abs(r).max()),
                status=int(sol.status), message=str(sol.message), nfev=int(sol.nfev))


def vgs_at_half(pts: list[dict]) -> float:
    """Digitized Vgs where Vds falls through Vdd/2 (linear interpolation between columns)."""
    for q0, q1 in zip(pts[:-1], pts[1:]):
        if q0["Vds_V"] >= 0.5 * VDD > q1["Vds_V"]:
            f = (q0["Vds_V"] - 0.5 * VDD) / (q0["Vds_V"] - q1["Vds_V"])
            return q0["Vgs_V"] + f * (q1["Vgs_V"] - q0["Vgs_V"])
    return math.nan


# ---------------------------------------------------------------------------------------------


def main() -> int:
    t0 = time.perf_counter()
    if _sha(SI_PDF) != SI_SHA256:
        raise RuntimeError("SI PDF hash differs from M-NEU 1")
    OUT.mkdir(parents=True, exist_ok=True)
    png = extract_raster(OUT / "raster")
    a = np.asarray(Image.open(png).convert("RGB")).astype(int)
    dk = 255.0 - a.mean(axis=2)
    dark = a.sum(axis=2) < 200
    frame = find_frame(dark)
    ticks = find_ticks(dk, frame)
    cal = calibrate(ticks)
    inset = find_inset(a, frame)
    pts, ddiag = digitize(a, frame, cal, inset)

    laws = []
    for law in ("printed", "halfK", "M-MOS"):
        for vth in VTH_LEVELS:
            laws.append(law_stats(pts, law, vth))
    ranking = [f"{d['law']}@{d['Vth_V']:.2f}" for d in sorted(laws, key=lambda d: d["rms_V"])]
    sel = next(d for d in laws if (d["law"], d["Vth_V"]) == SELECTED)
    fit = free_fit(pts)

    acc = dict(
        selected=dict(law=SELECTED[0], Vth_V=SELECTED[1], source="A07.5 (nothing is re-selected)"),
        rms=dict(value_V=sel["rms_V"], limit_V=LIM_RMS, pass_=sel["rms_V"] <= LIM_RMS),
        max=dict(value_V=sel["max_abs_V"], limit_V=LIM_MAX, pass_=sel["max_abs_V"] <= LIM_MAX),
        free_fit_Vth=dict(value_V=fit["Vth_V"], offset_V=fit["Vth_V"] - SELECTED[1], limit_V=LIM_VTH,
                          pass_=abs(fit["Vth_V"] - SELECTED[1]) <= LIM_VTH),
    )
    acc["verdict"] = "PASS" if all(acc[k]["pass_"] for k in ("rms", "max", "free_fit_Vth")) else "FAIL"

    # informational rows
    info_c3 = [law_stats(pts, law, vth, "Vgs_C3cal_V", "Vds_C3cal_V")
               for law in ("printed", "halfK", "M-MOS") for vth in VTH_LEVELS]
    pts_med = [dict(Vgs_V=q["Vgs_V"], Vds_V=q["Vds_median_strict_V"]) for q in pts
               if math.isfinite(q["Vds_median_strict_V"])]
    info_med = [law_stats(pts_med, law, vth) for law in ("halfK",) for vth in VTH_LEVELS]
    vh_dig = vgs_at_half(pts)
    vh_levels = {f"{v:.2f}": nm.v_half(v, K, RL, VDD)[0] for v in VTH_LEVELS}
    flat = [q["Vds_V"] for q in pts if q["Vgs_V"] <= 0.18]

    # outputs ---------------------------------------------------------------------------------
    dig_csv = OUT / "fig_s27_digitized.csv"
    cols = ["column", "x_px", "row_centroid_px", "Vgs_V", "Vds_V", "n_pixels", "weight",
            "row_median_strict_px", "Vds_median_strict_V", "Vgs_C3cal_V", "Vds_C3cal_V"]
    with dig_csv.open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for q in pts:
            wr.writerow([q[c] if isinstance(q[c], int) else repr(float(q[c])) for c in cols])
    err_csv = OUT / "c1_law_errors.csv"
    with err_csv.open("w", newline="") as fh:
        wr = csv.writer(fh)
        hdr = ["column", "Vgs_V", "Vds_digitized_V"]
        keys = [(law, vth) for law in ("printed", "halfK", "M-MOS") for vth in VTH_LEVELS]
        for (law, vth) in keys:
            hdr += [f"{law}@{vth:.2f}_Vds_V", f"{law}@{vth:.2f}_err_V"]
        wr.writerow(hdr)
        for q in pts:
            row = [q["column"], repr(q["Vgs_V"]), repr(q["Vds_V"])]
            for (law, vth) in keys:
                v = law_value(law, q["Vgs_V"], vth)
                row += [repr(v), repr(v - q["Vds_V"]) if math.isfinite(v) else "nan"]
            wr.writerow(row)

    summary = dict(
        experiment="S7-C1 readout reconciliation against SI Fig. S27 (S07 S7-C1; A07.5)",
        lineage="primary (Python)",
        date="2026-11-26",
        source=dict(si_pdf=str(SI_PDF), si_sha256=SI_SHA256, page=39,
                    command=f"{PDFIMAGES} -png -f 39 -l 39 <SI> raster/p39",
                    raster_png=str(png.relative_to(OUT)), raster_sha256=_sha(png),
                    raster_shape_hw=[int(a.shape[0]), int(a.shape[1])]),
        readout_parameters=dict(K_A_per_V2=K, Rl_ohm=RL, Vdd_V=VDD, Vth_levels_V=list(VTH_LEVELS)),
        frame_px=dict((k, [int(v[0]), int(v[1])]) for k, v in frame.items()),
        ticks=ticks,
        calibration=cal,
        calibration_C3_orientation=C3_CAL,
        calibration_offset_vs_C3_px=dict(x0=cal["x0"] - C3_CAL["x0"], x1=cal["x1"] - C3_CAL["x1"],
                                         y0=cal["y0"] - C3_CAL["y0"], y1=cal["y1"] - C3_CAL["y1"]),
        inset_px=inset,
        digitization=ddiag,
        flat_region_check=dict(rule="digitized Vds for Vgs <= 0.18 V (cutoff, law value 1.0 V)",
                               n=len(flat), mean_V=float(np.mean(flat)), min_V=float(np.min(flat)),
                               max_V=float(np.max(flat))),
        laws=laws,
        ranking_by_rms=ranking,
        free_fit_halfK=fit,
        acceptance=acc,
        informational=dict(
            note="no verdict; not the verifier's second digitization",
            same_pixels_with_C3_calibration=info_c3,
            strict_blue_median_estimator_halfK=info_med,
            Vgs_at_Vds_half_digitized_V=vh_dig,
            V_half_levels_V=vh_levels,
            V_half_minus_digitized_V={k: v - vh_dig for k, v in vh_levels.items()},
        ),
        tolerances_file=dict(path=str(TOL_PATH.relative_to(SIMS)), sha256=_sha(TOL_PATH)),
        code=dict(s7_c1_py=_sha(Path(__file__)), neuron_py=_sha(HERE / "neuron.py"),
                  mosfet_py=_sha(HERE / "mosfet.py")),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         pillow=Image.__version__, platform=platform.platform()),
        wall_time_s=time.perf_counter() - t0,
    )
    (OUT / "c1_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    files = [png, dig_csv, err_csv, OUT / "c1_summary.json"]
    (OUT / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.relative_to(OUT)}\n" for f in files))

    print(f"frame {frame}")
    print(f"calibration x0 {cal['x0']:.3f} x1 {cal['x1']:.3f} y0 {cal['y0']:.3f} y1 {cal['y1']:.3f} "
          f"(C3 {C3_CAL}); tick residual max x {cal['x_tick_residual_px_max']:.3f} "
          f"y {cal['y_tick_residual_px_max']:.3f} px")
    print(f"inset {inset}; digitization {ddiag}")
    for d in laws:
        print(f"  {d['law']:8s} Vth {d['Vth_V']:.2f}: rms {d['rms_V'] * 1e3:8.3f} mV  max "
              f"{d['max_abs_V'] * 1e3:8.3f} mV  no-solution columns {d['n_columns_without_solution']}")
    print(f"ranking {ranking}")
    print(f"free fit Vth {fit['Vth_V']:.5f} V, K Rl {fit['K_Rl']:.4f} (rms {fit['rms_V'] * 1e3:.3f} mV)")
    print(f"acceptance {acc['verdict']}: {json.dumps(acc, default=float)}")
    print(f"Vgs at Vds = 0.5 V digitized {vh_dig:.5f}; V_half {vh_levels}")
    return 0 if acc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
