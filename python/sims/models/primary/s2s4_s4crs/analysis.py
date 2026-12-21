"""Trajectory diagnostics of unit s4crs (claims_section04.md 5 definitions, applied to the blind trajectories).

All quantities are evaluated at the A01 arithmetic (expm1, legacy zero) through the gate-passed JART API:
node by the unit's Newton solver (vectorised, bit-identical to the scalar solve used in the ODE), device voltages
``v_A = U - w``, ``v_B = -w`` (Part II axis, DEC-VOLT-CONV), port currents into the OEs, rates, raw algebraic
temperature (S13, unfloored) and raw gamma (S11, unclipped).

Extrema (peak T, peak current, voltage extremes) are taken from the dense output, not from accepted samples: a dense
grid (accepted times plus interior points of every step) locates the extremum, then a golden-section search on the
dense output refines it.  Threshold first passages come from the solver's located events; the 10-90 % levels, which
depend on the end state, are located afterwards on the dense output by Ridders (same interpolant, same root rule).

Convention (declared): a level equal to the initial state of a device counts as passed at ``t = 0`` when the device
then moves away from it in its direction of motion (needed for the listed bins A 0.1->0.2 and B 0.8->0.7 of the
writes from the prepared states); tables WITHOUT that convention are stored too.
"""
from __future__ import annotations

import math

import numpy as np

from .common import jart, LEVELS, RAPID_RATE, SET_BAND, RESET_BAND, OOR, USE_EXPM1
from . import node, devlaw
from .crs_ode import ridders

GOLD = (math.sqrt(5.0) - 1.0) / 2.0
NEAR_LEVEL_TOL = 1e-9


# ---------------------------------------------------------------------------------------------
# Electrical quantities on many states
# ---------------------------------------------------------------------------------------------
def electrical_many(U: float, y: np.ndarray) -> dict:
    """Node, voltages, currents, rates, raw T and gamma at states ``y`` (2, n), vectorised."""
    y = np.asarray(y, dtype=float)
    xA, xB = y[0], y[1]
    w, info = node.solve_arrays(U, xA, xB, return_info=True)
    vA, vB = U - w, -w
    V = np.vstack([vA, vB])
    ev = jart.evaluate(-V, jart.N_of_x(y), oor=OOR, check=False, use_expm1=USE_EXPM1)
    I = -np.asarray(ev.I)                                   # port currents i_m = -I_J
    f = np.asarray(jart.f(V, y, oor=OOR, check=False, use_expm1=USE_EXPM1))
    return dict(w=w, g=info["g"], vA=vA, vB=vB, IA=I[0], IB=I[1], fA=f[0], fB=f[1],
                TA=np.asarray(ev.T)[0], TB=np.asarray(ev.T)[1], gammaA=np.asarray(ev.gamma)[0],
                gammaB=np.asarray(ev.gamma)[1], i_cell=I[0],
                power_balance=U * I[0] - (vA * I[0] + vB * I[1]), kcl=I[0] + I[1])


def quantity_at(U: float, dense, t: float, name: str) -> float:
    x = dense(np.array([t]))
    e = electrical_many(U, x)
    if name in ("xA", "xB"):
        return float(x["AB".index(name[1]), 0])
    if name == "max_abs_f":
        return float(max(abs(e["fA"][0]), abs(e["fB"][0])))
    return float(e[name][0])


def golden_max(fn, a: float, b: float, n_iter: int = 80, log: bool = True) -> tuple[float, float]:
    """Golden-section maximum of ``fn`` on [a, b] (in ln t if ``log`` and a > 0)."""
    if log and a > 0.0:
        lo, hi = math.log(a), math.log(b)
        tr = math.exp
    else:
        lo, hi = a, b
        tr = (lambda z: z)
    c = hi - GOLD * (hi - lo)
    d = lo + GOLD * (hi - lo)
    fc, fd = fn(tr(c)), fn(tr(d))
    for _ in range(n_iter):
        if hi - lo <= 4e-16 * max(abs(lo), abs(hi), 1e-300):
            break
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - GOLD * (hi - lo)
            fc = fn(tr(c))
        else:
            lo, c, fc = c, d, fd
            d = lo + GOLD * (hi - lo)
            fd = fn(tr(d))
    zb = c if fc > fd else d
    return tr(zb), max(fc, fd)


def dense_grid(t_acc: np.ndarray, n_inner: int = 3) -> np.ndarray:
    """Accepted times plus ``n_inner`` interior points per step (geometric where t > 0)."""
    t_acc = np.asarray(t_acc, dtype=float)
    pts = [t_acc]
    for k in range(1, n_inner + 1):
        a, b = t_acc[:-1], t_acc[1:]
        frac = k / (n_inner + 1)
        geo = (a > 0) & (b > a * 1.0000001)
        mid = np.where(geo, np.exp(np.log(np.where(a > 0, a, 1.0)) * (1 - frac) + np.log(np.where(b > 0, b, 1.0)) * frac),
                       a + frac * (b - a))
        pts.append(mid)
    g = np.unique(np.concatenate(pts))
    return g


def refined_extremum(U: float, dense, tg: np.ndarray, qg: np.ndarray, name: str, sign: float) -> dict:
    """Refine the extremum (``sign=+1`` max, ``-1`` min) of quantity ``name`` found on grid ``(tg, qg)``."""
    k = int(np.argmax(sign * qg))
    a = tg[max(k - 1, 0)]
    b = tg[min(k + 1, tg.size - 1)]
    if a == b:
        return dict(t=float(tg[k]), value=float(qg[k]), grid_value=float(qg[k]), refined=False)
    fn = lambda t: sign * quantity_at(U, dense, t, name)  # noqa: E731
    t_star, v_star = golden_max(fn, float(a), float(b), log=(a > 0))
    best_grid = float(qg[k])
    if sign * best_grid > v_star:                         # grid point is better (boundary extremum)
        return dict(t=float(tg[k]), value=best_grid, grid_value=best_grid, refined=False, at_index=k)
    return dict(t=float(t_star), value=float(sign * v_star), grid_value=best_grid, refined=True, at_index=k,
                bracket=[float(a), float(b)])


# ---------------------------------------------------------------------------------------------
# First passages, bins, 10-90 %
# ---------------------------------------------------------------------------------------------
def first_passages(res: dict, x0, x_end) -> dict:
    """First passage time of every level by each device, from the solver's located crossings, in the device's net
    direction of motion; plus the t = 0 start-on-level convention."""
    out = {}
    for j, dev in enumerate("AB"):
        direction = np.sign(x_end[j] - x0[j])
        rec = {}
        for lev in LEVELS:
            key = f"{dev}@{lev:.6g}"
            c = res["crossings"].get(key, dict(t=[], direction=[]))
            ts = [t for t, d in zip(c["t"], c["direction"]) if d == direction]
            first = min(ts) if ts else None
            start_on_level = (x0[j] == lev) and direction != 0
            near = (abs(x0[j] - lev) <= NEAR_LEVEL_TOL) and direction != 0
            rec[f"{lev:.1f}"] = dict(first_event_t=first, n_crossings=len(c["t"]),
                                     n_crossings_in_direction=len(ts), start_on_level=bool(start_on_level),
                                     start_within_1e9_of_level=bool(near), x0_minus_level=float(x0[j] - lev),
                                     first_t_with_start_convention=(0.0 if start_on_level else first),
                                     first_t_with_near_start_convention=(0.0 if near else first))
        out[dev] = dict(direction=float(direction), levels=rec)
    return out


def bin_transits(fp: dict, use_start_convention) -> dict:
    """Fixed-bin transits (claims_section04.md 5): for adjacent levels both passed, the time between their first
    passages; reported per device with the shortest bin.  ``use_start_convention``: True (exact start on a level =
    passage at t = 0), False (located events only) or "near" (start within 1e-9 of a level = passage at t = 0)."""
    out = {}
    key = {True: "first_t_with_start_convention", False: "first_event_t",
           "near": "first_t_with_near_start_convention"}[use_start_convention]
    for dev in "AB":
        d = fp[dev]
        bins = []
        for k in range(len(LEVELS) - 1):
            la, lb = LEVELS[k], LEVELS[k + 1]
            ta = d["levels"][f"{la:.1f}"][key]
            tb = d["levels"][f"{lb:.1f}"][key]
            if ta is None or tb is None:
                continue
            if d["direction"] > 0:
                bins.append(dict(bin=f"{la:.1f}->{lb:.1f}", t_from=ta, t_to=tb, transit_s=tb - ta))
            else:
                bins.append(dict(bin=f"{lb:.1f}->{la:.1f}", t_from=tb, t_to=ta, transit_s=ta - tb))
        shortest = min(bins, key=lambda b: b["transit_s"]) if bins else None
        out[dev] = dict(bins=bins, shortest=shortest, n_bins=len(bins))
    return out


def first_passage_dense(res: dict, j: int, level: float) -> float | None:
    """First time device ``j`` reaches ``level``: first sign change of ``x_j - level`` on accepted states, located by
    Ridders on the dense output (in ln t on (0, t0]-free parts)."""
    t, y = res["t"], res["y"]
    d = y[j] - level
    if d[0] == 0.0:
        return 0.0
    idx = np.nonzero(np.sign(d[1:]) != np.sign(d[0]))[0]
    if idx.size == 0:
        return None
    k = int(idx[0]) + 1
    a, b = float(t[k - 1]), float(t[k])
    dense = res["dense"]
    fn = lambda tt: float(dense(np.array([tt]))[j, 0] - level)  # noqa: E731
    fa, fb = fn(a), fn(b)
    if fa == 0.0:
        return a
    if (fa > 0) == (fb > 0):                       # interpolant disagrees at an end: fall back to accepted values
        fa, fb = float(d[k - 1]), float(d[k])
    return float(ridders(fn, a, b, fa, fb, xtol=4.0 * np.finfo(float).eps * max(abs(a), abs(b))))


def observed_10_90(res: dict) -> dict:
    """observed_10_90 (claims_section04.md 5): time between 10 % and 90 % of the recorded initial-to-final change of
    each device; N/A if |change| < 1e-8."""
    x0 = res["y"][:, 0]
    xe = res["y"][:, -1]
    out = {}
    for j, dev in enumerate("AB"):
        ch = float(xe[j] - x0[j])
        if abs(ch) < 1e-8:
            out[dev] = dict(change=ch, value_s=None, note="N/A (|change| < 1e-8)")
            continue
        l10, l90 = x0[j] + 0.1 * ch, x0[j] + 0.9 * ch
        t10 = first_passage_dense(res, j, l10)
        t90 = first_passage_dense(res, j, l90)
        out[dev] = dict(change=ch, level_10=float(l10), level_90=float(l90), t10_s=t10, t90_s=t90,
                        value_s=(t90 - t10) if (t10 is not None and t90 is not None) else None)
    return out


def rapid_intervals(res: dict) -> dict:
    """Maximal intervals with max(|f_A|, |f_B|) > 1e8 /s (tau_loc < 1 ns), from the located boundary events."""
    rc = res["rapid_crossings"]
    t_end = res["t"][-1]
    per = {}
    for j, dev in enumerate("AB"):
        state = (rc["at_t0"]["abs_fA"] if dev == "A" else rc["at_t0"]["abs_fB"]) > RAPID_RATE
        ivs, start = [], (0.0 if state else None)
        for tt, d in zip(rc[dev]["t"], rc[dev]["direction"]):
            if d > 0 and not state:
                state, start = True, tt
            elif d < 0 and state:
                ivs.append([start, tt])
                state, start = False, None
        if state:
            ivs.append([start, float(t_end)])
        per[dev] = ivs
    allv = sorted(per["A"] + per["B"])
    union = []
    for a, b in allv:
        if union and a <= union[-1][1]:
            union[-1][1] = max(union[-1][1], b)
        else:
            union.append([a, b])
    return dict(A=per["A"], B=per["B"], pair_union=union)


def on_box_passage(res: dict) -> dict:
    """First entry into and last exit from the ON box x_A >= 0.7 and x_B >= 0.7 (event-located)."""
    cand = sorted(set([0.0] + res["crossings"]["A@0.7"]["t"] + res["crossings"]["B@0.7"]["t"] + [float(res["t"][-1])]))
    inside = []
    dense = res["dense"]
    for a, b in zip(cand[:-1], cand[1:]):
        m = 0.5 * (a + b) if a > 0 else (b * 0.5)
        x = dense(np.array([m]))[:, 0]
        inside.append(bool(x[0] >= 0.7 and x[1] >= 0.7))
    ivs = [[a, b] for (a, b), ins in zip(zip(cand[:-1], cand[1:]), inside) if ins]
    merged = []
    for a, b in ivs:
        if merged and a == merged[-1][1]:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return dict(intervals=merged, first_entry_s=(merged[0][0] if merged else None),
                last_exit_s=(merged[-1][1] if merged else None))


# ---------------------------------------------------------------------------------------------
# Segment summary
# ---------------------------------------------------------------------------------------------
def segment_summary(res: dict, *, n_inner: int = 3) -> dict:
    """All diagnostics of one integrated constant-source segment, plus arrays for figures."""
    U = res["U"]
    t_acc, y_acc = res["t"], res["y"]
    e_acc = electrical_many(U, y_acc)
    tg = dense_grid(t_acc, n_inner)
    yg = res["dense"](tg)
    # dense() at accepted times returns the interpolant value; use the accepted state where they coincide
    eg = electrical_many(U, yg)
    x0, xe = y_acc[:, 0], y_acc[:, -1]
    ext = {}
    for name, sign in (("vA", 1), ("vA", -1), ("vB", 1), ("vB", -1), ("TA", 1), ("TB", 1), ("i_cell", 1),
                       ("i_cell", -1), ("TA", -1), ("TB", -1)):
        ext[f"{'max' if sign > 0 else 'min'}_{name}"] = refined_extremum(U, res["dense"], tg, eg[name], name, sign)
    absg = np.abs(np.concatenate([eg["gammaA"], eg["gammaB"], e_acc["gammaA"], e_acc["gammaB"]]))
    fp = first_passages(res, x0, xe)
    excursion = float(max(0.0, np.max(y_acc - 1.0), np.max(-y_acc)))
    excursion_dense = float(max(0.0, np.max(yg - 1.0), np.max(-yg)))
    rate_max = np.maximum(np.abs(eg["fA"]), np.abs(eg["fB"]))
    summ = dict(
        U=U, x0=x0.tolist(), x_end=xe.tolist(), t_end=float(t_acc[-1]),
        n_accepted=int(t_acc.size - 1), n_dense=int(tg.size),
        voltage_range_V=dict(A=[ext["min_vA"]["value"], ext["max_vA"]["value"]],
                             B=[ext["min_vB"]["value"], ext["max_vB"]["value"]]),
        voltage_range_accepted_V=dict(A=[float(e_acc["vA"].min()), float(e_acc["vA"].max())],
                                      B=[float(e_acc["vB"].min()), float(e_acc["vB"].max())]),
        w_range_V=[float(min(e_acc["w"].min(), eg["w"].min())), float(max(e_acc["w"].max(), eg["w"].max()))],
        peak_T_K=dict(A=ext["max_TA"], B=ext["max_TB"]), min_T_raw_K=dict(A=ext["min_TA"], B=ext["min_TB"]),
        min_T_raw_accepted_K=float(min(e_acc["TA"].min(), e_acc["TB"].min())),
        min_T_raw_dense_K=float(min(eg["TA"].min(), eg["TB"].min())),
        max_abs_gamma=float(absg.max()),
        peak_i_cell_A=ext["max_i_cell"], min_i_cell_A=ext["min_i_cell"],
        i_cell_initial_A=float(e_acc["i_cell"][0]), i_cell_final_A=float(e_acc["i_cell"][-1]),
        extrema=ext, first_passages=fp,
        bins_with_start_convention=bin_transits(fp, True), bins_event_only=bin_transits(fp, False),
        bins_with_near_start_convention=bin_transits(fp, "near"),
        observed_10_90=observed_10_90(res), rapid_intervals=rapid_intervals(res),
        on_box=on_box_passage(res),
        max_abs_kcl_accepted_A=float(np.max(np.abs(e_acc["g"]))), max_abs_kcl_dense_A=float(np.max(np.abs(eg["g"]))),
        max_abs_power_balance_W=float(max(np.max(np.abs(e_acc["power_balance"])), np.max(np.abs(eg["power_balance"])))),
        min_passivity_vI_W=float(min(np.min(e_acc["vA"] * e_acc["IA"]), np.min(e_acc["vB"] * e_acc["IB"]),
                                     np.min(eg["vA"] * eg["IA"]), np.min(eg["vB"] * eg["IB"]))),
        signs=dict(min_vA=float(min(e_acc["vA"].min(), eg["vA"].min())), max_vA=float(max(e_acc["vA"].max(), eg["vA"].max())),
                   min_vB=float(min(e_acc["vB"].min(), eg["vB"].min())), max_vB=float(max(e_acc["vB"].max(), eg["vB"].max())),
                   min_w=float(min(e_acc["w"].min(), eg["w"].min())), max_w=float(max(e_acc["w"].max(), eg["w"].max()))),
        excursion_beyond_01_accepted=excursion, excursion_beyond_01_dense=excursion_dense,
        max_abs_f_dense=float(rate_max.max()),
        band_status=dict(A=jart.band_status(float(ext["min_vA"]["value"]), float(ext["max_vA"]["value"])),
                         B=jart.band_status(float(ext["min_vB"]["value"]), float(ext["max_vB"]["value"]))),
        fraction_motion_in_band=_fraction_in_band(tg, yg, eg),
        rapid_mask_dense_fraction=float(np.mean(rate_max > RAPID_RATE)),
    )
    arrays = dict(t=t_acc, y=y_acc, w=e_acc["w"], vA=e_acc["vA"], vB=e_acc["vB"], IA=e_acc["IA"], IB=e_acc["IB"],
                  fA=e_acc["fA"], fB=e_acc["fB"], TA=e_acc["TA"], TB=e_acc["TB"], gammaA=e_acc["gammaA"],
                  gammaB=e_acc["gammaB"], kcl=e_acc["g"],
                  rapid=(np.maximum(np.abs(e_acc["fA"]), np.abs(e_acc["fB"])) > RAPID_RATE),
                  t_dense=tg, y_dense=yg, vA_dense=eg["vA"], vB_dense=eg["vB"], i_dense=eg["i_cell"],
                  TA_dense=eg["TA"], TB_dense=eg["TB"], fA_dense=eg["fA"], fB_dense=eg["fB"],
                  rapid_dense=(rate_max > RAPID_RATE))
    return summ, arrays


def _fraction_in_band(tg, yg, eg) -> dict:
    out = {}
    for j, dev in enumerate("AB"):
        v = eg["v" + dev]
        mid = 0.5 * (v[1:] + v[:-1])
        dx = np.abs(np.diff(yg[j]))
        inb = ((mid >= SET_BAND[0]) & (mid <= SET_BAND[1])) | ((mid >= RESET_BAND[0]) & (mid <= RESET_BAND[1]))
        tot = float(dx.sum())
        out[dev] = dict(total_abs_motion=tot, fraction=(float(dx[inb].sum()) / tot) if tot > 0 else None)
    return out


def static_point(U: float, x) -> dict:
    """Static electrical quantities at one state (weak-read/hold rows: quasi-constant)."""
    e = electrical_many(U, np.asarray(x, dtype=float).reshape(2, 1))
    return {k: float(np.asarray(v)[0]) for k, v in e.items()}
