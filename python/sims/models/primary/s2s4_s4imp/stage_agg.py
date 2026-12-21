"""Stage C of unit s4imp: group windows, selection rule, evaluations at the selected pulse, appendix-table metrics and
figure arrays, from the per-case outputs of stage B (no new trajectory; dense solutions are reloaded).

Writes arrays/agg.json, arrays/*.npz, fig/<FIG id>/*.npz + README.md and fig/TAB-S4-IMPLY/table.csv.

Run (from models/primary):  python3 -B -m s2s4_s4imp.stage_agg
"""
from __future__ import annotations

import csv
import math
import pickle
import sys
import time

import mpmath as mp
import numpy as np

from .common import (ARRAYS, CASES, FIG, LOADS, PREP_LOADS, OFFSETS, OFF_CODE, INPUTS, BIN_LEVELS, T_MAX, R_SEL, V_P,
                     V_Q, V_LIMITS, RATE_LIMIT, SET_BAND, RESET_BAND, READ_V, Q_LO, Q_HI, DELTA_P, T_PROVISIONAL,
                     case_name, case_x0, duration_grid_943, scan_grid, write_json, read_json, jart, jm, Timer)
from . import device as dev
from . import node as nd
from . import reads as rd
from . import traj as tj
from . import levels as lv

OFFSET_PAIRS = [(dp, dq) for dp in OFFSETS for dq in OFFSETS]


# ------------------------------------------------------------------------------------------------------------------
# interval algebra (closed intervals [a, b]; a cut by a screen limit t* keeps [a, min(b, t*)] with an open right end)
# ------------------------------------------------------------------------------------------------------------------
def intersect(A, B):
    out = []
    for a0, a1 in A:
        for b0, b1 in B:
            lo, hi = max(a0, b0), min(a1, b1)
            if lo <= hi:
                out.append([lo, hi])
    out.sort()
    return out


def intersect_all(lists):
    cur = [[0.0, T_MAX]]
    for L in lists:
        cur = intersect(cur, L)
    return cur


def cut(ints, tstar):
    """Screened part of closed intervals: tau < t* (t* = None: no violation in the horizon; t* = 0: nothing)."""
    if tstar is None:
        return [list(i) for i in ints], False
    out = []
    for a, b in ints:
        if a < tstar:
            out.append([a, min(b, tstar)])
    return out, True


def widest(ints):
    return max(ints, key=lambda i: i[1] - i[0]) if ints else None


def sel_point(iv):
    a, b = iv
    return math.sqrt(a * b) if a > 0 else 0.5 * b


# ------------------------------------------------------------------------------------------------------------------
def load_case(name):
    return read_json(CASES / f"{name}.json")


_PKL = {}


def load_sol(name):
    if name not in _PKL:
        with open(CASES / f"{name}.pkl", "rb") as fh:
            _PKL[name] = pickle.load(fh)
    return _PKL[name]


def eval_at(name, tau, levels):
    """States, post-read states, read currents, code and margin of one case at duration tau (fresh reads)."""
    c = load_case(name)
    res = load_sol(name)
    p, q = int(c["input"][0]), int(c["input"][1])
    xP0 = c["x0"][0]
    X = tj.states_at(res, np.array([tau]))
    xP, xQ = float(X[0, 0]), float(X[1, 0])
    sP, dP, _ = rd.read_map([xP])
    sQ, dQ, _ = rd.read_map([xQ])
    sP, sQ = float(sP[0]), float(sQ[0])
    IP, IQ = float(rd.read_current(sP)), float(rd.read_current(sQ))
    code = int(rd.classify_direct(sP, sQ, xP0, p, q))
    thr = c["thresholds_current_A"]
    margin = float(rd.output_margin(IQ, p, q, thr["j_lo"], thr["j_hi"]))
    # sequential protocol (S4I-006): Q held at zero bias during the P read: f(0, x_Q) must be exactly 0
    fq0 = float(dev.f_port(0.0, xQ))
    sQ_seq = float(rd.read_map([xQ + 2e-6 * fq0])[0][0])
    E = tj.electrical_vec(c["R_ohm"], [xP], [xQ])
    return dict(name=name, tau_s=tau, x_P=xP, x_Q=xQ, s_P=sP, s_Q=sQ, read_advance_P=float(dP[0]),
                read_advance_Q=float(dQ[0]), I_P_read_A=IP, I_Q_read_A=IQ, code=code,
                expected_output=rd.expected_output(p, q), margin_A=margin, drift_P=sP - xP0,
                sequential_minus_independent_sQ=sQ_seq - sQ, f_zero_bias_Q=fq0,
                w_V=float(E["w"][0]), vP_V=float(E["vP"][0]), vQ_V=float(E["vQ"][0]))


def prefix_metrics(name, t_op, n_log=3000):
    """Max v_Q, peak raw T (both devices), min local time and fixed-bin transits over the prefix [0, t_op]."""
    c = load_case(name)
    res = load_sol(name)
    R = c["R_ohm"]
    t0 = res["t0"]
    z = np.load(CASES / f"{name}.npz")
    tacc = z["t_acc"]
    ts = np.unique(np.r_[0.0, tacc[(tacc > 0) & (tacc < t_op)], np.geomspace(t0, t_op, n_log), t_op])
    X = tj.states_at(res, ts)
    E = tj.electrical_vec(R, X[0], X[1])
    fmax = np.maximum(np.abs(E["fP"]), np.abs(E["fQ"]))
    Tmax = np.maximum(E["TP"], E["TQ"])
    out = {}

    def refine(arr, fn, label):
        k = int(np.argmax(arr))
        if k == 0 or k == ts.size - 1:
            return float(arr[k]), float(ts[k]), "endpoint sample (no interior refinement)"
        a, b = ts[k - 1], ts[k + 1]
        sa, sb = (math.log(a) if a > 0 else math.log(t0)), math.log(b)

        def g(s):
            Xs = tj.states_at(res, np.array([math.exp(s)]))
            return fn(tj.electrical_vec(R, Xs[0], Xs[1]))

        sm, vm = tj.golden_max(g, sa, sb, n_iter=80)
        if vm >= arr[k]:
            return float(vm), float(math.exp(sm)), "golden-section refinement in ln t"
        return float(arr[k]), float(ts[k]), "sample (refinement not larger)"

    out["max_vQ_V"], out["t_max_vQ_s"], out["max_vQ_method"] = refine(E["vQ"], lambda e: float(e["vQ"][0]), "vQ")
    out["max_vP_V"] = float(E["vP"].max())
    out["min_vP_V"] = float(E["vP"].min())
    out["min_vQ_V"] = float(E["vQ"].min())
    out["peak_T_K"], out["t_peak_T_s"], out["peak_T_method"] = refine(
        Tmax, lambda e: float(max(e["TP"][0], e["TQ"][0])), "T")
    out["peak_T_device"] = "P" if E["TP"].max() >= E["TQ"].max() else "Q"
    out["max_abs_f_per_s"], out["t_max_abs_f_s"], out["max_f_method"] = refine(
        fmax, lambda e: float(max(abs(e["fP"][0]), abs(e["fQ"][0]))), "f")
    out["min_local_time_s"] = 0.1 / out["max_abs_f_per_s"]
    # fixed-bin transits (Q branch; x_Q is monotone increasing): first-passage times from the solver's events
    ev = c["events"]
    xQ0 = c["x0"][1]
    tl = {}
    for L in BIN_LEVELS:
        key = f"bin{L:.1f}"
        if key in c["levels_at_start"]:
            tl[L] = 0.0                                             # reached at t = 0 (start on the level)
        else:
            tt = ev.get("xQ:" + key, [])
            tl[L] = tt[0] if tt else None
    bins = []
    for lo_, hi_ in zip(BIN_LEVELS[:-1], BIN_LEVELS[1:]):
        a, b = tl[lo_], tl[hi_]
        start_on_lower = (f"bin{lo_:.1f}" in c["levels_at_start"])
        if a is not None and b is not None and b <= t_op:
            bins.append(dict(bin=[lo_, hi_], t_lower_s=a, t_upper_s=b, transit_s=b - a,
                             lower_reached_at_start=start_on_lower))
    strict = [bn for bn in bins if not bn["lower_reached_at_start"]]
    out["Q_bins"] = bins
    out["min_fixed_bin_transit_s"] = min((bn["transit_s"] for bn in bins), default=None)
    out["min_fixed_bin_transit_strict_s"] = min((bn["transit_s"] for bn in strict), default=None)
    out["P_bins"] = []
    out["P_max_abs_motion"] = float(np.max(np.abs(X[0] - c["x0"][0])))
    out["n_samples"] = int(ts.size)
    return out


def vp_zero_time(name, C):
    """Independent zero of v_P(t) near the x_Q* crossing: Illinois (modified regula falsi) in s = ln t on the dense
    output (both segments), node solved by Newton at every probe.  Returns dict or None (no crossing)."""
    c = C[name]
    tx = c["events"].get("xQ:xQstar", [])
    if not tx:
        return None
    res = load_sol(name)
    R = c["R_ohm"]

    def vP(s):
        X = tj.states_at(res, np.array([math.exp(s)]))
        return float(tj.electrical_vec(R, X[0], X[1])["vP"][0])

    s0 = math.log(tx[0])
    d = 1e-6
    a, b = s0 - d, min(s0 + d, res["s1"])
    fa, fb = vP(a), vP(b)
    k = 0
    while fa * fb > 0 and k < 20:
        d *= 4.0
        a, b = s0 - d, min(s0 + d, res["s1"])
        fa, fb = vP(a), vP(b)
        k += 1
    if fa * fb > 0:
        return dict(t_xQstar_s=tx[0], t_vP0_illinois_s=None, note="no sign change of v_P found around x_Q*")
    side = 0
    n = 0
    for n in range(200):
        m = (a * fb - b * fa) / (fb - fa)
        fm = vP(m)
        if fm == 0.0 or abs(b - a) <= 4e-16 * abs(m):
            break
        if fm * fb < 0:
            a, fa = b, fb
            b, fb = m, fm
            side = 0
        else:
            b, fb = m, fm
            fa = fa / 2.0 if side == -1 else fa
            side = -1
    t = math.exp(m)
    ev = c["events"].get("vP=0", [])
    return dict(t_xQstar_s=tx[0], t_vP0_illinois_s=t, t_vP0_event_s=(ev[0] if ev else None),
                rel_illinois_vs_xQstar=abs(t - tx[0]) / tx[0],
                rel_event_vs_xQstar=(abs(ev[0] - tx[0]) / tx[0] if ev else None), n_iter=n + 1,
                vP_at_root_V=fm, n_IP_sign_changes_on_samples=len(c["I_P_sign_change_brackets_s"]))


def group_members(kind, R):
    if kind == "nominal":
        return [case_name(R, pq) for pq in INPUTS]
    return [case_name(R, pq, dp, dq) for pq in INPUTS for dp, dq in OFFSET_PAIRS]


def group_windows(names, C):
    formal = intersect_all([C[n]["formal_intervals_s"] for n in names])
    tv = [C[n]["screens"]["first_voltage_violation_s"] for n in names]
    tr = [C[n]["screens"]["first_rate_violation_s"] for n in names]
    tvs = [t for t in tv if t is not None]
    trs = [t for t in tr if t is not None]
    t_v = min(tvs) if tvs else None
    t_s = min(tvs + trs) if (tvs or trs) else None
    volt, _ = cut(formal, t_v)
    scr, _ = cut(formal, t_s)
    t00 = [(n, C[n]["events"]["xQ:Rinv0.4"][0] if C[n]["events"].get("xQ:Rinv0.4") else None)
           for n in names if C[n]["input"] == "00"]
    t10 = [(n, C[n]["events"]["xQ:Rinv0.2"][0] if C[n]["events"].get("xQ:Rinv0.2") else None)
           for n in names if C[n]["input"] == "10"]
    t00v = [t for _, t in t00 if t is not None]
    t10v = [t for _, t in t10 if t is not None]
    slow00 = max(t00, key=lambda a: (math.inf if a[1] is None else a[1])) if t00 else None
    early10 = min(t10, key=lambda a: (math.inf if a[1] is None else a[1])) if t10 else None
    return dict(cases=names, n_cases=len(names), formal_intervals_s=formal, voltage_intervals_s=volt,
                screened_intervals_s=scr, first_voltage_violation_s=t_v, prefix_limit_s=t_s,
                rate_excluded_cases=[n for n in names if C[n]["screens"]["first_rate_violation_s"] is not None],
                rate_excluded_at_t0=[n for n in names if C[n]["screens"]["first_rate_violation_s"] == 0.0],
                voltage_excluded_cases=[n for n in names if C[n]["screens"]["first_voltage_violation_s"] is not None],
                n_formal_intervals=len(formal), n_screened_intervals=len(scr),
                slowest_00_completion=(dict(case=slow00[0], t_s=slow00[1]) if slow00 else None),
                earliest_10_departure=(dict(case=early10[0], t_s=early10[1]) if early10 else None),
                gap_slowest00_minus_earliest10_s=((max(t00v) - min(t10v)) if (t00v and t10v and
                                                                             len(t00v) == len(t00)) else None),
                t00_all={n: t for n, t in t00}, t10_all={n: t for n, t in t10})


def main():
    T = Timer()
    levels = lv.compute()
    st = read_json(ARRAYS / "static.json")
    Z = np.load(ARRAYS / "static_arrays.npz")
    C = {}
    for p in sorted(CASES.glob("*.json")):
        d = read_json(p)
        C[d["name"]] = d
    print("cases loaded", len(C), flush=True)
    agg = dict(n_cases_loaded=len(C))

    # ---- groups ---------------------------------------------------------------------------------------------
    groups = {}
    for R in LOADS:
        groups[f"R{int(R)}_nominal"] = group_windows(group_members("nominal", R), C)
        prep_names = group_members("prep", R)
        if all(n in C for n in prep_names):
            groups[f"R{int(R)}_preparation"] = group_windows(prep_names, C)
            groups[f"R{int(R)}_preparation"]["retained_in_paper_D02"] = R in PREP_LOADS
    agg["groups"] = groups

    # ---- selection rule per load (IMPLY_selection) ------------------------------------------------------------
    sel = {}
    for R in LOADS:
        gn = groups[f"R{int(R)}_nominal"]
        gp = groups.get(f"R{int(R)}_preparation") if R in PREP_LOADS else None
        if gp and gp["screened_intervals_s"]:
            iv, basis = widest(gp["screened_intervals_s"]), "preparation_screened"
        elif gn["screened_intervals_s"]:
            iv, basis = widest(gn["screened_intervals_s"]), "nominal_screened_only"
        elif gp and gp["formal_intervals_s"]:
            iv, basis = widest(gp["formal_intervals_s"]), "preparation_shared_formal_only"
        elif gn["formal_intervals_s"]:
            iv, basis = widest(gn["formal_intervals_s"]), "nominal_formal_only"
        else:
            iv, basis = None, "provisional_failure_demonstration"
        tsel = sel_point(iv) if iv else T_PROVISIONAL
        sel[str(int(R))] = dict(basis=basis, interval_s=iv, duration_s=tsel)
    agg["selection_by_rule"] = sel
    # D-03 table durations: the rule above; 27 kOhm D-03 prints 122.1296 us; record the rule value next to it
    d03 = {}
    for R in LOADS:
        s = sel[str(int(R))]
        d03[str(int(R))] = dict(t_op_s=s["duration_s"], basis=s["basis"])
    d03["27000"]["D03_printed_s"] = T_PROVISIONAL
    d03["27000"]["rule_minus_printed_rel"] = (sel["27000"]["duration_s"] - T_PROVISIONAL) / T_PROVISIONAL
    agg["t_op_by_load"] = d03
    tau_sel = sel[str(int(R_SEL))]["duration_s"]
    agg["tau_sel_s"] = tau_sel
    print("tau_sel", tau_sel, flush=True)

    # ---- evaluations at tau_sel (28 kOhm: nominal and 36 starts) ----------------------------------------------
    ev36 = {}
    for n in group_members("prep", R_SEL):
        ev36[n] = eval_at(n, tau_sel, levels)
    agg["at_tau_sel_28k"] = ev36
    codes = [e["code"] for e in ev36.values()]
    agg["at_tau_sel_28k_counts"] = {str(k): codes.count(k) for k in (0, 1, 2, 3)}

    # ---- appendix-table metrics per group at t_op --------------------------------------------------------------
    table = []
    pm = {}
    order = [("nominal", 25000.0), ("nominal", 26000.0), ("preparation", 26000.0), ("nominal", 26500.0),
             ("nominal", 27000.0), ("preparation", 27000.0), ("nominal", 27500.0), ("nominal", 28000.0),
             ("preparation", 28000.0), ("nominal", 29000.0), ("nominal", 30000.0), ("nominal", 35000.0)]
    for kind, R in order:
        gname = f"R{int(R)}_{kind}"
        t_op = d03[str(int(R))]["t_op_s"]
        names = groups[gname]["cases"]
        rows = {}
        for n in names:
            if n not in pm or abs(pm[n]["t_op_s"] - t_op) > 0:
                m = prefix_metrics(n, t_op)
                m["t_op_s"] = t_op
                pm[n] = m
            rows[n] = pm[n]
        mv = max(rows.values(), key=lambda m: m["max_vQ_V"])
        mt = max(rows.values(), key=lambda m: m["peak_T_K"])
        ml = min(rows.values(), key=lambda m: m["min_local_time_s"])
        bins = [(n, m["min_fixed_bin_transit_s"]) for n, m in rows.items() if m["min_fixed_bin_transit_s"] is not None]
        bins_s = [(n, m["min_fixed_bin_transit_strict_s"]) for n, m in rows.items()
                  if m["min_fixed_bin_transit_strict_s"] is not None]
        mb = min(bins, key=lambda a: a[1]) if bins else (None, None)
        mbs = min(bins_s, key=lambda a: a[1]) if bins_s else (None, None)
        table.append(dict(group=gname, kind=kind, R_ohm=R, cases=len(names), t_op_s=t_op,
                          t_op_basis=d03[str(int(R))]["basis"],
                          max_vQ_V=mv["max_vQ_V"], max_vQ_case=[k for k, v in rows.items() if v is mv][0],
                          peak_T_K=mt["peak_T_K"], peak_T_case=[k for k, v in rows.items() if v is mt][0],
                          peak_T_device=mt["peak_T_device"],
                          min_local_time_s=ml["min_local_time_s"],
                          min_local_case=[k for k, v in rows.items() if v is ml][0],
                          min_local_at_t_s=ml["t_max_abs_f_s"],
                          min_fixed_bin_transit_s=mb[1], min_fixed_bin_case=mb[0],
                          min_fixed_bin_transit_strict_s=mbs[1], min_fixed_bin_strict_case=mbs[0]))
        print(gname, "t_op", t_op, "maxvQ", mv["max_vQ_V"], "T", mt["peak_T_K"], "loc", ml["min_local_time_s"],
              "bin", mb[1], flush=True)
    agg["table"] = table
    agg["prefix_metrics"] = pm

    # ---- fraction of motion in the fitted band (S4-F16, S4-F17, S4I-019) --------------------------------------
    fr = {}
    for pq in INPUTS:
        n = case_name(R_SEL, pq)
        c = C[n]
        res = load_sol(n)
        xQs = float(tj.states_at(res, np.array([tau_sel]))[1, 0])
        tv = c["events"].get("vQ=0.6", [])
        z = np.load(CASES / f"{n}.npz")
        msk = z["t"] <= tau_sel
        t = np.r_[z["t"][msk], tau_sel]
        X = tj.states_at(res, t)
        E = tj.electrical_vec(R_SEL, X[0], X[1])
        out = {}
        for j, dvn in ((0, "P"), (1, "Q")):
            v = E["vP"] if j == 0 else E["vQ"]
            mid = 0.5 * (v[1:] + v[:-1])
            dx = np.abs(np.diff(X[j]))
            inb = ((mid >= SET_BAND[0]) & (mid <= SET_BAND[1])) | ((mid >= RESET_BAND[0]) & (mid <= RESET_BAND[1]))
            tot = float(dx.sum())
            out[dvn] = dict(sampled_fraction=(float(dx[inb].sum()) / tot if tot > 0 else None), n_samples=int(t.size),
                            v_min_V=float(v.min()), v_max_V=float(v.max()), total_motion=tot)
        exact = None
        if tv and tv[0] <= tau_sel and c["initial"]["vQ"] <= SET_BAND[1]:
            xQt = float(tj.states_at(res, np.array([tv[0]]))[1, 0])
            exact = dict(t_vQ_0p6_s=tv[0], x_Q_at_t=xQt, x_Q_tau_sel=xQs, x_Q0=c["x0"][1],
                         fraction=(xQt - c["x0"][1]) / (xQs - c["x0"][1]),
                         note="v_Q monotone decreasing from v_Q(0) <= 1.1 V; motion in band = x_Q(t*) - x_Q(0)")
        out["Q"]["exact_path_fraction"] = exact
        fr[pq] = out
    agg["fraction_in_band_28k"] = fr

    # ---- 943-grid arrays and load map (S4-G03, S4-G04) -----------------------------------------------------
    g943 = duration_grid_943()
    G = scan_grid()
    idx943 = np.searchsorted(G, g943)
    assert np.all(G[idx943] == g943)
    nominal_codes = {}
    lm_raw = np.zeros((len(LOADS), g943.size), dtype=bool)
    lm_scr = np.zeros((len(LOADS), g943.size), dtype=bool)
    for i, R in enumerate(LOADS):
        allok = np.ones(g943.size, dtype=bool)
        for pq in INPUTS:
            n = case_name(R, pq)
            z = np.load(CASES / f"{n}.npz")
            cd = z["scan_code"][idx943]
            nominal_codes[n] = cd
            allok &= cd == 0
        gl = groups[f"R{int(R)}_nominal"]["prefix_limit_s"]
        lm_raw[i] = allok
        lm_scr[i] = allok & ((g943 < gl) if gl is not None else True)
    lmap = np.where(~lm_raw, 0, np.where(lm_scr, 2, 1))
    # disagreement of grid codes with exact windows (G04): count cells and their distance to boundaries
    g04 = {}
    for R in LOADS:
        gw = groups[f"R{int(R)}_nominal"]["formal_intervals_s"]
        inside = np.zeros(g943.size, dtype=bool)
        for a, b in gw:
            inside |= (g943 >= a) & (g943 <= b)
        i = LOADS.index(R)
        g04[str(int(R))] = dict(n_cells=int(g943.size), n_disagree_raw_vs_exact=int(np.count_nonzero(inside != lm_raw[i])))
    agg["S4-G04_grid_vs_exact"] = g04
    agg["load_map_counts"] = {str(int(R)): {str(k): int(np.count_nonzero(lmap[i] == k)) for k in (0, 1, 2)}
                              for i, R in enumerate(LOADS)}

    # ---- trajectory-wide aggregates ---------------------------------------------------------------------------
    req = set()
    for R in LOADS:
        req |= set(group_members("nominal", R))
    for R in PREP_LOADS:
        req |= set(group_members("prep", R))
    agg["n_required_cases"] = len(req)
    allc = list(C)

    def amax(key, sub, names, absval=False):
        vals = [(n, C[n][sub][key]) for n in names]
        return max(vals, key=lambda a: abs(a[1]) if absval else a[1])

    agg["aggregates"] = {}
    for label, names in (("required_132", sorted(req)), ("all_cases", allc)):
        agg["aggregates"][label] = dict(
            n=len(names),
            max_abs_kcl_A=amax("max_abs_kcl_A", "diagnostics", names),
            max_abs_rhs_kcl_A=max(((n, C[n]["integration"]["counters"]["max_abs_kcl_residual_rhs_A"]) for n in names),
                                  key=lambda a: a[1]),
            max_abs_power_balance_W=amax("max_abs_power_balance_W", "diagnostics", names),
            min_vI_W=min(((n, C[n]["diagnostics"]["min_vI_W"]) for n in names), key=lambda a: a[1]),
            max_abs_gamma=amax("max_abs_gamma", "diagnostics", names),
            max_abs_gamma_rhs=max(((n, C[n]["integration"]["counters"]["guards"]["gamma_abs_max"]) for n in names),
                                  key=lambda a: a[1]),
            min_raw_T_K=min(((n, C[n]["diagnostics"]["min_raw_T_K"]) for n in names), key=lambda a: a[1]),
            min_raw_T_rhs_K=min(((n, C[n]["integration"]["counters"]["guards"]["T_min_K"]) for n in names),
                                key=lambda a: a[1]),
            max_raw_T_K=amax("max_raw_T_K", "diagnostics", names),
            max_excursion_beyond_01=max(((n, max(C[n]["diagnostics"]["max_excursion_beyond_01"],
                                                 C[n]["integration"]["counters"]["max_state_excursion_beyond_01"]))
                                         for n in names), key=lambda a: a[1]),
            n_states_in_legacy_zero_region=sum(C[n]["integration"]["counters"]["n_states_in_legacy_zero_region"]
                                               for n in names),
            min_fQ_per_s=min(((n, C[n]["monotonicity"]["min_fQ_per_s"]) for n in names), key=lambda a: a[1]),
            n_fQ_nonpositive=sum(C[n]["monotonicity"]["n_fQ_nonpositive"] for n in names),
            n_fP_sign_violations=sum(C[n]["monotonicity"]["n_fP_sign_violations"] for n in names),
            n_fP_skipped=sum(C[n]["monotonicity"]["n_fP_skipped_below_1em25"] for n in names),
            n_samples=sum(C[n]["monotonicity"]["n_samples"] for n in names),
            max_post_read_P_excursion=max(((n, C[n]["condition_extrema"]["max_post_read_excursion"]) for n in names),
                                          key=lambda a: a[1]),
            max_read_advance=max(((n, C[n]["scan"]["max_read_advance"]) for n in names), key=lambda a: a[1]),
            max_read_rate_per_s=max(((n, C[n]["scan"]["max_read_rate_per_s"]) for n in names), key=lambda a: a[1]),
            n_direct_vs_inverse_mismatch=sum(C[n]["scan"]["n_direct_vs_inverse_mismatch"] for n in names),
            n_direct_vs_current_mismatch=sum(C[n]["scan"]["n_direct_vs_current_mismatch"] for n in names),
            n_scan_durations_total=sum(C[n]["scan"]["n_durations"] for n in names),
            n_intervals_vs_scan_mismatch=sum(C[n]["scan"]["n_mismatch_intervals_vs_scan"] for n in names),
            max_formal_intervals_per_case=max(C[n]["n_formal_intervals"] for n in names),
            vmax_V=max(((n, max(C[n]["diagnostics"]["vP_range_V"][1], C[n]["diagnostics"]["vQ_range_V"][1]))
                        for n in names), key=lambda a: a[1]),
            vmin_V=min(((n, min(C[n]["diagnostics"]["vP_range_V"][0], C[n]["diagnostics"]["vQ_range_V"][0]))
                        for n in names), key=lambda a: a[1]),
            nfev_rhs_total=sum(C[n]["integration"]["counters"]["nfev_rhs"] for n in names),
            integration_wall_s=sum(C[n]["integration"]["wall_s"] for n in names),
            case_wall_s=sum(C[n]["wall_s"] for n in names),
        )
    # bisection route vs event route for every boundary; path-parametrised vs event
    bis_rel = []
    for n in allc:
        c = C[n]
        roots = []
        for k in ("xQ:Rinv0.2", "xQ:Rinv0.4"):
            roots += c["events"].get(k, [])
        for b in c["bisection_boundaries"]:
            if roots:
                r = min(roots, key=lambda t: abs(t - b["boundary_s"]))
                bis_rel.append((n, abs(b["boundary_s"] - r) / r))
    agg["bisection_vs_event_boundaries"] = dict(n=len(bis_rel), max_rel=max((a[1] for a in bis_rel), default=None),
                                                worst=max(bis_rel, key=lambda a: a[1]) if bis_rel else None)
    pp = []
    for n in allc:
        c = C[n]
        if c["path_parametrised"]:
            for k, v in c["path_parametrised"]["comparison"].items():
                pp.append((n, k, v["rel_diff"]))
    agg["path_vs_event"] = dict(n=len(pp), max_rel=max(a[2] for a in pp),
                                worst=max(pp, key=lambda a: a[2]),
                                max_rel_window_levels=max((a[2] for a in pp if a[1] in ("Rinv0.2", "Rinv0.4")),
                                                          default=None))

    # ---- independent v_P = 0 roots (S4-E11, S4I-011) ----------------------------------------------------------
    vz = {}
    for n in allc:
        r = vp_zero_time(n, C)
        if r is not None:
            vz[n] = r
    agg["vP_zero_crossings"] = vz
    rels = [v["rel_illinois_vs_xQstar"] for v in vz.values() if v.get("t_vP0_illinois_s") is not None]
    agg["vP_zero_crossings_summary"] = dict(
        n_cases_with_crossing=len(vz), n_located=len(rels), max_rel_vs_xQstar=max(rels) if rels else None,
        n_cases_without_crossing=len(allc) - len(vz),
        max_IP_sign_changes_on_samples=max(len(C[n]["I_P_sign_change_brackets_s"]) for n in allc),
        n_cases_IP_sign_change_count_ne_crossings=sum(
            int(len(C[n]["I_P_sign_change_brackets_s"]) != (1 if n in vz else 0)) for n in allc))
    print("vP zero roots", agg["vP_zero_crossings_summary"], flush=True)

    # ---- mp power balance at tau_sel (A01.2) ------------------------------------------------------------------
    pbm = {}
    for pq in INPUTS:
        n = case_name(R_SEL, pq)
        e = ev36[n]
        xP, xQ, w = e["x_P"], e["x_Q"], e["w_V"]
        wm = nd.solve_mp(V_P, V_Q, R_SEL, xP, xQ, w)
        NP, NQ = float(jart.N_of_x(xP)), float(jart.N_of_x(xQ))

        def bal(wv):
            IP = -jm.evaluate_mp(wv - mp.mpf(V_P), NP)["I"]
            IQ = -jm.evaluate_mp(wv - mp.mpf(V_Q), NQ)["I"]
            lhs = mp.mpf(V_P) * IP + mp.mpf(V_Q) * IQ
            rhs = (mp.mpf(V_P) - wv) * IP + (mp.mpf(V_Q) - wv) * IQ + wv ** 2 / mp.mpf(R_SEL)
            return lhs - rhs, IP + IQ - wv / mp.mpf(R_SEL)

        b_m, g_m = bal(wm)
        b_f, g_f = bal(mp.mpf(w))
        pbm[pq] = dict(at_exact_root_balance_W=float(b_m), at_exact_root_kcl_A=float(g_m),
                       at_float64_root_balance_W=float(b_f), at_float64_root_kcl_A=float(g_f),
                       float64_root_minus_mp_V=float(mp.mpf(w) - wm))
    agg["power_balance_mp_at_tau_sel"] = pbm

    # ---- figure arrays ---------------------------------------------------------------------------------------
    figdata(agg, groups, C, levels, st, Z, g943, nominal_codes, lm_raw, lm_scr, lmap, tau_sel, ev36)
    agg["wall_s"] = T()
    write_json(ARRAYS / "agg.json", agg)
    print("agg done", T(), flush=True)


def figdata(agg, groups, C, levels, st, Z, g943, nominal_codes, lm_raw, lm_scr, lmap, tau_sel, ev36):
    fi = FIG / "FIG-S4-IMPLY"
    fw = FIG / "FIG-S4-WIN"
    ft = FIG / "TAB-S4-IMPLY"
    for d in (fi, fw, ft):
        d.mkdir(parents=True, exist_ok=True)
    pre = levels["preimages"]
    xstar = levels["nullcline"][str(int(R_SEL))]["x_Q_star"]
    jlo, jhi = st["j_r"]["j_r_0p2_A"], st["j_r"]["j_r_0p4_A"]
    # (a) phase plane
    fP, fQ = Z["phase51_fP"], Z["phase51_fQ"]
    mag = np.hypot(fP, fQ)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = np.where(mag > 0, fP / mag, 0.0), np.where(mag > 0, fQ / mag, 0.0)
    th = np.r_[0.0, np.geomspace(1e-15, T_MAX, 2001)]
    paths = {}
    hist = {}
    for pq in INPUTS:
        n = case_name(R_SEL, pq)
        res = load_sol(n)
        X = tj.states_at(res, th)
        E = tj.electrical_vec(R_SEL, X[0], X[1])
        Xe = tj.states_at(res, np.array([tau_sel]))
        paths[f"nominal_{pq}_states"] = X
        paths[f"nominal_{pq}_prefix_end_state"] = Xe[:, 0]
        paths[f"nominal_{pq}_tau_index"] = int(np.searchsorted(th, tau_sel))
        hist[pq] = (X, E)
    np.savez_compressed(fi / "panel_a.npz", phase_grid=Z["phase51_grid"], phase_field_fP=fP, phase_field_fQ=fQ,
                        joint_rate_magnitude=mag, direction_u_xP=ux, direction_u_xQ=uy,
                        upper_voltage_mask=Z["phase51_upper_voltage_mask"], rapid_mask=Z["phase51_rapid_mask"],
                        phase_vP=Z["phase51_vP"], phase_vQ=Z["phase51_vQ"], time_s=th, nullcline_xQ_star=xstar,
                        tau_sel_s=tau_sel, **paths)
    # (b) x_Q(t), (d) voltages, (e) raw T, (g) I_P
    b, d, e, g = {}, {}, {}, {}
    for pq in INPUTS:
        X, E = hist[pq]
        b[f"nominal_{pq}_xQ"] = X[1]
        b[f"nominal_{pq}_xP"] = X[0]
        b[f"nominal_{pq}_xQ_at_tau_sel"] = ev36[case_name(R_SEL, pq)]["x_Q"]
        d[f"nominal_{pq}_vP_V"] = E["vP"]
        d[f"nominal_{pq}_vQ_V"] = E["vQ"]
        e[f"nominal_{pq}_TP_K"] = E["TP"]
        e[f"nominal_{pq}_TQ_K"] = E["TQ"]
        g[f"nominal_{pq}_IP_A"] = E["IP"]
        g[f"nominal_{pq}_IQ_A"] = E["IQ"]
    np.savez_compressed(fi / "panel_b.npz", time_s=th, R_inv_0p2=pre["q_lo"]["preimage"],
                        R_inv_0p4=pre["q_hi"]["preimage"], tau_sel_s=tau_sel, **b)
    np.savez_compressed(fi / "panel_d.npz", time_s=th, set_band_V=np.array(SET_BAND), reset_band_V=np.array(RESET_BAND),
                        tau_sel_s=tau_sel, **d)
    np.savez_compressed(fi / "panel_e.npz", time_s=th, T0_K=jart.T0, tau_sel_s=tau_sel, **e)
    np.savez_compressed(fi / "panel_g.npz", time_s=th, tau_sel_s=tau_sel, **g)
    # (c) post-read Q current and (f) post-read P change on the 943 grid
    G = scan_grid()
    i943 = np.searchsorted(G, g943)
    c_, f_ = {}, {}
    for pq in INPUTS:
        n = case_name(R_SEL, pq)
        z = np.load(CASES / f"{n}.npz")
        c_[f"nominal_{pq}_post_read_IQ_A"] = z["scan_IQr"][i943]
        c_[f"nominal_{pq}_post_read_IP_A"] = z["scan_IPr"][i943]
        c_[f"nominal_{pq}_IQ_at_tau_sel_A"] = ev36[n]["I_Q_read_A"]
        ch = z["scan_sP"][i943] - C[n]["x0"][0]
        f_[f"nominal_{pq}_post_read_P_change"] = ch
        f_[f"nominal_{pq}_post_read_P_change_drawn_1e-10"] = np.where(np.abs(ch) < 1e-14, 0.0, ch) / 1e-10
        f_[f"nominal_{pq}_P_change_at_tau_sel"] = ev36[n]["drift_P"]
    nomw = groups[f"R{int(R_SEL)}_nominal"]["formal_intervals_s"]
    np.savez_compressed(fi / "panel_c.npz", duration_grid_s=g943, read_thresholds_A=np.array([jlo, jhi]),
                        nominal_window_s=np.array(nomw), tau_sel_s=tau_sel, **c_)
    np.savez_compressed(fi / "panel_f.npz", duration_grid_s=g943, nominal_window_s=np.array(nomw), tau_sel_s=tau_sel,
                        **f_)
    # ---- FIG-S4-WIN ----
    cls = np.vstack([nominal_codes[case_name(R_SEL, pq)] for pq in INPUTS])
    np.savez_compressed(fw / "panel_a.npz", duration_grid_s=g943, inputs=np.array(INPUTS), nominal_classification=cls,
                        nominal_window_s=np.array(nomw), tau_sel_s=tau_sel)
    rows = {}
    g28 = groups[f"R{int(R_SEL)}_nominal"]
    c00 = C[case_name(R_SEL, "00")]["formal_intervals_s"]
    c10 = C[case_name(R_SEL, "10")]["formal_intervals_s"]
    rows["00_completion"] = c00
    rows["10_retains_zero"] = c10
    rows["4_starts_28k"] = g28["formal_intervals_s"]
    for R in (28000.0, 27000.0, 26000.0):
        gp = groups[f"R{int(R)}_preparation"]
        rows[f"36_starts_{int(R / 1000)}k_formal"] = gp["formal_intervals_s"]
        rows[f"36_starts_{int(R / 1000)}k_screened"] = gp["screened_intervals_s"]
    markers = {}
    for R in (28000.0, 27000.0):
        gp = groups[f"R{int(R)}_preparation"]
        markers[f"36_starts_{int(R / 1000)}k_earliest_10_departure_s"] = gp["earliest_10_departure"]["t_s"]
        markers[f"36_starts_{int(R / 1000)}k_slowest_00_completion_s"] = gp["slowest_00_completion"]["t_s"]
    np.savez_compressed(fw / "panel_b.npz", row_names=np.array(list(rows)),
                        **{f"row_{k}": np.array(v, dtype=float).reshape(-1, 2) for k, v in rows.items()},
                        **{f"marker_{k}": v for k, v in markers.items()},
                        rate_excluded_26k=np.array(len(groups["R26000_preparation"]["rate_excluded_at_t0"])))
    np.savez_compressed(fw / "panel_c.npz", loads_ohm=np.array(LOADS), duration_grid_s=g943, raw_success=lm_raw,
                        screened_success=lm_scr, load_map_code=lmap, star_load_ohm=R_SEL, star_tau_s=tau_sel)
    tab = agg["table"]
    nomrows = [r for r in tab if r["kind"] == "nominal"]
    np.savez_compressed(fw / "panel_d.npz", loads_ohm=np.array([r["R_ohm"] for r in nomrows]),
                        t_op_s=np.array([r["t_op_s"] for r in nomrows]),
                        min_local_time_ns=np.array([r["min_local_time_s"] * 1e9 for r in nomrows]),
                        min_fixed_bin_transit_ns=np.array([np.nan if r["min_fixed_bin_transit_s"] is None
                                                           else r["min_fixed_bin_transit_s"] * 1e9 for r in nomrows]),
                        max_vQ_V=np.array([r["max_vQ_V"] for r in nomrows]))
    names = list(ev36)
    np.savez_compressed(fw / "panel_e.npz", case_names=np.array(names),
                        margin_uA=np.array([ev36[n]["margin_A"] * 1e6 for n in names]),
                        nominal=np.array([n.endswith("_zz") for n in names]),
                        expected_output=np.array([ev36[n]["expected_output"] for n in names]),
                        code=np.array([ev36[n]["code"] for n in names]),
                        read_thresholds_A=np.array([jlo, jhi]), tau_sel_s=tau_sel)
    mat = np.zeros((9, 4), dtype=int)
    rate_x = np.zeros((9, 4), dtype=bool)
    volt_ok = np.zeros((9, 4), dtype=bool)
    rlab = []
    for i, (dp, dq) in enumerate(OFFSET_PAIRS):
        rlab.append(f"{OFF_CODE[dp]}{OFF_CODE[dq]}")
        for j, pq in enumerate(INPUTS):
            n = case_name(R_SEL, pq, dp, dq)
            mat[i, j] = ev36[n]["code"]
            rate_x[i, j] = C[n]["screens"]["first_rate_violation_s"] is not None and \
                C[n]["screens"]["first_rate_violation_s"] <= tau_sel
            volt_ok[i, j] = C[n]["screens"]["first_voltage_violation_s"] is None or \
                C[n]["screens"]["first_voltage_violation_s"] > tau_sel
    np.savez_compressed(fw / "panel_f.npz", offset_pairs=np.array(rlab), inputs=np.array(INPUTS),
                        classification_code=mat, local_rate_excluded=rate_x, voltage_admitted=volt_ok,
                        tau_sel_s=tau_sel)
    # ---- TAB-S4-IMPLY ----
    with open(ft / "table.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["group", "cases", "t_op_us", "t_op_basis", "max_vQ_V", "peak_T_K", "min_local_ns",
                     "min_fixed_bin_ns", "min_fixed_bin_strict_ns"])
        for r in tab:
            wr.writerow([r["group"], r["cases"], f"{r['t_op_s'] * 1e6:.9g}", r["t_op_basis"], f"{r['max_vQ_V']:.9g}",
                         f"{r['peak_T_K']:.9g}", f"{r['min_local_time_s'] * 1e9:.9g}",
                         "N/A" if r["min_fixed_bin_transit_s"] is None else f"{r['min_fixed_bin_transit_s'] * 1e9:.9g}",
                         "N/A" if r["min_fixed_bin_transit_strict_s"] is None else
                         f"{r['min_fixed_bin_transit_strict_s'] * 1e9:.9g}"])
    _readmes(fi, fw, ft)


def _readmes(fi, fw, ft):
    (fi / "README.md").write_text("""# FIG-S4-IMPLY arrays (unit s4imp, primary lineage)

R_G = 28 kOhm, (V_P, V_Q) = (1.5, 2.0) V, four nominal inputs 00, 01, 10, 11 (x = 0.1 / 0.8). Time in s, voltages in V,
currents in A, temperatures in K, states dimensionless. tau_sel_s = selected duration from this lineage's window.

| file | arrays | axes / units |
|---|---|---|
| panel_a.npz | phase_grid (51, linspace 0.025..0.975), phase_field_fP/fQ [i, j] = f at x_P = grid[j], x_Q = grid[i] (1/s), joint_rate_magnitude, direction_u_xP/xQ, upper_voltage_mask, rapid_mask, phase_vP/vQ, time_s, nominal_<pq>_states (2 x time: x_P, x_Q), nominal_<pq>_prefix_end_state, nominal_<pq>_tau_index, nullcline_xQ_star | x_P horizontal, x_Q vertical |
| panel_b.npz | time_s, nominal_<pq>_xQ, nominal_<pq>_xP, R_inv_0p2, R_inv_0p4, nominal_<pq>_xQ_at_tau_sel | x_Q versus time (s); time_s[0] = 0 |
| panel_c.npz | duration_grid_s (943), nominal_<pq>_post_read_IQ_A, nominal_<pq>_post_read_IP_A, read_thresholds_A [j_r(0.2), j_r(0.4)], nominal_window_s, nominal_<pq>_IQ_at_tau_sel_A | post-read current (A) versus duration (s), separate experiments |
| panel_d.npz | time_s, nominal_<pq>_vP_V, nominal_<pq>_vQ_V, set_band_V, reset_band_V | signed device voltages (tutorial convention) |
| panel_e.npz | time_s, nominal_<pq>_TP_K, nominal_<pq>_TQ_K, T0_K | raw algebraic quasi-steady temperature |
| panel_f.npz | duration_grid_s (943), nominal_<pq>_post_read_P_change, nominal_<pq>_post_read_P_change_drawn_1e-10 (|change| < 1e-14 set to 0, units 1e-10), nominal_<pq>_P_change_at_tau_sel | post-read P change versus duration |
| panel_g.npz | time_s, nominal_<pq>_IP_A, nominal_<pq>_IQ_A | branch currents into the OEs versus time |
""")
    (fw / "README.md").write_text("""# FIG-S4-WIN arrays (unit s4imp, primary lineage)

| file | arrays | axes / units |
|---|---|---|
| panel_a.npz | duration_grid_s (943), inputs, nominal_classification (4 x 943; 0 success, 1 wrong, 2 ambiguous, 3 input failure), nominal_window_s, tau_sel_s | 28 kOhm nominal inputs |
| panel_b.npz | row_names, row_<name> (k x 2 closed intervals, s), marker_* (s), rate_excluded_26k (count of 26 kOhm starts excluded at t = 0) | interval rows |
| panel_c.npz | loads_ohm (9), duration_grid_s (943), raw_success, screened_success (9 x 943 bool), load_map_code (0 logic fails, 1 formal only, 2 screened success), star_load_ohm, star_tau_s | nine-load map |
| panel_d.npz | loads_ohm, t_op_s, min_local_time_ns, min_fixed_bin_transit_ns (NaN = N/A), max_vQ_V | nominal groups at the load-specific trial durations (D-03 rule) |
| panel_e.npz | case_names (36), margin_uA, nominal (bool), expected_output, code, read_thresholds_A, tau_sel_s | output-current margin at tau_sel, positive = inside the required band |
| panel_f.npz | offset_pairs (9 rows: P offset code, Q offset code; m = -0.01, z = 0, p = +0.01), inputs (4 cols), classification_code (9 x 4), local_rate_excluded, voltage_admitted | 36 starts at 28 kOhm, tau_sel |
""")
    (ft / "README.md").write_text("""# TAB-S4-IMPLY (unit s4imp, primary lineage)

table.csv: one row per group (12 rows): group, cases, t_op_us (load-specific trial duration from the IMPLY_selection rule
on this lineage's windows; 29/30/35 kOhm use the provisional 122.1296 us), t_op_basis, max_vQ_V (max over cases and
prefix), peak_T_K (raw algebraic temperature, both devices), min_local_ns (0.1/max|f| over the prefix), min_fixed_bin_ns
(shortest first passage between adjacent levels 0.1..0.9 on the Q branch, a level on which the start sits counts as
reached at t = 0), min_fixed_bin_strict_ns (same, bins whose lower level is the start level excluded). N/A = no bin with
both levels reached within t_op.
""")


if __name__ == "__main__":
    sys.exit(main())
