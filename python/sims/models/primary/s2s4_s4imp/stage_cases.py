"""Stage B of unit s4imp: one IMPLY operation per case, integrated to 1 ms, with its per-case analysis.

For every case R{load}_{pq}_{dp}{dq}:
  * DOP853 in ln t to T_max = 1 ms with events (traj.integrate);
  * fresh isolated reads at every duration of the scan grid (>= 2000 log durations 1e-12..1e-3 s, 0.5 us spacing on
    20-250 us, the 943 display grid, 0) and post-read classification in the direct, inverse and current forms;
  * formal success intervals from the event roots of the decision levels, every open interval between roots tested
    with a fresh read at its midpoint, boundaries tested and included (R5); boundary times also obtained by an
    independent direct-form route: sign changes on the scan grid bisected to 1e-9 relative with fresh reads;
  * screens (R6): first voltage and first local-rate violation (event roots plus the static t = 0 test);
  * condition extrema, monotonicity/sign tests, KCL, power balance, passivity, guards, validity bands;
  * path-parametrised cross-check of the Q level times (dt/dx_Q = 1/f_Q).

Writes cases/<name>.json (summary), cases/<name>.npz (arrays) and cases/<name>.pkl (dense solution for stage C).
Resumable: a case with an existing json is skipped.

Run (from models/primary):  python3 -B -m s2s4_s4imp.stage_cases --set nominal | prep26 | prep27 | prep28 | extra<load>
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time

import numpy as np

from .common import (CASES, LOADS, PREP_LOADS, OFFSETS, INPUTS, BIN_LEVELS, T_MAX, R_SEL, V_P, V_Q, V_LIMITS,
                     RATE_LIMIT, SET_BAND, RESET_BAND, READ_V, Q_LO, Q_HI, DELTA_P, case_name, case_x0, scan_grid,
                     duration_grid_943, write_json, read_json, jart)
from . import device as dev
from . import levels as lv
from . import reads as rd
from . import traj as tj

START_TOL = 1e-12        # a level within this distance of the start state counts as reached at t = 0


def _fine_grid():
    return np.round(np.arange(100e-6, 250e-6 + 1e-12, 0.01e-6), 14)


def _sample_grid(res):
    """Diagnostic sample times: accepted steps, 4001 log points 1e-15..1e-3 s and the scan grid."""
    g = np.unique(np.r_[0.0, res["t_acc"], np.geomspace(1e-15, T_MAX, 4001), scan_grid()])
    return g[(g >= 0.0) & (g <= T_MAX)]


def _codes_at(res, R, tau, xP0, pq, pre, thr):
    p, q = int(pq[0]), int(pq[1])
    X = tj.states_at(res, tau)
    sP, dP, _ = rd.read_map(X[0])
    sQ, dQ, _ = rd.read_map(X[1])
    IPr = rd.read_current(sP)
    IQr = rd.read_current(sQ)
    cd = rd.classify_direct(sP, sQ, xP0, p, q)
    ci = rd.classify_inverse(X[0], X[1], p, q, pre)
    cc = rd.classify_current(IPr, IQr, xP0, p, q, thr)
    return dict(X=X, sP=sP, sQ=sQ, dP=dP, dQ=dQ, IPr=IPr, IQr=IQr, code=cd, code_inv=ci, code_cur=cc)


def _code_scalar(res, tau, xP0, pq):
    p, q = int(pq[0]), int(pq[1])
    X = tj.states_at(res, np.array([tau]))
    sP, _, _ = rd.read_map(X[0])
    sQ, _, _ = rd.read_map(X[1])
    return int(rd.classify_direct(sP, sQ, xP0, p, q)[0])


def _intervals_from_roots(res, roots, xP0, pq):
    """R5: test every open interval between the sorted roots with a fresh read at its midpoint, include boundaries."""
    b = sorted(set([0.0, T_MAX] + [r for r in roots if 0.0 < r < T_MAX]))
    seg = []
    for a, c in zip(b[:-1], b[1:]):
        m = math.sqrt(a * c) if a > 0 else 0.5 * c
        seg.append((a, c, _code_scalar(res, m, xP0, pq) == 0))
    pts = {t: (_code_scalar(res, t, xP0, pq) == 0) for t in b}
    # build closed success intervals: union of successful open intervals with their (included) ends,
    # plus isolated successful boundary points
    ints = []
    for a, c, ok in seg:
        if ok:
            if ints and abs(ints[-1][1] - a) == 0.0:
                ints[-1][1] = c
            else:
                ints.append([a, c])
    for t, ok in pts.items():
        if ok and not any(i[0] <= t <= i[1] for i in ints):
            ints.append([t, t])
    ints.sort()
    return ints, dict(n_roots=len(b) - 2, n_open_tested=len(seg), boundary_codes={repr(k): bool(v) for k, v in
                                                                                  pts.items()})


def _bisect_boundary(res, ta, tb, xP0, pq, ok_a, rel=1e-9):
    """Direct-form boundary between scan durations ta < tb whose success flags differ (fresh reads per probe)."""
    n = 0
    while (tb - ta) > rel * tb and n < 200:
        m = 0.5 * (ta + tb)
        ok = _code_scalar(res, m, xP0, pq) == 0
        if ok == ok_a:
            ta = m
        else:
            tb = m
        n += 1
    return 0.5 * (ta + tb), n


def _first_violation(res, ev_name, margin0):
    """First time the screen margin becomes negative: 0 if violated at t = 0, else the first event root (sign change
    from + to -; the margin starts non-negative), else None (no violation within the horizon)."""
    if margin0 < 0.0:
        return 0.0
    ts = res["events"].get(ev_name, {}).get("t", [])
    return float(ts[0]) if ts else None


def process_case(R, pq, dp, dq, levels, fine=False, tag=None):
    name = case_name(R, pq, dp, dq)
    wt = time.perf_counter()
    x0 = case_x0(pq, dp, dq)
    xP0, xQ0 = x0
    p, q = int(pq[0]), int(pq[1])
    pre = lv.preimage_dict(levels, xP0)
    xstar = levels["nullcline"][str(int(R))]["x_Q_star"]
    lq_all = {"Rinv0.2": pre["q_lo"], "Rinv0.4": pre["q_hi"], "xQstar": xstar}
    lq_all.update({f"bin{b:.1f}": b for b in BIN_LEVELS})
    lp_all = {"Rinv0.2": pre["q_lo"], "Rinv0.4": pre["q_hi"], "Rinv(xP0-0.02)": pre["d_lo"],
              "Rinv(xP0+0.02)": pre["d_hi"]}
    lq = {k: v for k, v in lq_all.items() if abs(v - xQ0) > START_TOL}
    lp = {k: v for k, v in lp_all.items() if abs(v - xP0) > START_TOL}
    at_start = [k for k in lq_all if k not in lq]
    res = tj.integrate(R, x0, levels_Q=lq, levels_P=lp)
    t_int = res["wall_s"]

    # ---- decision thresholds (current form) -------------------------------------------------------------------
    thr = dict(j_lo=float(rd.j_r(Q_LO)), j_hi=float(rd.j_r(Q_HI)), jd_lo=float(rd.j_r(xP0 - DELTA_P)),
               jd_hi=float(rd.j_r(xP0 + DELTA_P)))

    # ---- scan grid reads and codes ----------------------------------------------------------------------------
    G = scan_grid()
    S = _codes_at(res, R, G, xP0, pq, pre, thr)
    succ = S["code"] == 0

    # ---- formal intervals (event roots + midpoint tests) ------------------------------------------------------
    roots = []
    for k in ("xQ:Rinv0.2", "xQ:Rinv0.4", "xP:Rinv0.2", "xP:Rinv0.4", "xP:Rinv(xP0-0.02)", "xP:Rinv(xP0+0.02)"):
        roots += res["events"].get(k, {}).get("t", [])
    ints, iinfo = _intervals_from_roots(res, roots, xP0, pq)
    # consistency of the scan-grid codes with the intervals
    inside = np.zeros(G.size, dtype=bool)
    for a, b in ints:
        inside |= (G >= a) & (G <= b)
    n_mismatch = int(np.count_nonzero(inside != succ))
    # direct-form bisection route for the boundaries
    bis = []
    chg = np.nonzero(succ[1:] != succ[:-1])[0]
    for i in chg:
        tb, nb = _bisect_boundary(res, G[i], G[i + 1], xP0, pq, bool(succ[i]))
        bis.append(dict(t_left=float(G[i]), t_right=float(G[i + 1]), boundary_s=tb, n_bisect=nb,
                        success_left=bool(succ[i])))

    # ---- screens ----------------------------------------------------------------------------------------------
    v0 = np.asarray(res["v0"])
    f0 = np.asarray(res["f0"])
    m_vhi0 = V_LIMITS[1] - float(v0.max())
    m_vlo0 = float(v0.min()) - V_LIMITS[0]
    m_r0 = RATE_LIMIT - float(np.max(np.abs(f0)))
    tv1 = _first_violation(res, "vmax=1.1", m_vhi0)
    tv2 = _first_violation(res, "vmin=-1.2", m_vlo0)
    tvs = [t for t in (tv1, tv2) if t is not None]
    t_v = min(tvs) if tvs else None
    t_r = _first_violation(res, "maxf=1e8", m_r0)

    # ---- diagnostic samples -----------------------------------------------------------------------------------
    ts = _sample_grid(res)
    Xs = tj.states_at(res, ts)
    E = tj.electrical_vec(R, Xs[0], Xs[1])
    # power balance (float64), passivity, rates
    pb = (V_P * E["IP"] + V_Q * E["IQ"]) - (E["vP"] * E["IP"] + E["vQ"] * E["IQ"] + E["w"] ** 2 / R)
    kcl = (E["IP"] + E["IQ"]) - E["w"] / R
    mono_q_min = float(np.min(E["fQ"]))
    sig = np.abs(E["fP"]) > 1e-25
    sgn_ok = np.sign(E["fP"][sig]) == np.sign(xstar - Xs[1][sig])
    n_sign_viol = int(np.count_nonzero(~sgn_ok))
    n_skipped = int(np.count_nonzero(~sig))
    # condition extrema over [0, 1 ms]: start, nullcline crossing(s), end and sampled extremes
    cand = [(0.0, xP0)]
    for t_e, y_e in zip(res["events"].get("vP=0", {}).get("t", []), res["events"].get("vP=0", {}).get("y", [])):
        cand.append((t_e, y_e[0]))
    cand.append((T_MAX, float(Xs[0][-1])))
    imx = int(np.argmax(Xs[0]))
    imn = int(np.argmin(Xs[0]))
    cand += [(float(ts[imx]), float(Xs[0][imx])), (float(ts[imn]), float(Xs[0][imn]))]
    cx = np.array([c[1] for c in cand])
    csP, _, _ = rd.read_map(cx)
    exc = np.abs(csP - xP0)
    # I_P zero crossings on the samples
    sp = np.sign(E["IP"])
    nz = sp != 0
    ipc = []
    idx = np.nonzero(nz)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if sp[a] != sp[b]:
            ipc.append([float(ts[a]), float(ts[b])])
    # validity bands over [0, 1 ms]
    bands = dict(P=jart.band_status(float(E["vP"].min()), float(E["vP"].max())),
                 Q=jart.band_status(float(E["vQ"].min()), float(E["vQ"].max())))
    # read rates (screen during reads) and read advance
    read_rate_max = float(np.max(np.abs(dev.f_port(np.full(2 * G.size, READ_V), np.r_[S["X"][0], S["X"][1]]))))

    # ---- path-parametrised cross-check of Q level times --------------------------------------------------------
    pp_targets = {}
    for k, v in lq.items():
        tl = res["events"].get("xQ:" + k, {}).get("t", [])
        if tl and v > xQ0:
            pp_targets[k] = (v, tl[0])
    pp = None
    if pp_targets:
        ppr = tj.path_parametrised(R, x0, [v for v, _ in pp_targets.values()])
        pts = ppr["points"]
        cmp_ = {}
        for k, (v, te) in pp_targets.items():
            tp = pts[repr(float(v))]["t"]
            cmp_[k] = dict(level=v, t_event_s=te, t_path_s=tp, rel_diff=abs(tp - te) / te)
        pp = dict(comparison=cmp_, nfev=ppr["nfev"], wall_s=ppr["wall_s"], counters=ppr["counters"])

    # ---- fine grid (28 kOhm) for later evaluation at any duration -------------------------------------------
    fine_arr = {}
    if fine:
        F = _fine_grid()
        SF = _codes_at(res, R, F, xP0, pq, pre, thr)
        fine_arr = dict(fine_tau=F, fine_xP=SF["X"][0], fine_xQ=SF["X"][1], fine_sP=SF["sP"], fine_sQ=SF["sQ"],
                        fine_IQr=SF["IQr"], fine_IPr=SF["IPr"], fine_code=SF["code"])

    # ---- save -------------------------------------------------------------------------------------------------
    summary = dict(
        name=name, R_ohm=R, input=pq, offsets=[dp, dq], x0=list(x0), expected_output=rd.expected_output(p, q),
        x_Q_star=xstar, levels_Q=lq_all, levels_P=lp_all, levels_at_start=at_start,
        integration=dict(method="scipy solve_ivp DOP853", time_variable="s = ln t", rtol=res["rtol"],
                         atol=res["atol"], first_order_start_t0_s=res["t0"], t_end_s=res["t_end"],
                         n_steps=res["n_steps"], nfev_solver=res["nfev_solver"], wall_s=t_int,
                         counters=res["counters"], n_segments=res["n_segments"],
                         restart_at_zero_P_voltage=res["restart"],
                         restart_note="segment 1 ends at the terminal state event x_Q = x_Q* (P branch switch, "
                                      "derivative discontinuity of the right-hand side); segment 2 restarts there"),
        initial=dict(w=res["w0"], vP=res["v0"][0], vQ=res["v0"][1], fP=res["f0"][0], fQ=res["f0"][1],
                     IP=float(dev.I_port(res["v0"][0], xP0)), IQ=float(dev.I_port(res["v0"][1], xQ0))),
        end_state=Xs[:, -1].tolist(),
        events={k: v["t"] for k, v in res["events"].items()},
        event_states={k: v["y"] for k, v in res["events"].items()},
        formal_intervals_s=ints, interval_info=iinfo, n_formal_intervals=len(ints),
        scan=dict(n_durations=int(G.size), n_success=int(succ.sum()), n_mismatch_intervals_vs_scan=n_mismatch,
                  n_direct_vs_inverse_mismatch=int(np.count_nonzero(S["code"] != S["code_inv"])),
                  n_direct_vs_current_mismatch=int(np.count_nonzero(S["code"] != S["code_cur"])),
                  max_read_advance=float(max(np.max(np.abs(S["dP"])), np.max(np.abs(S["dQ"])))),
                  max_read_rate_per_s=read_rate_max),
        bisection_boundaries=bis,
        screens=dict(margin_vmax_t0_V=m_vhi0, margin_vmin_t0_V=m_vlo0, margin_rate_t0_per_s=m_r0,
                     max_abs_f_t0_per_s=float(np.max(np.abs(f0))), local_time_t0_s=0.1 / float(np.max(np.abs(f0))),
                     first_voltage_violation_s=t_v, first_rate_violation_s=t_r,
                     prefix_limit_s=min([t for t in (t_v, t_r) if t is not None], default=None)),
        condition_extrema=dict(candidates=[dict(t_s=c[0], x_P=c[1], s_P=float(s), excursion=float(e))
                                           for c, s, e in zip(cand, csP, exc)],
                               max_post_read_excursion=float(exc.max()),
                               x_P_min=float(Xs[0].min()), x_P_max=float(Xs[0].max())),
        monotonicity=dict(min_fQ_per_s=mono_q_min, n_fQ_nonpositive=int(np.count_nonzero(E["fQ"] <= 0.0)),
                          n_fP_sign_violations=n_sign_viol, n_fP_skipped_below_1em25=n_skipped,
                          n_samples=int(ts.size)),
        I_P_sign_change_brackets_s=ipc,
        diagnostics=dict(max_abs_kcl_A=float(np.max(np.abs(kcl))), max_abs_node_g_A=float(np.max(np.abs(E["g"]))),
                         max_abs_power_balance_W=float(np.max(np.abs(pb))),
                         min_vI_W=float(min(np.min(E["vP"] * E["IP"]), np.min(E["vQ"] * E["IQ"]))),
                         max_abs_gamma=float(max(np.max(np.abs(E["gP"])), np.max(np.abs(E["gQ"])))),
                         min_raw_T_K=float(min(E["TP"].min(), E["TQ"].min())),
                         max_raw_T_K=float(max(E["TP"].max(), E["TQ"].max())),
                         x_min=float(Xs.min()), x_max=float(Xs.max()),
                         max_excursion_beyond_01=float(max(0.0, -Xs.min(), Xs.max() - 1.0)),
                         vP_range_V=[float(E["vP"].min()), float(E["vP"].max())],
                         vQ_range_V=[float(E["vQ"].min()), float(E["vQ"].max())],
                         IP_range_A=[float(E["IP"].min()), float(E["IP"].max())],
                         IQ_range_A=[float(E["IQ"].min()), float(E["IQ"].max())]),
        validity_bands=bands,
        path_parametrised=pp,
        thresholds_current_A=thr, preimages=pre,
        wall_s=time.perf_counter() - wt, code_tag=tag,
    )
    CASES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CASES / f"{name}.npz", scan_tau=G, scan_xP=S["X"][0], scan_xQ=S["X"][1], scan_sP=S["sP"],
                        scan_sQ=S["sQ"], scan_IPr=S["IPr"], scan_IQr=S["IQr"], scan_code=S["code"],
                        scan_code_inv=S["code_inv"], scan_code_cur=S["code_cur"],
                        t=ts, xP=Xs[0], xQ=Xs[1], w=E["w"], vP=E["vP"], vQ=E["vQ"], IP=E["IP"], IQ=E["IQ"],
                        fP=E["fP"], fQ=E["fQ"], TP=E["TP"], TQ=E["TQ"], gP=E["gP"], gQ=E["gQ"], g=E["g"],
                        t_acc=res["t_acc"], y_acc=res["y_acc"], **fine_arr)
    keep = {k: res[k] for k in ("sol", "s0", "s1", "t0", "t_end", "x0", "f0", "events", "rtol", "atol")}
    with open(CASES / f"{name}.pkl", "wb") as fh:
        pickle.dump(keep, fh)
    write_json(CASES / f"{name}.json", summary)
    return summary


def code_tag():
    """sha256 over the code that determines a case result; a stored case is reused only if its tag matches."""
    import hashlib
    from .common import HERE
    h = hashlib.sha256()
    for f in ("common.py", "device.py", "node.py", "reads.py", "traj.py", "levels.py", "stage_cases.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


def case_set(which):
    if which == "nominal":
        return [(R, pq, 0.0, 0.0) for R in LOADS for pq in INPUTS]
    if which.startswith("prep"):
        R = float(which[4:]) * 1000.0
        return [(R, pq, dp, dq) for pq in INPUTS for dp in OFFSETS for dq in OFFSETS if not (dp == 0 and dq == 0)]
    if which.startswith("extra"):
        R = float(which[5:]) * 1000.0
        return [(R, pq, dp, dq) for pq in INPUTS for dp in OFFSETS for dq in OFFSETS if not (dp == 0 and dq == 0)]
    raise ValueError(which)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--budget-s", type=float, default=270.0)
    ap.add_argument("--only", default=None, help="comma-separated case names")
    a = ap.parse_args(argv)
    levels = lv.compute()
    todo = case_set(a.set)
    if a.only:
        keep = set(a.only.split(","))
        todo = [c for c in todo if case_name(*c) in keep]
    t0 = time.perf_counter()
    n_done = 0
    tag = code_tag()
    for (R, pq, dp, dq) in todo:
        name = case_name(R, pq, dp, dq)
        jp = CASES / f"{name}.json"
        if jp.exists():
            try:
                if read_json(jp).get("code_tag") == tag:
                    continue
            except Exception:
                pass
        if time.perf_counter() - t0 > a.budget_s:
            print(f"budget reached; {name} and later left for the next batch", flush=True)
            return 3
        s = process_case(R, pq, dp, dq, levels, fine=(R == R_SEL), tag=tag)
        n_done += 1
        print(f"{name}: wall {s['wall_s']:.2f} s (integration {s['integration']['wall_s']:.2f} s, "
              f"nfev {s['integration']['counters']['nfev_rhs']}), intervals {s['formal_intervals_s']}", flush=True)
    print(f"set {a.set}: {n_done} cases processed in {time.perf_counter() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
