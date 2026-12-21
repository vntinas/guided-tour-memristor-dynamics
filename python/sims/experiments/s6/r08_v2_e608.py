#!/usr/bin/env python3
"""R08-V2 = E6.08 tasks 1-5 on the V2 PAIR under fallback B (A06.16, A06.37 (b)).  PRIMARY lineage.

newspec_section06.md E6.08 (pre-amendment text; the V2 pair defines its coupling node: C_c between
the terminal nodes V1, V2, where C sits in V2).  PS-1-V2: V_in 1.2 V, R_L 1 kOhm, R_e 300 Ohm,
C = 100 pF across M*, C_c = 10 pF (C_c/C = 0.1).  Form A primary (event-resolved), Form B twin.

Declared before any R08-V2 run (2026-11-28):
  * Task 1 (mirror test, §3.6): the V2 pair in Parihar's topology (v2pair_lib.PariharPair: device
    to V_in, R_L to ground, output-node voltages vo, w = V_in - vo) against the §3.4 V2 pair (gated
    nbo2.Network).  Start: node 1 at x_cyc(0.2), node 2 at x_cyc(0.65) (Form A).  Both integrated
    over 5 isolated periods with the SAME tight tolerances, declared for this test: rtol 1e-13,
    atol 1e-14 V and 1e-10 K, max_step 0.5 ns (production tolerances cannot resolve 1e-12 V across two
    coordinate systems).  Compared: max |V_j(t) - (V_in - vo_j(t))| on a 0.01 ns grid and at both
    codes' E_T event times; acceptance 1e-12 V (spec).  Also reported: the same at production
    tolerances, and the rhs mirror identity at 2000 random states.
  * Task 2 (symmetry): in-phase start (both nodes at x_cyc(0.2)), 50 isolated periods, production
    tolerances, gated Network and FastPair; max |V1 - V2| < 1e-12 V over the run; the mean E_T period
    over all complete cycles equals the isolated cell's (same start state, same tolerances, same
    cycle count) to 1e-9 relative.
  * Task 3 (designed return map at PS-1-V2): node 1 at x_cyc(0.2), node 2 at x_cyc(0.2 + Phi0),
    Phi0 = k/101, k = 1..100 (k = 0 is the invariant start, not run); horizon 16 isolated periods
    (>= 15 node-1 cycles); lags theta_n (E_T, and E_V) per node-1 cycle; the first 3 discarded;
    pairs (Phi_n, Phi_n+1) for n = 3..14.  Fit: G(Phi) = wrap(Phi_n+1 - Phi_n) by a periodic
    P-spline (48 periodic cubic B-splines on [0, 1), second-difference penalty lambda = 1e-6 times
    the number of points), F = Phi + G.  "Valid as 1D" iff the MAX absolute residual < 1e-3 cycles
    (stricter than RMS; RMS reported).  Fixed points: sign changes of G on a 1e-5 grid refined by
    brentq; slope F' = 1 + G'; stable iff |F'| < 1.  Exchange symmetry: max |F(1 - Phi) - (1 - F(Phi))|
    (wrapped) on a 1000-point grid, compared with the scatter.
  * Task 4 (mode-existence pilot): C_c/C in {0.1, 0.5}, starts Phi0 in {0.05, 0.15, ..., 0.95},
    node 1 at x_cyc(0.2); horizon 150 isolated periods (pilot), LD with 4x extension; then every
    start rerun at 2x horizon (300 periods) for the "labels unchanged" clause.
  * Task 5 (coexistence at PS-1-V2, ratio 0.1): the 10 task-4 starts at 300 isolated periods.  Form A
    = the task-4 2x-horizon runs at ratio 0.1 (the same runs); Form B = 10 new runs with the Form B
    isolated cycle.  Acceptance: >= 2 starts LD-locked to each mode, from starts on both sides of
    each mode (in-phase: Phi0 < 0.5 side {0.05..0.45} and > 0.5 side {0.55..0.95} counted around 0,
    i.e. one start in (0, 0.5) and one in (0.5, 1); anti-phase: one start below 0.5 and one above).
  * Locked lags E_T vs E_V: |d(theta_ET, theta_EV)| < 1e-6 cycles for every locked in/anti-phase run.
  * Integrator for tasks 2-5: v2pair_lib.FastPair (same equations as the gated code; checked).
Run:  python3 experiments/s6/r08_v2_e608.py [t1|t2|t3|t4|t5|fit|all]
Output: data/s6/R08_V2/primary/
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2pair_lib as L   # noqa: E402

SCRIPT = "experiments/s6/r08_v2_e608.py"
OUT = L.ROOT / "data" / "s6" / "R08_V2" / "primary"
REFS = OUT / "R08_V2_refs.json"
TIGHT = L.tr.Tolerances(rtol=1e-13, atol_V=1e-14, atol_T=1e-10, max_step_s=5e-10)
T4_STARTS = [round(0.05 + 0.1 * k, 2) for k in range(10)]
T4_RATIOS = [0.1, 0.5]


def code_hash():
    h = L.code_hashes([SCRIPT])
    return h, L.combined_hash(h)


def get_refs():
    """Isolated references per form (computed once, cached with their trajectories in memory)."""
    return {f: L.isolated_reference(f) for f in ("A", "B")}


def _ref_light(r):
    return {k: v for k, v in r.items() if k != "traj"}


# ---------------------------------------------------------------------------------------------
# task 1
# ---------------------------------------------------------------------------------------------
def task1(refs):
    ref = refs["A"]
    x0 = L.pair_start(ref, 0.2, 0.45)
    P0 = ref["P0_s"]
    H = 5 * P0
    net = L.pair_net("A")
    par = L.PariharPair(L.CELL, "A", L.CC_RATIO * L.C)
    y0 = np.array([L.VIN - x0[0], L.VIN - x0[1], x0[2], x0[3]])
    out = {"start": x0.tolist(), "horizon_s": H, "tolerances_tight": TIGHT.as_dict()}
    rng = np.random.default_rng(20261128)
    worst = 0.0
    for _ in range(2000):
        x = np.r_[rng.uniform(0, 1.5, 2), rng.uniform(300, 2000, 2)]
        met = tuple(bool(t > L.P.TC) for t in x[2:])
        f = net.rhs(x, met)
        g = par.rhs(np.r_[L.VIN - x[:2], x[2:]], met)
        sc = np.abs(f) + 1.0
        worst = max(worst, float(np.max(np.abs(np.r_[f[:2] + g[:2], f[2:] - g[2:]]) / sc)))
    out["rhs_mirror_identity_max_rel"] = worst
    for name, tol in (("tight", TIGHT), ("production", L.PRODUCTION)):
        t0 = time.perf_counter()
        Ra = L.tr.integrate(net, x0, H, tol, extrema=False)
        Rb = L.tr.integrate(par, y0, H, tol, extrema=False)
        tt = np.arange(0.0, H, 1e-11)
        Xa = L.sample_traj(Ra, tt)
        Xb = L.sample_traj(Rb, tt)
        dV = np.max(np.abs(Xa[:2] - (L.VIN - Xb[:2])))
        dT = np.max(np.abs(Xa[2:] - Xb[2:]))
        ev = {}
        for j in range(2):
            ta, tb = Ra.event_times("ETup", j), Rb.event_times("ETup", j)
            ev[f"node{j+1}_n_ETup"] = [len(ta), len(tb)]
            if len(ta) == len(tb):
                ev[f"node{j+1}_ETup_max_abs_dt_s"] = float(np.max(np.abs(ta - tb))) if len(ta) else 0.0
                # state difference at each code's own event times
                dEa = max(float(np.max(np.abs(Ra.x(t)[:2] - (L.VIN - Rb.x(t)[:2])))) for t in ta) if len(ta) else 0.0
                ev[f"node{j+1}_max_dV_at_events_V"] = dEa
        out[name] = {"max_abs_dV_V_grid": float(dV), "max_abs_dT_K_grid": float(dT), "events": ev,
                     "stats_V2": Ra.stats, "stats_parihar": Rb.stats, "wall_s": time.perf_counter() - t0,
                     "n_cycles_node1": len(Ra.event_times("ETup", 0)), "pass_1e-12_V": bool(dV < 1e-12)}
    out["acceptance_1e-12_V_tight"] = out["tight"]["pass_1e-12_V"]
    return out


# ---------------------------------------------------------------------------------------------
# task 2
# ---------------------------------------------------------------------------------------------
def task2(refs):
    ref = refs["A"]
    x1 = L.x_cyc(ref, 0.2)
    x0 = np.array([x1[0], x1[0], x1[1], x1[1]])
    H = 50 * ref["P0_s"]
    out = {"start": x0.tolist(), "horizon_periods": 50}
    iso = L.tr.integrate(L.iso_net("A"), x1, H, L.PRODUCTION, extrema=False)
    ti = iso.event_times("ETup", 0)
    out["isolated"] = {"n_ETup": len(ti), "stats": iso.stats, "wall_s": iso.wall_s}
    for name, net in (("gated_Network", L.pair_net("A")), ("FastPair", L.fast_pair_net("A"))):
        R = L.tr.integrate(net, x0, H, L.PRODUCTION, extrema=False, V_star=ref["V_star_V"])
        t, X = R.accepted()
        tt = L.fine_times(R, 0.0, R.t_end, sub=4)
        Xs = L.sample_traj(R, tt)
        dV = max(float(np.max(np.abs(X[0] - X[1]))), float(np.max(np.abs(Xs[0] - Xs[1]))))
        dT = max(float(np.max(np.abs(X[2] - X[3]))), float(np.max(np.abs(Xs[2] - Xs[3]))))
        t1 = R.event_times("ETup", 0)
        n = min(len(t1), len(ti))
        P_pair = float(np.mean(np.diff(t1[:n])))
        P_iso = float(np.mean(np.diff(ti[:n])))
        ldT = L.tr.locking_diagnostic(R.event_times("ETup", 0), R.event_times("ETup", 1), R.t_start, R.t_end)
        out[name] = {"max_abs_V1_minus_V2_V": dV, "max_abs_T1_minus_T2_K": dT, "pass_1e-12_V": bool(dV < 1e-12),
                     "n_cycles": n - 1, "P_pair_mean_s": P_pair, "P_iso_mean_s": P_iso,
                     "period_rel_diff": abs(P_pair / P_iso - 1.0), "pass_period_1e-9": bool(abs(P_pair / P_iso - 1.0) < 1e-9),
                     "LD_ET_label_invariant_run": ldT.get("label"), "LD_ET_theta": ldT.get("theta_mean_cycles"),
                     "stats": R.stats, "wall_s": R.wall_s, "final_state": R.x_end.tolist(),
                     "n_switches": len(R.switches), "simultaneous_switch_pairs": int(sum(
                         1 for a, b in zip(R.switches[::2], R.switches[1::2]) if a["t_s"] == b["t_s"]))}
    return out


# ---------------------------------------------------------------------------------------------
# pooled pair runs (tasks 3, 4, 5)
# ---------------------------------------------------------------------------------------------
def _lags(t1, t2):
    rows = []
    for k in range(len(t1) - 1):
        j = int(np.searchsorted(t2, t1[k], side="right"))
        if j >= len(t2):
            continue
        rows.append(((t2[j] - t1[k]) / (t1[k + 1] - t1[k])) % 1.0)
    return rows


def pair_task(args):
    t, refd, ch = args
    path = OUT / "runs" / t["group"] / f"{t['id']}.json"
    if path.exists():
        try:
            old = json.load(open(path))
            if old.get("code_sha256_combined") == ch and old.get("status") == "ok":
                return {"id": t["id"], "skipped": True, "label": old.get("label")}
        except Exception:   # noqa: BLE001
            pass
    ref = refd[t["form"]]
    net = L.fast_pair_net(t["form"], t["ratio"])
    x0 = np.array(t["x0"])
    if t["group"] == "t3":
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            R = L.tr.integrate(net, x0, 16 * ref["P0_s"], L.PRODUCTION, V_star=ref["V_star_V"], extrema=False)
            lT = _lags(R.event_times("ETup", 0), R.event_times("ETup", 1))
            lV = _lags(R.event_times("EVup", 0), R.event_times("EVup", 1))
            res = {"status": "ok", "lags_ET": lT, "lags_EV": lV, "stats": R.stats, "wall_s": R.wall_s,
                   "n_ETup": [len(R.event_times("ETup", 0)), len(R.event_times("ETup", 1))],
                   "checks": L.tr.run_checks(R)}
        except Exception as ex:   # noqa: BLE001
            res = {"status": "exception", "exception": repr(ex)}
        res["task_wall_s"], res["task_cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    else:
        res = L.safe(L.run_pair_LD, net, x0, ref["P0_s"], ref["V_star_V"], horizon_periods=t["horizon_periods"],
                     want_traj=bool(t.get("trace")))
        tr_ = res.pop("_traj", None)
        if tr_ is not None:
            tb = tr_.event_times("ETup", 0)
            ta_ = float(tb[-6]) if len(tb) >= 6 else tr_.t_start
            tt = np.arange(ta_, tr_.t_end, 2e-10)
            X = L.sample_traj(tr_, tt)
            v, i = L.nb.electrode_split(X[:2], X[2:], L.P)
            tp = OUT / "traces" / f"{t['id']}.npz"
            tp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tp, time_s=tt, states=X, state_names=np.array(["V1_V", "V2_V", "T1_K", "T2_K"]),
                                v_core_V=v, i_device_A=i, ETup1_s=tr_.event_times("ETup", 0), ETup2_s=tr_.event_times("ETup", 1))
            res["trace_file"] = f"traces/{t['id']}.npz"
    out = {"id": t["id"], "task": t, "code_sha256_combined": ch, "platform": L.platform_info(),
           "net": {"class": type(net).__name__, "form": t["form"], "Cc_F": net.Cc}}
    out.update(res)
    L.write_json(path, out)
    return {"id": t["id"], "label": out.get("label"), "status": out.get("status"),
            "wall_s": round(out.get("task_wall_s", 0), 1)}


def build_tasks(refs):
    tasks = []
    rA, rB = refs["A"], refs["B"]
    for k in range(1, 101):
        tasks.append({"id": f"T3_k{k:03d}of101", "group": "t3", "form": "A", "ratio": 0.1, "Phi0": k / 101.0,
                      "x0": L.pair_start(rA, 0.2, k / 101.0).tolist()})
    for ratio in T4_RATIOS:
        for phi in T4_STARTS:
            x0 = L.pair_start(rA, 0.2, phi).tolist()
            for hp in (150.0, 300.0):
                tasks.append({"id": f"T4_r{ratio:.2f}_Phi{phi:.2f}_H{int(hp)}", "group": "t4", "form": "A", "ratio": ratio,
                              "Phi0": phi, "x0": x0, "horizon_periods": hp,
                              "trace": bool(ratio == 0.1 and hp == 300.0 and phi in (0.05, 0.45, 0.95, 0.55))})
    for phi in T4_STARTS:
        tasks.append({"id": f"T5_B_Phi{phi:.2f}_H300", "group": "t5", "form": "B", "ratio": 0.1, "Phi0": phi,
                      "x0": L.pair_start(rB, 0.2, phi).tolist(), "horizon_periods": 300.0,
                      "trace": bool(phi in (0.05, 0.45))})
    return tasks


def run_pool(tasks, refs, ch):
    refd = {f: {"P0_s": r["P0_s"], "V_star_V": r["V_star_V"]} for f, r in refs.items()}
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    for g in {t["group"] for t in tasks}:
        (OUT / "runs" / g).mkdir(parents=True, exist_ok=True)
    order = {"t4": 0, "t5": 1, "t3": 2}
    tasks = sorted(tasks, key=lambda t: (order[t["group"]], -t.get("horizon_periods", 0)))
    t0 = time.perf_counter()
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(pair_task, [(t, refd, ch) for t in tasks]):
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------------------------
# return-map fit (task 3)
# ---------------------------------------------------------------------------------------------
def _wrap(x):
    return (np.asarray(x) + 0.5) % 1.0 - 0.5


def _bspl_periodic(x, nb_=48):
    """Periodic cubic B-spline basis on [0, 1) with nb_ uniform knots; returns (B, dB)."""
    x = np.asarray(x) % 1.0
    h = 1.0 / nb_
    B = np.zeros((len(x), nb_))
    dB = np.zeros((len(x), nb_))
    u = x / h
    i0 = np.floor(u).astype(int)
    s = u - i0
    # cubic B-spline pieces (uniform): weights for knots i0-1 .. i0+2
    w = [(1 - s) ** 3 / 6, (3 * s**3 - 6 * s**2 + 4) / 6, (-3 * s**3 + 3 * s**2 + 3 * s + 1) / 6, s**3 / 6]
    dw = [-(1 - s) ** 2 / 2, (9 * s**2 - 12 * s) / 6, (-9 * s**2 + 6 * s + 3) / 6, s**2 / 2]
    for q in range(4):
        idx = (i0 - 1 + q) % nb_
        B[np.arange(len(x)), idx] += w[q]
        dB[np.arange(len(x)), idx] += dw[q] / h
    return B, dB


def fit_return_map(pairs: np.ndarray, nb_: int = 48, lam_per_point: float = 1e-6) -> dict:
    x, y = pairs[:, 0], pairs[:, 1]
    g = _wrap(y - x)
    B, _ = _bspl_periodic(x, nb_)
    D = np.zeros((nb_, nb_))
    for i in range(nb_):
        D[i, i], D[i, (i + 1) % nb_], D[i, (i - 1) % nb_] = -2.0, 1.0, 1.0
    lam = lam_per_point * len(x)
    A = B.T @ B + lam * D.T @ D
    c = np.linalg.solve(A, B.T @ g)
    res = g - B @ c
    Gf = lambda z: (_bspl_periodic(np.atleast_1d(z), nb_)[0] @ c)          # noqa: E731
    dGf = lambda z: (_bspl_periodic(np.atleast_1d(z), nb_)[1] @ c)         # noqa: E731
    grid = np.linspace(0.0, 1.0, 100001)
    Gg = Gf(grid)
    fps = []
    for k in range(len(grid) - 1):
        if Gg[k] == 0.0 or Gg[k] * Gg[k + 1] < 0:
            r = brentq(lambda z: float(Gf(z)[0]), grid[k], grid[k + 1], xtol=1e-14) if Gg[k] != 0.0 else grid[k]
            slope = 1.0 + float(dGf(r)[0])
            fps.append({"Phi": float(r % 1.0), "F_slope": slope, "stable": bool(abs(slope) < 1.0)})
    zz = np.linspace(0.0, 1.0, 1000, endpoint=False)
    F = (zz + Gf(zz)) % 1.0
    F1 = ((1.0 - zz) + Gf(1.0 - zz)) % 1.0
    sym = float(np.max(np.abs(_wrap(F1 - (1.0 - F)))))
    # data coverage of each fixed point (nearest data x)
    for f_ in fps:
        f_["nearest_data_dist"] = float(np.min(np.abs(_wrap(x - f_["Phi"]))))
    return {"n_points": int(len(x)), "n_basis": nb_, "lambda": lam, "residual_max_abs": float(np.max(np.abs(res))),
            "residual_rms": float(np.sqrt(np.mean(res**2))), "valid_as_1D_max_lt_1e-3": bool(np.max(np.abs(res)) < 1e-3),
            "fixed_points": fps, "exchange_symmetry_max_dev": sym, "coef": c.tolist(),
            "curve_Phi": zz.tolist(), "curve_F": F.tolist()}


def fit_task3():
    pairsT, pairsV, per_run = [], [], []
    for p in sorted((OUT / "runs" / "t3").glob("*.json")):
        d = json.load(open(p))
        if d.get("status") != "ok":
            per_run.append({"id": d["id"], "status": d.get("status")})
            continue
        for key, acc in (("lags_ET", pairsT), ("lags_EV", pairsV)):
            lg = d[key]
            for n in range(3, len(lg) - 1):
                acc.append((lg[n], lg[n + 1]))
        per_run.append({"id": d["id"], "Phi0": d["task"]["Phi0"], "n_lags_ET": len(d["lags_ET"]), "wall_s": d.get("wall_s"),
                        "nfev": d["stats"]["nfev"]})
    out = {"ET": fit_return_map(np.array(pairsT)), "EV": fit_return_map(np.array(pairsV)), "runs": per_run,
           "pairs_ET": pairsT, "pairs_EV": pairsV}
    fpsT = out["ET"]["fixed_points"]
    out["acceptance"] = {
        "stable_fixed_points_ET": [f for f in fpsT if f["stable"]],
        "unstable_fixed_points_ET": [f for f in fpsT if not f["stable"]],
        "stable_fp_within_1e-3_of_0": any(f["stable"] and L.tr.circ_dist(f["Phi"], 0.0) < 1e-3 for f in fpsT),
        "stable_fp_within_1e-3_of_0.5": any(f["stable"] and L.tr.circ_dist(f["Phi"], 0.5) < 1e-3 for f in fpsT),
    }
    return out


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    hashes, ch = code_hash()
    t0 = time.perf_counter()
    refs = get_refs()
    print(f"refs: P0 A {refs['A']['P0_s']:.9e}, B {refs['B']['P0_s']:.9e} ({time.perf_counter() - t0:.1f} s)", flush=True)
    L.write_json(REFS, {f: _ref_light(r) for f, r in refs.items()})
    meta = {"script": SCRIPT, "code_sha256": hashes, "code_sha256_combined": ch, "platform": L.platform_info(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    if what in ("t1", "all"):
        r = L.safe(task1, refs)
        r.update(meta)
        L.write_json(OUT / "task1_mirror.json", r)
        print("task1", {k: r.get(k) for k in ("status", "acceptance_1e-12_V_tight", "rhs_mirror_identity_max_rel")},
              r.get("tight", {}).get("max_abs_dV_V_grid"), r.get("production", {}).get("max_abs_dV_V_grid"), flush=True)
    if what in ("t2", "all"):
        r = L.safe(task2, refs)
        r.update(meta)
        L.write_json(OUT / "task2_symmetry.json", r)
        print("task2", r.get("status"), {k: (r.get(n, {}).get(k)) for n in ("gated_Network", "FastPair")
                                         for k in ("max_abs_V1_minus_V2_V", "period_rel_diff")}, flush=True)
    if what in ("pool", "all", "t345"):
        tasks = build_tasks(refs)
        L.write_json(OUT / "R08_V2_tasks.json", {"tasks": tasks, **meta})
        w = run_pool(tasks, refs, ch)
        L.write_json(OUT / "pool" / f"pool_{time.strftime('%Y%m%d-%H%M%S')}.json", {**meta, "n_tasks": len(tasks), "wall_s": w,
                                                                                    "workers": int(os.environ.get("PARTII_WORKERS", "4"))})
    if what in ("fit", "all", "t345"):
        f = fit_task3()
        f.update(meta)
        L.write_json(OUT / "task3_return_map.json", f)
        print("task3 fit", {k: f["ET"][k] for k in ("n_points", "residual_max_abs", "residual_rms", "valid_as_1D_max_lt_1e-3",
                                                     "exchange_symmetry_max_dev")}, f["ET"]["fixed_points"], flush=True)
    print(f"done in {time.perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
