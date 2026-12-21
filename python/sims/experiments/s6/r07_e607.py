#!/usr/bin/env python3
"""R07 = E6.07, case E6.07a only (DR16), on V2 at PS-L-V2, Forms A and B.  PRIMARY code (Python,
SciPy Radau).  Step 2 of the R1.26 basins ladder (spec §5.9, A06.22; run list row R07).

Declared before any R07 run (2026-11-28), from spec E6.07 (with A06.20), §3.1-V2, §3.2, §3.7,
§5.1-§5.3, E6.06 and model_nbo2.md §5.2, §7.3, §7.4:

  * Cell V2 (spec §3.1-V2, C across M* = R_e + M): the gated nbo2.Network (n = 1, default
    parameters, R_e = 300 Ohm) through s6v2_lib.V2Net (V2 core hooks), UNCHANGED, with a cached
    equilibrium list (nb.cell_equilibria, Newton refined).  PS-L-V2: V_in = 1.5 V, R_L = 1 kOhm,
    C = 100 pF across M* (A06.5).  State (V, T), V the terminal node voltage.
  * Basin grid: V(0) = 0.015 i V, i = 0..100 (101) x T(0) = 300.5 + 10 j K, j = 0..169 (170),
    never equal to T_C; 17170 starts per form.  Labels: cold equilibrium, hot equilibrium, cycle,
    undecided.  Horizon 2 us; a start whose E6.06 equilibrium tests fail at 2 us is EXTENDED to
    10 us (the same trajectory continued from its 2 us state, Form A branch carried over) and the
    tests are re-applied at 10 us (late window = last 10 % of the 10 us horizon).
  * "Final label by the E6.06 tests": equilibrium tests of E6.06 / §5.3 (s6_lib.equilibrium_tests,
    unchanged: final state within 1e-8 V and 1e-5 K of a Newton-refined equilibrium with
    |R(T*)| < 1e-15 W, all Re(lambda) < 0, late-window peak-to-peak < 1e-9 V and < 1e-6 K).  Pass ->
    'cold' if T* < T_C, 'hot' if T* > T_C (the E6.06 sub-label equilibrium / latch_hot /
    transient_oscillation(n) is recorded beside it).  Fail at 10 us and oscillating -> the 10 us
    run is repeated from x0 with the extremum events on (needed by C3 and V*), then the E6.06
    cycle tests C1-C6 (s6_lib.cycle_tests, unchanged, H = 10 us) -> 'cycle' if all pass;
    otherwise 'undecided'.  A Python exception is labelled 'error' (status 'exception', counted
    separately, never merged into 'undecided').
  * Tolerances: production (§5.2: rtol 1e-9, atol 1e-10 V / 1e-6 K, max_step 2 ns) for every
    grid, bisection and separatrix run (the §5.2 basin-grid relaxation is NOT used).
    Extremum events are switched off for the grid and bisection runs (diagnostics only, §5.1).
  * Separatrix construction (E6.07):
      Form B: saddle (Newton-refined, nb.cell_equilibria) +/- 1e-6 x unit stable eigenvector of the
      Jacobian in scaled coordinates (V/1 V, T/1000 K), integrated in reverse time until the orbit
      leaves the box V in [0, 1.6] V, T in [300, 2000] K (reverse-time cap 20 us, reported).
      Form A: (i) the escaping segment {T = T_C, N_T(T_C+) < V < N_T(T_C-)} (closed form, §3.7
      V2); (ii) the reverse-time orbit in the insulating field from (N_T(T_C-), T_C); (iii) the
      reverse-time orbit in the metallic field from (N_T(T_C+), T_C).  Reverse-time runs use the same
      event logic with directions reversed (§5.1): terminal event T = T_C, direction +1 on the
      insulating and -1 on the metallic branch of the REVERSED field; a transversal crossing flips the
      branch; a point where both reversed fields point into T = T_C (reverse-time sliding) ends the
      orbit and is reported.  Polylines: accepted points plus dense output every 0.05 ns.
  * Bisection (E6.07 (iv)), 40 lines per form, 30 steps each, labels by the E6.06 tests as above.
    Line rule (declared before any grid label exists): candidate seed pairs are the 4-neighbour
    grid pairs (same T row, adjacent V; or same V column, adjacent T) whose grid labels are
    {cold, hot}; the pairs are sorted by the polar angle of their midpoint (normalized coordinates
    V/1 V, T/1000 K) about the centroid of all candidate midpoints (ties: lowest pair index), and
    the pairs at ranks floor((k + 0.5) N_pairs / 40), k = 0..39, are taken (all pairs if fewer
    than 40).  [Revision of 2026-11-28, made after the laptop smoke test of the separatrix
    construction and before any grid or bisection label existed: the first rule (arclength of the
    projection onto the constructed polyline) was replaced because the Form B reverse-time branch
    winds many times, which makes that arclength ill-defined.]
    Cold seed = the cold point, hot seed = the hot point; each step labels the midpoint and keeps
    the bracket; the reported bisection point is the final bracket midpoint.  A step labelled
    neither cold nor hot ends the line and is reported.
  * Attractor verification (Acceptance (a)): for each form and each stable equilibrium, the full
    E6.06 regime pipeline (s6v2_lib.regime_pipeline_v2, H0 = 10 us) from the equilibrium
    +/- (1 mV, 1 K), both signs (E6.06 IC2), with exit report.
  * Traces (figure inputs) for 6 declared grid starts per form: (V, T) = (0.3, 0.9, 1.5 V) x
    (300.5, 1500.5 K).
  * Pool size from PARTII_WORKERS (default 4; HomePower 16); OMP/BLAS threads = 1.  Wall, CPU,
    nfev, njev, nlu per start.
Run:  PARTII_WORKERS=16 python3 experiments/s6/r07_e607.py [stage1|stage2|all]   (default all;
      resumable: finished task files with the same code hash are skipped)
      python3 experiments/s6/r07_e607.py smoke     (laptop smoke test, one process, a few starts)
Output: data/s6/R07/primary/ (grid/, sep/, attractors/, bisection/, traces/, labels_*.npz).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L      # noqa: E402
import s6v2_lib as V2   # noqa: E402

nb, tr = L.nb, L.tr
OUT = L.ROOT / "data" / "s6" / "R07" / "primary"
SCRIPT = "experiments/s6/r07_e607.py"
EXTRA_CODE = [SCRIPT] + V2.CODE_FILES_V2
VIN, RL, C = 1.5, 1000.0, 1e-10              # PS-L-V2 (A06.5)
FORMS = ("A", "B")
NV, NT = 101, 170
H_BASE, H_EXT = 2e-6, 10e-6
N_LINES, N_BISECT = 40, 30
BOX = (0.0, 1.6, 300.0, 2000.0)              # V_lo, V_hi, T_lo, T_hi (separatrix box)
SEP_OFFSET = 1e-6
SEP_TMAX = 20e-6
SEP_DENSE_DT = 5e-11
TRACED = [(i, j) for i in (20, 60, 100) for j in (0, 120)]   # V = 0.3, 0.9, 1.5 V; T = 300.5, 1500.5 K
P = V2.P
TC = P.TC
T_SCALE, TIME_UNIT = tr.T_SCALE, tr.TIME_UNIT


def grid_V(i: int) -> float:
    return float(Decimal(i) * Decimal("0.015"))


def grid_T(j: int) -> float:
    return float(Decimal("300.5") + Decimal(10 * j))


# ---------------------------------------------------------------------------------------------
# Cell with cached equilibria
# ---------------------------------------------------------------------------------------------
_EQ_CACHE: dict = {}


@dataclass(frozen=True)
class V2LNet(V2.V2Net):
    """V2Net (gated nbo2.Network, unchanged) with the equilibrium list cached per (cell, form)."""

    def equilibria(self):
        key = (self.cell.Vin, self.cell.RL, self.cell.C, self.form)
        if key not in _EQ_CACHE:
            _EQ_CACHE[key] = nb.cell_equilibria(self.cell, self.form, self.p)
        return _EQ_CACHE[key]


def net_of(form: str) -> V2LNet:
    return V2LNet(nb.Cell(Vin=VIN, RL=RL, C=C), form, n=1, p=P)


def eq_table(form: str) -> list:
    out = []
    for e in net_of(form).equilibria():
        out.append({"T_K": e["T_K"], "V_V": e["V_V"], "metallic": e["metallic"], "type": e["type"],
                    "residual_W": e["residual_W"], "trace_per_s": e["trace"], "det_per_s2": e["det"],
                    "eigenvalues_per_s": [[float(np.real(v)), float(np.imag(v))] for v in e["eigenvalues"]],
                    "J_SI": np.asarray(e["J"]).tolist()})
    return out


def code_hash_now():
    hashes = L.code_hashes(EXTRA_CODE)
    return hashes, L.hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------
# One start: label by the E6.06 tests
# ---------------------------------------------------------------------------------------------
def concat(R1: tr.Trajectory, R2: tr.Trajectory) -> tr.Trajectory:
    ev = {k: [list(R1.events[k][0]) + list(R2.events[k][0])] for k in R1.events}
    stats = {k: R1.stats[k] + R2.stats[k] for k in R1.stats}
    return tr.Trajectory(net=R1.net, segments=list(R1.segments) + list(R2.segments), events=ev,
                         switches=list(R1.switches) + list(R2.switches), stats=stats, tol=R1.tol,
                         t_start=R1.t_start, t_end=R2.t_end, wall_s=R1.wall_s + R2.wall_s, scale=R1.scale)


def label_start(net: V2LNet, x0, keep: bool = False) -> dict:
    t0, c0 = time.perf_counter(), time.process_time()
    x0 = np.asarray(x0, float)
    R = tr.integrate(net, x0, H_BASE, L.PRODUCTION, extrema=False)
    eq = L.equilibrium_tests(R)
    extended = False
    eq_base = {"pass": eq["pass"], "pass_state": eq.get("pass_state"), "pass_stable": eq.get("pass_stable"),
               "pass_late_flat": eq.get("pass_late_flat")}
    if not eq["pass"]:
        extended = True
        m0 = R.segments[-1].metallic if net.form == "A" else None
        R2 = tr.integrate(net, R.x_end, H_EXT, L.PRODUCTION, t_start=R.t_end, metallic0=m0, extrema=False)
        R = concat(R, R2)
        eq = L.equilibrium_tests(R)
    cs = tr.cycle_stats(R)
    ct = None
    e606 = None
    if eq["pass"]:
        Ts = eq["nearest_equilibrium"]["T_K"]
        label = "hot" if Ts > TC else "cold"
        e606 = L._eq_label(eq, cs["n_ET_up"], TC)
    elif cs.get("oscillating") and "period_mean_s" in cs:
        # the cycle tests need the extremum events (C3, V*): rerun the 10 us horizon from x0 with them
        R = tr.integrate(net, x0, R.t_end, L.PRODUCTION, extrema=True)
        cs = tr.cycle_stats(R)
        if cs.get("oscillating") and "period_mean_s" in cs:
            ct = L.cycle_tests(net, x0, R.t_end, R, cs, log=lambda s: None)
            label = "cycle" if ct["all_pass"] else "undecided"
        else:
            label = "undecided"
        e606 = label
    else:
        label = "undecided"
        e606 = "undecided"
    chk = V2.run_checks_v2(R)
    _, xa = R.accepted()
    rec = {"label": label, "e606_label": e606, "extended_to_10us": extended, "horizon_s": R.t_end,
           "T_star_K": eq.get("nearest_equilibrium", {}).get("T_K"), "final_V_V": float(R.x_end[0]),
           "final_T_K": float(R.x_end[1]), "abs_dV_V": eq.get("abs_dV_V"), "abs_dT_K": eq.get("abs_dT_K"),
           "late_p2p_V": eq.get("late_p2p_V"), "late_p2p_T_K": eq.get("late_p2p_T_K"),
           "eq_pass_state": eq.get("pass_state"), "eq_pass_stable": eq.get("pass_stable"),
           "eq_pass_late_flat": eq.get("pass_late_flat"), "eq_at_2us": eq_base,
           "n_switches": len(R.switches), "n_grazing": int(sum(1 for s in R.switches if s.get("grazing"))),
           "n_ET_up": int(len(R.event_times("ETup"))), "n_ET_down": int(len(R.event_times("ETdown"))),
           "nfev": R.stats["nfev"], "njev": R.stats["njev"], "nlu": R.stats["nlu"], "n_steps": R.stats["n_steps"],
           "T_min_acc_K": float(np.min(xa[1])), "T_max_acc_K": float(np.max(xa[1])),
           "max_abs_v_core_acc_V": chk["max_abs_core_v_V_accepted"], "kcl_residual_max_A": chk["kcl_residual_max_A"],
           "kcl_pass": chk["kcl_pass_lt_1e-12_A"]}
    if ct is not None:
        rec["cycle_tests"] = {k: {"pass": v.get("pass")} for k, v in ct["tests"].items()}
        rec["cycle_period_s"] = cs.get("period_mean_s")
    rec["wall_s"] = time.perf_counter() - t0
    rec["cpu_s"] = time.process_time() - c0
    if keep:
        rec["_traj"] = R
    return rec


# ---------------------------------------------------------------------------------------------
# Reverse-time integration (separatrix construction)
# ---------------------------------------------------------------------------------------------
def integrate_reverse(net: V2LNet, x0, branch, t_max: float = SEP_TMAX, tol=L.PRODUCTION, box=BOX) -> dict:
    """Reverse-time orbit of net from x0 (SI); Form A branch ``branch`` (None for Form B).
    Reversed field f_rev = -f, analytic Jacobian -J, Radau, scaled variables (tau = t/1e-7 s,
    theta = T/1000 K).  Terminal events: box exits; Form A T = T_C with direction +1 (insulating)
    / -1 (metallic) in the reversed field.  Returns polyline (reverse time, V, T), switches, stop."""
    scale = np.array([1.0, T_SCALE])
    atol = np.array([tol.atol_V, tol.atol_T / T_SCALE])
    Vlo, Vhi, Tlo, Thi = box
    tau, y, m = 0.0, np.asarray(x0, float) / scale, branch
    t_pts, V_pts, T_pts, br_pts = [0.0], [float(x0[0])], [float(x0[1])], [m]
    switches, stats = [], {"nfev": 0, "njev": 0, "nlu": 0, "n_steps": 0, "n_segments": 0}
    stop = None
    tw = time.perf_counter()
    while True:
        def f(tt, yy, m=m):
            return -TIME_UNIT * net.rhs(yy * scale, (m,)) / scale

        def jac(tt, yy, m=m):
            return -TIME_UNIT * net.jac(yy * scale, (m,)) * scale[None, :] / scale[:, None]

        evs, names = [], []
        for nm, fun, d in (("V<0", lambda tt, yy: yy[0] - Vlo, -1.0), ("V>1.6", lambda tt, yy: yy[0] - Vhi, 1.0),
                           ("T<300", lambda tt, yy: yy[1] * T_SCALE - Tlo, -1.0),
                           ("T>2000", lambda tt, yy: yy[1] * T_SCALE - Thi, 1.0)):
            evs.append(tr._event(fun, True, d))
            names.append(nm)
        if net.form == "A":
            evs.append(tr._event(lambda tt, yy: yy[1] * T_SCALE - TC, True, -1.0 if m else 1.0))
            names.append("switch")
        res = solve_ivp(f, (tau, t_max / TIME_UNIT), y, method="Radau", jac=jac, rtol=tol.rtol, atol=atol,
                        max_step=tol.max_step_s / TIME_UNIT, events=evs, dense_output=True)
        if res.status == -1:
            stop = {"reason": "solver_failure", "message": res.message}
            break
        for k in ("nfev", "njev", "nlu"):
            stats[k] += int(getattr(res, k))
        stats["n_steps"] += len(res.t) - 1
        stats["n_segments"] += 1
        tt_d = np.arange(res.t[0], res.t[-1], SEP_DENSE_DT / TIME_UNIT)
        tt_all = np.union1d(tt_d, res.t)
        Yd = res.sol(tt_all) * scale[:, None]
        t_pts += list(tt_all[1:] * TIME_UNIT)
        V_pts += list(Yd[0, 1:])
        T_pts += list(Yd[1, 1:])
        br_pts += [m] * (len(tt_all) - 1)
        if res.status == 0:
            stop = {"reason": "reverse_time_cap_reached", "t_rev_s": float(res.t[-1] * TIME_UNIT)}
            break
        fired = [nm for nm, te in zip(names, res.t_events) if len(te) and abs(te[-1] - res.t[-1]) <= 1e-12]
        x_ev = res.y[:, -1] * scale
        if any(nm != "switch" for nm in fired):
            stop = {"reason": "left_box", "side": [nm for nm in fired if nm != "switch"], "t_rev_s": float(res.t[-1] * TIME_UNIT),
                    "x_exit": x_ev.tolist()}
            break
        # Form A switch in reverse time
        f_minus_rev = -net.node_dTdt(x_ev, 0, m)
        f_plus_rev = -net.node_dTdt(x_ev, 0, not m)
        cont = (not m and f_plus_rev > 0) or (m and f_plus_rev < 0)
        sw = {"t_rev_s": float(res.t[-1] * TIME_UNIT), "from_metallic": bool(m), "V_V": float(x_ev[0]), "T_K": float(x_ev[1]),
              "f_minus_rev_K_per_s": f_minus_rev, "f_plus_rev_K_per_s": f_plus_rev, "transversal": bool(cont)}
        switches.append(sw)
        if not cont:
            stop = {"reason": "reverse_time_sliding_on_TC", "x": x_ev.tolist(), "t_rev_s": sw["t_rev_s"]}
            break
        if len(switches) > tr.MAX_SWITCHES:
            stop = {"reason": "too_many_switches"}
            break
        if not res.t[-1] > tau:
            stop = {"reason": "restart_time_did_not_advance"}
            break
        tau, y, m = float(res.t[-1]), res.y[:, -1].copy(), (not m)
    return {"t_rev_s": np.array(t_pts), "V_V": np.array(V_pts), "T_K": np.array(T_pts),
            "metallic": np.array([(-1 if b is None else int(b)) for b in br_pts]), "switches": switches, "stop": stop,
            "stats": stats, "wall_s": time.perf_counter() - tw, "x0": list(map(float, x0)), "branch0": branch}


def formA_landmarks() -> dict:
    """V2 closed forms of §3.7 at PS-L-V2: N_T(T_C-), N_T(T_C+), V_ps = N_V(T_C)."""
    g = float(nb.G(TC, P))
    NTm = (1.0 + P.Re * g) * math.sqrt((TC - P.Tamb) / (P.Rins * g))
    NTp = (1.0 + P.Re * g) * math.sqrt((TC - P.Tamb) / (P.Rmet * g))
    Vps = float(nb.cell_V_of_T(TC, nb.Cell(Vin=VIN, RL=RL, C=C), P))
    return {"G_TC_S": g, "N_T_TCminus_V": NTm, "N_T_TCplus_V": NTp, "V_ps_V": Vps,
            "pseudo_saddle_on_escaping_segment": bool(NTp < Vps < NTm)}


def sep_task(form: str) -> dict:
    net = net_of(form)
    out = {"form": form, "cell": "V2", "PS": "PS-L-V2", "equilibria": eq_table(form), "box": BOX, "offset_scaled": SEP_OFFSET,
           "reverse_time_cap_s": SEP_TMAX, "tolerances": L.PRODUCTION.as_dict(), "dense_dt_s": SEP_DENSE_DT}
    pieces = {}
    if form == "B":
        sad = [e for e in net.equilibria() if e["type"] == "saddle"]
        out["n_saddles"] = len(sad)
        if len(sad) != 1:
            out["error"] = f"expected one saddle, found {len(sad)}"
            return out, pieces
        e = sad[0]
        D = np.diag([1.0, T_SCALE])
        Js = np.linalg.inv(D) @ np.asarray(e["J"]) @ D
        w, U = np.linalg.eig(Js)
        k = int(np.argmin(np.real(w)))
        u = np.real(U[:, k]) / np.linalg.norm(np.real(U[:, k]))
        xs = np.array([e["V_V"], e["T_K"]])
        out["saddle"] = {"V_V": e["V_V"], "T_K": e["T_K"], "eig_scaled_per_s": [float(np.real(v)) for v in w],
                         "stable_eigvec_scaled": u.tolist(), "unstable_eigvec_scaled": (np.real(U[:, 1 - k]) / np.linalg.norm(np.real(U[:, 1 - k]))).tolist(),
                         "J_scaled": Js.tolist()}
        for sgn, nm in ((+1, "plus"), (-1, "minus")):
            x0 = xs + sgn * SEP_OFFSET * u * np.array([1.0, T_SCALE])
            r = integrate_reverse(net, x0, None)
            pieces[nm] = r
            out[f"branch_{nm}"] = {"x0": r["x0"], "stop": r["stop"], "stats": r["stats"], "wall_s": r["wall_s"],
                                   "n_points": int(len(r["t_rev_s"]))}
    else:
        lm = formA_landmarks()
        out["landmarks"] = lm
        for nm, x0, br in (("ins_from_NT_TCminus", [lm["N_T_TCminus_V"], TC], False),
                           ("met_from_NT_TCplus", [lm["N_T_TCplus_V"], TC], True)):
            r = integrate_reverse(net, np.array(x0), br)
            pieces[nm] = r
            out[f"orbit_{nm}"] = {"x0": r["x0"], "branch0_metallic": br, "stop": r["stop"], "switches": r["switches"],
                                  "stats": r["stats"], "wall_s": r["wall_s"], "n_points": int(len(r["t_rev_s"]))}
        out["escaping_segment"] = {"T_K": TC, "V_from_V": lm["N_T_TCplus_V"], "V_to_V": lm["N_T_TCminus_V"]}
    return out, pieces


def constructed_polyline(form: str, meta: dict, pieces: dict) -> np.ndarray:
    """One polyline (2 x N, SI) from box exit to box exit through the separatrix construction."""
    if form == "B":
        a, b = pieces["minus"], pieces["plus"]
        V = np.r_[a["V_V"][::-1], b["V_V"]]
        T = np.r_[a["T_K"][::-1], b["T_K"]]
    else:
        a, b = pieces["ins_from_NT_TCminus"], pieces["met_from_NT_TCplus"]
        lm = meta["landmarks"]
        segV = np.linspace(lm["N_T_TCminus_V"], lm["N_T_TCplus_V"], 2001)
        V = np.r_[a["V_V"][::-1], segV, b["V_V"]]
        T = np.r_[a["T_K"][::-1], np.full(segV.size, TC), b["T_K"]]
    return np.vstack([V, T])


def run_sep(form: str, code_hash: str) -> dict:
    jpath = OUT / "sep" / f"sep_{form}.json"
    if _done(jpath, code_hash):
        return {"task": f"sep_{form}", "skipped": True}
    t0 = time.perf_counter()
    meta, pieces = sep_task(form)
    arrays = {}
    for nm, r in pieces.items():
        for k in ("t_rev_s", "V_V", "T_K", "metallic"):
            arrays[f"{nm}__{k}"] = r[k]
    if "error" not in meta:
        poly = constructed_polyline(form, meta, pieces)
        arrays["constructed_V_V"], arrays["constructed_T_K"] = poly[0], poly[1]
    (OUT / "sep").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "sep" / f"sep_{form}.npz", **arrays)
    meta.update({"code_sha256_combined": code_hash, "status": "ok", "task_wall_s": time.perf_counter() - t0,
                 "platform": L.platform_info(), "host": platform.node(), "homepower_job": os.environ.get("HOMEPOWER_JOB_ID"),
                 "npz": f"sep/sep_{form}.npz"})
    L.write_json(jpath, meta)
    return {"task": f"sep_{form}", "status": "ok", "task_wall_s": meta["task_wall_s"]}


# ---------------------------------------------------------------------------------------------
# Grid rows, attractor runs
# ---------------------------------------------------------------------------------------------
def _done(jpath: Path, code_hash: str) -> bool:
    if not jpath.exists():
        return False
    try:
        old = json.load(open(jpath))
        return old.get("code_sha256_combined") == code_hash and old.get("status") == "ok"
    except Exception:   # noqa: BLE001
        return False


def run_row(form: str, j: int, code_hash: str) -> dict:
    jpath = OUT / "grid" / form / f"row_{j:03d}.json"
    if _done(jpath, code_hash):
        return {"task": f"row_{form}_{j}", "skipped": True}
    net = net_of(form)
    t0, c0 = time.perf_counter(), time.process_time()
    recs = []
    for i in range(NV):
        x0 = (grid_V(i), grid_T(j))
        keep = (i, j) in TRACED
        try:
            r = label_start(net, x0, keep=keep)
            r["status"] = "ok"
        except Exception as ex:   # noqa: BLE001
            import traceback
            r = {"label": "error", "status": "exception", "exception": repr(ex), "traceback": traceback.format_exc()}
        if keep and "_traj" in r:
            R = r.pop("_traj")
            L.save_traj_npz(OUT / "traces" / f"trace_{form}_i{i:03d}_j{j:03d}.npz", R, dt=1e-9, accepted=True)
            r["trace_file"] = f"traces/trace_{form}_i{i:03d}_j{j:03d}.npz"
        r.update({"i": i, "j": j, "V0_V": x0[0], "T0_K": x0[1]})
        recs.append(r)
    out = {"run": "R07", "experiment": "E6.07a (V2, PS-L-V2)", "form": form, "row_j": j, "T0_K": grid_T(j),
           "code_sha256": L.code_hashes(EXTRA_CODE), "code_sha256_combined": code_hash, "status": "ok",
           "tolerances": L.PRODUCTION.as_dict(), "H_base_s": H_BASE, "H_ext_s": H_EXT, "starts": recs,
           "task_wall_s": time.perf_counter() - t0, "task_cpu_s": time.process_time() - c0,
           "platform": L.platform_info(), "host": platform.node(), "homepower_job": os.environ.get("HOMEPOWER_JOB_ID")}
    L.write_json(jpath, out)
    labs = [r["label"] for r in recs]
    return {"task": f"row_{form}_{j}", "status": "ok", "task_wall_s": out["task_wall_s"],
            "counts": {k: labs.count(k) for k in set(labs)}}


def run_attractor(form: str, which: str, sgn: int, code_hash: str) -> dict:
    jpath = OUT / "attractors" / f"att_{form}_{which}_{'p' if sgn > 0 else 'm'}.json"
    if _done(jpath, code_hash):
        return {"task": jpath.stem, "skipped": True}
    net = net_of(form)
    st = [e for e in net.equilibria() if e["type"] == "stable"]
    e = min(st, key=lambda q: q["T_K"]) if which == "cold" else max(st, key=lambda q: q["T_K"])
    x0 = np.array([e["V_V"] + sgn * 1e-3, e["T_K"] + sgn * 1.0])
    logs = []
    res = L.run_safely(V2.regime_pipeline_v2, net, x0, 10e-6, log=lambda s: logs.append(s))
    res.pop("_final_traj", None)
    res.pop("_extra", None)
    res.pop("_final_cs", None)
    res.update({"form": form, "attractor": which, "equilibrium": {"T_K": e["T_K"], "V_V": e["V_V"], "type": e["type"],
                "eigenvalues_per_s": [[float(np.real(v)), float(np.imag(v))] for v in e["eigenvalues"]]},
                "x0": x0.tolist(), "IC": f"IC2 ({'+' if sgn > 0 else '-'}1 mV, {'+' if sgn > 0 else '-'}1 K)", "H0_s": 10e-6,
                "code_sha256_combined": code_hash, "platform": L.platform_info(), "host": platform.node(),
                "homepower_job": os.environ.get("HOMEPOWER_JOB_ID"), "log": logs})
    L.write_json(jpath, res)
    return {"task": jpath.stem, "status": res.get("status"), "label": res.get("label"), "task_wall_s": res.get("task_wall_s")}


def assemble(form: str) -> dict:
    lab = np.full((NT, NV), "", dtype="<U10")
    Tstar = np.full((NT, NV), np.nan)
    ext = np.zeros((NT, NV), bool)
    wall = np.zeros((NT, NV))
    nfev = np.zeros((NT, NV), int)
    njev = np.zeros((NT, NV), int)
    missing = []
    for j in range(NT):
        p = OUT / "grid" / form / f"row_{j:03d}.json"
        if not p.exists():
            missing.append(j)
            continue
        d = json.load(open(p))
        for r in d["starts"]:
            i = r["i"]
            lab[j, i] = r["label"]
            Tstar[j, i] = r["T_star_K"] if r.get("T_star_K") is not None else np.nan
            ext[j, i] = bool(r.get("extended_to_10us"))
            wall[j, i] = r.get("wall_s") or 0.0
            nfev[j, i] = r.get("nfev") or 0
            njev[j, i] = r.get("njev") or 0
    V0 = np.array([grid_V(i) for i in range(NV)])
    T0 = np.array([grid_T(j) for j in range(NT)])
    np.savez_compressed(OUT / f"labels_{form}.npz", labels=lab, T_star_K=Tstar, extended=ext, wall_s=wall, nfev=nfev, njev=njev,
                        V0_V=V0, T0_K=T0, axis_order=np.array(["T0 (rows j)", "V0 (columns i)"]))
    return {"form": form, "missing_rows": missing, "counts": {k: int(np.sum(lab == k)) for k in ("cold", "hot", "cycle", "undecided", "error", "")}}


# ---------------------------------------------------------------------------------------------
# Stage 2: bisection lines
# ---------------------------------------------------------------------------------------------
def _project(poly_n: np.ndarray, pts_n: np.ndarray):
    """Arclength s of the nearest point on the polyline (2 x N, normalized) and the distance."""
    A, B = poly_n[:, :-1], poly_n[:, 1:]
    seg = B - A
    seglen = np.hypot(seg[0], seg[1])
    s0 = np.r_[0.0, np.cumsum(seglen)]
    out_s, out_d = [], []
    for p in pts_n.T:
        w = p[:, None] - A
        tpar = np.clip((w[0] * seg[0] + w[1] * seg[1]) / np.maximum(seglen ** 2, 1e-300), 0.0, 1.0)
        q = A + seg * tpar
        d = np.hypot(p[0] - q[0], p[1] - q[1])
        k = int(np.argmin(d))
        out_s.append(s0[k] + tpar[k] * seglen[k])
        out_d.append(d[k])
    return np.array(out_s), np.array(out_d)


def select_lines(form: str) -> dict:
    g = np.load(OUT / f"labels_{form}.npz")
    lab = g["labels"]
    pairs = []
    for j in range(NT):
        for i in range(NV):
            for dj, di in ((0, 1), (1, 0)):
                j2, i2 = j + dj, i + di
                if j2 >= NT or i2 >= NV:
                    continue
                a, b = lab[j, i], lab[j2, i2]
                if {a, b} == {"cold", "hot"}:
                    pc, ph = ((i, j), (i2, j2)) if a == "cold" else ((i2, j2), (i, j))
                    pairs.append((pc, ph))
    if not pairs:
        return {"form": form, "n_candidate_pairs": 0, "lines": []}
    mids = np.array([[0.5 * (grid_V(pc[0]) + grid_V(ph[0])), 0.5 * (grid_T(pc[1]) + grid_T(ph[1])) / T_SCALE] for pc, ph in pairs]).T
    cen = mids.mean(axis=1)
    ang = np.arctan2(mids[1] - cen[1], mids[0] - cen[0])
    order = sorted(range(len(pairs)), key=lambda q: (ang[q], q))
    npairs = len(pairs)
    ranks = list(range(npairs)) if npairs <= N_LINES else [int(math.floor((k + 0.5) * npairs / N_LINES)) for k in range(N_LINES)]
    lines = []
    for k, rk in enumerate(ranks):
        q = order[rk]
        pc, ph = pairs[q]
        lines.append({"k": k, "rank": rk, "pair_index": q, "angle_rad": float(ang[q]),
                      "cold_seed_ij": list(pc), "hot_seed_ij": list(ph),
                      "cold_seed_V_T": [grid_V(pc[0]), grid_T(pc[1])], "hot_seed_V_T": [grid_V(ph[0]), grid_T(ph[1])]})
    return {"form": form, "n_candidate_pairs": npairs, "centroid_normalized": cen.tolist(), "lines": lines}


def run_line(form: str, line: dict, code_hash: str) -> dict:
    jpath = OUT / "bisection" / form / f"line_{line['k']:02d}.json"
    if _done(jpath, code_hash):
        return {"task": f"line_{form}_{line['k']}", "skipped": True}
    net = net_of(form)
    t0, c0 = time.perf_counter(), time.process_time()
    a = np.array(line["cold_seed_V_T"], float)
    b = np.array(line["hot_seed_V_T"], float)
    steps, stop = [], None
    for n in range(N_BISECT):
        m = 0.5 * (a + b)
        try:
            r = label_start(net, m)
        except Exception as ex:   # noqa: BLE001
            r = {"label": "error", "exception": repr(ex)}
        steps.append({"n": n, "V_V": float(m[0]), "T_K": float(m[1]), **{k: r.get(k) for k in (
            "label", "e606_label", "extended_to_10us", "T_star_K", "n_switches", "nfev", "njev", "nlu", "wall_s", "cpu_s", "exception")}})
        if r["label"] == "cold":
            a = m
        elif r["label"] == "hot":
            b = m
        else:
            stop = {"reason": f"step {n} labelled {r['label']}"}
            break
    fin = 0.5 * (a + b)
    out = {"form": form, "line": line, "steps": steps, "stop": stop, "completed_steps": len(steps),
           "final_bracket_cold_V_T": a.tolist(), "final_bracket_hot_V_T": b.tolist(), "bisection_point_V_T": fin.tolist(),
           "bracket_norm_length": float(np.hypot(b[0] - a[0], (b[1] - a[1]) / T_SCALE)),
           "code_sha256_combined": code_hash, "status": "ok", "task_wall_s": time.perf_counter() - t0,
           "task_cpu_s": time.process_time() - c0, "platform": L.platform_info(), "host": platform.node(),
           "homepower_job": os.environ.get("HOMEPOWER_JOB_ID")}
    L.write_json(jpath, out)
    return {"task": f"line_{form}_{line['k']}", "status": "ok", "stop": stop, "task_wall_s": out["task_wall_s"]}


# ---------------------------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------------------------
def task(args):
    kind = args[0]
    try:
        if kind == "sep":
            return run_sep(args[1], args[2])
        if kind == "row":
            return run_row(args[1], args[2], args[3])
        if kind == "att":
            return run_attractor(args[1], args[2], args[3], args[4])
        if kind == "line":
            return run_line(args[1], args[2], args[3])
    except Exception as ex:   # noqa: BLE001
        import traceback
        return {"task": repr(args[:3]), "status": "exception", "exception": repr(ex), "traceback": traceback.format_exc()}
    raise ValueError(kind)


def pool_run(tasks, workers, tag):
    res = []
    t0 = time.perf_counter()
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(task, tasks):
            res.append(r)
            print(f"{time.strftime('%H:%M:%S')} [{tag}] {json.dumps(L.jsonable(r))[:300]}", flush=True)
    return res, time.perf_counter() - t0


def smoke():
    """Laptop smoke test (one process, seconds): equilibria, landmarks, a few starts per form."""
    print("equilibria A:", [(round(e["T_K"], 9), e["type"]) for e in net_of("A").equilibria()])
    print("equilibria B:", [(round(e["T_K"], 9), e["type"]) for e in net_of("B").equilibria()])
    print("landmarks A:", formA_landmarks())
    for form in FORMS:
        net = net_of(form)
        for x0 in ((0.9, 300.5), (0.795, 1500.5), (1.5, 1990.5), (0.0, 300.5)):
            r = label_start(net, x0)
            print(form, x0, {k: r[k] for k in ("label", "e606_label", "extended_to_10us", "T_star_K", "n_switches", "nfev", "njev", "wall_s")}, flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "smoke":
        smoke()
        return
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    OUT.mkdir(parents=True, exist_ok=True)
    hashes, code_hash = code_hash_now()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    meta = {"script": SCRIPT, "mode": mode, "code_sha256": hashes, "code_sha256_combined": code_hash, "pool_workers": workers,
            "started": started, "host": platform.node(), "homepower_job": os.environ.get("HOMEPOWER_JOB_ID"),
            "platform": L.platform_info(), "stages": {}}
    print(f"R07: mode {mode}, {workers} workers, code hash {code_hash[:12]}", flush=True)
    if mode in ("all", "stage1"):
        tasks = [("sep", f, code_hash) for f in FORMS]
        tasks += [("att", f, w, s, code_hash) for f in FORMS for w in ("cold", "hot") for s in (+1, -1)]
        tasks += [("row", f, j, code_hash) for j in range(NT) for f in FORMS]
        res, wall = pool_run(tasks, workers, "stage1")
        asm = {f: assemble(f) for f in FORMS}
        meta["stages"]["stage1"] = {"n_tasks": len(tasks), "wall_s": wall, "n_exceptions": sum(1 for r in res if r.get("status") == "exception"),
                                    "exceptions": [r for r in res if r.get("status") == "exception"], "assembled": asm,
                                    "sum_row_task_wall_s": sum(r.get("task_wall_s") or 0 for r in res if str(r.get("task", "")).startswith("row"))}
        print(json.dumps(L.jsonable(asm)), flush=True)
    if mode in ("all", "stage2"):
        sel = {f: select_lines(f) for f in FORMS}
        L.write_json(OUT / "bisection" / "line_selection.json", sel)
        tasks = [("line", f, ln, code_hash) for f in FORMS for ln in sel[f]["lines"]]
        res, wall = pool_run(tasks, workers, "stage2")
        meta["stages"]["stage2"] = {"n_tasks": len(tasks), "wall_s": wall, "n_exceptions": sum(1 for r in res if r.get("status") == "exception"),
                                    "exceptions": [r for r in res if r.get("status") == "exception"],
                                    "n_candidate_pairs": {f: sel[f]["n_candidate_pairs"] for f in FORMS}}
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tag = os.environ.get("HOMEPOWER_JOB_ID") or "local"
    L.write_json(OUT / "pool" / f"pool_{mode}_{tag}.json", meta)
    print(f"R07 done ({mode})", flush=True)


if __name__ == "__main__":
    main()
