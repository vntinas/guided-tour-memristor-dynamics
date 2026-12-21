#!/usr/bin/env python3
"""R07 (E6.07a, V2 at PS-L-V2, Forms A and B): PRIMARY summary and acceptance evaluation.

Written and hashed BEFORE any HomePower output of R07 was opened (2026-11-28).  Reads only
data/s6/R07/primary/ (the job outputs after the bytes / sha256 check and copy).  Laptop, seconds.

Readings declared here (before any output was opened):
  * Normalized coordinates (V/1 V, T/1000 K) for every distance (spec E6.07 (b), (d)).
  * U = the constructed separatrix as the spec defines it, the full union:
      Form A: escaping segment (i) + reverse-time orbits (ii) and (iii);
      Form B: both reverse-time branches of the saddle's stable manifold, as integrated (to box exit
      or to the 20 us reverse-time cap), joined at the saddle.
    Distances in (b) and (d) are to U (point-to-segment on the stored polylines).
  * Gamma = the closed part of U, used only to define the "separatrix side" in (c):
      Form A: orbit (ii), if it ends on T = T_C (reverse-time sliding stop), closed by the T = T_C
      segment from its end point to N_T(T_C-);
      Form B: the last full winding of the minus branch between its last two downward (in reverse-time
      order) crossings of the section T = 800 K, closed by the chord between them (its closure
      error and reverse-time period are reported).
    The cold side is the interior of Gamma (ray-casting point-in-polygon); the cold equilibrium's side
    is reported as a check.  If Gamma does not exist, (c) is reported as not evaluable.
  * "Within one grid cell": a grid point is adjacent to a curve if a point of the curve lies within
    |dV| <= 0.015 V and |dT| <= 10 K of it (curve linearly densified to <= 0.1 grid units).
    (c) uses adjacency to Gamma (primary) and to U (also reported).  (d) excludes points adjacent
    to U_A or U_B.
  * (d) Hausdorff distance between U_A and U_B "away from the 1 K layer around T_C": both point sets
    with |T - T_C| <= 1 K removed (primary); the |T - T_C| <= 0.5 K variant is also reported.  Curves
    densified to <= 2e-4 normalized spacing; directed distances by KD-tree.
  * (e) basin fraction = count / 17170 per label.
  * (a) attractor verification: the 4 E6.06 regime-pipeline runs per form (equilibrium +/- (1 mV,
    1 K)) must each end with the E6.06 'equilibrium' label at their own equilibrium (state, stable,
    late-flat tests), and both stable equilibria must be eigenvalue-stable.
  * T1 (A06.36): an A-vs-B label disagreement is a T1 event only when (d)'s 99.5 % rule fails.
    T2 candidates: every Python exception (solver failure) is listed.
Output: data/s6/R07/primary/r07_summary.json and SHA256SUMS (whole folder).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "s6" / "R07" / "primary"
sys.path.insert(0, str(Path(__file__).resolve().parent))
TC, TS = 1070.0, 1000.0
NV, NT = 101, 170
DV, DT, T0 = 0.015, 10.0, 300.5
FORMS = ("A", "B")


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return str(o)
    return o


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------
def norm(V, T):
    return np.vstack([np.asarray(V, float), np.asarray(T, float) / TS])


def densify(P, max_step):
    """Linear densification of a polyline P (2 x N) so that consecutive points are <= max_step apart
    (max of the per-axis differences, in the units of P)."""
    d = np.max(np.abs(np.diff(P, axis=1)), axis=0)
    n = np.maximum(1, np.ceil(d / max_step).astype(int))
    pts = [P[:, :1]]
    # vectorized: for each segment k, n[k] points at fractions 1/n .. n/n
    idx = np.repeat(np.arange(P.shape[1] - 1), n)
    frac = (np.arange(idx.size) - np.repeat(np.cumsum(n) - n, n) + 1) / np.repeat(n, n)
    Q = P[:, idx] + (P[:, idx + 1] - P[:, idx]) * frac
    return np.hstack([pts[0], Q])


def point_polyline_dist(pts, P):
    """Min point-to-segment distance from each column of pts to polyline P (normalized coords)."""
    A, B = P[:, :-1], P[:, 1:]
    S = B - A
    L2 = np.maximum(S[0] ** 2 + S[1] ** 2, 1e-300)
    out = []
    for p in pts.T:
        t = np.clip(((p[0] - A[0]) * S[0] + (p[1] - A[1]) * S[1]) / L2, 0.0, 1.0)
        dx = A[0] + t * S[0] - p[0]
        dy = A[1] + t * S[1] - p[1]
        out.append(float(np.sqrt(np.min(dx * dx + dy * dy))))
    return np.array(out)


def inside_polygon(px, py, poly):
    """Ray casting, vectorized over points; poly (2 x N), closed implicitly."""
    x, y = poly[0], poly[1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    inside = np.zeros(px.shape, bool)
    for k in range(x.size):
        xi, yi, xj, yj = x[k], y[k], x2[k], y2[k]
        cond = (yi > py) != (yj > py)
        if not np.any(cond):
            continue
        xint = xi + (py - yi) * (xj - xi) / ((yj - yi) if yj != yi else 1e-300)
        inside ^= cond & (px < xint)
    return inside


def adjacency_mask(V, T):
    """Grid points within one grid cell (|dV| <= 0.015 V, |dT| <= 10 K) of the curve (V, T)."""
    u = np.asarray(V) / DV
    w = (np.asarray(T) - T0) / DT
    Pg = densify(np.vstack([u, w]), 0.1)
    u, w = Pg[0], Pg[1]
    m = np.zeros((NT, NV), bool)
    iu, iw = np.floor(u).astype(int), np.floor(w).astype(int)
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            ii, jj = iu + di, iw + dj
            ok = (ii >= 0) & (ii < NV) & (jj >= 0) & (jj < NT) & (np.abs(ii - u) <= 1.0 + 1e-12) & (np.abs(jj - w) <= 1.0 + 1e-12)
            m[jj[ok], ii[ok]] = True
    return m


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------
def load_form(form):
    lab = np.load(D / f"labels_{form}.npz")
    sepj = json.load(open(D / "sep" / f"sep_{form}.json"))
    sepz = np.load(D / "sep" / f"sep_{form}.npz")
    rows = [json.load(open(D / "grid" / form / f"row_{j:03d}.json")) for j in range(NT)]
    atts = {p.stem: json.load(open(p)) for p in sorted((D / "attractors").glob(f"att_{form}_*.json"))}
    lines = [json.load(open(p)) for p in sorted((D / "bisection" / form).glob("line_*.json"))]
    return {"lab": lab, "sepj": sepj, "sepz": sepz, "rows": rows, "atts": atts, "lines": lines}


def curves(form, F):
    z, sj = F["sepz"], F["sepj"]
    U = norm(z["constructed_V_V"], z["constructed_T_K"])
    gamma, ginfo = None, {}
    if form == "A":
        st = sj["orbit_ins_from_NT_TCminus"]["stop"]
        ginfo["orbit_ii_stop"] = st
        if st and st.get("reason") == "reverse_time_sliding_on_TC":
            V, T = z["ins_from_NT_TCminus__V_V"], z["ins_from_NT_TCminus__T_K"]
            v_end = float(V[-1])
            v_tan = float(sj["landmarks"]["N_T_TCminus_V"])
            segV = np.linspace(v_end, v_tan, 501)[1:-1]
            gamma = np.hstack([norm(V, T), norm(segV, np.full(segV.size, TC))])
            gamma = np.hstack([gamma, gamma[:, :1]])          # closed polyline (back to the tangency point)
            ginfo.update({"orbit_ii_end_V_on_TC": v_end, "orbit_ii_reverse_time_s": float(z["ins_from_NT_TCminus__t_rev_s"][-1]),
                          "closing_TC_segment_V": [v_end, v_tan], "orbit_ii_T_min_K": float(np.min(T)),
                          "orbit_ii_V_range_V": [float(np.min(V)), float(np.max(V))]})
    else:
        V, T, t = z["minus__V_V"], z["minus__T_K"], z["minus__t_rev_s"]
        sec = 800.0
        down = np.nonzero((T[:-1] > sec) & (T[1:] <= sec))[0]
        ginfo["section_T_K"] = sec
        ginfo["n_section_crossings_minus_branch"] = int(down.size)
        ginfo["minus_branch_stop"] = sj["branch_minus"]["stop"]
        if down.size >= 2:
            def xing(k):
                f = (T[k] - sec) / (T[k] - T[k + 1])
                return V[k] + f * (V[k + 1] - V[k]), t[k] + f * (t[k + 1] - t[k])
            xs = [xing(k) for k in down]
            k1, k2 = down[-2], down[-1]
            gamma = norm(V[k1 + 1:k2 + 1], T[k1 + 1:k2 + 1])
            gamma = np.hstack([gamma, gamma[:, :1]])          # closed by the chord across the section
            ginfo["last_winding_reverse_period_s"] = float(xs[-1][1] - xs[-2][1])
            ginfo["last_winding_closure_error_V"] = float(abs(xs[-1][0] - xs[-2][0]))
            ginfo["section_V_sequence_last10_V"] = [float(x[0]) for x in xs[-10:]]
            ginfo["section_periods_last10_s"] = [float(xs[q + 1][1] - xs[q][1]) for q in range(max(0, len(xs) - 11), len(xs) - 1)]
            ginfo["last_winding_T_range_K"] = [float(np.min(T[k1:k2 + 1])), float(np.max(T[k1:k2 + 1]))]
            ginfo["last_winding_V_range_V"] = [float(np.min(V[k1:k2 + 1])), float(np.max(V[k1:k2 + 1]))]
    return U, gamma, ginfo


# ---------------------------------------------------------------------------------------------
def form_summary(form, F):
    lab = F["lab"]["labels"]
    out = {"form": form}
    # counts and costs
    keys = ("cold", "hot", "cycle", "undecided", "error", "")
    out["counts"] = {k: int(np.sum(lab == k)) for k in keys}
    out["n_grid"] = int(lab.size)
    out["fractions"] = {k: out["counts"][k] / lab.size for k in ("cold", "hot", "cycle", "undecided", "error")}
    st = [s for r in F["rows"] for s in r["starts"]]
    exc = [{k: s.get(k) for k in ("i", "j", "V0_V", "T0_K", "exception")} for s in st if s.get("status") == "exception"]
    out["exceptions"] = exc
    out["n_exceptions"] = len(exc)
    ok = [s for s in st if s.get("status") == "ok"]
    out["n_extended_to_10us"] = int(sum(1 for s in ok if s.get("extended_to_10us")))
    out["n_cycle_tests_run"] = int(sum(1 for s in ok if "cycle_tests" in s))
    out["e606_sublabels"] = {}
    for s in ok:
        k = s.get("e606_label")
        k = k.split("(")[0] if isinstance(k, str) else str(k)
        out["e606_sublabels"][k] = out["e606_sublabels"].get(k, 0) + 1
    out["n_grazing_switches_total"] = int(sum(s.get("n_grazing") or 0 for s in ok))
    out["n_kcl_fail"] = int(sum(1 for s in ok if not s.get("kcl_pass")))
    out["max_kcl_residual_A"] = float(max((s.get("kcl_residual_max_A") or 0.0) for s in ok)) if ok else None
    out["exit_report_accepted_points"] = {
        "n_T_max_gt_2000K": int(sum(1 for s in ok if s["T_max_acc_K"] > 2000.0)),
        "max_T_max_K": float(max(s["T_max_acc_K"] for s in ok)) if ok else None,
        "min_T_min_K": float(min(s["T_min_acc_K"] for s in ok)) if ok else None,
        "max_abs_v_core_V": float(max(s["max_abs_v_core_acc_V"] for s in ok)) if ok else None,
        "note": "accepted-point values over the whole horizon (not root-refined); report only (A06.14)"}
    out["cost"] = {"sum_start_wall_s": float(sum(s.get("wall_s") or 0 for s in ok)), "sum_start_cpu_s": float(sum(s.get("cpu_s") or 0 for s in ok)),
                   "sum_nfev": int(sum(s.get("nfev") or 0 for s in ok)), "sum_njev": int(sum(s.get("njev") or 0 for s in ok)),
                   "sum_nlu": int(sum(s.get("nlu") or 0 for s in ok)), "sum_row_task_wall_s": float(sum(r["task_wall_s"] for r in F["rows"])),
                   "mean_start_wall_s": float(np.mean([s.get("wall_s") or 0 for s in ok])) if ok else None}
    out["hosts"] = sorted({r.get("host") for r in F["rows"]})
    out["homepower_jobs"] = sorted({str(r.get("homepower_job")) for r in F["rows"]})
    out["platform"] = F["rows"][0].get("platform")
    out["code_sha256_combined"] = sorted({r.get("code_sha256_combined") for r in F["rows"]})
    # attractors
    eqs = F["sepj"]["equilibria"]
    out["equilibria"] = [{k: e[k] for k in ("T_K", "V_V", "type", "eigenvalues_per_s", "residual_W")} for e in eqs]
    stab = [e for e in eqs if e["type"] == "stable"]
    att = {}
    a_ok = len(stab) == 2
    for nm, a in F["atts"].items():
        eqt = a.get("equilibrium_tests", {})
        lab_a = a.get("label")
        target = a["equilibrium"]["T_K"]
        near = eqt.get("nearest_equilibrium", {}).get("T_K")
        good = (a.get("status") == "ok" and isinstance(lab_a, str) and lab_a.startswith("equilibrium") and eqt.get("pass") is True
                and near is not None and abs(near - target) < 1e-6)
        a_ok = a_ok and good
        att[nm] = {"label": lab_a, "x0": a.get("x0"), "target_T_K": target, "nearest_T_K": near, "eq_tests_pass": eqt.get("pass"),
                   "abs_dV_V": eqt.get("abs_dV_V"), "abs_dT_K": eqt.get("abs_dT_K"), "late_p2p_V": eqt.get("late_p2p_V"),
                   "late_p2p_T_K": eqt.get("late_p2p_T_K"), "exit_report_T_max_K": (a.get("exit_report") or {}).get("summary", {}).get("T_max_K"),
                   "task_wall_s": a.get("task_wall_s"), "verified": good}
    out["attractor_runs"] = att
    out["acceptance_a"] = {"pass": bool(a_ok and len(att) == 4), "n_runs": len(att), "n_stable_equilibria": len(stab)}
    # separatrix
    U, gamma, ginfo = curves(form, F)
    out["separatrix_meta"] = {k: v for k, v in F["sepj"].items() if k not in ("equilibria",)}
    out["gamma"] = ginfo
    out["_U"], out["_gamma"] = U, gamma
    adjU = adjacency_mask(U[0], U[1] * TS)
    out["_adjU"] = adjU
    Vg = np.array(F["lab"]["V0_V"])
    Tg = np.array(F["lab"]["T0_K"])
    VV, TT = np.meshgrid(Vg, Tg)
    # (c)
    if gamma is not None:
        ins = inside_polygon(VV, TT / TS, gamma)
        cold_eq = min(stab, key=lambda e: e["T_K"]) if stab else None
        hot_eq = max(stab, key=lambda e: e["T_K"]) if stab else None
        ce_in = bool(inside_polygon(np.array([cold_eq["V_V"]]), np.array([cold_eq["T_K"] / TS]), gamma)[0]) if cold_eq else None
        he_in = bool(inside_polygon(np.array([hot_eq["V_V"]]), np.array([hot_eq["T_K"] / TS]), gamma)[0]) if hot_eq else None
        side = np.where(ins, "cold", "hot")
        adjG = adjacency_mask(gamma[0], gamma[1] * TS)
        lab_ch = (lab == "cold") | (lab == "hot")
        dis = lab_ch & (lab != side)
        out["acceptance_c"] = {
            "reading": "side = interior (cold) / exterior (hot) of Gamma; adjacency = within one grid cell",
            "cold_equilibrium_inside_gamma": ce_in, "hot_equilibrium_inside_gamma": he_in,
            "n_disagree_total": int(np.sum(dis)), "n_disagree_not_adjacent_to_gamma": int(np.sum(dis & ~adjG)),
            "n_disagree_not_adjacent_to_U": int(np.sum(dis & ~adjU)),
            "disagree_not_adjacent_to_gamma_ij": [[int(i), int(j)] for j, i in zip(*np.nonzero(dis & ~adjG))][:200],
            "n_non_cold_hot_labels": int(np.sum(~lab_ch)), "n_non_cold_hot_not_adjacent_to_gamma": int(np.sum(~lab_ch & ~adjG)),
            "n_grid_adjacent_to_gamma": int(np.sum(adjG)), "n_grid_adjacent_to_U": int(np.sum(adjU)),
            "n_inside_gamma": int(np.sum(ins))}
        out["acceptance_c"]["pass"] = bool(out["acceptance_c"]["n_disagree_not_adjacent_to_gamma"] == 0
                                           and out["acceptance_c"]["n_non_cold_hot_not_adjacent_to_gamma"] == 0
                                           and ce_in is True and he_in is False)
        out["_side"] = side
        # which candidate pieces of U separate different labels (diagnostic)
    else:
        out["acceptance_c"] = {"pass": False, "evaluable": False, "reason": "no closed part Gamma of the constructed separatrix"}
    # (b)
    bl = []
    pts = []
    for ln in F["lines"]:
        p = ln["bisection_point_V_T"]
        pts.append([p[0], p[1] / TS])
        bl.append({"k": ln["line"]["k"], "cold_seed": ln["line"]["cold_seed_V_T"], "hot_seed": ln["line"]["hot_seed_V_T"],
                   "bisection_point_V_T": p, "completed_steps": ln["completed_steps"], "stop": ln["stop"],
                   "final_bracket_norm_length": ln["bracket_norm_length"], "line_wall_s": ln["task_wall_s"],
                   "n_extended_steps": int(sum(1 for s in ln["steps"] if s.get("extended_to_10us"))),
                   "abs_T_minus_TC_K": abs(p[1] - TC)})
    if pts:
        P = np.array(pts).T
        dU = point_polyline_dist(P, U)
        dG = point_polyline_dist(P, gamma) if gamma is not None else np.full(P.shape[1], np.nan)
        for b, x, y in zip(bl, dU, dG):
            b["dist_norm_to_U"] = float(x)
            b["dist_norm_to_gamma"] = float(y)
            b["pass"] = bool(x <= 2e-3 and b["completed_steps"] == 30 and b["stop"] is None)
    out["bisection_lines"] = bl
    out["acceptance_b"] = {"n_lines": len(bl), "n_pass": int(sum(1 for b in bl if b.get("pass"))),
                           "max_dist_norm_to_U": float(max(b["dist_norm_to_U"] for b in bl)) if bl else None,
                           "max_dist_norm_to_gamma": float(np.nanmax([b["dist_norm_to_gamma"] for b in bl])) if bl else None,
                           "n_lines_ending_within_0p5K_of_TC": int(sum(1 for b in bl if b["abs_T_minus_TC_K"] < 0.5)),
                           "pass": bool(len(bl) == 40 and all(b.get("pass") for b in bl))}
    # (e)
    fc, fh = out["fractions"]["cold"], out["fractions"]["hot"]
    out["acceptance_e"] = {"cold_fraction": fc, "hot_fraction": fh, "threshold": 0.05, "pass": bool(fc >= 0.05 and fh >= 0.05)}
    return out


def hausdorff(UA, UB, layer_K):
    def prep(U):
        Q = densify(U, 2e-4)
        keep = np.abs(Q[1] * TS - TC) > layer_K
        return Q[:, keep]
    A, B = prep(UA), prep(UB)
    if A.shape[1] == 0 or B.shape[1] == 0:
        return {"layer_K": layer_K, "error": "empty set"}
    tA, tB = cKDTree(A.T), cKDTree(B.T)
    dAB, iAB = tB.query(A.T)
    dBA, iBA = tA.query(B.T)
    kA, kB = int(np.argmax(dAB)), int(np.argmax(dBA))
    return {"layer_K": layer_K, "hausdorff_norm": float(max(dAB.max(), dBA.max())), "directed_A_to_B": float(dAB.max()),
            "directed_B_to_A": float(dBA.max()), "argmax_A_point_V_T": [float(A[0, kA]), float(A[1, kA] * TS)],
            "argmax_B_point_V_T": [float(B[0, kB]), float(B[1, kB] * TS)], "n_points_A": int(A.shape[1]), "n_points_B": int(B.shape[1]),
            "densify_spacing_norm": 2e-4}


def main():
    F = {f: load_form(f) for f in FORMS}
    S = {f: form_summary(f, F[f]) for f in FORMS}
    labA, labB = F["A"]["lab"]["labels"], F["B"]["lab"]["labels"]
    excl = S["A"]["_adjU"] | S["B"]["_adjU"]
    agree = labA == labB
    n_in = int(np.sum(~excl))
    d = {"reading": "labels compared on grid points not adjacent (one grid cell) to U_A or U_B",
         "n_compared": n_in, "n_agree": int(np.sum(agree & ~excl)),
         "agreement_fraction_excluding_adjacent": float(np.sum(agree & ~excl) / n_in) if n_in else None,
         "agreement_fraction_all": float(np.mean(agree)), "n_disagree_all": int(np.sum(~agree)),
         "n_disagree_not_adjacent": int(np.sum(~agree & ~excl)),
         "disagree_not_adjacent_ij_A_B": [[int(i), int(j), str(labA[j, i]), str(labB[j, i])] for j, i in zip(*np.nonzero(~agree & ~excl))][:200],
         "disagree_adjacent_ij_A_B": [[int(i), int(j), str(labA[j, i]), str(labB[j, i])] for j, i in zip(*np.nonzero(~agree & excl))][:200]}
    d["label_pass"] = bool(d["agreement_fraction_excluding_adjacent"] is not None and d["agreement_fraction_excluding_adjacent"] >= 0.995)
    d["hausdorff_U_layer_1K"] = hausdorff(S["A"]["_U"], S["B"]["_U"], 1.0)
    d["hausdorff_U_layer_0p5K"] = hausdorff(S["A"]["_U"], S["B"]["_U"], 0.5)
    if S["A"]["_gamma"] is not None and S["B"]["_gamma"] is not None:
        d["hausdorff_gamma_layer_1K"] = hausdorff(S["A"]["_gamma"], S["B"]["_gamma"], 1.0)
    d["hausdorff_pass"] = bool(d["hausdorff_U_layer_1K"].get("hausdorff_norm", 1.0) <= 5e-3)
    d["pass"] = bool(d["label_pass"] and d["hausdorff_pass"])
    t1 = {"rule": "A06.36: an A-vs-B label disagreement is T1 only when it breaks E6.07 (d) 99.5 %",
          "T1_fires": bool(not d["label_pass"]),
          "T2_candidates_exceptions": {f: S[f]["n_exceptions"] for f in FORMS}}
    acc = {f: {k: S[f][f"acceptance_{k}"]["pass"] for k in ("a", "b", "c", "e")} for f in FORMS}
    acc["d_A_vs_B"] = d["pass"]
    for f in FORMS:
        for k in ("_U", "_gamma", "_adjU", "_side"):
            S[f].pop(k, None)
    res = {"run": "R07", "experiment": "E6.07a on V2 at PS-L-V2 (Vin 1.5 V, RL 1 kOhm, C 100 pF across M*), Forms A and B",
           "summary_script_sha256": sha256(Path(__file__)), "forms": S, "acceptance_d": d, "triggers": t1, "acceptance_overview": acc,
           "all_clauses_pass": bool(all(acc[f][k] for f in FORMS for k in ("a", "b", "c", "e")) and d["pass"])}
    with open(D / "r07_summary.json", "w") as fh:
        json.dump(jsonable(res), fh, indent=1)
    files = sorted(p for p in D.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with open(D / "SHA256SUMS", "w") as fh:
        for p in files:
            fh.write(f"{sha256(p)}  {p.relative_to(D)}\n")
    print(json.dumps(jsonable({"acceptance": acc, "d": {k: d[k] for k in ("agreement_fraction_excluding_adjacent", "n_disagree_not_adjacent", "label_pass", "hausdorff_pass")},
                               "hausdorff_1K": d["hausdorff_U_layer_1K"].get("hausdorff_norm"), "counts": {f: S[f]["counts"] for f in FORMS},
                               "triggers": t1}), indent=1))


if __name__ == "__main__":
    main()
