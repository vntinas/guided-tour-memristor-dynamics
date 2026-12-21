"""Driver of unit s4crs (primary lineage): one checkpointed part per invocation (each well under 5 min).

Usage (from models/primary, through tools/slot.sh):

    python3 -B -m s2s4_s4crs.run_s4crs <part> [--tag TAG] [--rtol R] [--atol A] [--t0 T0] [--tsplit TS|none]

Parts (in dependency order):

    statics                 static claims (CRSMOD, B01, B12 static, B13 static, B14, C03, METH M01/M02, passivity box)
    W+0 W+1 W-0 W-1         100 us writes at +-2 V from bit 0 / bit 1 (IM-CRS)
    IW                      weak reads IW0, IW1, IWON of the encoded states (IM-READ)
    PW                      post-write weak reads PW+0..PW-1 (needs the four writes)
    AI0 AI1                 1.2 V, 1 us interrogations from the IW end states (IM-CRS)
    DW                      diagnostic weak reads from the AI end states
    RS0 RS1                 restoration: -2 V 100 us from DW0 (decoded 0) / zero-input hold 100 us from DW1
    FW                      final weak reads from the RS end states
    holds                   zero-input 100 us holds from several states (S4-B13)
    scans                   A02 uniqueness scans and dI/dv on the used voltage excursions (needs all segments)

Variants (self-checks) use ``--tag``: e.g. ``W+0 --tag tol10 --rtol 1e-13 --atol 1e-18``, ``--tag t0div10 --t0 1e-19``,
``--tag lnt --rtol 1e-10 --atol 1e-15 --tsplit none --restart off`` (pure ln t, FEAS-2 route).
Output: data/s2s4/s4crs/primary/parts/<part>[__<tag>].{json,npz}.
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time

import mpmath as mp
import numpy as np

from .common import (jart, gate_circuits, ARITH, PARTS_DIR, PKG_DIR, ROOT, GATE_FILES, sha256_file, dump_json,
                     load_json, BIT0, BIT1, ON_STATE, U_WRITE,
                     T_WRITE, U_READ, T_READ, U_INTERROGATE, T_INTERROGATE, U_RESTORE, T_RESTORE, T0_START,
                     decode_state, decode_current, in_on_box, arithmetic_record, LEVELS)
from . import node, devlaw, crs_ode, analysis

PROD = dict(rtol=1e-12, atol=1e-17, t0=T0_START, tsplit=1e-9)
READ_SET = dict(rtol=1e-12, atol=1e-30)
WRITES = {"W+0": (U_WRITE, BIT0), "W+1": (U_WRITE, BIT1), "W-0": (-U_WRITE, BIT0), "W-1": (-U_WRITE, BIT1)}


def _pfile(name, tag=None, ext="json"):
    safe = name.replace("+", "p").replace("-", "m")
    return PARTS_DIR / (f"{safe}__{tag}.{ext}" if tag else f"{safe}.{ext}")


def code_hashes() -> dict:
    files = sorted(p for p in PKG_DIR.rglob("*.py") if "__pycache__" not in p.parts) + list(GATE_FILES)
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in files}


def save_part(name, tag, summary, arrays=None, dense=None):
    summary = dict(summary)
    summary["part"] = name
    summary["tag"] = tag
    summary["arithmetic"] = arithmetic_record()
    summary["produced_with"] = dict(command_line=sys.argv, code_sha256=code_hashes())
    dump_json(_pfile(name, tag), summary)
    if arrays is not None:
        np.savez_compressed(_pfile(name, tag, "npz"), **{k: np.asarray(v) for k, v in arrays.items()})
    if dense is not None:
        with open(_pfile(name, tag, "dense.pkl"), "wb") as fh:
            pickle.dump(dense, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_dense(name, tag=None):
    """Dense output (SegmentDense, physical time) of a segment part, pickled by this unit's own driver."""
    with open(_pfile(name, tag, "dense.pkl"), "rb") as fh:
        return pickle.load(fh)


def load_part(name, tag=None):
    return load_json(_pfile(name, tag))


# ---------------------------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------------------------
def run_segment(name, U, x0, duration, args, extra_meta=None):
    w0 = time.perf_counter()
    res = crs_ode.integrate_crs_bdf(U, x0, duration, rtol=args.rtol, atol=args.atol, t0=args.t0,
                                    t_split=args.tsplit, restart_on_rapid=(args.restart == "on"))
    summ, arrays = analysis.segment_summary(res)
    meta = {k: res[k] for k in ("U", "x0", "t_end", "method", "time_variable", "first_order_start_t0_s", "t_split_s",
                                "rtol", "atol", "status", "message", "phases", "restarts", "n_bdf_instances",
                                "n_accepted", "nfev_solver", "njev", "nlu", "wall_time_s", "crossings",
                                "rapid_crossings", "counters", "f0", "event_location")}
    meta["restart_on_rapid"] = args.restart == "on"
    meta["node_solver"] = ("safeguarded Newton with analytic dI/dv on [min(0,U),max(0,U)], bracket sign test, "
                           "collapse to adjacent doubles with a sign change, |g| <= 1e-15 A enforced (node.py)")
    out = dict(segment=name, integration=meta, summary=summ, wall_total_s=time.perf_counter() - w0)
    if extra_meta:
        out.update(extra_meta)
    if res["status"] != 0:
        raise RuntimeError(f"{name}: integration failed: {res['message']}")
    return out, arrays, res["dense"]


def weak_read_record(name, x0, rtol=READ_SET["rtol"], atol=READ_SET["atol"]):
    r = crs_ode.weak_read(x0, U=U_READ, duration=T_READ, rtol=rtol, atol=atol)
    b = crs_ode.weak_read_bdf_increment(x0, U=U_READ, duration=T_READ)
    r10 = crs_ode.weak_read(x0, U=U_READ, duration=T_READ, rtol=rtol / 10, atol=atol)
    st0 = analysis.static_point(U_READ, x0)
    st1 = analysis.static_point(U_READ, r["x_end"])
    inc = np.asarray(r["increment"])
    rec = dict(segment=name, protocol="coupled-pair weak read, U = +0.1 V, 1 us (IM-READ: DOP853 on the increment, "
                                      "Newton node at every evaluation)",
               x0=list(map(float, x0)), x_end=r["x_end"], increment=r["increment"],
               abs_change=[abs(float(inc[0])), abs(float(inc[1]))], max_abs_change=float(np.max(np.abs(inc))),
               i_cell_end_A=r["i_cell_end_A"], i_B_end_A=r["i_B_end_A"], w_end_V=r["w_end"], g_end_A=r["g_end"],
               i_cell_static_start_A=st0["i_cell"],
               rel_end_vs_static_start=abs(r["i_cell_end_A"] - st0["i_cell"]) / abs(st0["i_cell"]),
               static_start=st0, static_end=st1,
               voltage_range_V=dict(A=[min(st0["vA"], st1["vA"]), max(st0["vA"], st1["vA"])],
                                    B=[min(st0["vB"], st1["vB"]), max(st0["vB"], st1["vB"])]),
               peak_T_K=dict(A=max(st0["TA"], st1["TA"]), B=max(st0["TB"], st1["TB"])),
               max_abs_gamma=max(abs(st0["gammaA"]), abs(st0["gammaB"]), abs(st1["gammaA"]), abs(st1["gammaB"])),
               min_T_raw_K=min(st0["TA"], st0["TB"], st1["TA"], st1["TB"]),
               solver=dict(method=r["method"], formulation=r["formulation"], rtol=r["rtol"], atol=r["atol"],
                           nfev=r["nfev_solver"], wall_time_s=r["wall_time_s"], counters=r["counters"]),
               crosscheck_bdf_increment=dict(increment=b["increment"], rtol=b["rtol"],
                                             max_abs_diff=float(np.max(np.abs(inc - np.asarray(b["increment"]))))),
               rerun_rtol_div10=dict(increment=r10["increment"],
                                     max_abs_diff=float(np.max(np.abs(inc - np.asarray(r10["increment"])))),
                                     i_cell_rel_diff=abs(r10["i_cell_end_A"] - r["i_cell_end_A"]) / abs(r["i_cell_end_A"])),
               decoded_bit=decode_state(*r["x_end"]))
    return rec, dict(t=r["t"], d=r["d"])


# ---------------------------------------------------------------------------------------------
# Static part
# ---------------------------------------------------------------------------------------------
def part_statics(args):
    out = {}
    rng = np.random.default_rng(20261101)
    t0 = time.perf_counter()
    # ---- S4-A01 / S4-M01 / S4-M02 ----
    n = 10000
    a01 = {}
    m01 = {}
    for U in (2.0, -2.0, 0.1, -0.1, 1.2):
        xA, xB = rng.random(n), rng.random(n)
        w, info = node.solve_arrays(U, xA, xB, return_info=True)
        # node potentials of the schematic: OE_A = U, OE_B = 0, AE_A = AE_B = w
        V_OE_A, V_OE_B, V_AE = U, 0.0, w
        vA = V_OE_A - V_AE
        vB = V_OE_B - V_AE
        a01[f"{U:g}"] = dict(n=n, max_abs_vA_minus_U_minus_w=float(np.max(np.abs(vA - (U - w)))),
                             max_abs_vB_plus_w=float(np.max(np.abs(vB + w))), max_abs_g_A=float(np.max(np.abs(info["g"]))),
                             n_newton_max=int(info["n_newton"].max()), n_newton_mean=float(info["n_newton"].mean()))
        if U in (2.0, -2.0, 0.1, 1.2):
            wb = node_bisection_arrays(U, xA, xB, 200)
            dwb = np.abs(w - wb)
            k = rng.choice(n, 30, replace=False)
            dmp = [abs(w[i] - float(node.solve_mp(U, float(xA[i]), float(xB[i])))) for i in k]
            dbmp = [abs(wb[i] - float(node.solve_mp(U, float(xA[i]), float(xB[i])))) for i in k]
            m01[f"{U:g}"] = dict(n=n, max_abs_g_A=float(np.max(np.abs(info["g"]))),
                                 n_abs_g_gt_1e15=int(np.sum(np.abs(info["g"]) > 1e-15)),
                                 max_abs_w_newton_minus_bisect200_V=float(dwb.max()),
                                 n_gt_1e13=int(np.sum(dwb > 1e-13)), p99_abs_diff_V=float(np.quantile(dwb, 0.99)),
                                 subsample_mp=dict(n=30, max_abs_w_newton_minus_mp40_V=float(max(dmp)),
                                                   max_abs_w_bisect_minus_mp40_V=float(max(dbmp))))
    out["A01"] = a01
    out["M01"] = m01
    grid201 = np.linspace(0.0, 1.0, 201)
    XA, XB = np.meshgrid(grid201, grid201)
    m02 = {}
    for U in (2.0, -2.0, 0.1, -0.1, 1.2):
        lo, hi = min(0.0, U), max(0.0, U)
        NA = jart.N_of_x(XA.ravel())
        NB = jart.N_of_x(XB.ravel())
        glo = node.residual(U, NA, NB, np.full(NA.size, lo))
        ghi = node.residual(U, NA, NB, np.full(NA.size, hi))
        m02[f"{U:g}"] = dict(n_states=int(NA.size), bracket=[lo, hi], all_ok=bool(np.all((glo >= 0) & (ghi <= 0))),
                             n_fail=int(np.sum(~((glo >= 0) & (ghi <= 0)))), min_g_lo_A=float(glo.min()),
                             max_g_hi_A=float(ghi.max()), n_g_lo_exact_zero=int(np.sum(glo == 0)),
                             n_g_hi_exact_zero=int(np.sum(ghi == 0)))
    out["M02"] = m02
    # ---- S4-A03 ----
    a03 = []
    for U, x in ((0.1, (0.1, 0.8)), (0.1, (0.8, 0.1)), (0.1, (0.8, 0.8)), (0.1, (0.1, 0.1)), (1.2, (0.1, 0.8)),
                 (2.0, (0.1, 0.8))):
        w, g = node.solve(U, *x)
        IA = float(devlaw.port_current(U - w, x[0]))
        IB = float(devlaw.port_current(-w, x[1]))
        em = node.electrical_mp(U, *x)
        a03.append(dict(U=U, x=list(x), w_V=w, i_cell_A=IA, I_B_into_grounded_OE_A=IB, sum_A=IA + IB,
                        mp40=dict(i_cell_A=float(em["IA"]), sum_A=float(em["IA"] + em["IB"]),
                                  rel_i_cell_float_vs_mp=float(abs((IA - em["IA"]) / em["IA"])))))
    out["A03"] = a03
    # ---- S4-A04 / A07 grid / B14 ----
    grid91 = np.linspace(0.025, 0.975, 91)
    GA, GB = np.meshgrid(grid91, grid91)            # GA[i, j] = grid[j] (x_A), GB[i, j] = grid[i] (x_B)
    e91 = analysis.electrical_many(2.0, np.vstack([GA.ravel(), GB.ravel()]))
    fA91 = e91["fA"].reshape(91, 91)
    fB91 = e91["fB"].reshape(91, 91)
    fA_chk = np.asarray(jart.f(np.vstack([e91["vA"], e91["vB"]]), np.vstack([GA.ravel(), GB.ravel()]),
                               oor="legacy_zero", check=True, use_expm1=True))   # guards asserted on the grid
    wpt, gpt = node.solve(2.0, 0.1, 0.8)
    fpt = devlaw.port_rate(np.array([2.0 - wpt, -wpt]), np.array([0.1, 0.8]))
    empt = node.electrical_mp(2.0, 0.1, 0.8)
    out["A04"] = dict(point=dict(U=2.0, x=[0.1, 0.8], w_V=wpt, fA_per_s=float(fpt[0]), fB_per_s=float(fpt[1]),
                                 mp40_fA=float(empt["fA"]), mp40_fB=float(empt["fB"]),
                                 rel_fA_float_vs_mp=float(abs((fpt[0] - empt["fA"]) / empt["fA"])),
                                 rel_fB_float_vs_mp=float(abs((fpt[1] - empt["fB"]) / empt["fB"]))),
                      grid=dict(definition="grid=linspace(0.025,0.975,91); field[k][i,j]=rate_k(x_A=grid[j], x_B=grid[i])",
                                fA_min=float(fA91.min()), fA_max=float(fA91.max()), fB_min=float(fB91.min()),
                                fB_max=float(fB91.max()), guards_asserted_ok=bool(np.array_equal(fA_chk[0], e91["fA"])),
                                array="arrays/crs_field_U2.npz"))
    out["A07_grid"] = dict(U=2.0, n=91 * 91, min_vA=float(e91["vA"].min()), max_vA=float(e91["vA"].max()),
                           min_vB=float(e91["vB"].min()), max_vB=float(e91["vB"].max()), min_w=float(e91["w"].min()),
                           max_w=float(e91["w"].max()),
                           all_strict=bool(np.all((e91["w"] > 0) & (e91["w"] < 2.0) & (e91["vA"] > 0) & (e91["vB"] < 0))))
    e201 = analysis.electrical_many(2.0, np.vstack([XA.ravel(), XB.ravel()]))
    fA201, fB201 = e201["fA"].reshape(201, 201), e201["fB"].reshape(201, 201)
    interior = (XA > 0) & (XA < 1) & (XB > 0) & (XB < 1)
    out["B14"] = dict(
        grid91=dict(n_points=91 * 91, n_fA_pos=int(np.sum(fA91 > 0)), n_fB_neg=int(np.sum(fB91 < 0)),
                    n_fA_zero=int(np.sum(fA91 == 0)), n_fB_zero=int(np.sum(fB91 == 0)),
                    n_tiny_skipped=int(np.sum((np.abs(fA91) < 1e-300) | (np.abs(fB91) < 1e-300))),
                    min_fA=float(fA91.min()), max_fB=float(fB91.max()),
                    argmin_fA=[float(GA.ravel()[np.argmin(fA91)]), float(GB.ravel()[np.argmin(fA91)])],
                    argmax_fB=[float(GA.ravel()[np.argmax(fB91)]), float(GB.ravel()[np.argmax(fB91)])],
                    all_strict=bool(np.all(fA91 > 0) and np.all(fB91 < 0))),
        grid201_with_edges=dict(n_points=201 * 201, n_interior=int(interior.sum()),
                                interior_all_strict=bool(np.all(fA201[interior] > 0) and np.all(fB201[interior] < 0)),
                                interior_min_fA=float(fA201[interior].min()), interior_max_fB=float(fB201[interior].max()),
                                edge_xA1_fA_values_unique=sorted(set(map(float, fA201[XA == 1.0]))),
                                edge_xB0_fB_values_unique=sorted(set(map(float, fB201[XB == 0.0]))),
                                n_edge_points=int((~interior).sum()),
                                edge_n_fA_pos=int(np.sum(fA201[~interior] > 0)), edge_n_fA_zero=int(np.sum(fA201[~interior] == 0)),
                                edge_n_fB_neg=int(np.sum(fB201[~interior] < 0)), edge_n_fB_zero=int(np.sum(fB201[~interior] == 0))))
    speed = np.sqrt(fA91 ** 2 + fB91 ** 2)
    np.savez_compressed(PARTS_DIR / "crs_field_U2.npz", grid=grid91, fA=fA91, fB=fB91, w=e91["w"].reshape(91, 91),
                        speed=speed, ux=np.where(speed > 0, fA91 / np.where(speed > 0, speed, 1), 0.0),
                        uy=np.where(speed > 0, fB91 / np.where(speed > 0, speed, 1), 0.0),
                        index_convention=np.array("field[k][i,j] = rate_k(x_A=grid[j], x_B=grid[i])"))
    # ---- S4-A06: analytic dI/dv on the box (A02.1 check against 50-digit mp.diff) ----
    a06 = {}
    for nv, nx in ((801, 201), (1601, 401)):
        v = np.linspace(-2.0, 2.0, nv)
        x = np.linspace(0.0, 1.0, nx)
        Vg, Xg = np.meshgrid(v, x, indexing="ij")
        d = devlaw.port_dIdv(Vg.ravel(), Xg.ravel()).reshape(nv, nx)
        k = int(np.argmin(d))
        iv, ix = np.unravel_index(k, d.shape)
        rec = dict(n_v=nv, n_x=nx, v_contains_zero=bool(np.any(v == 0.0)), min_S=float(d.min()),
                   argmin_v=float(v[iv]), argmin_x=float(x[ix]), all_positive=bool(np.all(d > 0)),
                   n_nonpositive=int(np.sum(d <= 0)), max_S=float(d.max()))
        if np.any(v == 0.0):
            d0p = devlaw.port_dIdv(np.zeros(nx), x, branch_at_zero="neg")      # v -> 0+ (negative native branch)
            rec["at_v0_model_branch_min_S"] = float(d[np.nonzero(v == 0.0)[0][0]].min())
            rec["at_v0_other_side_min_S"] = float(d0p.min())
            rec["at_v0_both_sides_positive"] = bool(np.all(d[np.nonzero(v == 0.0)[0][0]] > 0) and np.all(d0p > 0))
        a06[f"{nv}x{nx}"] = rec
    # 1-D refinement of the minimum along x at the corner v = 2 V (finer sampling can only lower the sampled min)
    neg_d = lambda xx: -float(devlaw.port_dIdv(2.0, xx))  # noqa: E731
    x_ref, negmin = analysis.golden_max(neg_d, max(0.0, a06["801x201"]["argmin_x"] - 0.01),
                                        min(1.0, a06["801x201"]["argmin_x"] + 0.01), log=False)
    a06["refined_min_at_v2"] = dict(x=float(x_ref), min_S=float(-negmin), method="golden section in x at v = 2 V")
    # mp reference (A02.1): argmin + 300 random + v = 0 both sides
    pts = [(a06["801x201"]["argmin_v"], a06["801x201"]["argmin_x"]), (a06["1601x401"]["argmin_v"], a06["1601x401"]["argmin_x"]),
           (2.0, a06["refined_min_at_v2"]["x"])]
    rv = rng.uniform(-2.0, 2.0, 300)
    rx = rng.uniform(0.0, 1.0, 300)
    pts += list(zip(rv.tolist(), rx.tolist()))
    rels = []
    for vv, xx in pts:
        a = float(devlaw.port_dIdv(vv, xx))
        side = 0 if abs(vv) > 1e-6 else (-1 if vv <= 0 else 1)
        r = devlaw.dIdv_mp_reference(vv, xx, side=side)
        rels.append(float(abs((a - r) / r)))
    zs = []
    for xx in (0.0, 0.1, 0.5, 0.8, 1.0):
        am = float(devlaw.port_dIdv(0.0, xx))                         # model branch = v -> 0- side
        ap = float(devlaw.port_dIdv(0.0, xx, branch_at_zero="neg"))   # v -> 0+ side
        rm = devlaw.dIdv_mp_reference(0.0, xx, side=-1)
        rp = devlaw.dIdv_mp_reference(0.0, xx, side=+1)
        zs.append(dict(x=xx, left_analytic=am, left_mp=float(rm), rel_left=float(abs((am - rm) / rm)),
                       right_analytic=ap, right_mp=float(rp), rel_right=float(abs((ap - rp) / rp))))
    a06["A02_1_mp_check"] = dict(n_points=len(pts), max_rel=float(max(rels)), median_rel=float(np.median(rels)),
                                 argmin_rel=[rels[0], rels[1], rels[2]], v0_one_sided=zs, digits=int(mp.mp.dps),
                                 reference="mpmath.diff of partii_models.circuits.port_current_mp (50 digits), "
                                           "float64 N(x) as exact input", frozen_gate_rel=1e-6)
    out["A06"] = a06
    # passivity box (S4-M15) on the same 801 x 201 grid
    v = np.linspace(-2.0, 2.0, 801)
    x = np.linspace(0.0, 1.0, 201)
    Vg, Xg = np.meshgrid(v, x, indexing="ij")
    I = np.asarray(devlaw.port_current(Vg.ravel(), Xg.ravel()))
    vI = Vg.ravel() * I
    out["M15_box"] = dict(n=int(vI.size), min_vI_W=float(vI.min()), n_negative=int(np.sum(vI < 0)),
                          n_exact_zero=int(np.sum(vI == 0)))
    # asymmetry of the law (S4-B12 last clause, S4-C03)
    Ip = np.asarray(devlaw.port_current(Vg.ravel(), Xg.ravel()))
    Im = np.asarray(devlaw.port_current(-Vg.ravel(), Xg.ravel()))
    asym = np.abs(Ip + Im)
    ka = int(np.argmax(asym))
    out["B12_asymmetry"] = dict(max_abs_I_v_plus_I_minus_v_A=float(asym.max()), at_v=float(Vg.ravel()[ka]),
                                at_x=float(Xg.ravel()[ka]),
                                at_0p1_V=dict((f"x={xx}", float(abs(devlaw.port_current(0.1, xx) + devlaw.port_current(-0.1, xx))))
                                              for xx in (0.1, 0.8)))
    # ---- S4-B01 decoder truth tables ----
    out["B01"] = decoder_tables()
    # ---- S4-B12 static exchange identity (A01.2: binding in 50 digits; float64 reported) ----
    ex_rows = []
    for U in (2.0, 1.2, 0.1, -0.1, -2.0):                       # 2000 random states per source value (vectorised)
        xa, xb = rng.random(2000), rng.random(2000)
        w1, _ = node.solve(U, xa, xb)
        w2, _ = node.solve(-U, xb, xa)
        i1 = np.asarray(devlaw.port_current(U - w1, xa))
        i2 = np.asarray(devlaw.port_current(-U - w2, xb))
        f1 = np.asarray(devlaw.port_rate(np.vstack([U - w1, -w1]), np.vstack([xa, xb])))
        f2 = np.asarray(devlaw.port_rate(np.vstack([-U - w2, -w2]), np.vstack([xb, xa])))
        def vrel(a, b):
            m = np.maximum(np.abs(a), np.abs(b))
            return np.where(m == 0, 0.0, np.abs(a - b) / np.where(m == 0, 1.0, m))
        ex_rows.append(np.vstack([np.abs(w2 - (w1 - U)), vrel(i2, -i1), vrel(f2[0], f1[1]), vrel(f2[1], f1[0])]).T)
    ex_f = np.vstack(ex_rows)
    ex_mp = []
    for _ in range(40):
        U = float(rng.choice([2.0, 1.2, 0.1]))
        xa, xb = float(rng.random()), float(rng.random())
        e1 = node.electrical_mp(U, xa, xb)
        e2 = node.electrical_mp(-U, xb, xa)
        ex_mp.append((float(abs(e2["w"] - (e1["w"] - U))), float(_srel(e2["IA"], -e1["IA"])),
                      float(_srel(e2["fA"], e1["fB"])), float(_srel(e2["fB"], e1["fA"]))))
    ex_mp = np.asarray(ex_mp)
    out["B12_static"] = dict(float64=dict(n=len(ex_f), max_abs_w=float(ex_f[:, 0].max()), max_rel_i_cell=float(ex_f[:, 1].max()),
                                          max_rel_fA=float(ex_f[:, 2].max()), max_rel_fB=float(ex_f[:, 3].max()),
                                          note="float64 route, two independent Newton roots; limited by the float64 "
                                               "determinacy band of the node (A01.2: not binding)"),
                             mp40=dict(n=len(ex_mp), max_abs_w=float(ex_mp[:, 0].max()), max_rel_i_cell=float(ex_mp[:, 1].max()),
                                       max_rel_fA=float(ex_mp[:, 2].max()), max_rel_fB=float(ex_mp[:, 3].max()),
                                       digits=int(mp.mp.dps),
                                       note="binding route (A01.2): 50-digit Ridders roots on the gate-passed residual"))
    # ---- S4-B13 static ----
    xz = np.unique(np.concatenate([np.linspace(0.0, 1.0, 2001), [0.0, 1.0, 1e-17, 1 - 1e-16]]))
    f0 = np.asarray(devlaw.port_rate(np.zeros(xz.size), xz))
    I0 = np.asarray(devlaw.port_current(np.zeros(xz.size), xz))
    out["B13_static"] = dict(n=int(xz.size), max_abs_f0=float(np.max(np.abs(f0))), max_abs_I0=float(np.max(np.abs(I0))),
                             node_U0=dict(w=node.solve(0.0, 0.1, 0.8)[0]))
    # ---- S4-C03 static ----
    out["C03"] = c03_static()
    out["wall_time_s"] = time.perf_counter() - t0
    save_part("statics", None, out)
    print("statics done", out["wall_time_s"])


def _srel(a, b):
    m = max(abs(a), abs(b))
    return 0.0 if m == 0 else abs(a - b) / m


def node_bisection_arrays(U, xA, xB, n_steps=200):
    """Vectorised plain bisection (n_steps halvings) on the physical bracket (S4-M01 reference)."""
    NA = np.asarray(jart.N_of_x(xA), dtype=float)
    NB = np.asarray(jart.N_of_x(xB), dtype=float)
    lo, hi = min(0.0, U), max(0.0, U)
    a = np.full(NA.size, lo)
    b = np.full(NA.size, hi)
    for _ in range(n_steps):
        m = 0.5 * (a + b)
        gm = node.residual(U, NA, NB, m)
        a = np.where(gm > 0, m, a)
        b = np.where(gm < 0, m, b)
        z = gm == 0
        a = np.where(z, m, a)
        b = np.where(z, m, b)
    ga = node.residual(U, NA, NB, a)
    gb = node.residual(U, NA, NB, b)
    return np.where(np.abs(ga) <= np.abs(gb), a, b)


def decoder_tables():
    grids = {"{0,0.1,...,0.9}^2": np.round(np.arange(10) * 0.1, 1),
             "linspace(0,1,10)^2": np.linspace(0.0, 1.0, 10),
             "{0,0.1,...,1.0}^2": np.round(np.arange(11) * 0.1, 1)}
    out = {}
    for name, g in grids.items():
        tab = [[decode_state(float(a), float(b)) for b in g] for a in g]   # rows x_A, columns x_B
        n1 = sum(1 for r in tab for c in r if c == 1)
        n0 = sum(1 for r in tab for c in r if c == 0)
        nn = sum(1 for r in tab for c in r if c is None)
        out[name] = dict(values=g.tolist(), table_rows_xA_cols_xB=tab, n_bit1=n1, n_bit0=n0, n_none=nn)
    out["examples"] = {str(k): decode_state(*k) for k in [(0.1, 0.8), (0.8, 0.1), (0.5, 0.5), (0.3, 0.8), (0.8, 0.8),
                                                         (0.1, 0.1), (0.7, 0.2), (0.2, 0.7)]}
    out["rule"] = "bit=1 iff x_A>=0.7 and x_B<=0.2 (checked first); bit=0 iff x_B>=0.7 and x_A<=0.2; else None"
    return out


def c03_static():
    r = {}
    w1, _ = node.solve(0.1, 0.8, 0.1)
    w0, _ = node.solve(0.1, 0.1, 0.8)
    wm, _ = node.solve(-0.1, 0.1, 0.8)
    i_bit1 = float(devlaw.port_current(0.1 - w1, 0.8))
    i_bit0 = float(devlaw.port_current(0.1 - w0, 0.1))
    i_neg_bit0 = float(devlaw.port_current(-0.1 - wm, 0.1))
    e1 = node.electrical_mp(0.1, 0.8, 0.1)
    em = node.electrical_mp(-0.1, 0.1, 0.8)
    r["i_cell_plus0p1_bit1_A"] = i_bit1
    r["minus_i_cell_minus0p1_bit0_A"] = -i_neg_bit0
    r["exchange_rel_float64"] = _srel(i_bit1, -i_neg_bit0)
    r["exchange_rel_mp40"] = float(_srel(e1["IA"], -em["IA"]))
    r["i_cell_plus0p1_bit0_A"] = i_bit0
    r["rel_diff_I1_I0"] = abs(i_bit1 - i_bit0) / i_bit0
    r["abs_diff_I1_I0_A"] = abs(i_bit1 - i_bit0)
    for xx in (0.1, 0.8):
        r[f"I(+0.1,{xx})"] = float(devlaw.port_current(0.1, xx))
        r[f"I(-0.1,{xx})"] = float(devlaw.port_current(-0.1, xx))
        r[f"|I(0.1,{xx})+I(-0.1,{xx})|"] = abs(float(devlaw.port_current(0.1, xx)) + float(devlaw.port_current(-0.1, xx)))
    return r


# ---------------------------------------------------------------------------------------------
# Dynamic parts
# ---------------------------------------------------------------------------------------------
def part_write(name, args):
    U, x0 = WRITES[name]
    rec, arrays, dense = run_segment(name, U, x0, T_WRITE, args,
                                     extra_meta=dict(protocol=f"CRS write U = {U:+g} V for 100 us from bit "
                                                              f"{0 if tuple(x0) == BIT0 else 1} preparation {list(x0)}"))
    save_part(name, args.tag, rec, arrays, dense)
    print(name, args.tag, "done", rec["wall_total_s"], rec["summary"]["x_end"])


def part_reads(group, args):
    if group == "IW":
        items = {"IW0": BIT0, "IW1": BIT1, "IWON": ON_STATE}
    elif group == "PW":
        items = {f"PW{k[1:]}": load_part(k)["summary"]["x_end"] for k in WRITES}
    elif group == "DW":
        items = {"DW0": load_part("AI0")["summary"]["x_end"], "DW1": load_part("AI1")["summary"]["x_end"]}
    elif group == "FW":
        items = {"FW0": load_part("RS0")["summary"]["x_end"], "FW1": load_part("RS1")["x_end"]}
    else:
        raise ValueError(group)
    out, arrs = {}, {}
    for nm, x0 in items.items():
        rec, ar = weak_read_record(nm, x0)
        out[nm] = rec
        for k, v in ar.items():
            arrs[f"{nm}_{k}"] = v
    save_part(group, args.tag, dict(reads=out), arrs)
    print(group, "done", {k: (v["x_end"], v["i_cell_end_A"]) for k, v in out.items()})


def part_interrogate(name, args):
    bit = int(name[-1])
    pre = load_part("IW")["reads"][f"IW{bit}"]
    x_pre = pre["x_end"]
    rec, arrays, dense = run_segment(name, U_INTERROGATE, x_pre, T_INTERROGATE, args,
                              extra_meta=dict(protocol=f"active interrogation U = +1.2 V for 1 us from the post-IW{bit} "
                                                       "state (pre_read_state)", pre_read_state=x_pre,
                                              pre_read_current_A=pre["i_cell_end_A"]))
    xe = rec["summary"]["x_end"]
    w, g = node.solve(U_INTERROGATE, *xe)
    i_act = float(devlaw.port_current(U_INTERROGATE - w, xe[0]))
    rec["active_end_current_A"] = i_act
    ws, _ = node.solve(U_INTERROGATE, *x_pre)
    rec["static_current_at_start_A"] = float(devlaw.port_current(U_INTERROGATE - ws, x_pre[0]))
    rec["static_current_note"] = "i_cell at the pre-read state with 1.2 V applied (no state motion)"
    rec["active_end_current_note"] = "i_cell at the 1 us end state with the 1.2 V source still applied"
    rec["decoded_initial_bit"] = decode_current(i_act)
    rec["active_end_in_on_box"] = in_on_box(*xe)
    save_part(name, args.tag, rec, arrays, dense)
    print(name, args.tag, "done", xe, i_act, rec["decoded_initial_bit"])


def part_restore(name, args):
    bit = int(name[-1])
    dw = load_part("DW")["reads"][f"DW{bit}"]
    ai = load_part(f"AI{bit}")
    dec = ai["decoded_initial_bit"]
    U = U_RESTORE[dec]
    x_start = dw["x_end"]
    if U != 0.0:
        rec, arrays, dense = run_segment(name, U, x_start, T_RESTORE, args,
                                         extra_meta=dict(protocol=f"restoration for decoded bit {dec}: U = {U:+g} V for "
                                                                  "100 us from the diagnostic-read state", decoded_bit=dec,
                                                         start_state=x_start))
        save_part(name, args.tag, rec, arrays, dense)
        print(name, "done", rec["summary"]["x_end"])
    else:
        h = crs_ode.zero_input_hold(x_start, duration=T_RESTORE, rtol=args.rtol, atol=args.atol)
        st = analysis.static_point(0.0, x_start)
        rec = dict(segment=name, protocol=f"restoration for decoded bit {dec}: U = 0 for 100 us (zero-input hold, "
                                          "integrated by the same BDF route; identity)", decoded_bit=dec,
                   start_state=x_start, x_end=h["x_end"], hold=h, static=st,
                   voltage_range_V=dict(A=[st["vA"], st["vA"]], B=[st["vB"], st["vB"]]),
                   peak_T_K=dict(A=st["TA"], B=st["TB"]))
        save_part(name, args.tag, rec)
        print(name, "done (hold)", h)


def part_holds(args):
    out = []
    for x0 in (BIT0, BIT1, ON_STATE, (0.0, 1.0), (1.0, 0.0), (0.5, 0.5), (0.25, 0.75)):
        out.append(crs_ode.zero_input_hold(x0, duration=T_WRITE, rtol=args.rtol, atol=args.atol))
    save_part("holds", args.tag, dict(holds=out, max_abs_change=max(h["max_abs_change"] for h in out)))
    print("holds", [h["max_abs_change"] for h in out])


def part_scans(args):
    """S4-A02 uniqueness scans on every accepted state of every production trajectory; A06 dI/dv on the used
    voltage excursions."""
    t0 = time.perf_counter()
    segs = ["W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0"]
    res = {}
    vA_lo, vA_hi, vB_lo, vB_hi = [], [], [], []
    for nm in segs:
        z = np.load(_pfile(nm, None, "npz"))
        rec = load_part(nm)
        U = rec["integration"]["U"]
        y = z["y"]
        sc = node.sign_changes_many(U, y[0], y[1], n_points=2001)
        res[nm] = dict(U=U, n_states=int(y.shape[1]), n_exactly_one=int(np.sum(sc == 1)),
                       min_sign_changes=int(sc.min()), max_sign_changes=int(sc.max()),
                       max_abs_kcl_accepted_A=rec["summary"]["max_abs_kcl_accepted_A"],
                       max_abs_kcl_dense_A=rec["summary"]["max_abs_kcl_dense_A"],
                       max_abs_kcl_rhs_A=rec["integration"]["counters"]["max_abs_kcl_residual_rhs_A"])
        if U > 0 and nm.startswith("W"):
            vA_lo.append(rec["summary"]["voltage_range_V"]["A"][0]); vA_hi.append(rec["summary"]["voltage_range_V"]["A"][1])
            vB_lo.append(rec["summary"]["voltage_range_V"]["B"][0]); vB_hi.append(rec["summary"]["voltage_range_V"]["B"][1])
    # weak reads (coupled pair at 0.1 V): scan the start and end states
    for grp in ("IW", "PW", "DW", "FW"):
        for nm, r in load_part(grp)["reads"].items():
            sc = [node.sign_changes(U_READ, *r["x0"]), node.sign_changes(U_READ, *r["x_end"])]
            res[nm] = dict(U=U_READ, n_states=2, n_exactly_one=int(sum(1 for s in sc if s == 1)),
                           max_abs_kcl_A=abs(r["g_end_A"]))
    # dI/dv on the voltage excursions of the +2 V writes (A06 second clause)
    vAmax = max(vA_hi)
    vBmin = min(vB_lo)
    x = np.linspace(0.0, 1.0, 401)
    exc = {}
    for lab, (a, b) in (("v_A in [0, max v_A]", (0.0, vAmax)), ("v_B in [min v_B, 0]", (vBmin, 0.0))):
        v = np.linspace(a, b, 4001)
        Vg, Xg = np.meshgrid(v, x, indexing="ij")
        d = devlaw.port_dIdv(Vg.ravel(), Xg.ravel())
        dn = devlaw.port_dIdv(np.zeros(x.size), x, branch_at_zero="neg")
        exc[lab] = dict(range_V=[a, b], n=int(d.size), min_S=float(min(d.min(), dn.min())), all_positive=bool(np.all(d > 0) and np.all(dn > 0)))
    out = dict(sign_scans=res, A06_excursions=exc, wall_time_s=time.perf_counter() - t0)
    save_part("scans", None, out)
    print("scans done", out["wall_time_s"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--rtol", type=float, default=PROD["rtol"])
    ap.add_argument("--atol", type=float, default=PROD["atol"])
    ap.add_argument("--t0", type=float, default=PROD["t0"])
    ap.add_argument("--tsplit", default=str(PROD["tsplit"]))
    ap.add_argument("--restart", default="on", choices=("on", "off"))
    args = ap.parse_args(argv)
    args.tsplit = None if args.tsplit == "none" else float(args.tsplit)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    p = args.part
    if p == "statics":
        part_statics(args)
    elif p in WRITES:
        part_write(p, args)
    elif p in ("IW", "PW", "DW", "FW"):
        part_reads(p, args)
    elif p in ("AI0", "AI1"):
        part_interrogate(p, args)
    elif p in ("RS0", "RS1"):
        part_restore(p, args)
    elif p == "holds":
        part_holds(args)
    elif p == "scans":
        part_scans(args)
    else:
        raise SystemExit(f"unknown part {p}")


if __name__ == "__main__":
    main(sys.argv[1:])
