"""Stage A of unit s4imp: static (IM-STATIC) quantities of the IMPLY rows.

Writes data/s2s4/s4imp/primary/arrays/static.json and static_*.npz.  No ODE except the isolated read map.

Run (from models/primary):  python3 -B -m s2s4_s4imp.stage_static
"""
from __future__ import annotations

import math
import sys
import time

import mpmath as mp
import numpy as np

from .common import (ARRAYS, LOADS, V_P, V_Q, R_SEL, READ_V, READ_T, Q_LO, Q_HI, V_LIMITS, RATE_LIMIT, jart, jm,
                     write_json, Timer)
from . import device as dev
from . import node as nd
from . import levels as lv
from . import reads as rd

PHASE = np.linspace(0.025, 0.975, 51)      # 51 x 51 phase grid (S4I-003)
G201 = np.linspace(0.0, 1.0, 201)          # 201 x 201 grid including edges (S4-D04, S4-D05, S4-M02)
NOM_STATES = {"00": (0.1, 0.1), "01": (0.1, 0.8), "10": (0.8, 0.1), "11": (0.8, 0.8)}


def f_port_mp(v, x):
    """50-digit rate f(v, x) from the gate-passed jart_mpmath transcription (no mask applies at the states used)."""
    N = float(jart.N_of_x(float(x)))
    ev = jm.evaluate_mp(-mp.mpf(v), N)
    return ev["dNdt_raw"] / (mp.mpf(N) * mp.mpf(jart.LN_RANGE))


def didv_grids(out, arr):
    """S4I-002 (401 x 101), S4I-061 (801 x 201) and the device-law grid (401 x 81): min analytic dI/dv; A02.1 check."""
    res = {}
    for nv, nx in ((401, 101), (801, 201), (401, 81)):
        v = np.linspace(-2.0, 2.0, nv)
        x = np.linspace(0.0, 1.0, nx)
        VV, XX = np.meshgrid(v, x, indexing="ij")
        d = dev.dI_port_dv(VV, XX)
        k = np.unravel_index(int(np.argmin(d)), d.shape)
        res[f"{nv}x{nx}"] = dict(min_dIdv_S=float(d[k]), at_v_V=float(v[k[0]]), at_x=float(x[k[1]]),
                                 n_nonpositive=int(np.count_nonzero(d <= 0.0)), max_dIdv_S=float(d.max()))
        if nv == 801:
            arr["didv_801x201"] = d
            arr["didv_v"] = v
            arr["didv_x"] = x
    # A02.1: analytic vs >= 40-digit reference (mp.diff of the gate-passed 50-digit law), A01.3 quotient as diagnostic
    rng = np.random.default_rng(20261101)
    pts = [(res["801x201"]["at_v_V"], res["801x201"]["at_x"]), (res["401x101"]["at_v_V"], res["401x101"]["at_x"]),
           (0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (2.0, 0.0), (-2.0, 1.0), (0.1, 0.2), (0.1, 0.4), (0.5, 0.2875),
           (0.9415, 0.1), (-0.44, 0.1)]
    pts += [(float(a), float(b)) for a, b in zip(rng.uniform(-2, 2, 200), rng.uniform(0, 1, 200))]
    rels, relfd = [], []
    worst = None
    for v, x in pts:
        N = float(jart.N_of_x(x))
        V = -v
        a = float(dev.dIJ_dV(V, N))
        r = dev.dIJ_dV_mp_reference(V, N, direction=(1 if V == 0.0 else 0))
        rel = float(abs(mp.mpf(a) - r) / abs(r))
        cd = float(dev.central_difference_A013(V, N))
        rels.append(rel)
        relfd.append(abs(cd - float(r)) / abs(float(r)))
        if worst is None or rel > worst[0]:
            worst = (rel, v, x)
    res["A02_1_check"] = dict(n_points=len(pts), max_rel_analytic_vs_mp=float(max(rels)),
                              worst_point_v_x=[worst[1], worst[2]], tolerance_rel=1e-6,
                              reference="mpmath diff (50 digits) of jart_mpmath.evaluate_mp I at the float64 inputs",
                              A01_3_central_difference_max_rel_diagnostic=float(max(relfd)))
    out["dIdv"] = res


def node_grid_uniqueness(out, arr, R=R_SEL):
    """S4-D04 / S4I-002: g(w) on 4001 points of [0, 2] V for every state of the 201 x 201 grid: sign changes, strict
    decrease, analytic dg/dw < 0; Newton from both bracket ends."""
    w = np.linspace(0.0, 2.0, 4001)
    xs = G201
    N = jart.N_of_x(xs)
    WW, NN = np.meshgrid(w, N, indexing="ij")                     # (4001, 201)
    A = -np.asarray(jart.current(WW - V_P, NN, use_expm1=True)).T   # I(V_P - w, x) rows x, cols w
    B = -np.asarray(jart.current(WW - V_Q, NN, use_expm1=True)).T
    dA = dev.dIJ_dV(WW - V_P, NN).T                                # d/dv I(v, x) at v = V_P - w equals I_J'(w - V_P)
    dB = dev.dIJ_dV(WW - V_Q, NN).T
    nsc = np.zeros((201, 201), dtype=int)
    nnondec = np.zeros((201, 201), dtype=int)
    max_dg = -np.inf
    min_absdg = np.inf
    for i in range(201):                                           # x_P index
        g = A[i][None, :] + B - w[None, :] / R                    # (201 x_Q, 4001)
        s = np.sign(g)
        nsc[i] = np.count_nonzero(s[:, 1:] * s[:, :-1] < 0, axis=1) + np.count_nonzero(s == 0, axis=1)
        nnondec[i] = np.count_nonzero(np.diff(g, axis=1) >= 0.0, axis=1)
        dg = -(dA[i][None, :] + dB) - 1.0 / R
        max_dg = max(max_dg, float(dg.max()))
        min_absdg = min(min_absdg, float(np.abs(dg).min()))
    arr["d04_sign_changes"] = nsc
    # Newton from both ends
    XP, XQ = np.meshgrid(xs, xs, indexing="ij")
    w_lo = nd.solve(V_P, V_Q, R, XP.ravel(), XQ.ravel(), w0=0.0)
    w_hi = nd.solve(V_P, V_Q, R, XP.ravel(), XQ.ravel(), w0=V_Q)
    out["S4-D04"] = dict(grid="201 x 201 (x_P, x_Q) in [0,1]^2 incl. edges; 4001 w points on [0, 2] V", R_G=R,
                         n_states=201 * 201, n_states_exactly_one_sign_change=int(np.count_nonzero(nsc == 1)),
                         n_states_other=int(np.count_nonzero(nsc != 1)),
                         n_nonstrictly_decreasing_steps=int(nnondec.sum()),
                         max_dgdw_S=max_dg, min_abs_dgdw_S=min_absdg, one_over_RG_S=1.0 / R,
                         newton_both_ends_max_abs_diff_V=float(np.max(np.abs(w_lo - w_hi))))


def node_states(out, arr, R=R_SEL):
    """S4-D02, S4-D03, S4-E09, S4I-009: initial nodes, voltages, currents and rates of the four inputs (float64 and
    extended-precision route)."""
    d = {}
    for pq, (xp, xq) in NOM_STATES.items():
        w, info = nd.solve(V_P, V_Q, R, xp, xq, return_info=True)
        w = float(w[0])
        wm = nd.solve_mp(V_P, V_Q, R, xp, xq, w)
        vP, vQ = V_P - w, V_Q - w
        fP, fQ = (float(a) for a in dev.f_port(np.array([vP, vQ]), np.array([xp, xq])))
        fPm, fQm = f_port_mp(mp.mpf(V_P) - wm, xp), f_port_mp(mp.mpf(V_Q) - wm, xq)
        IP, IQ = float(dev.I_port(vP, xp)), float(dev.I_port(vQ, xq))
        d[pq] = dict(x=[xp, xq], w_V=w, w_mp_V=mp.nstr(wm, 30), w_minus_mp_V=float(mp.mpf(w) - wm),
                     g_A=float(info["g"][0]), vP_V=vP, vQ_V=vQ, IP_A=IP, IQ_A=IQ, I_load_A=w / R,
                     fP_per_s=fP, fQ_per_s=fQ, fP_mp=mp.nstr(fPm, 20), fQ_mp=mp.nstr(fQm, 20),
                     rel_fP_vs_mp=(float(abs(mp.mpf(fP) - fPm) / abs(fPm)) if fPm != 0 else 0.0),
                     rel_fQ_vs_mp=(float(abs(mp.mpf(fQ) - fQm) / abs(fQm)) if fQm != 0 else 0.0),
                     max_abs_f_per_s=max(abs(fP), abs(fQ)), local_time_s=0.1 / max(abs(fP), abs(fQ)))
    out["nominal_states_28k"] = d


def phase_grids(out, arr, levels, R=R_SEL):
    """S4-D05, S4I-003, S4-D07, S4-G01: voltages, node and rate field on the 51 x 51 phase grid and the 201 x 201 grid."""
    xstar = levels["nullcline"][str(int(R))]["x_Q_star"]
    for tag, grid in (("51", PHASE), ("201", G201)):
        XQ, XP = np.meshgrid(grid, grid, indexing="ij")             # field[i, j]: x_P = grid[j], x_Q = grid[i]
        w = nd.solve(V_P, V_Q, R, XP.ravel(), XQ.ravel()).reshape(XP.shape)
        vP = V_P - w
        vQ = V_Q - w
        fP = dev.f_port(vP.ravel(), XP.ravel()).reshape(XP.shape)
        fQ = dev.f_port(vQ.ravel(), XQ.ravel()).reshape(XP.shape)
        arr[f"phase{tag}_grid"] = grid
        arr[f"phase{tag}_w"] = w
        arr[f"phase{tag}_vP"] = vP
        arr[f"phase{tag}_vQ"] = vQ
        arr[f"phase{tag}_fP"] = fP
        arr[f"phase{tag}_fQ"] = fQ
        sig = np.abs(fP) > 1e-300
        above = XQ > xstar
        below = XQ < xstar
        viol_above = int(np.count_nonzero(sig & above & ~(fP < 0.0)))
        viol_below = int(np.count_nonzero(sig & below & ~(fP > 0.0)))
        skipped = int(np.count_nonzero(~sig))
        upper = (vP > V_LIMITS[1]) | (vQ > V_LIMITS[1]) | (vP < V_LIMITS[0]) | (vQ < V_LIMITS[0])
        rapid = np.maximum(np.abs(fP), np.abs(fQ)) > RATE_LIMIT
        arr[f"phase{tag}_upper_voltage_mask"] = upper
        arr[f"phase{tag}_rapid_mask"] = rapid
        out[f"phase_{tag}"] = dict(
            grid=("linspace(0.025, 0.975, 51) (S4I-003)" if tag == "51" else "linspace(0, 1, 201) incl. edges"),
            index_convention="field[i, j] = value at x_P = grid[j], x_Q = grid[i]",
            w_min_V=float(w.min()), w_max_V=float(w.max()), vQ_min_V=float(vQ.min()), vQ_max_V=float(vQ.max()),
            vP_min_V=float(vP.min()), vP_max_V=float(vP.max()),
            vQ_argmin=[float(XP.ravel()[np.argmin(vQ)]), float(XQ.ravel()[np.argmin(vQ)])],
            vQ_argmax=[float(XP.ravel()[np.argmax(vQ)]), float(XQ.ravel()[np.argmax(vQ)])],
            n_vP_pos=int(np.count_nonzero(vP > 0)), n_vP_neg=int(np.count_nonzero(vP < 0)),
            n_vP_zero=int(np.count_nonzero(vP == 0)),
            fP_sign=dict(x_Q_star=xstar, n_above_points=int(np.count_nonzero(above)),
                         n_below_points=int(np.count_nonzero(below)), n_violations_above=viol_above,
                         n_violations_below=viol_below, n_skipped_abs_f_below_1em300=skipped),
            n_cells_vQ_gt_1p1=int(np.count_nonzero(vQ > V_LIMITS[1])),
            n_cells_vP_gt_1p1=int(np.count_nonzero(vP > V_LIMITS[1])),
            n_cells_v_lt_m1p2=int(np.count_nonzero((vP < V_LIMITS[0]) | (vQ < V_LIMITS[0]))),
            n_cells_upper_voltage_mask=int(np.count_nonzero(upper)),
            n_cells_rapid_mask=int(np.count_nonzero(rapid)),
            max_joint_rate_per_s=float(np.max(np.hypot(fP, fQ))))
    # border states x in {0, 1} (S4I-003)
    b = np.array([0.0, 1.0])
    bx = []
    for xp in np.r_[PHASE, b]:
        for xq in b:
            bx.append((xp, xq))
    for xq in PHASE:
        for xp in b:
            bx.append((xp, xq))
    bx = np.array(bx)
    wb = nd.solve(V_P, V_Q, R, bx[:, 0], bx[:, 1])
    out["phase_border"] = dict(n_states=int(bx.shape[0]), vQ_min_V=float((V_Q - wb).min()),
                               w_max_V=float(wb.max()), w_min_V=float(wb.min()))


def nullcline_checks(out, levels):
    """S4-D06 / S4I-004: x_Q* (Ridders), its 40-digit counterpart, v_P = 0 independence of x_P and the sign rule."""
    d = {}
    for R in LOADS:
        e = levels["nullcline"][str(int(R))]
        xs = e["x_Q_star"]
        rec = dict(x_Q_star=xs, x_Q_star_mp=e["x_Q_star_mp"], abs_diff_vs_mp=e["abs_diff_vs_mp"],
                   residual_A=e["residual_A"])
        if R == R_SEL:
            xps = [0.0, 0.05, 0.1, 0.3, 0.5, 0.6, 0.8, 0.95, 1.0]
            w = nd.solve(V_P, V_Q, R, np.array(xps), np.full(len(xps), xs))
            rec["independence_float64"] = dict(x_P=xps, w_minus_VP_V=(w - V_P).tolist(),
                                               max_abs_vP_V=float(np.max(np.abs(w - V_P))))
            # 40-digit identity (A01.2): residual at w = V_P with x_Q = x*_mp is I(0, x_P) + I(0.5, x*) - V_P/R_G = 0
            xm = mp.mpf(e["x_Q_star_mp"])
            Nm = mp.mpf(jart.N_MIN) * mp.exp(xm * mp.mpf(jart.LN_RANGE))
            gm = []
            for xp in xps:
                NP = float(jart.N_of_x(xp))
                g = (-jm.evaluate_mp(mp.mpf(0), NP)["I"] - jm.evaluate_mp(mp.mpf(V_P) - mp.mpf(V_Q), Nm)["I"]
                     - mp.mpf(V_P) / mp.mpf(R))
                gm.append(float(g))
            rec["independence_mp"] = dict(g_at_w_eq_VP_A=gm, max_abs_A=float(max(abs(a) for a in gm)),
                                          I_at_zero_voltage_exact=bool(all(
                                              float(dev.I_port(0.0, xp)) == 0.0 for xp in xps)))
            sg = []
            for xp in [0.05, 0.3, 0.6, 0.95]:
                for dx in (-0.05, 0.05):
                    wq = float(nd.solve(V_P, V_Q, R, xp, xs + dx)[0])
                    fP = float(dev.f_port(V_P - wq, xp))
                    sg.append(dict(x_P=xp, x_Q=xs + dx, w_minus_VP_V=wq - V_P,
                                   sign_ok=bool(np.sign(wq - V_P) == np.sign(dx)),
                                   fP_per_s=fP, fP_sign_ok=bool(np.sign(fP) == -np.sign(dx)) if fP != 0 else None))
            rec["sign_rule"] = dict(points=sg, all_ok=bool(all(s["sign_ok"] for s in sg)))
        d[str(int(R))] = rec
    out["nullcline"] = d


def thresholds(out, arr):
    """S4-E04 / S4I-007: j_r(0.2), j_r(0.4) (float64 and 40-digit) and monotonicity of j_r on 2001 points."""
    jl, jh = float(rd.j_r(Q_LO)), float(rd.j_r(Q_HI))
    jlm = -jm.evaluate_mp(-mp.mpf(READ_V), float(jart.N_of_x(Q_LO)))["I"]
    jhm = -jm.evaluate_mp(-mp.mpf(READ_V), float(jart.N_of_x(Q_HI)))["I"]
    x = np.linspace(0.0, 1.0, 2001)
    j = rd.j_r(x)
    arr["jr_x"] = x
    arr["jr_A"] = j
    out["j_r"] = dict(j_r_0p2_A=jl, j_r_0p4_A=jh, j_r_0p2_mp_A=mp.nstr(jlm, 25), j_r_0p4_mp_A=mp.nstr(jhm, 25),
                      rel_0p2_vs_mp=float(abs(mp.mpf(jl) - jlm) / jlm), rel_0p4_vs_mp=float(abs(mp.mpf(jh) - jhm) / jhm),
                      n_points=2001, n_nonincreasing_steps=int(np.count_nonzero(np.diff(j) <= 0.0)),
                      min_relative_step=float(np.min(np.diff(j) / j[1:])))


def zero_input(out):
    x = np.linspace(0.0, 1.0, 2001)
    I0 = dev.I_port(np.zeros_like(x), x)
    f0 = dev.f_port(np.zeros_like(x), x)
    out["zero_input"] = dict(n_points=2001, max_abs_I_A=float(np.max(np.abs(I0))), max_abs_f_per_s=float(np.max(np.abs(f0))),
                             exact_zero=bool(np.all(I0 == 0.0) and np.all(f0 == 0.0)))


def passivity(out):
    """S4-M15: min v*I over the (v, x) box [-2, 2] x [0, 1] (801 x 201)."""
    v = np.linspace(-2.0, 2.0, 801)
    x = np.linspace(0.0, 1.0, 201)
    VV, XX = np.meshgrid(v, x, indexing="ij")
    p = VV * dev.I_port(VV, XX)
    k = np.unravel_index(int(np.argmin(p)), p.shape)
    out["passivity_box"] = dict(grid="801 x 201 on [-2, 2] V x [0, 1]", min_vI_W=float(p[k]),
                                at=[float(v[k[0]]), float(x[k[1]])], n_negative=int(np.count_nonzero(p < 0.0)))


def node_accuracy(out):
    """S4-M01 (IMPLY side): 1e4 random states per IMPLY load; |g| and Newton vs 200-step bisection; mp reference on the
    20 largest disagreements (float64 determinacy band)."""
    rng = np.random.default_rng(4001)
    res = {}
    for R in LOADS:
        x1 = rng.random(10000)
        x2 = rng.random(10000)
        w, info = nd.solve(V_P, V_Q, R, x1, x2, return_info=True)
        wb, nb = nd.bisect_reference(V_P, V_Q, R, x1, x2, steps=200)
        dw = np.abs(w - wb)
        worst = np.argsort(dw)[-5:] if R in (R_SEL,) else np.argsort(dw)[-2:]
        mpc = []
        for k in worst:
            wm = nd.solve_mp(V_P, V_Q, R, x1[k], x2[k], w[k])
            mpc.append(dict(x=[float(x1[k]), float(x2[k])], newton_minus_mp_V=float(mp.mpf(w[k]) - wm),
                            bisect_minus_mp_V=float(mp.mpf(wb[k]) - wm)))
        res[str(int(R))] = dict(n_states=10000, max_abs_g_A=float(np.max(np.abs(info["g"]))),
                                max_newton_iterations=int(info["n_iter"].max()),
                                mean_newton_iterations=float(info["n_iter"].mean()),
                                n_bisection_safeguard_steps=int(info["n_bisect"].sum()),
                                max_abs_newton_minus_bisect200_V=float(dw.max()),
                                n_above_1em13_V=int(np.count_nonzero(dw > 1e-13)),
                                bisection_steps_used=int(nb), worst_vs_mp=mpc)
    out["S4-M01_imply"] = res


def bracket_test(out):
    """S4-M02 (IMPLY side): g(0) >= 0 >= g(max(V_P, V_Q)) on the 201 x 201 grid, every load."""
    XP, XQ = np.meshgrid(G201, G201, indexing="ij")
    NP, NQ = jart.N_of_x(XP.ravel()), jart.N_of_x(XQ.ravel())
    res = {}
    for R in LOADS:
        g0 = nd.residual(V_P, V_Q, R, NP, NQ, np.zeros(NP.size))
        g1 = nd.residual(V_P, V_Q, R, NP, NQ, np.full(NP.size, max(V_P, V_Q)))
        res[str(int(R))] = dict(n_states=int(NP.size), n_fail_lower=int(np.count_nonzero(g0 < 0.0)),
                                n_fail_upper=int(np.count_nonzero(g1 > 0.0)), min_g_lower_A=float(g0.min()),
                                max_g_upper_A=float(g1.max()))
    out["S4-M02_imply"] = res


def read_map_checks(out, arr, levels):
    """S4-M05 preimages; S4-M14 / S4I-067 largest read advance on [0, 1]; read-integration cross-checks."""
    pr = levels["preimages"]
    sel = {k: pr[k] for k in ("q_lo", "q_hi", "d_lo@0.1", "d_hi@0.1")}
    out["S4-M05"] = {k: dict(target=v["target"], preimage=v["preimage"], shift=v["shift"], roundtrip=v["roundtrip"],
                             tol10_change=v["tol10_change"]) for k, v in sel.items()}
    x = np.linspace(0.0, 1.0, 2001)
    s, d, info = rd.read_map(x)
    k = int(np.argmax(np.abs(d)))
    # local refinement of the maximum of |d| (golden section on the increment of a single read)
    from .traj import golden_max
    a, b = x[max(k - 1, 0)], x[min(k + 1, x.size - 1)]
    xm, dm = golden_max(lambda xx: float(np.abs(rd.read_increment([xx])[0][0])), a, b, n_iter=80)
    static = np.abs(dev.f_port(np.full(x.size, READ_V), x)) * READ_T
    ks = int(np.argmax(static))
    arr["read_x"] = x
    arr["read_increment"] = d
    # cross-checks: scalar integrations and the Euler estimate f(0.1, x) * 1 us
    sc = [float(rd.read_increment([xx])[0][0]) for xx in x[::100]]
    out["read_advance"] = dict(n_points=2001, max_abs_advance=float(np.abs(d).max()), at_x=float(x[k]),
                               refined_max_abs_advance=float(dm), refined_at_x=float(xm),
                               static_bound_max_f_times_1us=float(static.max()), static_bound_at_x=float(x[ks]),
                               vector_vs_scalar_max_abs_diff=float(np.max(np.abs(np.array(sc) - d[::100]))),
                               vector_vs_euler_max_rel_diff=float(np.max(np.abs(d - static * np.sign(d))[static > 0]
                                                                         / static[static > 0])),
                               read_nfev=info["nfev"])


def main():
    T = Timer()
    out, arr = {}, {}
    levels = lv.compute()
    timings = {}
    for fn, args in ((didv_grids, (out, arr)), (node_grid_uniqueness, (out, arr)), (node_states, (out, arr)),
                     (phase_grids, (out, arr, levels)), (nullcline_checks, (out, levels)), (thresholds, (out, arr)),
                     (zero_input, (out,)), (passivity, (out,)), (node_accuracy, (out,)), (bracket_test, (out,)),
                     (read_map_checks, (out, arr, levels))):
        t = time.perf_counter()
        fn(*args)
        timings[fn.__name__] = time.perf_counter() - t
        print(fn.__name__, f"{timings[fn.__name__]:.1f} s", flush=True)
    out["levels"] = levels
    out["timings_s"] = timings
    out["wall_s"] = T()
    np.savez_compressed(ARRAYS / "static_arrays.npz", **arr)
    write_json(ARRAYS / "static.json", out)
    print("static done", T(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
