"""Unit tests of the new code of unit s4crs (primary lineage).

Run from models/primary through the slot limiter:
    ../../tools/slot.sh --wait 240 -- python3 -B -m s2s4_s4crs.tests.test_s4crs
Writes a JSON report to logs/s2s4/s4crs_primary/unit_tests.json and exits 1 on any failure.
"""
from __future__ import annotations

import math
import sys
import time
import traceback

import mpmath as mp
import numpy as np

from s2s4_s4crs.common import jart, gate_circuits, LOG_DIR, dump_json, decode_state, decode_current, in_on_box
from s2s4_s4crs import node, devlaw, crs_ode, analysis

RESULTS = []


def check(name, cond, **info):
    RESULTS.append(dict(test=name, ok=bool(cond), **info))
    if not cond:
        print("FAIL", name, info)


def test_residual_bit_identical():
    rng = np.random.default_rng(1)
    n_bad = 0
    for U in (2.0, -2.0, 0.1, 1.2, -0.1):
        for _ in range(50):
            xa, xb = rng.random(), rng.random()
            w = rng.uniform(min(0, U), max(0, U))
            g1 = gate_circuits.node_residual(gate_circuits.crs(U), (xa, xb), w, arith=gate_circuits.A01_CIRCUIT)
            g2 = float(node.residual(U, np.atleast_1d(jart.N_of_x(xa)), np.atleast_1d(jart.N_of_x(xb)),
                                     np.array([w]))[0])
            n_bad += int(g1 != g2)
    check("residual bit-identical to gate-passed circuits.node_residual", n_bad == 0, n_mismatch=n_bad)


def test_node_solve():
    rng = np.random.default_rng(2)
    worst_g, worst_mp, mism = 0.0, 0.0, 0
    for U in (2.0, -2.0, 0.1, 1.2):
        xa, xb = rng.random(200), rng.random(200)
        w, g = node.solve(U, xa, xb)
        worst_g = max(worst_g, float(np.max(np.abs(g))))
        ws = np.array([node.solve(U, float(a), float(b))[0] for a, b in zip(xa[:40], xb[:40])])
        mism += int(np.sum(ws != w[:40]))
        for k in range(5):
            worst_mp = max(worst_mp, abs(w[k] - float(node.solve_mp(U, float(xa[k]), float(xb[k])))))
        assert np.all((w >= min(0, U)) & (w <= max(0, U)))
    check("node |g| <= 1e-15 A", worst_g <= 1e-15, max_abs_g=worst_g)
    check("node vector == scalar (bitwise)", mism == 0, n_mismatch=mism)
    check("node within float64 band of the 40-digit root (<= 1e-12 V)", worst_mp <= 1e-12, max_abs_dw=worst_mp)
    w0, g0 = node.solve(0.0, 0.3, 0.6)
    check("U = 0 gives w = 0 exactly", w0 == 0.0 and g0 == 0.0)
    check("bisection reference agrees", abs(node.bisection_reference(2.0, 0.1, 0.8) - node.solve(2.0, 0.1, 0.8)[0]) < 1e-12)
    check("single sign change (0.1,0.8) U=2", node.sign_changes(2.0, 0.1, 0.8) == 1)


def test_dIdv():
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(60):
        v, x = rng.uniform(-2, 2), rng.uniform(0, 1)
        if abs(v) < 1e-3:
            continue
        a = devlaw.port_dIdv(v, x)
        r = devlaw.dIdv_mp_reference(v, x)
        worst = max(worst, float(abs((a - r) / r)))
    check("analytic dI/dv vs 50-digit mp.diff (rel <= 1e-10)", worst <= 1e-10, max_rel=worst)
    for x in (0.0, 0.5, 1.0):
        l = devlaw.port_dIdv(0.0, x)
        r = devlaw.port_dIdv(0.0, x, branch_at_zero="neg")
        rl = devlaw.dIdv_mp_reference(0.0, x, side=-1)
        rr = devlaw.dIdv_mp_reference(0.0, x, side=+1)
        check(f"one-sided dI/dv at v=0, x={x}", abs((l - rl) / rl) < 1e-10 and abs((r - rr) / rr) < 1e-10,
              left=float(l), right=float(r))
    # derivative of the residual is negative
    g, dg = node.residual_and_slope(2.0, np.atleast_1d(jart.N_of_x(0.1)), np.atleast_1d(jart.N_of_x(0.8)),
                                    np.array([0.5]))
    check("dg/dw < 0", dg[0] < 0, dg=float(dg[0]))


def test_ridders():
    r = crs_ode.ridders(lambda z: z ** 3 - 2.0, 0.0, 2.0, -2.0, 6.0, xtol=1e-15)
    check("ridders cube root of 2", abs(r - 2 ** (1 / 3)) < 1e-14, root=r)


def test_weak_read_and_hold():
    r = crs_ode.weak_read((0.1, 0.8))
    b = crs_ode.weak_read_bdf_increment((0.1, 0.8))
    rel = abs(r["increment"][0] - b["increment"][0]) / abs(r["increment"][0])
    check("weak read increment DOP853 vs BDF (rel <= 1e-6)", rel <= 1e-6, rel=rel, inc=r["increment"])
    check("weak read increment positive and tiny for bit 0 (A)", 0 < r["increment"][0] < 1e-12)
    h = crs_ode.zero_input_hold((0.3, 0.6), duration=1e-4)
    check("zero-input hold is an identity", h["max_abs_change"] == 0.0, change=h["max_abs_change"])


def test_short_integration():
    a = crs_ode.integrate_crs_bdf(2.0, (0.1, 0.8), 2e-13, rtol=1e-12, atol=1e-17)
    b = crs_ode.integrate_crs_bdf(2.0, (0.1, 0.8), 2e-13, rtol=1e-13, atol=1e-18)
    ta, tb = a["crossings"]["A@0.5"]["t"], b["crossings"]["A@0.5"]["t"]
    check("short W+0 run: one A@0.5 crossing each", len(ta) == 1 and len(tb) == 1)
    rel = abs(ta[0] - tb[0]) / tb[0]
    check("short W+0 run: tol/10 change of t(x_A=0.5) <= 1e-8", rel <= 1e-8, rel=rel)
    check("short W+0 run: x_A monotone increasing", bool(np.all(np.diff(a["y"][0]) >= 0)))
    xd = a["dense"](np.array([a["t"][5]]))[:, 0]
    check("dense output reproduces an accepted state", float(np.max(np.abs(xd - a["y"][:, 5]))) < 1e-14)
    s, arr = analysis.segment_summary(a)
    check("segment summary: KCL residual <= 1e-15 A", s["max_abs_kcl_accepted_A"] <= 1e-15)
    check("segment summary: power balance tiny", s["max_abs_power_balance_W"] <= 1e-15,
          pb=s["max_abs_power_balance_W"])


def test_decoders_and_bins():
    check("decode bit0", decode_state(0.1, 0.8) == 0)
    check("decode bit1", decode_state(0.8, 0.1) == 1)
    check("decode none", decode_state(0.5, 0.5) is None and decode_state(0.3, 0.8) is None)
    check("decode current", decode_current(1e-4) == 0 and decode_current(9.9e-5) == 1)
    check("on box", in_on_box(0.8, 0.8) and not in_on_box(0.69, 0.8))
    fp = {"A": dict(direction=1.0, levels={f"{l:.1f}": dict(first_event_t=(None if l == 0.1 else l), start_on_level=(l == 0.1),
                                                            first_t_with_start_convention=(0.0 if l == 0.1 else l),
                                                            first_t_with_near_start_convention=(0.0 if l == 0.1 else l))
                                           for l in [0.1 * k for k in range(1, 10)]}),
          "B": dict(direction=-1.0, levels={f"{l:.1f}": dict(first_event_t=(1.0 - l), start_on_level=False,
                                                             first_t_with_start_convention=(1.0 - l),
                                                             first_t_with_near_start_convention=(1.0 - l))
                                            for l in [0.1 * k for k in range(1, 10)]})}
    bc = analysis.bin_transits(fp, True)
    be = analysis.bin_transits(fp, False)
    check("bins with start convention: 8 A bins", bc["A"]["n_bins"] == 8)
    check("bins event-only: 7 A bins", be["A"]["n_bins"] == 7)
    check("B bins decreasing direction labels", bc["B"]["bins"][0]["bin"] == "0.2->0.1")


def main():
    t0 = time.perf_counter()
    for fn in (test_residual_bit_identical, test_node_solve, test_dIdv, test_ridders, test_weak_read_and_hold,
               test_short_integration, test_decoders_and_bins):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            RESULTS.append(dict(test=fn.__name__, ok=False, error=repr(exc), tb=traceback.format_exc()))
            print("ERROR", fn.__name__, exc)
    n_fail = sum(1 for r in RESULTS if not r["ok"])
    rep = dict(n_tests=len(RESULTS), n_failed=n_fail, wall_time_s=time.perf_counter() - t0, results=RESULTS)
    dump_json(LOG_DIR / "unit_tests.json", rep)
    print(f"{len(RESULTS)} checks, {n_fail} failed, {rep['wall_time_s']:.1f} s")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
