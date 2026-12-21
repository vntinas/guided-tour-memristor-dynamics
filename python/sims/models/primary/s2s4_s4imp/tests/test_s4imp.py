"""Unit tests of the new code of unit s4imp (primary lineage).  Plain functions with ``assert``; run directly:

    cd PartII_sims/models/primary
    ../../tools/slot.sh --wait 240 -- python3 -B s2s4_s4imp/tests/test_s4imp.py

The gate-passed ``partii_models.circuits`` is imported here ONLY as a reference for the bit-identity of the residual
and for the 50-digit node root; the unit's production code never calls its brentq route.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from s2s4_s4imp import common as cm, device as dev, node as nd, reads as rd, traj as tj   # noqa: E402
from s2s4_s4imp.stage_agg import intersect, intersect_all, cut, sel_point                 # noqa: E402
from partii_models import circuits as C, jart                                            # noqa: E402

RNG = np.random.default_rng(7)


def test_a01_flags_explicit():
    assert cm.USE_EXPM1 is True and cm.OOR == "legacy_zero"
    md = cm.arith_record()
    assert md["use_expm1"] is True and md["oor"] == "legacy_zero" and md["mp_route_digits"] >= 40


def test_residual_bit_identical_to_gate_residual():
    net = C.imply(cm.V_P, cm.V_Q, 28000.0)
    for _ in range(40):
        x = RNG.random(2)
        w = RNG.uniform(0, 2)
        a = float(nd.residual(cm.V_P, cm.V_Q, 28000.0, jart.N_of_x(x[0]), jart.N_of_x(x[1]), w))
        b = C.node_residual(net, (x[0], x[1]), w, arith=C.A01_CIRCUIT)
        assert a == b, (a, b)


def test_node_newton_vs_mp_and_residual():
    for R in (25000.0, 28000.0, 35000.0):
        xs = np.r_[RNG.random((40, 2)), [[0, 0], [0, 1], [1, 0], [1, 1], [0.1, 0.1], [0.8, 0.8]]]
        w, info = nd.solve(cm.V_P, cm.V_Q, R, xs[:, 0], xs[:, 1], return_info=True)
        assert np.max(np.abs(info["g"])) <= 1e-15
        for k in range(0, xs.shape[0], 5):
            wm = C.solve_node_mp(C.imply(cm.V_P, cm.V_Q, R), (xs[k, 0], xs[k, 1]))
            assert abs(float(mp.mpf(w[k]) - wm)) <= 1e-12, (R, xs[k], float(mp.mpf(w[k]) - wm))


def test_scalar_node_equals_vector_node():
    S = nd.ScalarNode(cm.V_P, cm.V_Q, 28000.0)
    for _ in range(30):
        x = RNG.random(2)
        ws, g = S(x[0], x[1])
        wv = float(nd.solve(cm.V_P, cm.V_Q, 28000.0, x[0], x[1])[0])
        assert abs(ws - wv) <= 5e-13 and abs(g) <= 1e-15


def test_analytic_didv_vs_mp():
    worst = 0.0
    for V in (-2.0, -1.2, -0.94, -0.5, -0.1, -1e-3, 0.0, 1e-3, 0.1, 0.3, 0.9, 1.5, 2.0):
        for x in (0.0, 0.1, 0.3, 0.61, 0.8, 1.0):
            N = float(jart.N_of_x(x))
            a = dev.dIJ_dV(V, N)
            r = dev.dIJ_dV_mp_reference(V, N, direction=(1 if V == 0.0 else 0))
            worst = max(worst, abs(a - float(r)) / abs(float(r)))
    assert worst < 1e-10, worst


def test_zero_input_exact():
    x = np.linspace(0, 1, 501)
    assert np.all(dev.I_port(np.zeros_like(x), x) == 0.0)
    assert np.all(dev.f_port(np.zeros_like(x), x) == 0.0)


def test_read_roundtrip_and_vectorisation():
    y = np.array([0.08, 0.12, 0.2, 0.4, 0.79, 0.83])
    pre, sh, rt = rd.preimage(y)
    assert np.max(np.abs(rt)) <= 1e-15
    assert np.all(sh < 0) and np.all(np.abs(sh) < 2e-13)
    x = np.linspace(0, 1, 41)
    dv, _ = rd.read_increment(x)
    ds = np.array([rd.read_increment([a])[0][0] for a in x])
    # vectorised (RMS error norm over components) vs scalar integrations: agree to well below the read rtol 1e-13
    m0 = np.abs(ds) > 0
    assert np.max(np.abs(dv[m0] - ds[m0]) / np.abs(ds[m0])) < 1e-11
    assert np.all(dv[~m0] == ds[~m0])
    eul = dev.f_port(np.full(x.size, cm.READ_V), x) * cm.READ_T
    m = np.abs(eul) > 0
    assert np.max(np.abs(dv[m] - eul[m]) / np.abs(eul[m])) < 1e-10


def test_classification_truth_table_and_edges():
    # nominal successes
    assert rd.classify_direct(0.1, 0.45, 0.1, 0, 0) == 0          # 00 -> Q = 1
    assert rd.classify_direct(0.1, 0.85, 0.1, 0, 1) == 0          # 01 -> Q = 1
    assert rd.classify_direct(0.8, 0.15, 0.8, 1, 0) == 0          # 10 -> Q stays 0
    assert rd.classify_direct(0.8, 0.85, 0.8, 1, 1) == 0          # 11 -> Q = 1
    # boundaries inclusive
    assert rd.classify_direct(0.1, 0.4, 0.1, 0, 0) == 0
    assert rd.classify_direct(0.8, 0.2, 0.8, 1, 0) == 0
    assert rd.classify_direct(0.12, 0.45, 0.1, 0, 0) == 0         # drift exactly 0.02 (float sum) passes
    # failures
    assert rd.classify_direct(0.1, 0.3, 0.1, 0, 0) == 2           # ambiguous
    assert rd.classify_direct(0.8, 0.45, 0.8, 1, 0) == 1          # wrong output
    assert rd.classify_direct(0.13, 0.45, 0.1, 0, 0) == 3         # drift > 0.02
    assert rd.classify_direct(0.45, 0.45, 0.45, 0, 0) == 3        # P bit lost
    assert [rd.expected_output(p, q) for p, q in ((0, 0), (0, 1), (1, 0), (1, 1))] == [1, 1, 0, 1]


def test_grids():
    g = cm.duration_grid_943()
    assert g.size == 943 and g[0] == 0.0 and abs(g[-1] - 1e-3) < 1e-18
    s = cm.scan_grid()
    assert np.all(np.isin(g, s)) and s.size >= 2000 + 461
    assert len(cm.all_cases()) == 132


def test_interval_algebra():
    assert intersect([[0, 2]], [[1, 3]]) == [[1, 2]]
    assert intersect([[0, 1]], [[2, 3]]) == []
    u = 1e-4                                   # intersect_all starts from [0, T_max = 1 ms]
    assert intersect_all([[[0, 5 * u]], [[1 * u, 4 * u]], [[2 * u, 6 * u]]]) == [[2 * u, 4 * u]]
    assert intersect_all([[[0, 2 * u]], [[3 * u, 4 * u]]]) == []
    assert cut([[1, 3]], None)[0] == [[1, 3]]
    assert cut([[1, 3]], 0.0)[0] == []
    assert cut([[1, 3]], 2.0)[0] == [[1, 2.0]]
    assert sel_point([0.0, 4.0]) == 2.0 and abs(sel_point([1.0, 4.0]) - 2.0) < 1e-15


def test_rtn1_regression_and_restart_continuity():
    """Within-lineage regression against data/gates/node/primary/rt_n1.json (Radau): t_00 and the nullcline crossing
    agree to T5 (1e-6 relative); the dense output is continuous at the restart point."""
    import json
    g = json.load(open(cm.ROOT / "data" / "gates" / "node" / "primary" / "rt_n1.json"))["gate_quantities"]
    pre = float(rd.preimage([0.4])[0][0])
    xs = g["x_Q_star"]
    r = tj.integrate(28000.0, (0.1, 0.1), levels_Q={"Rinv0.4": pre, "xQstar": xs}, levels_P={}, t_end=2e-4)
    t00 = r["events"]["xQ:Rinv0.4"]["t"][0]
    tn = r["events"]["xQ:xQstar"]["t"][0]
    assert abs(t00 - g["t_xQ_reaches_preimage_s"]) / g["t_xQ_reaches_preimage_s"] < 1e-6, t00
    assert abs(tn - g["t_xQ_crosses_nullcline_s"]) / g["t_xQ_crosses_nullcline_s"] < 1e-6, tn
    assert r["n_segments"] == 2
    s_e = math.log(r["restart"]["t_restart_s"])
    a = r["sol"].segs[0][2](s_e)
    b = r["sol"].segs[1][2](s_e)
    assert np.max(np.abs(a - b)) < 1e-14
    assert abs(float(a[1]) - xs) < 1e-12


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    n_fail = 0
    t0 = time.perf_counter()
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}", flush=True)
        except Exception:
            n_fail += 1
            print(f"FAIL {t.__name__}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - n_fail}/{len(tests)} passed in {time.perf_counter() - t0:.1f} s", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
