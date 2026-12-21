"""Unit tests of the new code of unit s2a (primary lineage).  pytest is not installed: plain functions + runner.

Run (through the slot limiter, from PartII_sims/):
    tools/slot.sh --wait 240 -- env PYTHONPATH=models/primary python3 -B \
        models/primary/s2s4_s2a/tests/test_s2a.py

Oracles: closed forms, 50-digit mpmath references (A01.2 / A02.1), and known integrals / ODE solutions.  No value of the
original pipeline is used.
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))          # models/primary

import mpmath as mp  # noqa: E402

from s2s4_s2a import cells, common, dae_bdf, deriv, mpref, quad, roots, traj  # noqa: E402
from partii_models import jart, mosfet, t1r_mpref  # noqa: E402

UE, OOR = common.USE_EXPM1, common.OOR


# ------------------------------------------------------------------ deriv (A02.1: 50-digit reference)
def test_dIJ_vs_mp_diff():
    rng = np.random.default_rng(1)
    worst_V = worst_L = 0.0
    pts = [(-1.2, 0.008), (-0.7, 0.05), (-0.1, 19.99), (-1e-3, 1.0), (1e-3, 1.0), (0.1, 0.008), (0.7, 20.0),
           (1.2, 3.0), (0.0098, 0.008)]
    for _ in range(30):
        V = float(rng.uniform(-1.2, 1.2))
        if abs(V) < 1e-4:
            continue
        N = float(0.008 * 2500 ** rng.uniform(0, 1))
        pts.append((V, N))
    for V, N in pts:
        a = deriv.dIJ_scalar(V, N)
        rv, rl = float(mpref.dIdV_mp(V, N)), float(mpref.dIdL_mp(V, N))
        worst_V = max(worst_V, abs(a[0] - rv) / abs(rv))
        worst_L = max(worst_L, abs(a[1] - rl) / max(abs(rl), 1e-300))
    assert worst_V < 1e-12 and worst_L < 1e-12, (worst_V, worst_L)


def test_dIJ_vector_equals_scalar():
    V = np.linspace(-1.2, 1.2, 97)
    N = 0.008 * 2500 ** np.linspace(0, 1, 97)
    dv, dl = deriv.dIJ(V, N)
    for k in range(V.size):
        s = deriv.dIJ_scalar(float(V[k]), float(N[k]))
        assert abs(s[0] - dv[k]) <= 1e-13 * abs(s[0]) and abs(s[1] - dl[k]) <= 1e-13 * max(abs(s[1]), 1e-300)


def test_port_slopes_sign_and_mp():
    # di/dv > 0 (passive, increasing) and di/dx > 0 for v>0 (SET side) at a few states
    for vm in (0.05, 0.3, 0.7):
        for x in (0.0, 0.3, 0.9, 1.0):
            iv, ix = deriv.port_slopes_scalar(vm, float(jart.N_of_x(x)))
            assert iv > 0 and ix > 0
            r = float(mpref.di_dx_mp(vm, x)) if 0 < x < 1 else None
            if r is not None:
                assert abs(ix - r) <= 1e-10 * abs(r), (vm, x, ix, r)


# ------------------------------------------------------------------ roots
def test_chandrupatla_cubic():
    r = roots.chandrupatla(lambda x: x ** 3 - 2 * x - 5, 2.0, 3.0)
    assert abs(r.x - 2.0945514815423265) < 4e-16 and r.converged


def test_newton_chandrupatla_exp():
    # increasing residual with a steep exponential: root of exp(30 s) - 1 - 50 s = 0 on [0.01, 1]
    F = lambda s: (math.exp(30 * s) - 1 - 50 * s, 30 * math.exp(30 * s) - 50)  # noqa: E731
    r = roots.newton_chandrupatla(F, 0.01, 1.0)
    with mp.workdps(40):
        ref = float(mp.findroot(lambda s: mp.exp(30 * s) - 1 - 50 * s, 0.07))
    assert abs(r.x - ref) <= 4e-16 * abs(ref), (r.x, ref)
    assert r.n_safeguard >= 0


def test_golden_section():
    x, fx, _ = roots.golden_section_max(lambda x: -(x - 0.3) ** 2, 0.0, 1.0, xtol=1e-10)
    assert abs(x - 0.3) < 1e-7


# ------------------------------------------------------------------ quadrature
def test_tanh_sinh_known():
    r = quad.tanh_sinh(np.exp, 0.0, 1.0, rtol=1e-14)
    assert abs(r.value - (math.e - 1)) < 1e-15 and r.converged
    r = quad.tanh_sinh(lambda x: 1.0 / (1.0 + x * x), 0.0, 1.0, rtol=1e-14)
    assert abs(r.value - math.pi / 4) < 1e-15
    r = quad.tanh_sinh(lambda x: np.sqrt(x), 0.0, 1.0, rtol=1e-13)        # endpoint singular derivative
    assert abs(r.value - 2.0 / 3.0) < 1e-14


# ------------------------------------------------------------------ cells: KCL against the 50-digit exact root
def test_cells_vs_exact_root():
    worst_s = 0.0
    for kind, ctrl in (("R", 5000.0), ("T", 0.6), ("T", 0.5), ("T", 0.8)):
        for x in (0.0, 0.1, 0.37, 0.5, 0.9, 1.0):
            c = cells.Cell(kind, Rs=ctrl if kind == "R" else common.RS_NOM, Vg=ctrl if kind == "T" else common.VG_NOM)
            p = cells.op_point(c, x, use_expm1=UE, oor=OOR)
            if kind == "R":
                ex = t1r_mpref.solve_exact_resistor(c.U, c.Rs, x, p.vm)
            else:
                ex = t1r_mpref.solve_exact_t1r(c.U, c.Vg, x, p.vm)
            worst_s = max(worst_s, abs(p.vm - float(ex["s"])))
            assert abs(p.residual_A) < 1e-16, (kind, x, p.residual_A)
    assert worst_s < 1e-13, worst_s


def test_flag_required():
    try:
        cells.op_point(cells.Cell("R"), 0.5, use_expm1=1, oor=OOR)       # not a bool
    except TypeError:
        return
    raise AssertionError("non-bool use_expm1 accepted")


# ------------------------------------------------------------------ traj
def test_bdf_trajectory_logistic_and_crossings():
    g = lambda x: 50.0 * x * (1.0 - x)  # noqa: E731   x(t) = 1/(1 + 9 exp(-50 t)) from 0.1
    sol, info = traj.bdf_trajectory(g, 0.1, 0.5, rtol=1e-12, atol=1e-14)
    ct = traj.crossing_times(sol, (0.3, 0.9))
    for z in (0.3, 0.9):
        t_ex = math.log(9 * z / (1 - z)) / 50.0
        assert abs(ct[f"{z}"]["t"] - t_ex) <= 1e-9 * t_ex, (z, ct[f"{z}"]["t"], t_ex)
    q = traj.flight_time_quad(lambda x: 50.0 * x * (1.0 - x), 0.1, 0.9, rtol=1e-13)
    assert abs(q["value"] - math.log(81) / 50) < 1e-15
    fb = traj.flight_time_bdf(g, 0.1, 0.9, rtol=1e-12, atol=1e-16)
    assert abs(fb["t_total"] - math.log(81) / 50) <= 1e-10 * math.log(81) / 50


# ------------------------------------------------------------------ DAE BDF
def test_dae_bdf_linear():
    # x' = -v, 0 = v - 2 x  ->  x = exp(-2 t)
    F = lambda t, y: np.array([-y[1], y[1] - 2 * y[0]])  # noqa: E731
    J = lambda t, y: np.array([[0.0, -1.0], [-2.0, 1.0]])  # noqa: E731
    r = dae_bdf.integrate(F, J, 0.0, [1.0, 2.0], [-2.0, -4.0], 3.0, n_diff=1, rtol=1e-10, atol=1e-13,
                          first_step=1e-6)
    assert abs(r.y[-1, 0] - math.exp(-6.0)) < 1e-9
    assert abs(r.sol(1.234)[0] - math.exp(-2.468)) < 1e-8


def test_dae_bdf_nonlinear():
    # x' = v, 0 = v - x^2 (x(0)=0.5)  ->  x = 0.5/(1 - 0.5 t) on [0, 1]
    F = lambda t, y: np.array([y[1], y[1] - y[0] ** 2])  # noqa: E731
    J = lambda t, y: np.array([[0.0, 1.0], [-2 * y[0], 1.0]])  # noqa: E731
    r = dae_bdf.integrate(F, J, 0.0, [0.5, 0.25], [0.25, 0.25], 1.0, n_diff=1, rtol=1e-11, atol=1e-14,
                          first_step=1e-6)
    assert abs(r.y[-1, 0] - 1.0) < 1e-8, r.y[-1, 0]


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    out = {}
    n_fail = 0
    for t in TESTS:
        t0 = time.perf_counter()
        try:
            t()
            out[t.__name__] = dict(ok=True, wall_s=time.perf_counter() - t0)
            print("PASS", t.__name__)
        except Exception:
            n_fail += 1
            out[t.__name__] = dict(ok=False, error=traceback.format_exc(limit=3))
            print("FAIL", t.__name__)
            traceback.print_exc()
    common.write_json(common.LOGS / "unit_tests.json", dict(n_tests=len(TESTS), n_failed=n_fail, tests=out))
    sys.exit(1 if n_fail else 0)
