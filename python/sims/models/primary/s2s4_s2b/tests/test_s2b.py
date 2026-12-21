"""Unit tests of the new code of unit s2b (primary).  Run: python3 -B -m s2s4_s2b.tests.test_s2b (PYTHONPATH=models/primary).

Writes logs/s2s4/s2b_primary/tests.json with one record per test (name, pass, numbers).
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np

from s2s4_s2b import common, devderiv, odes, opsolve, quad, settle
from partii_models import circuits_t1r, jart

RESULTS = []


def check(name, cond, **nums):
    RESULTS.append(dict(name=name, passed=bool(cond), **nums))
    if not cond:
        raise AssertionError(f"{name}: {nums}")


def test_a01_flags():
    check("a01_flags", common.USE_EXPM1 is True and common.OOR == "legacy_zero",
          use_expm1=common.USE_EXPM1, oor=common.OOR)


def test_dIdV_vs_mp():
    V = [-1.9, -1.2, -0.7, -0.31, -0.05, -1e-4, 0.0, 1e-4, 0.1, 0.45, 1.0, 1.9]
    N = [0.008, 0.03, 0.4, 2.0, 19.99, 0.1, 0.5, 0.008, 20.0, 1.3, 0.05, 7.0]
    r = devderiv.mp_check(V, N)
    check("dIdV_vs_mp50", r["max_rel"] <= 1e-12, max_rel=r["max_rel"], n=r["n_points"])


def test_scalar_vs_vector_slope():
    V = np.linspace(-1.9, 1.9, 97)
    mx = 0.0
    for x in np.linspace(0, 1, 21):
        N = float(jart.N_of_x(x))
        a = np.array([devderiv.dIJ_dV_scalar(float(v), N) for v in V])
        b = devderiv.dIJ_dV(V, N)
        mx = max(mx, float(np.max(np.abs(a - b) / np.abs(b))))
    check("slope_scalar_vs_vector", mx <= 1e-13, max_rel=mx)


def test_opsolve_vs_gate_solver():
    worst_dv, worst_R = 0.0, 0.0
    for c in (opsolve.Circuit("R", Rs=5000.0), opsolve.Circuit("R", Rs=5e4), opsolve.Circuit("T", vg=0.6),
              opsolve.Circuit("T", vg=1.0), opsolve.Circuit("T", vg=0.6, K=0.25 * common.K0)):
        xs = np.linspace(0, 1, 26)
        p = opsolve.profile(c, xs)
        worst_R = max(worst_R, float(np.max(np.abs(p["R"]))))
        for i, x in enumerate(xs):
            g = (circuits_t1r.resistor_operating_point(c.U, c.Rs, float(x), use_expm1=True, oor="legacy_zero")
                 if c.kind == "R" else
                 circuits_t1r.t1r_operating_point(c.U, c.vg, float(x), use_expm1=True, oor="legacy_zero", K=c.K))
            worst_dv = max(worst_dv, abs(g.vm_V - p["vm"][i]))
    check("opsolve_vs_circuits_t1r", worst_dv <= 1e-12 and worst_R <= 1e-15, max_abs_dvm=worst_dv, max_abs_R=worst_R)


def test_scalar_flow_matches_vector():
    c = opsolve.Circuit("T", vg=0.8)
    fl = opsolve.ScalarFlow(c)
    xs = np.linspace(0.1, 0.99, 200)
    a = np.array([fl(x) for x in xs])
    b = opsolve.profile(c, xs)["F"]
    rel = float(np.max(np.abs(a - b) / b))
    check("scalar_flow_vs_vector", rel <= 1e-10, max_rel=rel)


def test_cutoff_exact():
    c = opsolve.Circuit("T", vg=0.22)
    p = opsolve.profile(c, np.linspace(0, 1, 101))
    ok = np.all(p["vm"] == 0.0) and np.all(p["F"] == 0.0) and np.all(p["I"] == 0.0)
    check("cutoff_exact_zeros", ok)


def test_clock_grid():
    g = settle.clock_grid(4001)
    ok = (g.size == 4001 and g[0] == 0.1 and abs(g[3000] - 0.99) < 1e-15 and abs(g[-1] - (1 - 1e-9)) < 1e-18
          and np.all(np.diff(g) > 0))
    check("clock_grid_4001", ok, n=int(g.size), last=float(g[-1]))


def test_ts_fixed_tiny_interval():
    import mpmath as mp
    mp.mp.dps = 30
    a, b = 0.268, 0.268 + 1.0 / 75000
    g = lambda x: quad._inv_abs_f_x(x, 0.45)  # noqa: E731
    ref = mp.quad(lambda t: mp.mpf(float(g(np.array([float(t)]))[0])), [mp.mpf(a), mp.mpf(b)])
    I, _ = quad.ts_fixed(g, [a], [b], level=3)
    rel = float(abs((I[0] - ref) / ref))
    check("ts_fixed_vs_mp_tiny_interval", rel <= 1e-14, rel=rel)


def test_ts_polynomial_and_coordinates():
    # exactness on a smooth analytic integrand: int_0^1 exp(x) dx
    r = quad.ts_panels(lambda x, sl: np.exp(x), np.linspace(0, 1, 9)[None, :])
    e1 = abs(float(r["value"][0]) - (math.e - 1)) / (math.e - 1)
    tx = quad.flight_x(0.7, 0.1, 0.9)["value"]
    tN = quad.flight_N(0.7, 0.1, 0.9)["value"]
    ts = quad.flight_s(0.7, 0.1, 0.9)["value"]
    rel = float(max(abs(tx - tN), abs(tx - ts)) / tx)
    check("tanh_sinh_exp_and_coordinate_invariance", e1 <= 1e-15 and rel <= 1e-12, exp_rel=e1, x_N_s_rel=rel)


def test_dtdx_analytic():
    r = odes.dtdx(lambda x: x, 0.1, 0.9)
    ex = math.log(9.0)
    rel = abs(r["t"] - ex) / ex
    check("dtdx_vs_analytic_log", rel <= 1e-10, rel=rel)


def test_crossing_logistic():
    F = lambda x: 50.0 * x * (1 - x)  # noqa: E731
    r = odes.crossing_times(F, 0.1, [0.5, 0.9])
    ex = [math.log((z / (1 - z)) / (0.1 / 0.9)) / 50.0 for z in (0.5, 0.9)]
    rel = max(abs(a - b) / b for a, b in zip(r["times"], ex))
    check("crossing_times_logistic", rel <= 1e-9, rel=rel, rtol_used=r["rtol_used"])


def test_increment_constant():
    r = odes.increment(lambda x: 1e-3, 0.5, 0.01, fractions=np.linspace(0, 1, 11))
    err = float(np.max(np.abs(r["delta"] - 1e-3 * 0.01 * np.linspace(0, 1, 11))))
    check("increment_constant_rate", err <= 1e-18, max_abs_err=err)


def test_crossing_vs_quadrature_iso():
    fl = opsolve.ScalarFlow(opsolve.Circuit("iso", U=0.7))
    r = odes.crossing_times(fl, 0.1, [0.9])
    q = quad.flight_x(0.7, 0.1, 0.9)["value"]
    rel = abs(r["times"][0] - q) / q
    check("bdf_event_vs_tanh_sinh_0p7V", rel <= 1e-8, rel=rel)


def test_settling_state_definition():
    c = opsolve.Circuit("R", Rs=5000.0)
    g = settle.clock_grid(4001)
    F = opsolve.profile(c, g)["F"]
    rec = settle.settling_states(c, g, F, [1e-3])[0]
    Fx = opsolve.profile(c, np.array([rec["x_s"], rec["x_s"] - 1e-6]))["F"]
    ok = abs(Fx[0] / 1e-3 - 1) <= 1e-9 and Fx[1] > 1e-3
    check("settling_state_root", ok, F_over_eps_minus_1=float(Fx[0] / 1e-3 - 1))


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    n_fail = 0
    t0 = time.perf_counter()
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            n_fail += 1
            RESULTS.append(dict(name=t.__name__, passed=False, error=traceback.format_exc()))
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    common.write_json(common.LOG_DIR / "tests.json", dict(n_tests=len(tests), n_failed=n_fail, results=RESULTS,
                                                         wall_s=time.perf_counter() - t0))
    print(f"{len(tests) - n_fail}/{len(tests)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
