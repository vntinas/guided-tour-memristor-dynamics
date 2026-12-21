"""Unit tests of the new code of unit s3 (primary lineage).

Run from models/primary through the slot limiter:
    tools/slot.sh --wait 240 -- python3 -B s2s4_s3/tests/test_s3_core.py
Plain-assert tests (no pytest dependency); exit 1 on the first failure, results written to
data/s2s4/s3/primary/checkpoints/unit_tests.json.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))           # models/primary

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

from s2s4_s3 import controllers, core, flows, mpref, validity  # noqa: E402
from partii_models import circuits_t1r, jart, mosfet  # noqa: E402

OUT = HERE.parents[4] / "data" / "s2s4" / "s3" / "primary" / "checkpoints" / "unit_tests.json"
RESULTS: dict = {}


def check(name):
    def deco(fn):
        def run():
            t0 = time.perf_counter()
            try:
                info = fn() or {}
                RESULTS[name] = dict(passed=True, wall_s=time.perf_counter() - t0, **info)
            except Exception:  # noqa: BLE001
                RESULTS[name] = dict(passed=False, wall_s=time.perf_counter() - t0, error=traceback.format_exc())
        run.__name__ = name
        TESTS.append(run)
        return fn
    return deco


TESTS: list = []


@check("a01_flags_explicit")
def _():
    assert core.USE_EXPM1 is True and core.OOR == "legacy_zero"
    rec = core.arithmetic_record()
    assert rec["use_expm1"] is True and rec["oor"] == "legacy_zero"
    return dict(record=rec)


@check("current_value_is_gate_passed_value")
def _():
    v = np.array([0.05, 0.3, 0.6, -0.4])
    x = np.array([0.1, 0.35, 0.6, 0.5])
    I, _, _ = core.cell_current_partials(v, x)
    ref = jart.i_m(v, x, use_expm1=True)
    assert np.array_equal(I, ref), (I, ref)


@check("A02.1_native_partials_vs_mp50")
def _():
    worst = 0.0
    for V in (-1.1, -0.7, -0.55, -0.3, -0.15, -0.02, 0.02, 0.2, 0.6, 1.0):
        for N in (0.009, 0.04, 0.3, 1.0, 5.0, 19.0):
            I, dV, dL = core.native_current_partials(V, N)
            mdV, mdL = mpref.native_partials_mp(V, N)
            worst = max(worst, float(abs(dV / mdV - 1)), float(abs(dL / mdL - 1)))
    assert worst <= 1e-10, worst
    return dict(worst_rel=worst, tol=1e-10)


@check("A02.1_rate_partials_gprime_hprime_vs_mp50")
def _():
    rows = []
    worst = dict(fv=0.0, fx=0.0, gprime=0.0, hprime=0.0, Iv=0.0, Ix=0.0)
    for (U, Vg, x) in [(0.7, 0.6, 0.06), (0.7, 0.6, 0.2), (0.7, 0.6, 0.35), (0.7, 0.6, 0.5), (0.7, 0.5, 0.3),
                       (0.2, 0.6, 0.06), (0.2, 0.6, 0.35), (0.2, 0.6, 0.5), (0.4, 0.6, 0.4)]:
        gv, gp, op = core.g_and_gprime(U, Vg, x)
        f0, fv, fx = core.rate_partials(op.vm, op.x)
        hp = float(op.Ix * op.Td / (op.Iv + op.Td))
        ref = mpref.partials_mp(U, Vg, x, float(op.d))

        def rel(a, b):
            b = float(b)
            if b == 0.0:                     # saturated channel: T_d = 0 and h' = 0 exactly (both codes)
                return abs(float(a))
            return abs(float(a) / b - 1)
        e = dict(fv=rel(fv[0], ref["fv"]), fx=rel(fx[0], ref["fx"]), gprime=rel(gp, ref["gprime"]),
                 hprime=rel(hp, ref["hprime"]), Iv=rel(op.Iv, ref["Iv"]), Ix=rel(op.Ix, ref["Ix"]))
        for k in worst:
            worst[k] = max(worst[k], e[k])
        rows.append(dict(U=U, Vg=Vg, x=x, **e))
    assert max(worst.values()) <= 1e-6, worst          # A02.1 frozen rel 1e-6
    return dict(worst_rel=worst, tol=1e-6, rows=rows)


@check("kcl_solver_residual_and_gate_agreement")
def _():
    worst_R = 0.0
    worst_dd = 0.0
    for (U, Vg) in [(0.7, 0.5), (0.7, 0.6), (0.7, 0.65), (0.7, 0.8), (0.2, 0.6), (0.1, 0.6), (0.4, 0.6), (-0.7, 0.6)]:
        xs = np.linspace(0.04, 0.65, 123)
        op = core.solve_kcl(U, Vg, xs)
        worst_R = max(worst_R, float(np.max(np.abs(op.R))))
        for k in range(0, 123, 30):
            p = circuits_t1r.t1r_operating_point(U, Vg, float(xs[k]), use_expm1=True, oor="legacy_zero")
            worst_dd = max(worst_dd, abs(p.d_V - float(op.d[k])))
    assert worst_R < core.KCL_BOUND_A, worst_R
    assert worst_dd < 1e-12, worst_dd
    return dict(max_abs_R=worst_R, max_abs_d_vs_gate_newton_illinois_V=worst_dd)


@check("kcl_vectorised_equals_scalar")
def _():
    xs = np.linspace(0.05, 0.6, 17)
    opv = core.solve_kcl(0.7, 0.6, xs)
    for k, x in enumerate(xs):
        ops = core.solve_kcl(0.7, 0.6, float(x))
        assert float(ops.d) == float(opv.d[k])


@check("A01.2_kcl_residual_mp50_at_float_roots")
def _():
    worst = 0.0
    for (U, Vg, x) in [(0.7, 0.6, 0.2), (0.7, 0.5, 0.06), (0.2, 0.6, 0.35), (0.1, 0.6, 0.5)]:
        op = core.solve_kcl(U, Vg, x)
        r = mpref.kcl_residual_at_float_root(U, Vg, x, float(op.d))
        worst = max(worst, abs(r))
    assert worst < core.KCL_BOUND_A, worst
    return dict(max_abs_residual_mp50_A=worst)


@check("zero_source_rate_exact_zero")
def _():
    xs = np.linspace(0.0, 1.0, 101)
    for Vg in (0.0, 0.5, 0.6, 0.8):
        gv, op = core.g(0.0, Vg, xs)
        assert np.all(gv == 0.0) and np.all(op.d == 0.0)
    # no-shortcut KCL on a widened bracket: root must come back at d = 0 within 1e-15 V
    op = core.solve_kcl(0.0, 0.6, xs[1:-1], lo=-1e-3, hi=1e-3)
    assert np.max(np.abs(op.d)) <= 1e-15, np.max(np.abs(op.d))
    assert mpref.g_mp_at(0.0, 0.6, 0.35, 0.0) == 0
    return dict(max_abs_d_widened_bracket_V=float(np.max(np.abs(op.d))))


@check("read_function_triode_and_hprime_richardson")
def _():
    xs = np.array([0.06, 0.1, 0.2, 0.35, 0.5])
    hv, hp, op = core.h_and_hprime(xs)
    assert np.all(op.d > 0) and np.all(op.d < 0.2)
    assert np.all(mosfet.region(0.6, op.d) == "triode")
    worst = 0.0
    for k, x in enumerate(xs):
        fd = core.richardson5(lambda s: core.h(s)[0], float(x), 1e-4)
        worst = max(worst, abs(fd / hp[k] - 1))
    assert worst < 1e-8, worst
    return dict(worst_rel_implicit_vs_richardson=worst)


@check("gl_route_equals_dop853_route_single_write")
def _():
    a = flows.flow_map(0.7, 0.6, 0.2, 5e-6, integ="DOP853")
    b = flows.endpoint_tof(0.7, 0.6, 0.2, 5e-6)["x_end"]
    assert abs(a - b) < 1e-12, (a, b)
    return dict(dop853=a, gl=b, diff=a - b)


@check("variational_equals_rate_ratio")
def _():
    phi, eta, _ = flows.integrate_variational(0.7, 0.6, 0.3, 5e-6, integ="DOP853")
    ratio = float(core.g(0.7, 0.6, phi)[0] / core.g(0.7, 0.6, 0.3)[0])
    assert abs(eta / ratio - 1) < 1e-9, (eta, ratio)
    return dict(eta=eta, ratio=ratio)


@check("hold_segment_identity")
def _():
    r = flows.integrate_segment(0.0, 0.6, 0.3, 4e-6, integ="DOP853")
    assert r.z_end == 0.0 and r.x_end == 0.3


@check("gate_schedules")
def _():
    assert [core.vg_stepped(n) for n in (1, 2, 10, 11, 12, 30)] == [0.5, 0.51, 0.59, 0.6, 0.6, 0.6]
    assert [core.vg_coarse(n) for n in (1, 2, 3, 4, 7, 8, 20)] == [0.5, 0.55, 0.6, 0.65, 0.8, 0.8, 0.8]


@check("controller_rule_logic")
def _():
    lo, hi = 0.98, 1.02
    assert controllers.classify(0.98, lo, hi) == "success"
    assert controllers.classify(1.02, lo, hi) == "success"
    assert controllers.classify(0.9799999, lo, hi) == "undershoot"
    assert controllers.classify(1.0200001, lo, hi) == "overshoot"


@check("validity_band_fraction")
def _():
    # v_m along a 0.7 V / 0.6 V write is decreasing in x; the band fraction uses the v_m = 0.6 V crossing
    out = validity.band_fraction_along_write(0.7, 0.6, 0.06, 0.3)
    assert 0.0 < out["fraction_dx_in_set_band"] < 1.0
    return out


@check("gl_region_break_and_split_convergence")
def _():
    br = flows.region_breaks(0.7, 0.6, 0.2, 0.45)
    assert len(br) == 1, br
    d = float(core.solve_kcl(0.7, 0.6, br[0]).d)
    assert abs(d - (0.6 - core.VTH)) < 1e-12, d
    assert flows.region_breaks(0.2, 0.6, 0.04, 0.65) == []            # read: triode throughout
    info = {}
    q, P, err = flows.gl_adaptive(0.7, 0.6, 0.2, 0.38, rel=1e-12, info=info)
    assert info["breaks"] and P <= 512, (P, info)
    return dict(break_x=br[0], panels_to_0p38=P, doubling_diff=err)


@check("out_of_domain_trial_stage_rejected")
def _():
    m = flows.Monitor()
    rhs = flows._rhs_factory(0.7, 0.6, 0.2, m)
    assert np.isnan(rhs(0.0, [-0.9])[0]) and m.n_trial_rejected == 1
    assert np.isfinite(rhs(0.0, [0.0])[0])


@check("apply_rule_prefix_equals_separate_run_gl_route")
def _():
    I_star = float(core.h(core.X_TARGET)[0])
    sep = controllers.run("verify", 0.10, I_star, schedule="coarse", route="gl")
    trace = controllers.run("fixed", 0.10, I_star, n_fixed=sep["n_writes"] + 2, schedule="coarse", route="gl")["records"]
    pre = controllers.apply_rule(trace, "verify", I_star)
    assert pre["n_writes"] == sep["n_writes"] and pre["status"] == sep["status"]
    assert [r["y"] for r in pre["records"]] == [r["y"] for r in sep["records"]]
    return dict(n=sep["n_writes"], status=sep["status"])


def main() -> int:
    for t in TESTS:
        t()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(RESULTS, indent=1, default=float))
    n_fail = sum(1 for v in RESULTS.values() if not v["passed"])
    for k, v in RESULTS.items():
        print(("PASS " if v["passed"] else "FAIL ") + k + ("" if v["passed"] else "\n" + v["error"]))
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
