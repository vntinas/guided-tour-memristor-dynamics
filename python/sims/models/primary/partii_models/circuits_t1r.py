"""Composite circuits of Part II Sections 2-3: the 1T1R cell and the series-resistor cell (GATE-1T1R).

(File name note: ``circuits.py`` of this package holds the Section 4 CRS/IMPLY composites of GATE-NODE and
``hybrid_circuits.py`` the B10 composites of GATE-HYB, so the Section 2-3 composites live here.)

Built only on the gate-passed device modules ``jart.py`` (model_jart.md) and ``mosfet.py`` (model_mosfet.md).
"spec J x" / "spec M x" refer to ``model_jart.md`` / ``model_mosfet.md``; "claims02 x" / "claims03 x" refer to the
redacted ``claims_section02.md`` / ``claims_section03.md``; "A01.n" to ``verify/amendments/A01_arithmetic_and_declarations.md``.

Circuit constraints (all quasistatic, no capacitance, no body diode, no noise)
-------------------------------------------------------------------------------
Source ``U`` on the memristor ohmic electrode (OE), memristor AE on the load node ``d`` (spec J 5, spec M 5.1)::

    device voltage        v_m = U - d                               [V]  (v_m > 0 drives SET)
    1T1R   (spec M 3.5)   I(U - d, x) = T(V_g, d)                   [A]  T from mosfet.py
    series resistor       I(U - d, x) = d / R_s                     [A]  (claims02 4.1: U = v_m + R_s I)
    reduced flow          x' = g(x) = f(v_m*, x)                         (spec M 3.5 "reduced flow", claims02 4.1/4.2)

``I`` and ``f`` are the Part II wrappers ``i_m`` and ``f`` of ``jart.py`` ((P2), (P3)).

Arithmetic and out-of-range policy (Amendment A01, binding for every circuit-level evaluation)
------------------------------------------------------------------------------------------------
* A01.1: every JART evaluation of this module (node residual, slope, reported current, rate) uses the expm1 form of the
  ExpLin bracket of (C1), ``p2*expm1(u) + (L - p3)``.  It is passed to ``jart`` explicitly at every call site as
  ``use_expm1=...``; the module-level value is :data:`USE_EXPM1` (= ``jart.A01_CIRCUIT_USE_EXPM1`` = ``True``).
* A01.5: every state rate uses the legacy zero rule of claims02 3.3 item 1 (rate 0 for ``N`` outside
  ``[0.008(1-1e-4), 20(1+1e-4)]``) on top of the (S6) directional exit, passed explicitly as ``oor=...``; module value
  :data:`OOR` (= ``jart.A01_CIRCUIT_OOR`` = ``"legacy_zero"``).
* Every public function that evaluates JART takes ``use_expm1`` (and, where a rate is evaluated, ``oor``) as a
  REQUIRED keyword-only argument with no default, exactly like the explicit switches of ``jart.py``: a caller that
  forgets one gets a ``TypeError`` instead of silently inheriting an arithmetic (A01.1: "Circuit drivers must set it
  explicitly").  :data:`USE_EXPM1` / :data:`OOR` are the values a circuit-level caller passes.  ``use_expm1=False`` (the
  literal form of the GATE-JART reproduction of TV-J1) stays available as a diagnostic only.  (Coherence audit
  2026-11-01: the previous revision defaulted these arguments to the A01 values while ``jart.py`` defaults to the
  literal form and ``oor="model"``; the two default conventions are no longer mixed.)

Operating-point solver (DEC-METHOD-FAMILY, claims02 7.3: "Newton with analytic dI/dv (and dT/dd) in the
device-voltage variable with an Illinois safeguard; not bisection/Brent/TOMS748 on d")
--------------------------------------------------------------------------------------
The unknown is the device voltage ``s = v_m`` on the bracket ``[min(0,U), max(0,U)]`` and the residual is the
node current balance ``R(s) = I(s, x) - h(U - s)`` with load law ``h`` (``T`` or ``d/R_s``).  ``dR/ds = I_v + h' > 0``
so the root is unique and ``R`` is increasing: ``R(lo) <= 0 <= R(hi)`` (spec M 3.5).  A Newton step with the
load slope ``h'`` analytic (spec M 3.3) is taken whenever it stays strictly inside the current bracket, otherwise an
Illinois (modified regula falsi) step.  The memristor slope ``I_v`` comes from a central difference of the closed-form
``i_m`` (``h = 1e-6`` V, evaluated together with ``i_m`` in one vectorised call): an analytic ``I_v`` would duplicate the
coefficient algebra of ``jart.py``, and Newton needs ``I_v`` to about 1e-3 relative only because the iteration
terminates on the bracket and on the residual, never on the derivative.  (This step is a solver device, not a Jacobian
check, so the A01.3 scheme does not apply to it.)

Float64 limit of the residual: under A01.1 the expm1 bracket leaves a float64 rounding noise in ``I`` of a few 1e-18 A
on the GATE-1T1R grid (at most 6.5e-18 A within +-3e-12 V of the exact roots; the literal bracket
``p2*(exp(u)-1) + (L-p3)`` carried a few 1e-16 A, spec M 7), so ``|R|`` cannot be driven below that noise.  The solver
returns the evaluated point with the smallest ``|R|``; it stops when that ``|R|`` is at most ``SolveSettings.r_stop_A``
(1e-17 A), when the bracket or step is below ``vtol_V`` or after ``patience`` stalls.  Under A01.1 the ``r_stop_A`` rule
is the one that usually fires, so the root error is bounded by about ``(r_stop_A + noise)/(I_v + h')`` (a few 1e-14 V
on the GATE-1T1R grid).  The gate *reports* ``|R|`` against the declared 1e-15 A bound (``KCL_BOUND_A``) and the solver
only raises at the 2e-12 A guard of spec M 7.

No clipping, smoothing or leakage is added anywhere (spec M 7).  JART guards (``|gamma| < 0.9999``, ``T >= T0``) are
asserted inside ``jart.py`` on every evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import jart, mosfet

#: Declared KCL-residual bound of GATE-1T1R (inventory.md 2.3 TV-T1; claims03 R-A "KCL residual < 1e-15 A").
KCL_BOUND_A = 1e-15
#: Hard guard of the operating-point solve (spec M 7: the primary raises above 2e-12 A).
RESIDUAL_GUARD_A = mosfet.RESIDUAL_TOL_A

#: Part II nominal circuit values (claims02 section 2 table).
U_WRITE_V = 0.7
RS_NOMINAL_OHM = 5000.0

#: Amendment A01 settings of every circuit-level JART evaluation (A01.1 arithmetic, A01.5 out-of-range policy).  These are
#: the values circuit-level callers pass explicitly; they are not argument defaults.
USE_EXPM1: bool = jart.A01_CIRCUIT_USE_EXPM1
OOR: str = jart.A01_CIRCUIT_OOR


def check_arithmetic(use_expm1, oor) -> tuple[bool, str]:
    """Validate an (arithmetic, out-of-range policy) pair with the rules of ``jart`` and return it (A01.1, A01.5)."""
    meta = jart.arithmetic_metadata(use_expm1=use_expm1, oor=oor)      # raises TypeError / ValueError on bad input
    return bool(meta["use_expm1"]), str(meta["oor"])


def _check_flag(use_expm1) -> bool:
    """Validate the arithmetic flag alone (functions that evaluate only the current, no rate)."""
    return check_arithmetic(use_expm1, OOR)[0]


def arithmetic_record(*, use_expm1: bool, oor: str) -> dict:
    """JSON-ready record of the arithmetic and out-of-range policy of a run (A01.1: "record it in metadata")."""
    rec = jart.arithmetic_metadata(use_expm1=use_expm1, oor=oor)
    rec["is_A01_circuit_setting"] = bool(use_expm1 == jart.A01_CIRCUIT_USE_EXPM1 and oor == jart.A01_CIRCUIT_OOR)
    rec["applies_to"] = ("every JART evaluation of circuits_t1r: node residual, Newton slope, reported current, "
                         "state rate, guard log")
    return rec


# ---------------------------------------------------------------------------------------------
# Solver settings and result containers
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SolveSettings:
    """Numerical settings of the Newton/Illinois operating-point solve (numerical devices, not model physics)."""
    vtol_V: float = 1e-15          #: stop when the bracket width or the step is below this [V]
    r_stop_A: float = 1e-17        #: stop when |R| is below this [A]
    patience: int = 4              #: stop after this many iterations without a 10 % better |R| (float64 noise floor)
    max_iter: int = 200            #: hard iteration cap (raises)
    fd_step_V: float = 1e-6        #: central-difference step of the memristor slope I_v [V]

    def divided_by_10(self) -> "SolveSettings":
        """Tolerances divided by 10 (inventory.md 2: every code reruns with tolerances divided by 10)."""
        return SolveSettings(vtol_V=self.vtol_V / 10.0, r_stop_A=self.r_stop_A / 10.0, patience=self.patience,
                             max_iter=self.max_iter, fd_step_V=self.fd_step_V)

    def as_dict(self) -> dict:
        return dict(vtol_V=self.vtol_V, r_stop_A=self.r_stop_A, patience=self.patience, max_iter=self.max_iter,
                    fd_step_V=self.fd_step_V)


DEFAULT_SOLVE = SolveSettings()


@dataclass(frozen=True)
class NodePoint:
    """Result of one series-node solve ``I(U - d) = h(d)``."""
    U_V: float            #: source voltage on the OE [V]
    d_V: float            #: load-node voltage (memristor AE) [V]
    vm_V: float           #: device voltage v_m = U - d [V]
    I_A: float            #: memristor current [A]
    load_A: float         #: load current h(d) [A]
    residual_A: float     #: R = I - h at the returned point [A]
    n_iter: int           #: solver iterations
    n_eval: int           #: current evaluations
    method: str


@dataclass(frozen=True)
class CellPoint:
    """Operating point of a cell at a frozen state ``x`` including the reduced-flow rate."""
    kind: str             #: "1T1R" or "R_s"
    U_V: float
    control: float        #: V_g [V] (1T1R) or R_s [ohm] (series resistor)
    x: float
    N_1e26: float         #: N(x) (P1) [1e26 m^-3]
    d_V: float
    vm_V: float
    I_A: float
    load_A: float
    f_per_s: float        #: reduced flow g(x) = f(v_m*, x) [1/s]
    residual_A: float
    region: str           #: channel region (1T1R) or "n/a"
    n_iter: int
    n_eval: int


@dataclass
class FlowMonitor:
    """Accumulates, over every right-hand-side call of a transient, the KCL residual and the JART guard statistics.

    ``max_abs_residual_A`` is the quantity tested against the declared bound ``KCL_BOUND_A`` "at every RHS call"
    (claims03 R-A; verify/t1r_tolerances.json checks RT-T*.kcl).  ``vm_*`` give the device-voltage range for the
    fitted-band report (DEC-VALIDITY-BANDS).
    """
    n_calls: int = 0
    n_solver_iterations: int = 0
    max_abs_residual_A: float = 0.0
    n_residual_ge_bound: int = 0
    vm_min_V: float = math.inf
    vm_max_V: float = -math.inf
    guard: jart.GuardLog = field(default_factory=jart.GuardLog)

    def record(self, pt: CellPoint) -> None:
        self.n_calls += 1
        self.n_solver_iterations += pt.n_iter
        r = abs(pt.residual_A)
        self.max_abs_residual_A = max(self.max_abs_residual_A, r)
        if not r < KCL_BOUND_A:
            self.n_residual_ge_bound += 1
        self.vm_min_V = min(self.vm_min_V, pt.vm_V)
        self.vm_max_V = max(self.vm_max_V, pt.vm_V)

    def as_dict(self) -> dict:
        return dict(n_rhs_calls=self.n_calls, n_solver_iterations=self.n_solver_iterations,
                    max_abs_kcl_residual_A=self.max_abs_residual_A, kcl_bound_A=KCL_BOUND_A,
                    n_calls_with_residual_not_below_bound=self.n_residual_ge_bound,
                    kcl_bound_met_at_every_call=bool(self.n_residual_ge_bound == 0),
                    vm_min_V=self.vm_min_V, vm_max_V=self.vm_max_V,
                    jart_guard=self.guard.as_dict(),
                    jart_guards_asserted=dict(gamma_abs_lt=jart.GAMMA_GUARD, T_ge_T0=True, violations=0),
                    band_status=jart.band_status(self.vm_min_V, self.vm_max_V))


def _nz(v: float) -> float:
    """Turn -0.0 into +0.0 ("exact zeros reproduced as 0")."""
    return float(v) + 0.0


# ---------------------------------------------------------------------------------------------
# Memristor current with slope (one vectorised JART call)
# ---------------------------------------------------------------------------------------------
def memristor_current_and_slope(x: float, h: float = DEFAULT_SOLVE.fd_step_V, *,
                                use_expm1: bool) -> Callable[[float], tuple[float, float]]:
    """Return ``cs(v_m) -> (I, I_v)`` for the frozen state ``x``: (P2) at ``v_m`` and a central difference of (P2).

    One vectorised ``jart.i_m`` call on ``[v_m - h, v_m, v_m + h]`` (guards asserted for all three points) in the
    arithmetic ``use_expm1`` (A01.1, required).  The value ``I`` is bit-identical to the scalar ``jart.i_m(v_m, x)``
    (elementwise ufuncs), which ``test_newton_point_current_equals_scalar_current`` checks.
    """
    use_expm1 = _check_flag(use_expm1)

    def cs(v: float) -> tuple[float, float]:
        out = jart.i_m(np.array([v - h, v, v + h]), x, use_expm1=use_expm1)
        return float(out[1]), float((out[2] - out[0]) / (2.0 * h))
    return cs


def memristor_current(x: float, *, use_expm1: bool) -> Callable[[float], float]:
    """Return ``I(v_m)`` of (P2) for the frozen state ``x`` (scalar) in the arithmetic ``use_expm1`` (A01.1, required)."""
    use_expm1 = _check_flag(use_expm1)
    return lambda v: float(jart.i_m(v, x, use_expm1=use_expm1))


def memristor_rate(v_m: float, x: float, *, use_expm1: bool, oor: str,
                   log: jart.GuardLog | None = None) -> float:
    """State rate (P3) ``f(v_m, x)`` [1/s] with the arithmetic (A01.1) and the out-of-range policy (A01.5) explicit.

    ``-0.0`` is returned as ``+0.0``.  The analytic zero at ``x = 1`` in the SET direction is applied inside ``jart.f``.
    """
    use_expm1, oor = check_arithmetic(use_expm1, oor)
    return _nz(jart.f(v_m, x, oor=oor, use_expm1=use_expm1, log=log))


# ---------------------------------------------------------------------------------------------
# Generic series-node solve  I(U - d) = h(d)
# ---------------------------------------------------------------------------------------------
def solve_series_node(U: float, current: Callable[[float], float],
                      load: Callable[[float], float], load_slope: Callable[[float], float], *,
                      current_and_slope: Callable[[float], tuple[float, float]] | None = None,
                      settings: SolveSettings = DEFAULT_SOLVE) -> NodePoint:
    """Solve ``R(s) = I(s) - h(U - s) = 0`` for the device voltage ``s = v_m`` (spec M 3.5, Appendix A).

    ``current(v_m)`` is the memristor current (positive into OE), ``load(d)`` the load current and ``load_slope(d)`` its
    slope ``h'(d) >= 0``.  Bracket ``[min(0,U), max(0,U)]``; ``U == 0`` returns ``d = 0`` exactly.  If an endpoint
    residual is exactly 0 it is the root (the ideal selector in cutoff: ``U > 0``, ``h(U) = 0`` gives ``v_m = 0``,
    ``d = U``; spec M 3.5).  Newton step with the load slope analytic and the memristor slope from
    ``current_and_slope`` (central difference of ``current`` if not given); Illinois step when the Newton step leaves
    the open bracket or the slope is not positive.  Returns the evaluated point with the smallest ``|R|``.
    """
    U = float(U)
    if not math.isfinite(U):
        raise ValueError("U must be finite")
    n_eval = 0

    def ev(s: float, want_slope: bool):
        nonlocal n_eval
        n_eval += 1
        d = U - s                       # load-node voltage
        vm = U - d                      # device voltage consistent with d (spec M 3.5: v_m = U - d)
        if want_slope:
            if current_and_slope is not None:
                i, iv = current_and_slope(vm)
            else:
                hf = settings.fd_step_V
                i, iv = current(vm), (current(vm + hf) - current(vm - hf)) / (2.0 * hf)
            dR = iv + load_slope(d)
        else:
            i, dR = current(vm), None
        hl = load(d)
        return (i - hl, d, vm, i, hl, dR)

    if U == 0.0:
        r, d, vm, i, hl, _ = ev(0.0, False)
        return NodePoint(0.0, 0.0, 0.0, _nz(i), _nz(hl), _nz(r), 0, n_eval, "trivial U=0")

    lo, hi = min(0.0, U), max(0.0, U)
    e_lo, e_hi = ev(lo, False), ev(hi, False)
    for e, name in ((e_lo, "lo"), (e_hi, "hi")):
        if e[0] == 0.0:
            return NodePoint(U, e[1], e[2], _nz(e[3]), _nz(e[4]), _nz(e[0]), 0, n_eval, f"endpoint({name})")
    if e_lo[0] > 0.0 or e_hi[0] < 0.0:
        raise RuntimeError(f"Unbracketed circuit operating point: R({lo})={e_lo[0]:.3e}, R({hi})={e_hi[0]:.3e}")
    R_lo, R_hi = e_lo[0], e_hi[0]            # (weighted) residuals used by the Illinois step
    best = e_lo if abs(e_lo[0]) < abs(e_hi[0]) else e_hi
    s = 0.5 * (lo + hi)
    last_side = 0
    stale = 0
    n_iter = 0
    for n_iter in range(1, settings.max_iter + 1):
        e = ev(s, True)
        R = e[0]
        if abs(R) < abs(best[0]):
            # "meaningful" improvement = at least 10 %; smaller gains are float64 noise-floor dancing around a jump of R
            stale = 0 if abs(R) < 0.9 * abs(best[0]) else stale + 1
            best = e
        else:
            stale += 1
        if R == 0.0:
            best = e
            break
        # update bracket (R is increasing in s)
        if R < 0.0:
            lo, R_lo = s, R
            if last_side == -1:
                R_hi *= 0.5            # Illinois: retained endpoint hi has been kept twice in a row
            last_side = -1
        else:
            hi, R_hi = s, R
            if last_side == +1:
                R_lo *= 0.5
            last_side = +1
        if abs(best[0]) <= settings.r_stop_A or (hi - lo) <= settings.vtol_V or stale >= settings.patience:
            break
        # next iterate: Newton if strictly inside the bracket, otherwise Illinois
        dR = e[5]
        s_new = None
        if dR is not None and dR > 0.0 and math.isfinite(dR):
            cand = s - R / dR
            if lo < cand < hi:
                s_new = cand
        if s_new is None:
            s_new = (lo * R_hi - hi * R_lo) / (R_hi - R_lo)
            if not (lo < s_new < hi):
                s_new = 0.5 * (lo + hi)
        if s_new == s or abs(s_new - s) <= settings.vtol_V:
            break
        s = s_new
    else:
        raise RuntimeError(f"series-node solve did not converge in {settings.max_iter} iterations (U={U})")
    r, d, vm, i, hl, _ = best
    if not abs(r) <= RESIDUAL_GUARD_A:
        raise RuntimeError(f"current-balance residual {r:.3e} A exceeds {RESIDUAL_GUARD_A:.1e} A (U={U})")
    return NodePoint(U, d, vm, _nz(i), _nz(hl), _nz(r), n_iter, n_eval, "newton-illinois")


# ---------------------------------------------------------------------------------------------
# Cell wrappers (state x frozen)
# ---------------------------------------------------------------------------------------------
def t1r_operating_point(U: float, vg: float, x: float, *, use_expm1: bool, oor: str, K: float = mosfet.K_NOMINAL,
                        vth: float = mosfet.VTH_NOMINAL, settings: SolveSettings = DEFAULT_SOLVE,
                        log: jart.GuardLog | None = None) -> CellPoint:
    """1T1R operating point: ``I(U - d, x) = T(V_g, d)`` (spec M 3.5, claims02 4.2), and the reduced-flow rate
    ``g = f(U - d*, x)`` (spec M 3.5, claims02 4.2; (P3)).

    ``use_expm1`` (A01.1, required) is the arithmetic of every JART evaluation (root, slope, reported current, rate);
    ``oor`` (A01.5, required) the out-of-range policy of the rate.
    """
    use_expm1, oor = check_arithmetic(use_expm1, oor)
    U, vg, x = float(U), float(vg), float(x)
    pt = solve_series_node(
        U, memristor_current(x, use_expm1=use_expm1),
        lambda d: mosfet.channel_current_scalar(vg, d, K, vth),
        lambda d: float(mosfet.channel_slope(vg, d, K, vth)),
        current_and_slope=memristor_current_and_slope(x, settings.fd_step_V, use_expm1=use_expm1), settings=settings)
    rate = memristor_rate(pt.vm_V, x, use_expm1=use_expm1, oor=oor, log=log)
    return CellPoint("1T1R", U, vg, x, float(jart.N_of_x(x)), pt.d_V, pt.vm_V, pt.I_A, pt.load_A, rate, pt.residual_A,
                     mosfet.region(vg, pt.d_V, vth), pt.n_iter, pt.n_eval)


def resistor_operating_point(U: float, Rs: float, x: float, *, use_expm1: bool, oor: str,
                             settings: SolveSettings = DEFAULT_SOLVE, log: jart.GuardLog | None = None) -> CellPoint:
    """Series-resistor operating point: ``U = v_m + R_s I(v_m, x)`` (claims02 4.1).

    Written as the same node balance ``I(U - d, x) = d/R_s`` (``d = R_s I`` is the resistor drop), so the residual is a
    current in A.  Root ``v_m`` on ``[min(0,U), max(0,U)]``; ``dR/dv_m = I_v + 1/R_s > 0`` (claims02 4.1).
    ``use_expm1`` (A01.1) and ``oor`` (A01.5), both required, as in :func:`t1r_operating_point`.
    """
    use_expm1, oor = check_arithmetic(use_expm1, oor)
    U, Rs, x = float(U), float(Rs), float(x)
    if not (Rs > 0.0 and math.isfinite(Rs)):
        raise ValueError("R_s must be finite and > 0")
    pt = solve_series_node(
        U, memristor_current(x, use_expm1=use_expm1), lambda d: d / Rs, lambda d: 1.0 / Rs,
        current_and_slope=memristor_current_and_slope(x, settings.fd_step_V, use_expm1=use_expm1), settings=settings)
    rate = memristor_rate(pt.vm_V, x, use_expm1=use_expm1, oor=oor, log=log)
    return CellPoint("R_s", U, Rs, x, float(jart.N_of_x(x)), pt.d_V, pt.vm_V, pt.I_A, pt.load_A, rate, pt.residual_A,
                     "n/a", pt.n_iter, pt.n_eval)


# ---------------------------------------------------------------------------------------------
# Reduced flows  x' = g(x)
# ---------------------------------------------------------------------------------------------
def reduced_flow_t1r(U: float, vg: float, *, use_expm1: bool, oor: str, monitor: FlowMonitor | None = None,
                     K: float = mosfet.K_NOMINAL, vth: float = mosfet.VTH_NOMINAL,
                     settings: SolveSettings = DEFAULT_SOLVE) -> Callable[[float], float]:
    """``g(x) = f_T(x; U, V_g) = f(U - d*(x), x)`` (spec M 3.5 "reduced flow"; claims02 4.2), A01.1 / A01.5 required."""
    use_expm1, oor = check_arithmetic(use_expm1, oor)

    def g(x: float) -> float:
        pt = t1r_operating_point(U, vg, x, K=K, vth=vth, settings=settings, log=None if monitor is None else monitor.guard,
                                 use_expm1=use_expm1, oor=oor)
        if monitor is not None:
            monitor.record(pt)
        return pt.f_per_s
    return g


def reduced_flow_resistor(U: float, Rs: float, *, use_expm1: bool, oor: str, monitor: FlowMonitor | None = None,
                          settings: SolveSettings = DEFAULT_SOLVE) -> Callable[[float], float]:
    """``g(x) = f_R(x; U) = f(v_R(U, x), x)`` (claims02 4.1), A01.1 / A01.5 required."""
    use_expm1, oor = check_arithmetic(use_expm1, oor)

    def g(x: float) -> float:
        pt = resistor_operating_point(U, Rs, x, settings=settings, log=None if monitor is None else monitor.guard,
                                      use_expm1=use_expm1, oor=oor)
        if monitor is not None:
            monitor.record(pt)
        return pt.f_per_s
    return g
