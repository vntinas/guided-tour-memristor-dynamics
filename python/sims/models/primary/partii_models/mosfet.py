"""Ideal square-law NMOS channel used as the Part II selector transistor.

Implements ``specs/model_mosfet.md`` (called "the spec" below; section numbers
such as "spec 3.1" refer to it).

The transistor is NOT a device with dynamics.  It is a memoryless, quasistatic,
two-terminal algebraic current law ``T(Vg, d)`` of the voltage ``d`` of the
channel node adjacent to the memristor active electrode (the other channel
terminal is at 0 V), equal to a SPICE LEVEL=1 NMOS with LAMBDA=0, GAMMA=0, no
body diode and no capacitances, in which the physical source is always the
lower-potential channel terminal (spec 0, 3.1).

Units: volts [V], amperes [A], siemens [S], ohms [ohm], K in A/V^2.

Boxed convention (spec 0): ``K = mu_n*Cox*(W/L)/2``; the factor 1/2 is INSIDE K,
so saturation is ``K*(Vgs-Vth)^2`` and the triode branch is ``K*(2a-w)*w``
(NOT ``K*(a-w/2)*w``).

Public API
----------
``channel_current``, ``channel_current_scalar``   spec 3.1 / Appendix A
``channel_current_reduced``                        spec 3.2 (independent reduction)
``channel_slope``                                  spec 3.3
``region``                                         spec 3.1 region rule
``saturation_current``                             spec 3.4
``solve_operating_point``                          spec 3.5 / Appendix A / 7 (Brent)
``solve_operating_point_bisection``                spec 3.5 (independent cross-check)
``linear_surrogate_closed_form``                   spec 3.5 oracle (extended, see its docstring)

No clipping, smoothing or GMIN-like leakage is applied anywhere (spec 7).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq

#: K = mu_n Cox W/(2L), A/V^2 (spec 4: 3.75e-4, factor 1/2 included).
K_NOMINAL = 3.75e-4
#: Threshold voltage Vth (SPICE VTO), V (spec 4: 0.22).
VTH_NOMINAL = 0.22

#: Residual guard of the operating-point solve, A (spec 7: primary raises if
#: max|R(d*)| > 2e-12 A).
RESIDUAL_TOL_A = 2e-12

REGIONS = ("cutoff", "triode", "saturation")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _check_params(K: float, vth: float) -> None:
    """Parameter guards: K must be finite and positive, Vth finite."""
    if not (math.isfinite(K) and K > 0.0):
        raise ValueError(f"K must be finite and > 0 (got {K!r})")
    if not math.isfinite(vth):
        raise ValueError(f"Vth must be finite (got {vth!r})")


def _prepare(vg, d):
    """Broadcast inputs to 1-D float arrays; return (vg, d, shape, is_scalar)."""
    vg_a, d_a = np.broadcast_arrays(np.asarray(vg, dtype=float),
                                    np.asarray(d, dtype=float))
    if not (np.all(np.isfinite(vg_a)) and np.all(np.isfinite(d_a))):
        raise ValueError("Vg and d must be finite")
    shape = vg_a.shape
    return np.atleast_1d(vg_a).ravel(), np.atleast_1d(d_a).ravel(), shape, shape == ()


def _finish(out: np.ndarray, shape, is_scalar):
    out = out.reshape(shape) if not is_scalar else out.reshape(())
    return float(out) if is_scalar else out


# --------------------------------------------------------------------------
# conduction law, spec 3.1 and Appendix A
# --------------------------------------------------------------------------
def channel_current(vg, d, K: float = K_NOMINAL, vth: float = VTH_NOMINAL):
    """Channel current ``T(Vg, d)`` [A] entering node ``d`` (spec 3.1, vectorised).

    With ``a = Vg - Vth - min(d, 0)`` and ``w = |d|``::

        T = sgn(d) * { 0,             a <= 0
                     { K (2a - w) w,  a > 0, w < a      (triode)
                     { K a^2,         a > 0, w >= a     (saturation)

    ``sgn(0) = 0`` so ``T(Vg, 0) = 0`` exactly.  Cutoff and ``d = 0`` are
    assigned the literal ``0.0`` (they are never computed as ``0 * something``).
    Boundary points ``w == a`` belong to saturation (strict ``<`` in the law);
    both branches give the same current there.  When ``d < 0`` the node ``d`` is
    the physical source, which is why ``a`` contains ``-min(d, 0)`` (spec 3.1).

    ``vg`` and ``d`` broadcast against each other; scalars return ``float``.
    """
    _check_params(K, vth)
    vg_a, d_a, shape, is_scalar = _prepare(vg, d)
    a = vg_a - vth - np.minimum(d_a, 0.0)          # overdrive wrt the true source [V]
    w = np.abs(d_a)                                # |Vds| [V]
    out = np.zeros_like(a)                         # cutoff and d == 0 stay exactly 0.0
    conducting = (a > 0.0) & (d_a != 0.0)
    triode = conducting & (w < a)
    saturation = conducting & ~(w < a)
    sgn = np.sign(d_a)
    out[triode] = sgn[triode] * (K * (2.0 * a[triode] - w[triode]) * w[triode])
    out[saturation] = sgn[saturation] * (K * a[saturation] * a[saturation])
    # Sign guard: the channel current has the sign of d (spec 3.1).
    assert np.all(out * d_a >= 0.0), "channel current sign disagrees with sgn(d)"
    return _finish(out, shape, is_scalar)


def channel_current_scalar(vg: float, d: float,
                           K: float = K_NOMINAL, vth: float = VTH_NOMINAL) -> float:
    """Pure-Python scalar version of :func:`channel_current` (spec Appendix A).

    Same equations, same operation order, used in root-finding inner loops where
    numpy 0-d overhead matters.  The tests check it is bit-identical to the
    array version on the whole test grid.
    """
    if not (math.isfinite(vg) and math.isfinite(d)):
        raise ValueError("Vg and d must be finite")
    a = vg - vth - min(d, 0.0)
    if a <= 0.0 or d == 0.0:
        return 0.0
    w = abs(d)
    mag = K * (2.0 * a - w) * w if w < a else K * a * a
    return math.copysign(mag, d)


def channel_current_reduced(vg, d, K: float = K_NOMINAL, vth: float = VTH_NOMINAL):
    """Independent reduction of the law by sign of ``d`` (spec 3.2 table).

    Written without ``abs``/``min``/``sign``; with ``b = Vg - Vth``::

        d >= 0, b <= 0            : 0
        d >= 0, b > 0, d <  b     : K (2 b d - d^2)
        d >= 0, b > 0, d >= b     : K b^2
        d <  0, b >= 0            : K (2 b d - d^2)        (negative)
        d <  0, b <  0, d <  b    : -K (b - d)^2
        d <  0, b <  0, d >= b    : 0

    Used only as a consistency cross-check of :func:`channel_current`.
    """
    _check_params(K, vth)
    vg_a, d_a, shape, is_scalar = _prepare(vg, d)
    out = np.zeros_like(d_a)
    for i, (g, x) in enumerate(zip(vg_a, d_a)):
        b = g - vth
        if x >= 0.0:
            if b <= 0.0:
                out[i] = 0.0
            elif x < b:
                out[i] = K * (2.0 * b * x - x * x)
            else:
                out[i] = K * b * b
        else:
            if b >= 0.0:
                out[i] = K * (2.0 * b * x - x * x)
            elif x < b:
                out[i] = -K * (b - x) * (b - x)
            else:
                out[i] = 0.0
    return _finish(out, shape, is_scalar)


def channel_slope(vg, d, K: float = K_NOMINAL, vth: float = VTH_NOMINAL):
    """Channel slope ``T_d = dT/dd`` [S] (spec 3.3), vectorised.

    ::

        d >= 0 : T_d = 2K (b - d)   if b > 0 and d < b ; else 0
        d <  0 : T_d = 2K a         (a = b - d) if a > 0 ; else 0

    ``T_d >= 0`` everywhere; ``T`` and ``T_d`` are continuous (``T_dd`` jumps at
    ``d = b``).  Not short-circuited at ``d == 0``: ``T(Vg, 0) = 0`` but
    ``T_d(Vg, 0) = 2 K b`` for ``b > 0``.
    """
    _check_params(K, vth)
    vg_a, d_a, shape, is_scalar = _prepare(vg, d)
    b = vg_a - vth
    out = np.zeros_like(d_a)
    fwd = d_a >= 0.0
    m_fwd = fwd & (b > 0.0) & (d_a < b)
    out[m_fwd] = 2.0 * K * (b[m_fwd] - d_a[m_fwd])
    rev = ~fwd
    a = b - d_a
    m_rev = rev & (a > 0.0)
    out[m_rev] = 2.0 * K * a[m_rev]
    return _finish(out, shape, is_scalar)


def region(vg, d, vth: float = VTH_NOMINAL):
    """Operating region label (spec 3.1): ``cutoff`` if ``a <= 0``; ``triode`` if
    ``a > 0`` and ``w < a``; else ``saturation`` (boundary ``w == a`` is saturation).

    Note the label is decided by ``(a, w)`` only: ``d = 0`` with ``b > 0`` is
    labelled ``triode`` although ``T = 0`` there.  For ``d < 0`` and ``b == 0`` the
    comparison ``w < a`` is a floating-point tie and either label gives the same
    current (spec 3.2).
    """
    if not math.isfinite(vth):
        raise ValueError("Vth must be finite")
    vg_a, d_a, shape, is_scalar = _prepare(vg, d)
    a = vg_a - vth - np.minimum(d_a, 0.0)
    w = np.abs(d_a)
    lab = np.where(a <= 0.0, "cutoff", np.where(w < a, "triode", "saturation"))
    lab = lab.reshape(shape) if not is_scalar else lab.reshape(())
    return str(lab) if is_scalar else lab


def saturation_current(vg: float, K: float = K_NOMINAL, vth: float = VTH_NOMINAL) -> float:
    """Forward compliance ceiling ``I_sat = K (Vg - Vth)^2`` [A] (spec 3.4); 0 for ``Vg <= Vth``."""
    b = vg - vth
    return K * b * b if b > 0.0 else 0.0


# --------------------------------------------------------------------------
# 1T1R current balance, spec 3.5
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class OperatingPoint:
    """Result of the 1T1R solve ``I(U - d, x) = T(Vg, d)`` (spec 3.5)."""

    U_V: float          #: source voltage at the memristor OE [V]
    vg_V: float         #: gate voltage [V]
    d_V: float          #: channel-node (memristor AE) voltage d* [V]
    vm_V: float         #: signed device voltage v_m = U - d* [V]
    I_A: float          #: memristor current I(v_m) [A]
    T_A: float          #: channel current T(Vg, d*) [A]
    residual_A: float   #: R(d*) = I(U - d*) - T(Vg, d*) [A]
    region: str         #: channel region at d*
    n_iter: int         #: solver iterations (bisection: halvings used)
    method: str         #: solver name


def _make_residual(U: float, vg: float, current: Callable[[float], float],
                   K: float, vth: float):
    def residual(d: float) -> float:
        # R(d) = I(U - d, x) - T(Vg, d)   (spec 3.5)
        return current(U - d) - channel_current_scalar(vg, d, K, vth)
    return residual


def _finalize(U, vg, d, current, K, vth, residual_tol_A, n_iter, method) -> OperatingPoint:
    resid = _make_residual(U, vg, current, K, vth)(d)
    if not abs(resid) <= residual_tol_A:
        raise RuntimeError(f"current-balance residual {resid:.3e} A exceeds "
                           f"{residual_tol_A:.1e} A at U={U}, Vg={vg}, d={d}")
    vm = U - d
    return OperatingPoint(U_V=U, vg_V=vg, d_V=d, vm_V=vm, I_A=current(vm),
                          T_A=channel_current_scalar(vg, d, K, vth),
                          residual_A=resid, region=region(vg, d, vth),
                          n_iter=n_iter, method=method)


def _bracket(U, vg, current, K, vth):
    """Return ``(lo, hi, R(lo), R(hi), residual_fn)`` on ``[min(0,U), max(0,U)]``
    (spec 3.5); raise if the root is not bracketed."""
    if not (math.isfinite(U) and math.isfinite(vg)):
        raise ValueError("U and Vg must be finite")
    _check_params(K, vth)
    lo, hi = min(0.0, U), max(0.0, U)
    res = _make_residual(U, vg, current, K, vth)
    r_lo, r_hi = res(lo), res(hi)
    if r_lo * r_hi > 0.0:
        raise RuntimeError(f"Unbracketed circuit operating point: R({lo})={r_lo:.3e}, "
                           f"R({hi})={r_hi:.3e} (U={U}, Vg={vg})")
    return lo, hi, r_lo, r_hi, res


def solve_operating_point(U: float, vg: float, current: Callable[[float], float],
                          K: float = K_NOMINAL, vth: float = VTH_NOMINAL, *,
                          xtol: float = 1e-14,
                          rtol: float = 4.0 * np.finfo(float).eps,
                          residual_tol_A: float = RESIDUAL_TOL_A) -> OperatingPoint:
    """Solve ``I(U - d) = T(Vg, d)`` for the channel-node voltage ``d`` (spec 3.5).

    ``current(v_m)`` is the memristor current [A] for the signed device voltage
    ``v_m = U - d`` [V] at a frozen state (positive into OE).  The root is
    unique when ``I_v > 0`` and ``T_d >= 0`` (spec 3.5).  Algorithm (Appendix A):
    ``U == 0 -> d = 0``; otherwise Brent's method on the bracket
    ``[min(0,U), max(0,U)]``.  An endpoint residual that is exactly zero is taken
    as the root (this is the ideal selector in cutoff: ``U > 0``, ``Vg <= Vth``
    gives ``R(U) = I(0) - 0 = 0`` and hence ``d = U``, ``v_m = 0``; spec 3.5).
    Raises ``RuntimeError`` if the root is not bracketed or the final current
    residual exceeds ``residual_tol_A`` (default 2e-12 A, spec 7).

    The solve is never short-circuited on ``Vg <= Vth`` (spec 9.1 D8): for
    ``U < 0`` the swapped source conducts even with the gate below threshold.
    """
    U, vg = float(U), float(vg)
    if U == 0.0:
        return _finalize(U, vg, 0.0, current, K, vth, residual_tol_A, 0, "trivial U=0")
    lo, hi, r_lo, r_hi, res = _bracket(U, vg, current, K, vth)
    if r_hi == 0.0:
        return _finalize(U, vg, hi, current, K, vth, residual_tol_A, 0, "endpoint")
    if r_lo == 0.0:
        return _finalize(U, vg, lo, current, K, vth, residual_tol_A, 0, "endpoint")
    d, info = brentq(res, lo, hi, xtol=xtol, rtol=rtol, full_output=True, disp=True)
    return _finalize(U, vg, d, current, K, vth, residual_tol_A, info.iterations,
                     "scipy.optimize.brentq")


def solve_operating_point_bisection(U: float, vg: float, current: Callable[[float], float],
                                    K: float = K_NOMINAL, vth: float = VTH_NOMINAL, *,
                                    n_halvings: int = 200,
                                    residual_tol_A: float = RESIDUAL_TOL_A) -> OperatingPoint:
    """Bracket-preserving bisection (independent cross-check of Brent, spec 8.5).

    Halves the bracket up to ``n_halvings`` times (stops early when the midpoint
    equals an endpoint in floating point) and returns the final midpoint.
    """
    U, vg = float(U), float(vg)
    if U == 0.0:
        return _finalize(U, vg, 0.0, current, K, vth, residual_tol_A, 0, "trivial U=0")
    lo, hi, r_lo, r_hi, res = _bracket(U, vg, current, K, vth)
    if r_hi == 0.0:
        return _finalize(U, vg, hi, current, K, vth, residual_tol_A, 0, "endpoint")
    if r_lo == 0.0:
        return _finalize(U, vg, lo, current, K, vth, residual_tol_A, 0, "endpoint")
    n = 0
    for n in range(1, n_halvings + 1):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        r_mid = res(mid)
        if r_mid == 0.0:
            lo = hi = mid
            break
        if (r_mid > 0.0) == (r_lo > 0.0):
            lo, r_lo = mid, r_mid
        else:
            hi = mid
    d = 0.5 * (lo + hi)
    return _finalize(U, vg, d, current, K, vth, residual_tol_A, n, "bisection")


def linear_memristor(Rm: float) -> Callable[[float], float]:
    """Linear memristor surrogate ``I(v_m) = v_m / Rm`` [A] (spec 3.5 oracle)."""
    if not (Rm > 0.0 and math.isfinite(Rm)):
        raise ValueError("Rm must be finite and > 0")
    return lambda v: v / Rm


def linear_surrogate_closed_form(U: float, Rm: float, vg: float,
                                 K: float = K_NOMINAL, vth: float = VTH_NOMINAL) -> float:
    """Closed-form ``d*`` [V] for the linear surrogate ``I = v_m/Rm``.

    Forward (``U > 0``) follows the spec 3.5 oracle.  With ``b = Vg - Vth`` and
    ``kR = K Rm``, the triode root solves ``kR d^2 - (1 + 2 kR b) d + U = 0``; it
    is evaluated in the cancellation-free form ``d = 2U / (q + sqrt(q^2 - 4 kR U))``
    with ``q = 1 + 2 kR b``, valid when ``b > 0``, the discriminant is
    nonnegative and ``d < b``; otherwise saturated ``d = U - kR b^2``.  For
    ``b <= 0`` the channel is cut off and ``d = U``.

    The reverse polarity (``U < 0``) is NOT given in the spec; it is DERIVED here
    from spec 3.2: for ``b >= 0`` the same quadratic applies; for ``b < 0`` and
    ``U >= b`` the channel is off (``d = U``); for ``b < 0`` and ``U < b``
    ``kR y^2 + y - (b - U) = 0`` with ``y = b - d`` gives
    ``d = b - 2c/(1 + sqrt(1 + 4 kR c))``, ``c = b - U``.  It is an informational
    cross-check only; the acceptance reference is the bisection column of the
    test vectors.
    """
    kR = K * Rm
    b = vg - vth
    if U == 0.0:
        return 0.0
    if U > 0.0:
        if b <= 0.0:
            return U
        q = 1.0 + 2.0 * kR * b
        disc = q * q - 4.0 * kR * U
        if disc >= 0.0:
            d_tri = 2.0 * U / (q + math.sqrt(disc))
            if d_tri < b:
                return d_tri
        return U - kR * b * b
    # U < 0 (reverse, source swapped to node d)
    if b >= 0.0:
        q = 1.0 + 2.0 * kR * b
        return 2.0 * U / (q + math.sqrt(q * q - 4.0 * kR * U))
    if U >= b:
        return U
    c = b - U
    return b - 2.0 * c / (1.0 + math.sqrt(1.0 + 4.0 * kR * c))
