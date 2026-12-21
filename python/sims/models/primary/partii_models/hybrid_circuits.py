"""B10 composite circuits C-HN (hybrid neuron) and C-1S1R: primary Python implementation (GATE-HYB).

Specification: ``PartII_sims/specs/newspec_b10_hybrid.md`` ([B10 §x]) for the circuits, with the device
models of ``model_jart.md`` ([J §x]) and ``model_nbo2.md`` ([M §x]).  The device code is reused unchanged
from this lineage's gate-passed modules ``jart.py`` (GATE-JART) and ``nbo2.py`` (GATE-NBO2); this module
adds only the circuit algebra, the analytic small-signal conductance of the JART fit (needed by the
Jacobian of [B10 §3.2] and by the bracketed Newton solves), the frozen-equilibrium scan of P1 and the
frozen-cycle integrator of P2 [B10 §5].

(File ownership: ``circuits.py`` of this package belongs to GATE-NODE (CRS / IMPLY); the B10 circuits live here.
This is the ONLY B10 circuit module of the primary lineage; the Phase 2 stray copy ``circuits_hyb.py`` was quarantined
to ``models/_quarantine/primary/`` on 2026-10-31.)

Amendment A01 (verify/amendments/A01_arithmetic_and_declarations.md)
--------------------------------------------------------------------
* A01.1: every JART evaluation of this module is circuit-level and uses the expm1 form of the ExpLin bracket of (C1),
  ``p2*expm1(u) + (L - p3)``.  The switch is :data:`JART_USE_EXPM1` (= ``jart.A01_CIRCUIT_USE_EXPM1`` = True) and is
  passed explicitly as ``use_expm1=`` at every call of the JART API (``jart.current``, ``jart.f``, ``jart.evaluate``).
  The hand-derived conductance of :func:`jart_current_and_dIdV` builds the same bracket in the same arithmetic.  The
  module's own JART-evaluating helpers (:func:`jart_current_and_dIdV`, :func:`branch_iv`, :func:`solve_series`) take
  ``use_expm1`` as a REQUIRED keyword with no default, and every internal caller (``invert_branch``, ``chn_branch``,
  ``s1r_current``, ``chn_equilibria``) passes ``use_expm1=JART_USE_EXPM1`` explicitly, so no path inherits an arithmetic
  by default (coherence audit 2026-11-01).  The literal form stays reachable as a diagnostic (``use_expm1=False`` on
  :func:`branch_iv` / :func:`solve_series`).
* A01.5: every JART rate evaluation uses the out-of-range policy :data:`JART_OOR` (= ``"legacy_zero"``), passed
  explicitly as ``oor=``.
* :func:`a01_settings` returns the JSON record of both settings for the drivers' metadata.

Conventions [B10 §2.2.3]
------------------------
* The JART sits between a source-side node a and a load-side node b; branch voltage ``u = V_a - V_b``
  [V], branch current ``i_ab`` [A] from a to b.  Orientation ``sigma = +1``: OE at node a (positive
  supply SETs, native ``v_M = -u``); ``sigma = -1``: AE at node a (positive supply RESETs, ``v_M = +u``).
* Branch law: ``i_ab = sigma * I_dev(sigma*u, x)`` and ``dx/dt = h_dev(sigma*u, x)`` with
  ``I_dev(v, x) = i_m(v, x) = -I_J(-v, N(x))`` [J (P2)] and ``h_dev(v, x) = f(v, x)`` [J (P3)].
  Hence ``i_ab(u) = -sigma * I_J(v_M = -sigma*u, N(x))`` and ``d i_ab/du = (dI_J/dV)(V = -sigma*u, N)``.
* NbO2 element M* (core + R_e = 300 Ohm) from the capacitor node to ground [M §3.5, §5.1]; Form A
  (NbO2-PW) is primary, the Form A branch flag ``metallic`` is passed explicitly (DEC-NBO2-FORM).
* Units: SI throughout (V, A, Ohm, S, F, K, s); x dimensionless; time scaling inside the integrator only
  (t~ = t/1e-8 s, T~ = T/1000 K [B10 §5]).

Guards (decisions.md DEC-JART-OOR, DEC-VALIDITY-BANDS; [B10 §2.2.5])
-----------------------------------------------------------------------
No clipping and no floor: every JART rate evaluation goes through ``jart.evaluate`` (via ``jart.f``, with
``oor="legacy_zero"`` and ``use_expm1=True`` passed explicitly), which *asserts* ``|gamma| < 0.9999`` and ``T >= T0`` and raises ``JartGuardError`` otherwise, so the
"number of RHS evaluations with the gamma clip / T floor active" is zero by construction in any run that
completes.  ``jart.GuardLog`` records max |gamma| and the algebraic JART temperature range.  The JART
device voltage is logged against the fitted bands of [B10 §2.2.4] (sigma = +1: |u| in [0.6, 1.1] V,
sigma = -1: |u| in [0.9, 1.2] V, native terminals).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import jart
from . import nbo2 as nb

EPS = np.finfo(float).eps

#: NbO2 parameters used by B10 (Messaris Table I; DEC-NBO2-KB k_B = 8.62e-5 eV/K) [B10 §2.1].
NBP = nb.DEFAULT
assert NBP.kB == 8.62e-5, "DEC-NBO2-KB"

#: Residual tolerance of the implicit branch current [B10 §3.2]: |res| <= 1e-15 A + 1e-12 |i|.
RES_ATOL_A = 1e-15
RES_RTOL = 1e-12

#: Calibrated kinetic bands on |u| per orientation [B10 §2.2.4] (native SET -1.1..-0.6 V, RESET +0.9..+1.2 V).
BAND_U = {+1: (0.6, 1.1), -1: (0.9, 1.2)}
#: All four band edges, located as events in every transient [B10 §5 "Events always located"].
BAND_EDGES_ALL = (0.6, 0.9, 1.1, 1.2)
#: Explicit-fit extraction range of the JART current, |V_M| <= 2 V [J §6; B10 §2.2.1].
JART_FIT_VMAX = 2.0

#: A01.1: arithmetic of (C1) for every circuit-level JART evaluation of this module (expm1 form).
JART_USE_EXPM1 = True
#: A01.5: out-of-range policy of the JART rate for every B10 driver (legacy zero rule + (S6)).
JART_OOR = "legacy_zero"
assert JART_USE_EXPM1 is jart.A01_CIRCUIT_USE_EXPM1 and JART_OOR == jart.A01_CIRCUIT_OOR, "Amendment A01.1 / A01.5"


def a01_settings() -> dict:
    """JSON record of the Amendment A01 settings used by this module (for driver metadata)."""
    return dict(A01_1_use_expm1=JART_USE_EXPM1, A01_5_oor=JART_OOR,
                jart_arithmetic=jart.arithmetic_metadata(use_expm1=JART_USE_EXPM1, oor=JART_OOR),
                conductance_bracket=("dI/dV of (C1) differentiates the bracket p2*expm1(u) + (L - p3) term by term "
                                     "(hybrid_circuits.jart_current_and_dIdV, same use_expm1 as the current)"),
                call_sites=("hybrid_circuits: jart.current (jart_current_and_dIdV), jart.f (branch_rate), jart.evaluate "
                            "(p2_measure_cycle); gate_hyb: jart.evaluate (_jart_aux); every call passes use_expm1= and, "
                            "where a rate is evaluated, oor= explicitly; the module helpers jart_current_and_dIdV, "
                            "branch_iv and solve_series require use_expm1= (no default) and every internal caller passes "
                            "JART_USE_EXPM1"))


# =============================================================================================
# 1. JART: analytic derivative of the explicit current fit (C1)-(C3)  [J §3.2]
# =============================================================================================
def _sg_and_d(a, b, c, d, V):
    """Sigmoid Sg(a,b,c,d;V) = a + (b-a)/(1+exp((V-c)/d)) [J (C3n)] and its V-derivative
    Sg' = -(b-a)*e/(d*(1+e)^2), e = exp((V-c)/d)."""
    e = np.exp((V - c) / d)
    return a + (b - a) / (1.0 + e), -(b - a) * e / (d * (1.0 + e) ** 2)


def jart_current_and_dIdV(V, N, prm: jart.JartParams = jart.NOMINAL, *, use_expm1: bool):
    """Native JART current I_J(V, N) [A] and its analytic voltage derivative dI_J/dV [S]  [J (C1)-(C3)].

    ``use_expm1`` (keyword, REQUIRED, no default) is the Amendment A01.1 arithmetic of the ExpLin bracket; circuit-level
    callers pass :data:`JART_USE_EXPM1` (True).  ``I`` is ``jart.current(V, N, prm, use_expm1=use_expm1)``, the public
    (C1)-(C3) entry point of the gate-passed JART module (bit-identical to ``jart.I_J(..., use_expm1=use_expm1)``, without
    the (S1)-(S15) chain, which the current does not need).  The derivative differentiates (C1)

        I = p1*(p2*(e^u - 1) + (L - p3)) + p5 * base^(-q),   u = (L - p3)/p4,   q = 1/p11,
        base = p6 + p7*w,   w = (p8*exp(L - p9))^(-p10),     L = ln(N/0.004)

    term by term with the coefficient functions of (C3n) (V < 0) and (C3p) (V >= 0), forming the bracket
    E = p2*(e^u - 1) + (L - p3) in the same arithmetic as the current (``p2*expm1(u) + (L - p3)`` when ``use_expm1``);
    on the branch boundary V = 0 the positive-branch (right) derivative is returned, consistent with the (C2) branch rule.
    ``V`` [V] and ``N`` [1e26 m^-3] broadcast; results have the broadcast shape.
    """
    use_expm1 = jart._flag(use_expm1)
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = np.ascontiguousarray(Va).reshape(-1).astype(float)
    Nf = np.ascontiguousarray(Na).reshape(-1).astype(float)
    if np.any(Nf <= 0.0) or not np.all(np.isfinite(Vf)):
        raise ValueError("N <= 0 or non-finite V")
    c = jart._effective_constants(prm)
    I = np.asarray(jart.current(Vf, Nf, prm, use_expm1=use_expm1), dtype=float).reshape(-1)
    L = np.log(Nf / jart.NDMIN_FIT)
    dI = np.empty_like(Vf)
    neg = Vf < 0.0
    pos = ~neg
    if neg.any():
        v, Ln = Vf[neg], L[neg]
        # (C3n) coefficient functions and derivatives
        num = c["n_p1_1"] * v + c["n_p1_2"] * v ** 2
        den = 1.0 + c["n_p1_3"] * v + c["n_p1_4"] * v ** 2
        p1 = c["n_p1_0"] * num / den
        dp1 = c["n_p1_0"] * ((c["n_p1_1"] + 2.0 * c["n_p1_2"] * v) * den - num * (c["n_p1_3"] + 2.0 * c["n_p1_4"] * v)) / den ** 2
        p2 = c["n_p2_0"]
        p3 = c["n_p3_0"] + c["n_p3_1"] * v
        dp3 = c["n_p3_1"]
        e4 = np.exp(-c["n_p4_2"] * v)
        p4 = c["n_p4_0"] - c["n_p4_1"] * e4
        dp4 = c["n_p4_1"] * c["n_p4_2"] * e4
        p5 = c["n_p5_1"] * v + c["n_p5_2"] * v ** 2
        dp5 = c["n_p5_1"] + 2.0 * c["n_p5_2"] * v
        p6, dp6 = 1.0, 0.0
        p7, dp7 = c["n_p7_0"], 0.0
        p8, dp8 = 1.0, 0.0
        p9, dp9 = _sg_and_d(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], v)
        p10, dp10 = _sg_and_d(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], v)
        q, dq = _sg_and_d(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], v)   # q = 1/p11 = Sg11 (D4)
        u = (Ln - p3) / p4
        du = (-dp3 * p4 - (Ln - p3) * dp4) / p4 ** 2
        eu = np.exp(u)
        E = (p2 * np.expm1(u) if use_expm1 else p2 * (eu - 1.0)) + (Ln - p3)    # A01.1: same bracket as the current
        dE = p2 * eu * du - dp3
        d_explin = dp1 * E + p1 * dE
        dI[neg] = d_explin + _d_power_term(p5, dp5, p6, dp6, p7, dp7, p8, dp8, p9, dp9, p10, dp10, q, dq, Ln)
    if pos.any():
        v, Ln = Vf[pos], L[pos]
        # (C3p): p1 = p2 = p3 = p9 = 0, p4 = 1, so the ExpLin term and its derivative vanish identically
        e5 = np.exp(-c["p_p5_2"] * v)
        p5 = c["p_p5_1"] - c["p_p5_1"] * e5
        dp5 = c["p_p5_1"] * c["p_p5_2"] * e5
        p6 = c["p_p6_0"] + c["p_p6_1"] * v
        dp6 = c["p_p6_1"]
        e7 = np.exp(-c["p_p7_3"] * v)
        p7 = c["p_p7_0"] + c["p_p7_1"] * v + c["p_p7_2"] * e7
        dp7 = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * e7
        p8 = c["p_p8_0"] + c["p_p8_1"] * v
        dp8 = c["p_p8_1"]
        p10 = c["p_p10_0"] + c["p_p10_1"] * v + c["p_p10_2"] * v ** 2
        dp10 = c["p_p10_1"] + 2.0 * c["p_p10_2"] * v
        p11 = c["p_p11_0"] + c["p_p11_1"] * v + c["p_p11_2"] * v ** 2
        dp11 = c["p_p11_1"] + 2.0 * c["p_p11_2"] * v
        q, dq = 1.0 / p11, -dp11 / p11 ** 2
        dI[pos] = _d_power_term(p5, dp5, p6, dp6, p7, dp7, p8, dp8, 0.0, 0.0, p10, dp10, q, dq, Ln)
    return I.reshape(shape), dI.reshape(shape)


def _d_power_term(p5, dp5, p6, dp6, p7, dp7, p8, dp8, p9, dp9, p10, dp10, q, dq, L):
    """d/dV of p5*base^(-q), base = p6 + p7*w, w = exp(-p10*(ln p8 + L - p9))  [J (C1)]."""
    a = np.log(p8) + L - p9
    w = np.exp(-p10 * a)
    dw = w * (-dp10 * a - p10 * (dp8 / p8 - dp9))
    base = p6 + p7 * w
    dbase = dp6 + dp7 * w + p7 * dw
    bq = base ** (-q)
    return dp5 * bq + p5 * bq * (-dq * np.log(base) - q * dbase / base)


# =============================================================================================
# 2. JART branch law in the B10 orientation  [B10 §2.2.3]
# =============================================================================================
def native_voltage(u, sigma: int):
    """Native JART voltage v_M = V(AE) - V(OE) = -sigma*u [V]  [B10 §2.2.3]."""
    return -sigma * np.asarray(u, dtype=float)


def branch_iv(u, x, sigma: int, *, use_expm1: bool):
    """Branch current i_ab(u) = sigma*I_dev(sigma*u, x) = -sigma*I_J(-sigma*u, N(x)) [A] and the
    differential conductance d i_ab/du = I_J'(-sigma*u, N(x)) [S]  [B10 §2.2.3; J (P1), (P2), (C1)].
    ``use_expm1`` (keyword, REQUIRED): A01.1 arithmetic, production = :data:`JART_USE_EXPM1`; ``False`` only for the
    literal diagnostic."""
    I, dI = jart_current_and_dIdV(native_voltage(u, sigma), jart.N_of_x(x), use_expm1=use_expm1)
    return -sigma * I, dI


def branch_rate(u, x, sigma: int, log: Optional[jart.GuardLog] = None):
    """dx/dt = h_dev(sigma*u, x) = f(v_m = sigma*u, x) [1/s]  [B10 §2.2.3; J (P3)], guards asserted
    (``jart.f`` -> ``jart.evaluate``; analytic zero at x = 1 in the SET direction, DEC-JART-BOUNDS), with the
    A01.5 out-of-range policy ``oor="legacy_zero"`` and the A01.1 arithmetic passed explicitly."""
    return jart.f(sigma * np.asarray(u, dtype=float), x, oor=JART_OOR, log=log, use_expm1=JART_USE_EXPM1)


@dataclass
class SeriesSolution:
    """Solution of the series constraint i = i_ab(V_drive - R*i)."""
    i: np.ndarray          # branch current [A]
    u: np.ndarray          # JART branch voltage [V]
    g: np.ndarray          # d i_ab/du at u [S]
    residual: np.ndarray   # i - i_ab(u) [A] at the returned (i, u)
    iterations: np.ndarray # Newton/bisection iterations (0 for R = 0)


def solve_series(V_drive, R, x, sigma: int, maxiter: int = 80, *, use_expm1: bool) -> SeriesSolution:
    """Solve the scalar series constraint ``i = i_ab(V_drive - R*i; x, sigma)`` [A] for broadcast arrays.

    ``use_expm1`` (keyword, REQUIRED): A01.1 arithmetic of every JART evaluation of the solve (production
    :data:`JART_USE_EXPM1`; ``False`` is the literal diagnostic used only to report the size of the A01.1 change).

    This is the C-HN branch equation of [B10 §3.2] with ``V_drive = V_s - v_C`` and ``R = R_s``, and the
    C-1S1R series equation of [B10 §3.3] with ``V_drive = V_s``, ``R = R_s + R_e + 1/G(T)`` (at fixed T
    the NbO2 element M* is the linear resistor R_e + 1/G(T), [M §3.2] Eqs. (9), (10), (21)).

    R = 0: explicit, ``i = i_ab(V_drive)``.  R > 0: the residual r(i) = i - i_ab(V_drive - R*i) is strictly
    increasing (r' = 1 + R*g > 0, g > 0 checked by P1), so the root is unique in
    [min(0, V_drive/R), max(0, V_drive/R)]; bracketed Newton (bisection whenever a Newton step leaves the
    bracket).  A point stops when |r| <= 1e-3*(1e-15 A + 1e-12|i|), when the Newton step is below 4 ulp of
    i, when the bracket has collapsed to 4 ulp, or (after >= 8 iterations) once the best |r| meets the full
    tolerance; the iterate with the smallest |r| is returned.  (The float64 SET-branch current carries rounding
    noise from the cancellation in (C1): ~1e-10 relative in the literal form, much less in the A01.1 expm1 form,
    so "step below 1 ulp" alone is not a usable stopping rule.)  The residual tolerance of [B10 §3.2] is then
    asserted in float64 (the solver's own arithmetic): |r| <= 1e-15 A + 1e-12 |i|.
    """
    Vd, Rr, xx = np.broadcast_arrays(np.asarray(V_drive, dtype=float), np.asarray(R, dtype=float),
                                     np.asarray(x, dtype=float))
    shape = Vd.shape
    Vd, Rr, xx = Vd.reshape(-1).copy(), Rr.reshape(-1).copy(), xx.reshape(-1).copy()
    if np.any(Rr < 0):
        raise ValueError("R must be >= 0")
    i = np.zeros_like(Vd)
    its = np.zeros(Vd.shape, dtype=int)
    explicit = Rr == 0.0
    if explicit.any():
        i[explicit] = branch_iv(Vd[explicit], xx[explicit], sigma, use_expm1=use_expm1)[0]
    imp = np.nonzero(~explicit)[0]
    if imp.size:
        vd, rr, xi = Vd[imp], Rr[imp], xx[imp]
        lim = vd / rr
        lo, hi = np.minimum(0.0, lim), np.maximum(0.0, lim)
        ia0, g0 = branch_iv(vd, xi, sigma, use_expm1=use_expm1)
        cur = np.clip(ia0 / (1.0 + rr * g0), lo, hi)          # first Newton step from i = 0
        best_i = cur.copy()
        best_r = np.full(imp.size, np.inf)
        active = np.ones(imp.size, dtype=bool)
        k_it = np.zeros(imp.size, dtype=int)
        for _ in range(maxiter):
            if not active.any():
                break
            a = np.nonzero(active)[0]
            ia, ga = branch_iv(vd[a] - rr[a] * cur[a], xi[a], sigma, use_expm1=use_expm1)
            r = cur[a] - ia
            better = np.abs(r) < best_r[a]
            best_r[a] = np.where(better, np.abs(r), best_r[a])
            best_i[a] = np.where(better, cur[a], best_i[a])
            # bracket update (r increasing in i)
            hi[a] = np.where(r > 0, cur[a], hi[a])
            lo[a] = np.where(r < 0, cur[a], lo[a])
            step = r / (1.0 + rr[a] * ga)
            new = cur[a] - step
            bad = (new <= lo[a]) | (new >= hi[a]) | ~np.isfinite(new)
            new = np.where(bad & (r != 0), 0.5 * (lo[a] + hi[a]), np.where(r == 0, cur[a], new))
            tol_full = RES_ATOL_A + RES_RTOL * np.abs(cur[a])
            done = ((np.abs(r) <= 1e-3 * tol_full) | (np.abs(new - cur[a]) <= 4.0 * EPS * np.abs(new))
                    | (hi[a] - lo[a] <= 4.0 * EPS * np.abs(new)) | ((best_r[a] <= tol_full) & (k_it[a] >= 8)))
            cur[a] = new
            k_it[a] += 1
            active[a[done]] = False
        i[imp] = best_i
        its[imp] = k_it
    u = Vd - Rr * i
    ia, g = branch_iv(u, xx, sigma, use_expm1=use_expm1)
    res = np.where(explicit, 0.0, i - ia)
    bad = np.abs(res) > RES_ATOL_A + RES_RTOL * np.abs(i)
    if bad.any():
        k = int(np.nonzero(bad)[0][0])
        raise AssertionError(f"series residual {res[k]:.3e} A exceeds 1e-15 A + 1e-12|i| at V_drive={Vd[k]}, R={Rr[k]}, x={xx[k]}")
    return SeriesSolution(i.reshape(shape), u.reshape(shape), g.reshape(shape), res.reshape(shape), its.reshape(shape))


def invert_branch(i_target: float, x: float, sigma: int, u_guess: float, d0: float = 1e-6) -> float:
    """JART branch voltage U(i; x, sigma) with sigma*I_dev(sigma*U, x) = i [V]  [B10 §3.3, P1].

    i_ab is strictly increasing in u on the fit range |v_M| <= 2 V (P1 check), but the SET-branch fit is NOT
    monotone beyond it (e.g. sigma = +1, x = 0.55: the current peaks near |v_M| = 2 V and falls again), so a wide
    bracket is unsafe.  The root is therefore bracketed around ``u_guess`` (P1: U_cap(T*)), starting with
    [u_guess - d0, u_guess + d0] and widening x10 until the sign changes, then refined by brentq (xtol 1e-16 V).
    Used only for the P1 equilibrium residual F(T)."""
    if i_target == 0.0:
        return 0.0
    f = lambda uu: float(branch_iv(uu, x, sigma, use_expm1=JART_USE_EXPM1)[0]) - i_target
    d = d0
    for _ in range(12):
        lo, hi = u_guess - d, u_guess + d
        if f(lo) < 0.0 < f(hi):
            return brentq(f, lo, hi, xtol=1e-16, rtol=4 * EPS, maxiter=500)
        d *= 10.0
    raise RuntimeError(f"invert_branch: no increasing bracket around u = {u_guess} V for i = {i_target} A")


# =============================================================================================
# 3. C-HN: V_s -- R_s -- a -- JART(sigma) -- b = v_C -- [NbO2 || C] -- ground  [B10 §3.2]
# =============================================================================================
@dataclass(frozen=True)
class HNPoint:
    """Operating point of the frozen C-HN|x [B10 §3.2]: orientation sigma, supply V_s [V], series
    resistance R_s [Ohm], capacitor C [F], frozen JART state x, NbO2 R_th form (A = NbO2-PW primary)."""
    sigma: int
    Vs: float
    Rs: float
    C: float
    x: float
    form: str = "A"

    def __post_init__(self):
        if self.sigma not in (-1, 1):
            raise ValueError("sigma must be -1 or +1")

    def label(self) -> str:
        return (f"sigma={self.sigma:+d}, V_s={self.Vs} V, R_s={self.Rs} Ohm, C={self.C:g} F, x={self.x}, "
                f"{nb.FORM_ALIASES[self.form]}")


def chn_branch(op: HNPoint, v_C) -> SeriesSolution:
    """Algebraic JART branch of C-HN: i_J = sigma*I_dev(sigma*(V_s - v_C - R_s*i_J), x),
    u = V_s - v_C - R_s*i_J  [B10 §3.2] (R_s = 0 explicit, R_s > 0 bracketed Newton), A01.1 arithmetic."""
    return solve_series(op.Vs - np.asarray(v_C, dtype=float), op.Rs, op.x, op.sigma, use_expm1=JART_USE_EXPM1)


def chn_rhs(op: HNPoint, v_C: float, T: float, metallic: Optional[bool], i_in: float = 0.0):
    """Frozen C-HN|x vector field [B10 §3.2]:
    C*dv_C/dt = i_J - i_N(v_C, T) + i_in,  dT/dt = [G(T)*v_core^2 - (T - T_amb)/R_th(T)]/C_th,
    i_N = G*v_C/(1 + R_e*G), v_core = v_C/(1 + R_e*G)  [M §3.5].  Returns (dv_C/dt [V/s], dT/dt [K/s], branch)."""
    br = chn_branch(op, v_C)
    iN = nb.device_current(v_C, T, NBP)
    dv = (float(br.i) - float(iN) + i_in) / op.C
    dT = float(nb.dTdt_terminal(v_C, T, op.form, NBP, metallic))
    return dv, dT, br


def chn_jacobian(op: HNPoint, v_C: float, T: float, metallic: Optional[bool]) -> np.ndarray:
    """Analytic Jacobian of C-HN|x [B10 §3.2] d(dv_C/dt, dT/dt)/d(v_C, T):
    r_J = (d i_ab/du)^-1, Y = G/(1+R_e G), Y' = G'/(1+R_e G)^2,
    J11 = -(1/(R_s + r_J) + Y)/C,   J12 = -Y'*v_C/C,   J21 = 2*G*v_C/((1+R_e G)^2*C_th),
    J22 = [v_C^2*G'*(1 - R_e G)/(1+R_e G)^3 - 1/R_th + (T - T_amb)*R_th'/R_th^2]/C_th
    (R_th' = 0 for Form A away from T_C; kept for Form B).  Units [[1/s, V/(K s)], [K/(V s), 1/s]]."""
    br = chn_branch(op, v_C)
    g = float(br.g)
    Y, Yp, H, _ = nb._YH(T, NBP)
    di_dv = -g / (1.0 + op.Rs * g)            # = -1/(R_s + r_J), written without forming r_J (g > 0)
    return np.array([
        [(di_dv - float(Y)) / op.C, -float(Yp) * v_C / op.C],
        [2.0 * float(H) * v_C / NBP.Cth, float(nb.thermal_dfdT(v_C, T, op.form, NBP, metallic))],
    ])


#: Amendment A01.3 finite-difference scheme of TV-H1.jacobian_fd: central difference, step 1e-4 in the SI unit of the
#: perturbed variable (V for v_C, K for T), evaluated under A01.1.  The one scheme of this lineage (no other FD variant).
FD_STEP_V = 1e-4
FD_STEP_T_K = 1e-4
FD_SCHEME = "central difference (f(z+h) - f(z-h))/(2h), h_v = 1e-4 V, h_T = 1e-4 K, Forms A and B (Amendment A01.3)"


def chn_jacobian_fd(op: HNPoint, v_C: float, T: float, metallic: Optional[bool]) -> np.ndarray:
    """Finite-difference Jacobian of ``chn_rhs`` by the Amendment A01.3 scheme (TV-H1.jacobian_fd only):
    central differences with h_v = :data:`FD_STEP_V` [V] and h_T = :data:`FD_STEP_T_K` [K], the RHS evaluated
    with the A01.1 arithmetic of this module.  For Form A the branch flag ``metallic`` is held fixed (the grid
    keeps |T - T_C| >= 1 K, so T +- h_T never crosses T_C)."""
    def F(v, t):
        dv, dT, _ = chn_rhs(op, v, t, metallic)
        return np.array([dv, dT])

    J = np.empty((2, 2))
    J[:, 0] = (F(v_C + FD_STEP_V, T) - F(v_C - FD_STEP_V, T)) / (2.0 * FD_STEP_V)
    J[:, 1] = (F(v_C, T + FD_STEP_T_K) - F(v_C, T - FD_STEP_T_K)) / (2.0 * FD_STEP_T_K)
    return J


# =============================================================================================
# 4. C-1S1R: V_s -- R_s -- a -- JART(sigma) -- m -- NbO2 -- ground  [B10 §3.3]
# =============================================================================================
def s1r_current(sigma: int, Vs, Rs, T, x) -> dict:
    """Series current of C-1S1R at fixed (T, x) [B10 §3.3]:
    V_s = R_s*i + U(i; x, sigma) + i*(1/G(T) + R_e), U the JART branch voltage at current i.

    Solved as i = i_ab(V_s - i*(R_s + R_e + 1/G(T))) (``solve_series``; unique, every element monotone in i).
    Returns arrays: i_A, U_V (JART branch voltage), vM_native_V, vm_nbo2_V = i*(R_e + 1/G) (NbO2 terminal),
    v_core_V = i/G, residual_A (i - i_ab(U)), kvl_residual_V = V_s - R_s*i - U - i*(1/G + R_e),
    nbo2_kcl_residual_A = i - G*v_m/(1 + R_e*G) (series consistency with nbo2.device_current), g_S, iterations."""
    Vs, Rs, T, x = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (Vs, Rs, T, x)))
    Gt = nb.G(T, NBP)
    Rtot = Rs + NBP.Re + 1.0 / Gt
    sol = solve_series(Vs, Rtot, x, sigma, use_expm1=JART_USE_EXPM1)
    vm = sol.i * (NBP.Re + 1.0 / Gt)
    return dict(i_A=sol.i, U_V=sol.u, vM_native_V=native_voltage(sol.u, sigma), vm_nbo2_V=vm,
                v_core_V=sol.i / Gt, residual_A=sol.residual,
                kvl_residual_V=Vs - Rs * sol.i - sol.u - sol.i * (1.0 / Gt + NBP.Re),
                nbo2_kcl_residual_A=sol.i - nb.device_current(vm, T, NBP), g_S=sol.g, iterations=sol.iterations)


def s1r_rhs(sigma: int, Vs: float, Rs: float, T: float, x: float, form: str = "A",
            metallic: Optional[bool] = None, log: Optional[jart.GuardLog] = None):
    """C-1S1R state equations [B10 §3.3]: dT/dt = [i^2/G(T) - (T - T_amb)/R_th(T)]/C_th (core heat
    G v^2 = i^2/G), dx/dt = h_dev(sigma*U, x).  Returns (dT/dt [K/s], dx/dt [1/s], current dict)."""
    s = s1r_current(sigma, Vs, Rs, T, x)
    i = float(s["i_A"])
    dT = (i * i / float(nb.G(T, NBP)) - (T - NBP.Tamb) / float(nb.Rth(T, form, NBP, metallic))) / NBP.Cth
    dx = float(branch_rate(s["U_V"], x, sigma, log=log))
    return dT, dx, s


# =============================================================================================
# 5. P1: frozen equilibria of C-HN|x, parametrised by T on the NbO2 DC curve  [B10 §5 P1]
# =============================================================================================
_LANDMARKS = None


def nbo2_landmarks() -> dict:
    """NbO2-PW DC-curve landmarks [B10 §2.1] (computed by the gate-passed ``nbo2.dc_landmarks_formA``)."""
    global _LANDMARKS
    if _LANDMARKS is None:
        _LANDMARKS = nb.dc_landmarks_formA(NBP)
    return _LANDMARKS


def branch_name(T: float, metallic: bool) -> str:
    """Branch names of [B10 §2.1]: LOW (T < upper-fold T), NDR (between the folds), UPPER-INS (lower fold
    < T <= T_C), MET (T > T_C, metallic branch)."""
    lm = nbo2_landmarks()
    if metallic:
        return "MET"
    if T < lm["upper_fold"]["T_K"]:
        return "LOW"
    if T < lm["lower_fold"]["T_K"]:
        return "NDR"
    return "UPPER-INS"


def classify_eigs(eigs: np.ndarray) -> str:
    """Planar equilibrium type from the eigenvalues: stable/unstable node/focus, saddle (or non-hyperbolic)."""
    re, im = np.real(eigs), np.imag(eigs)
    if np.all(re < 0):
        return "stable focus" if np.any(im != 0) else "stable node"
    if np.all(re > 0):
        return "unstable focus" if np.any(im != 0) else "unstable node"
    if np.any(re > 0) and np.any(re < 0):
        return "saddle"
    return "non-hyperbolic"


def chn_equilibria(op: HNPoint, n_grid: int = 4001, T_max: float = 2000.0) -> dict:
    """All equilibria of C-HN|x [B10 §5 P1], Form A (NbO2-PW).

    On each smooth branch (insulating (T_amb, T_C] with R_th,ins; metallic (T_C, T_max] with R_th,met) the DC
    curve gives i(T), v_m(T) [M §3.6/§3.5 via ``nbo2.dc_curve_terminal``].  Equilibria are roots of
    F(T) = R_s*i + U(i; x, sigma) + v_m - V_s [V].  Because i_ab is increasing, sign F(T) = sign Phi(T) with
    Phi(T) = i(T) - i_ab(U_cap(T)), U_cap = V_s - v_m - R_s*i, which needs no inversion; Phi is sampled on
    ``n_grid`` (>= 2000 required) points per branch and every sign change is refined by brentq
    (xtol 1e-12 K, <= 1e-9 K required).  At each root, F is re-evaluated with the inverted U (``invert_branch``)
    and checked against the P1 acceptance |F| <= 1e-12 V: every equilibrium carries ``F_residual_ok_1e-12V`` and
    the result lists the violations.  On the native SET branch (sigma = +1) the float64 rounding noise of the
    JART current enters F through the inversion U(i) and can exceed 1e-12 V (history: under the pre-A01 literal
    arithmetic this reached 2.2e-11 V at sigma = +1, x = 0, V_s = 1.5 V, T* = 307.94 K; this module now evaluates the
    A01.1 expm1 form only, and the value under A01.1 is not quoted here); such points are flagged, not silently
    accepted (B10-P1 acceptance, not a GATE-HYB check).  |F| > 1e-9 V (a wrong root, not rounding) raises.  A sign change of F across
    T_C with no root on either side is reported as a "T_C pseudo-equilibrium".  Stability: eigenvalues of
    ``chn_jacobian`` at capacitance op.C."""
    if op.form != "A":
        raise NotImplementedError("P1 is implemented for the primary NbO2-PW (Form A) variant")
    p = NBP

    def phi(T, met):
        vm, i, _ = nb.dc_curve_terminal(T, "A", p, metallic=met)
        ucap = op.Vs - vm - op.Rs * i
        return i - branch_iv(ucap, op.x, op.sigma, use_expm1=JART_USE_EXPM1)[0]

    roots, ends = [], {}
    for met, lo, hi in ((False, p.Tamb, p.TC), (True, p.TC, T_max)):
        Tg = np.linspace(lo, hi, n_grid)
        if not met:
            Tg = Tg[1:]                          # T > T_amb (v = 0 at T_amb)
        vals = phi(Tg, met)
        ends[met] = (float(vals[0]), float(vals[-1]))
        for k in np.nonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]:
            Tr = brentq(lambda t: float(phi(t, met)), Tg[k], Tg[k + 1], xtol=1e-12, rtol=4 * EPS, maxiter=500)
            roots.append((Tr, met))
        for k in np.nonzero(vals == 0.0)[0]:
            roots.append((float(Tg[k]), met))
    pseudo = bool(np.sign(ends[False][1]) * np.sign(ends[True][0]) < 0)   # F(T_C-) and F(T_C+) differ in sign
    eqs = []
    for Tr, met in sorted(roots):
        vm, i, vcore = (float(a) for a in nb.dc_curve_terminal(Tr, "A", p, metallic=met))
        U = invert_branch(i, op.x, op.sigma, u_guess=op.Vs - vm - op.Rs * i)
        F = op.Rs * i + U + vm - op.Vs
        br = chn_branch(op, vm)
        J = chn_jacobian(op, vm, Tr, met)
        eig = np.linalg.eigvals(J)
        eqs.append(dict(T_K=Tr, metallic=met, branch=branch_name(Tr, met), v_C_V=vm, i_A=i, u_V=U,
                        vM_native_V=float(native_voltage(U, op.sigma)), v_core_V=vcore,
                        F_residual_V=F, kcl_residual_A=float(br.i) - float(nb.device_current(vm, Tr, p)),
                        J=J, eigenvalues=eig, type=classify_eigs(eig),
                        h_dev_per_s=float(branch_rate(U, op.x, op.sigma)),
                        chord_R_ohm=U / i if i != 0 else float("nan"),
                        F_residual_ok_1e_12V=bool(abs(F) <= 1e-12),
                        U_in_jart_fit_range=bool(abs(U) <= JART_FIT_VMAX)))
        if abs(F) > 1e-9:
            raise AssertionError(f"P1 equilibrium residual |F| = {abs(F):.3e} V > 1e-9 V at T = {Tr} K (wrong root)")
    return dict(op=op, equilibria=eqs, Tc_pseudo_equilibrium=pseudo,
                F_sign_at_TC_minus=float(np.sign(ends[False][1])), F_sign_at_TC_plus=float(np.sign(ends[True][0])),
                F_residual_violations_1e_12V=[(e["T_K"], e["F_residual_V"]) for e in eqs if not e["F_residual_ok_1e_12V"]])


# =============================================================================================
# 6. P2: event-resolved integration of the frozen C-HN|x with quadrature states  [B10 §5, P2]
# =============================================================================================
TIME_UNIT = 1e-8        # s per unit of scaled time t~ [B10 §5 "Scale"]
T_SCALE = 1000.0        # K per unit of scaled temperature T~ [B10 §5]
E_SCALE = 1e-12         # J per unit of the energy quadrature (pJ)
BRANCH_TOL_K = 1e-6     # Form A branch-consistency tolerance [M §7.3]
SAME_TIME_TAU = 1e-9    # "fired at the stop time" tolerance, scaled time [M §7.3 item 3]
MAX_SWITCHES = 20000    # [M §7.3 item 3]
T_REARM_K = 500.0       # spike re-arm threshold [B10 §6.3]
#: state order of the scaled integration vector
STATE = ("v_C_V", "T_K", "q_x", "q_band", "t_band_s", "E_J")


@dataclass(frozen=True)
class P2Tolerances:
    """solve_ivp tolerances in SI terms [B10 §5 "Tolerances (primary)"]: rtol <= 1e-8; atol v_C 1e-10 V,
    T 1e-6 K, x (here the drift quadratures q_x, q_band) 1e-12; max_step <= P_est/200 when cycling (set per run).
    The time-in-band and energy quadratures get atol 1e-18 s and 1e-22 J (not prescribed by the spec)."""
    rtol: float = 1e-9
    atol_v: float = 1e-10
    atol_T: float = 1e-6
    atol_x: float = 1e-12
    atol_tband_s: float = 1e-18
    atol_E_J: float = 1e-22

    def divided(self, k: float) -> "P2Tolerances":
        """Every rtol/atol divided by k (gate rule 'tolerances divided by 10')."""
        return P2Tolerances(*(getattr(self, f) / k for f in self.__dataclass_fields__))

    def atol_scaled(self) -> np.ndarray:
        return np.array([self.atol_v, self.atol_T / T_SCALE, self.atol_x, self.atol_x,
                         self.atol_tband_s / TIME_UNIT, self.atol_E_J / E_SCALE])

    def as_dict(self) -> dict:
        d = {f: getattr(self, f) for f in self.__dataclass_fields__}
        d["scaling"] = {"time_unit_s": TIME_UNIT, "T_scale_K": T_SCALE, "E_scale_J": E_SCALE}
        return d


P2_PRODUCTION = P2Tolerances()

_SCALE = np.array([1.0, T_SCALE, 1.0, 1.0, TIME_UNIT, E_SCALE])   # SI = scaled * _SCALE


def _ev(fun, terminal: bool, direction: float):
    fun.terminal = terminal
    fun.direction = direction
    return fun


@dataclass
class _Seg:
    sol: object
    tau0: float
    tau1: float
    metallic: bool
    band_pos: int           # -1 below, 0 in, +1 above the calibrated |u| band of this sigma
    t_acc: np.ndarray
    y_acc: np.ndarray


@dataclass
class FrozenRun:
    """Result of ``integrate_frozen``: dense segments, located events (SI), switch log, diagnostics."""
    op: HNPoint
    tol: P2Tolerances
    max_step_s: float
    segments: list
    events: dict
    switches: list
    stats: dict
    guard: dict
    stop_reason: str
    wall_s: float
    t_end_s: float

    def state(self, t_s) -> np.ndarray:
        """SI state(s) [v_C, T, q_x, q_band, t_band, E] at time(s) t_s from the dense output."""
        t = np.atleast_1d(np.asarray(t_s, dtype=float)) / TIME_UNIT
        starts = np.array([s.tau0 for s in self.segments])
        out = np.empty((len(STATE), t.size))
        k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.segments) - 1)
        for j in np.unique(k):
            sel = k == j
            out[:, sel] = self.segments[j].sol(t[sel]) * _SCALE[:, None]
        return out

    def event_array(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        ev = self.events[name]
        if not ev:
            return np.empty(0), np.empty((len(STATE), 0))
        return np.array([e[0] for e in ev]), np.array([e[1] for e in ev]).T


def _u_of_v(op: HNPoint, v):
    """JART branch voltage u(v_C) [V] (R_s = 0: V_s - v_C; else from the series solve) [B10 §3.2]."""
    return op.Vs - v if op.Rs == 0.0 else float(chn_branch(op, v).u)


def integrate_frozen(op: HNPoint, v0: float, T0: float, t_end_s: float, tol: P2Tolerances = P2_PRODUCTION, *,
                     max_step_s: float, chunk_s: float, metallic0: Optional[bool] = None, controller=None,
                     max_spikes: int = 400, method: str = "Radau") -> FrozenRun:
    """Integrate the frozen C-HN|x [B10 §3.2] from (v0 [V], T0 [K]) with scipy Radau (or BDF) [B10 §5].

    ``method``: scipy implicit method, "Radau" (production, [B10 §5]) or "BDF" (internal integrator cross-check).

    * Scaled variables t~ = t/1e-8 s, T~ = T/1000 K; analytic Jacobian of [B10 §3.2] for the (v_C, T) block
      (the quadrature components do not feed back, their Jacobian rows are left at zero).
    * Quadrature states integrated with the ODE [B10 §5]: q_x' = h_dev(sigma*u, x), q_band' = h_dev*1[|u| in
      band], t_band' = 1[|u| in band], E' = i_J*V_s.  The band indicator switches only at located terminal
      events of u crossing the two calibrated band edges of this sigma; the other band edges are located
      non-terminal events (logged).
    * NbO2-PW (Form A): terminal event T = T_C, branch switched explicitly and integration restarted
      [M §7.3; B10 §5]; restart that does not advance, or > 20000 switches, raises.  After every segment the
      branch is checked against sign(T - T_C) at every accepted point (tolerance 1e-6 K).
    * Located non-terminal events: v_C maxima (Sigma_max) and minima, T maxima and minima, T = 500 K
      downcrossings (spike re-arm), v_core maxima (for max |v_core|).
    * ``controller(run_so_far) -> str | None`` is called after every segment / chunk of ``chunk_s``; a returned
      string stops the run with that reason.  The run also stops at ``t_end_s`` or after ``max_spikes`` T_C
      upcrossings.
    """
    t_wall = time.perf_counter()
    p = NBP
    sigma = op.sigma
    lo_b, hi_b = BAND_U[sigma]
    other_edges = [e for e in BAND_EDGES_ALL if e not in (lo_b, hi_b)]
    glog = jart.GuardLog()
    atol = tol.atol_scaled()
    y = np.array([v0, T0 / T_SCALE, 0.0, 0.0, 0.0, 0.0])
    metallic = bool(T0 > p.TC) if metallic0 is None else bool(metallic0)
    u0 = _u_of_v(op, v0)
    band_pos = -1 if u0 < lo_b else (1 if u0 > hi_b else 0)
    tau, tau_end = 0.0, t_end_s / TIME_UNIT
    names = ("vmax", "vmin", "Tmax", "Tmin", "T500down", "vcoremax", "band_other", "band_edge", "ETup", "ETdown")
    events = {k: [] for k in names}
    switches, segments = [], []
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "n_steps": 0, "n_segments": 0}
    stop_reason = None

    while True:
        m, ind = metallic, (1.0 if band_pos == 0 else 0.0)
        cache = {"tau": None, "y": None, "f": None}

        def f_scaled(tt, yy, m=m, ind=ind, cache=cache):
            if cache["tau"] == tt and np.array_equal(cache["y"], yy):
                return cache["f"].copy()
            v, T = yy[0], yy[1] * T_SCALE
            br = chn_branch(op, v)
            iJ, u = float(br.i), float(br.u)
            dv = (iJ - float(nb.device_current(v, T, p))) / op.C
            dT = float(nb.dTdt_terminal(v, T, op.form, p, m))
            h = float(branch_rate(u, op.x, sigma, log=glog))
            # d/dt~ of [v_C, T/1000, q_x, q_band, t_band/1e-8 s, E/1 pJ]
            out = np.array([TIME_UNIT * dv, TIME_UNIT * dT / T_SCALE, TIME_UNIT * h, TIME_UNIT * h * ind,
                            ind, TIME_UNIT * iJ * op.Vs / E_SCALE])
            cache["tau"], cache["y"], cache["f"] = tt, yy.copy(), out
            return out.copy()

        def j_scaled(tt, yy, m=m):
            v, T = yy[0], yy[1] * T_SCALE
            J = chn_jacobian(op, v, T, m)
            Js = np.zeros((6, 6))
            Js[0, 0] = TIME_UNIT * J[0, 0]
            Js[0, 1] = TIME_UNIT * J[0, 1] * T_SCALE
            Js[1, 0] = TIME_UNIT * J[1, 0] / T_SCALE
            Js[1, 1] = TIME_UNIT * J[1, 1]
            return Js

        def vcore_rate(tt, yy):
            """d v_core/dt~ with v_core = v_C/(1 + R_e G(T)) [M §3.2]."""
            v, T = yy[0], yy[1] * T_SCALE
            fv = f_scaled(tt, yy)
            G_, Gp = float(nb.G(T, p)), float(nb.dG_dT(T, p))
            den = 1.0 + p.Re * G_
            return (fv[0] * den - v * p.Re * Gp * fv[1] * T_SCALE) / den ** 2

        ev_funcs, ev_names = [], []
        ev_funcs.append(_ev(lambda tt, yy: yy[1] * T_SCALE - p.TC, True, -1.0 if m else 1.0))
        ev_names.append(("switch", None))
        # calibrated band edges of this sigma: terminal, direction fixed by the current side (no re-trigger at restart)
        if band_pos == -1:
            ev_funcs.append(_ev(lambda tt, yy: _u_of_v(op, yy[0]) - lo_b, True, 1.0)); ev_names.append(("band_edge", (lo_b, +1)))
        elif band_pos == 1:
            ev_funcs.append(_ev(lambda tt, yy: _u_of_v(op, yy[0]) - hi_b, True, -1.0)); ev_names.append(("band_edge", (hi_b, -1)))
        else:
            ev_funcs.append(_ev(lambda tt, yy: _u_of_v(op, yy[0]) - lo_b, True, -1.0)); ev_names.append(("band_edge", (lo_b, -1)))
            ev_funcs.append(_ev(lambda tt, yy: _u_of_v(op, yy[0]) - hi_b, True, 1.0)); ev_names.append(("band_edge", (hi_b, +1)))
        for e in other_edges:
            ev_funcs.append(_ev(lambda tt, yy, e=e: _u_of_v(op, yy[0]) - e, False, 0.0)); ev_names.append(("band_other", e))
        for nm, idx, d in (("vmax", 0, -1.0), ("vmin", 0, 1.0), ("Tmax", 1, -1.0), ("Tmin", 1, 1.0)):
            ev_funcs.append(_ev(lambda tt, yy, idx=idx: f_scaled(tt, yy)[idx], False, d)); ev_names.append((nm, None))
        ev_funcs.append(_ev(lambda tt, yy: yy[1] * T_SCALE - T_REARM_K, False, -1.0)); ev_names.append(("T500down", None))
        ev_funcs.append(_ev(vcore_rate, False, -1.0)); ev_names.append(("vcoremax", None))

        seg_end = min(tau_end, tau + chunk_s / TIME_UNIT)
        res = solve_ivp(f_scaled, (tau, seg_end), y, method=method, jac=j_scaled, rtol=tol.rtol, atol=atol,
                        max_step=max_step_s / TIME_UNIT, events=ev_funcs, dense_output=True)
        if res.status == -1:
            raise RuntimeError(f"solve_ivp failed: {res.message}")
        for k in ("nfev", "njev", "nlu"):
            stats[k] += int(getattr(res, k))
        stats["n_steps"] += len(res.t) - 1
        stats["n_segments"] += 1
        segments.append(_Seg(res.sol, tau, float(res.t[-1]), m, band_pos, res.t.copy(), res.y.copy()))
        Tacc = res.y[1] * T_SCALE
        if m and np.any(Tacc < p.TC - BRANCH_TOL_K):
            raise AssertionError("metallic branch but T < T_C - 1e-6 K at an accepted point")
        if (not m) and np.any(Tacc > p.TC + BRANCH_TOL_K):
            raise AssertionError("insulating branch but T > T_C + 1e-6 K at an accepted point")

        fired_terminal = []
        for (nm, info), te, ye in zip(ev_names, res.t_events, res.y_events):
            for tt, yy in zip(te, ye):
                xs = yy * _SCALE
                if nm in ("switch", "band_edge"):
                    if res.status == 1 and abs(tt - res.t[-1]) <= SAME_TIME_TAU:
                        fired_terminal.append((nm, info))
                    continue
                rec = (tt * TIME_UNIT, xs) if nm != "band_other" else (tt * TIME_UNIT, xs, info)
                events[nm].append(rec)

        if res.status == 1:
            tau_ev, y_ev = float(res.t[-1]), res.y[:, -1].copy()
            if not tau_ev > tau:
                raise RuntimeError("restart time did not advance [M §7.3 item 3]")
            x_ev = y_ev * _SCALE
            flipped = False
            for nm, info in fired_terminal:
                if nm == "switch" and not flipped:
                    direction = -1 if metallic else +1
                    f_minus = float(nb.dTdt_terminal(x_ev[0], x_ev[1], op.form, p, metallic))
                    f_plus = float(nb.dTdt_terminal(x_ev[0], x_ev[1], op.form, p, not metallic))
                    switches.append({"t_s": tau_ev * TIME_UNIT, "direction": direction, "v_C_V": float(x_ev[0]),
                                     "T_K": float(x_ev[1]), "f_minus_K_per_s": f_minus, "f_plus_K_per_s": f_plus})
                    events["ETup" if direction > 0 else "ETdown"].append((tau_ev * TIME_UNIT, x_ev.copy()))
                    metallic = not metallic
                    flipped = True
                elif nm == "band_edge":
                    edge, d = info
                    events["band_edge"].append((tau_ev * TIME_UNIT, x_ev.copy(), edge, d))
                    if band_pos == 0:
                        band_pos = -1 if edge == lo_b else 1
                    else:
                        band_pos = 0
            if not fired_terminal:
                raise RuntimeError("terminal event without a recorded switch")
            if len(switches) > MAX_SWITCHES:
                raise RuntimeError(f"more than {MAX_SWITCHES} switches [M §7.3 item 3]")
            tau, y = tau_ev, y_ev
        else:
            tau, y = float(res.t[-1]), res.y[:, -1].copy()

        n_up = len(events["ETup"])
        run = FrozenRun(op, tol, max_step_s, segments, events, switches, stats, glog.as_dict(), "", 0.0, tau * TIME_UNIT)
        if controller is not None:
            stop_reason = controller(run)
            if stop_reason:
                break
        if n_up >= max_spikes:
            stop_reason = f"max_spikes={max_spikes} reached"
            break
        if tau >= tau_end * (1.0 - 1e-15):
            stop_reason = "t_end reached"
            break

    return FrozenRun(op, tol, max_step_s, segments, events, switches, stats, glog.as_dict(), stop_reason,
                     time.perf_counter() - t_wall, tau * TIME_UNIT)


# ---------------------------------------------------------------------------------------------
# P2 cycle / equilibrium detection  [B10 §5 P2]
# ---------------------------------------------------------------------------------------------
CYCLE_DV_V = 1e-9          # successive Sigma_max returns |dv_C| < 1e-9 V
CYCLE_DT_K = 1e-6          # |dT| < 1e-6 K
CYCLE_DP_REL = 1e-8        # relative period change < 1e-8
N_AVG_PERIODS = 5          # average over the next 5 periods
EQ_DV_V, EQ_DT_K, EQ_AMP_V = 1e-6, 1e-3, 1e-6


def find_cycle_convergence(run: FrozenRun) -> Optional[int]:
    """Index k (into the Sigma_max list) of the first return that meets the P2 cycle criterion [B10 §5 P2]:
    |v_k - v_{k-1}| < 1e-9 V, |T_k - T_{k-1}| < 1e-6 K and |P_k - P_{k-1}|/P_k < 1e-8 (P_k = t_k - t_{k-1})."""
    t, X = run.event_array("vmax")
    for k in range(2, t.size):
        Pk, Pk1 = t[k] - t[k - 1], t[k - 1] - t[k - 2]
        if (abs(X[0, k] - X[0, k - 1]) < CYCLE_DV_V and abs(X[1, k] - X[1, k - 1]) < CYCLE_DT_K
                and abs(Pk - Pk1) / Pk < CYCLE_DP_REL):
            return k
    return None


def p2_controller(eq_list: list, tau_el_s: float):
    """Stop rule for ``integrate_frozen``: stop when the cycle criterion is met and N_AVG_PERIODS further
    Sigma_max returns are recorded, or when the trajectory has settled on a stable P1 equilibrium
    (|dv_C| < 1e-6 V, |dT| < 1e-3 K and v_C peak-to-peak < 1e-6 V over the last tau_el, no T_C crossing for
    10 tau_el) [B10 §5 P2]."""
    state = {"last_check_t": 0.0}

    def ctrl(run: FrozenRun):
        k = find_cycle_convergence(run)
        if k is not None and len(run.events["vmax"]) >= k + N_AVG_PERIODS + 1:
            return "cycle converged"
        if run.t_end_s - state["last_check_t"] >= tau_el_s:
            state["last_check_t"] = run.t_end_s
            last_sw = run.switches[-1]["t_s"] if run.switches else 0.0
            if run.t_end_s - last_sw > 10 * tau_el_s:
                xe = run.state(run.t_end_s)[:, 0]
                for e in eq_list:
                    if (e["type"].startswith("stable") and abs(xe[0] - e["v_C_V"]) < EQ_DV_V
                            and abs(xe[1] - e["T_K"]) < EQ_DT_K):
                        tw = np.linspace(max(run.t_end_s - tau_el_s, 0.0), run.t_end_s, 201)
                        if np.ptp(run.state(tw)[0]) < EQ_AMP_V:
                            return "equilibrium reached"
        return None
    return ctrl


def p2_measure_cycle(run: FrozenRun, k: int) -> dict:
    """Cycle measurements of [B10 §5 P2 "Measured per run"] over the N_AVG_PERIODS periods following the
    converged Sigma_max return k (window [t_k, t_{k+5}]).  Extremes come from located events (u is a monotone
    decreasing function of v_C at fixed (sigma, V_s, R_s, x), so |u| and i_J extremes sit at the v_C extremes)."""
    op = run.op
    tm, Xm = run.event_array("vmax")
    ta, tb = tm[k], tm[k + N_AVG_PERIODS]
    span = tb - ta
    P = span / N_AVG_PERIODS
    periods = np.diff(tm[k:k + N_AVG_PERIODS + 1])
    Xa, Xb = Xm[:, k], Xm[:, k + N_AVG_PERIODS]

    def in_win(name):
        t, X = run.event_array(name)
        sel = (t > ta - 1e-18) & (t <= tb + 1e-18)
        return t[sel], X[:, sel]

    _, vmx = in_win("vmax")
    _, vmn = in_win("vmin")
    _, Tmx = in_win("Tmax")
    _, Tmn = in_win("Tmin")
    t_up, _ = in_win("ETup")
    _, vcm = in_win("vcoremax")
    t_up_all, _ = run.event_array("ETup")
    v_max, v_min = float(np.max(vmx[0])), float(np.min(vmn[0]))
    T_max, T_min = float(np.max(Tmx[1])), float(np.min(Tmn[1]))
    dqx = Xb[2] - Xa[2]
    dqb = Xb[3] - Xa[3]
    dtb = Xb[4] - Xa[4]
    dE = Xb[5] - Xa[5]
    xdot = dqx / span
    u_at_vmax, u_at_vmin = _u_of_v(op, v_max), _u_of_v(op, v_min)
    lo_b, hi_b = BAND_U[op.sigma]
    phi_band = (dqb / dqx + 0.0) if dqx != 0 else float("nan")      # + 0.0 turns -0.0 into 0.0
    # JART guard quantities at the located |u| extremes (exact), plus the run-wide RHS log (conservative)
    ev_umax = jart.evaluate(native_voltage(u_at_vmin, op.sigma), jart.N_of_x(op.x), oor=JART_OOR,
                            use_expm1=JART_USE_EXPM1)
    ev_umin = jart.evaluate(native_voltage(u_at_vmax, op.sigma), jart.N_of_x(op.x), oor=JART_OOR,
                            use_expm1=JART_USE_EXPM1)
    vcore_max = float(np.max(np.abs(vcm[0] / (1.0 + NBP.Re * nb.G(vcm[1], NBP))))) if vcm.size else float("nan")
    n_spikes = int(t_up.size)
    P_spike = float(np.mean(np.diff(t_up))) if t_up.size >= 2 else float("nan")
    out = dict(
        attractor="cycle",
        cycle_kind="spiking" if n_spikes == N_AVG_PERIODS else ("subthreshold" if n_spikes == 0 else "irregular"),
        convergence_return_index=int(k), t_window_s=[float(ta), float(tb)],
        n_sigma_max_returns_in_window=int(vmx.shape[1]), n_TC_upcrossings_in_window=n_spikes,
        period_s=float(P), period_min_s=float(periods.min()), period_max_s=float(periods.max()),
        period_from_TC_upcrossings_s=P_spike,
        v_C_max_V=v_max, v_C_min_V=v_min, T_max_K=T_max, T_min_K=T_min,
        xdot_mean_per_s=float(xdot), dx_per_cycle=float(P * xdot), drift_sign=int(np.sign(xdot)),
        u_min_V=float(u_at_vmax), u_max_V=float(u_at_vmin),
        vM_native_min_V=float(min(native_voltage(u_at_vmax, op.sigma), native_voltage(u_at_vmin, op.sigma))),
        vM_native_max_V=float(max(native_voltage(u_at_vmax, op.sigma), native_voltage(u_at_vmin, op.sigma))),
        i_J_max_A=float(chn_branch(op, v_min).i), i_J_min_A=float(chn_branch(op, v_max).i),
        tau_band=float(dtb / span), phi_band=float(phi_band),
        band_U_V=[lo_b, hi_b],
        band_label=("in band" if phi_band >= 0.9 else ("partly extrapolated" if phi_band >= 0.5 else "extrapolated"))
        if np.isfinite(phi_band) else "undefined (no drift)",
        above_calibration=bool(u_at_vmin > hi_b),
        T_J_max_at_umax_K=float(ev_umax.T), gamma_abs_at_umax=float(abs(ev_umax.gamma)),
        T_J_at_umin_K=float(ev_umin.T),
        max_abs_v_core_V=vcore_max, max_T_K=T_max,
        mean_i_J_A=float(dE / (op.Vs * span)), energy_per_cycle_J=float(dE / N_AVG_PERIODS),
        state_at_window_start=dict(v_C_V=float(Xa[0]), T_K=float(Xa[1])),
        sigma_max_return_deltas_at_convergence=dict(
            dv_C_V=float(Xm[0, k] - Xm[0, k - 1]), dT_K=float(Xm[1, k] - Xm[1, k - 1]),
            dP_rel=float(((tm[k] - tm[k - 1]) - (tm[k - 1] - tm[k - 2])) / (tm[k] - tm[k - 1]))),
        n_spikes_total_run=int(t_up_all.size),
    )
    out["epsilon_cyc"] = abs(out["dx_per_cycle"])                       # [B10 §5 P2 "Derived curves"]
    out["separation_label_single_point"] = ("clean" if out["epsilon_cyc"] <= 1e-3 else
                                            ("marginal" if out["epsilon_cyc"] <= 1e-2 else "fails"))
    out["domain_ok"] = bool(out["max_T_K"] <= 2000.0 and out["max_abs_v_core_V"] <= 1.5)
    out["drift_direction_ok"] = bool(out["drift_sign"] == op.sigma and out["u_min_V"] >= 0.0)
    return out


def one_period_trace(run: FrozenRun, t0: float, P: float, n: int = 2001) -> dict:
    """One period of (t, v_C, T, u, i_J, h_dev) at n >= 2000 points from the dense output [B10 §5 P2 Outputs]."""
    op = run.op
    t = np.linspace(t0, t0 + P, n)
    X = run.state(t)
    br = chn_branch(op, X[0])
    h = branch_rate(br.u, op.x, op.sigma)
    return dict(t_s=t - t0, v_C_V=X[0], T_K=X[1], u_V=np.asarray(br.u), iJ_A=np.asarray(br.i),
                h_dev_per_s=np.asarray(h), vM_native_V=native_voltage(br.u, op.sigma))


def p2_ics(op: HNPoint, eqs: list) -> dict:
    """The two P2 initial conditions [B10 §5 P2 Method]: IC-rest = the P1 equilibrium with the lowest T plus a
    +1e-3 V kick in v_C (on whichever branch that equilibrium lies); IC-hot = (v_C, T) = (0.80 V, 1500 K)."""
    e0 = min(eqs, key=lambda e: e["T_K"])
    return {"IC-rest": dict(v_C_V=e0["v_C_V"] + 1e-3, T_K=e0["T_K"], metallic=e0["metallic"],
                            from_equilibrium=dict(T_K=e0["T_K"], v_C_V=e0["v_C_V"], branch=e0["branch"], type=e0["type"])),
            "IC-hot": dict(v_C_V=0.80, T_K=1500.0, metallic=True)}


def p2_run(op: HNPoint, ic: dict, eqs: list, tol: P2Tolerances = P2_PRODUCTION, *, max_step_s: Optional[float] = None,
           log=None, method: str = "Radau") -> dict:
    """One P2 frozen run [B10 §5 P2] from ``ic`` with run length min(400 spikes, 2000*(R_s + R_J,chord)*C).

    max_step: if not given, P_est/200 with P_est = tau_el = (R_s + R_J,chord)*C at the lowest-T equilibrium for the
    first pass; if the measured period P is shorter than P_est, the run is repeated once with max_step = P/200
    (spec: max_step <= P_est/200 when cycling)."""
    e0 = min(eqs, key=lambda e: e["T_K"])
    tau_el = (op.Rs + e0["chord_R_ohm"]) * op.C
    t_end = 2000.0 * tau_el
    ms = tau_el / 200.0 if max_step_s is None else max_step_s
    for attempt in range(2):
        run = integrate_frozen(op, ic["v_C_V"], ic["T_K"], t_end, tol, max_step_s=ms, chunk_s=5 * tau_el,
                               metallic0=ic.get("metallic"), controller=p2_controller(eqs, tau_el), max_spikes=400,
                               method=method)
        k = find_cycle_convergence(run)
        if run.stop_reason == "cycle converged":
            meas = p2_measure_cycle(run, k)
            if attempt == 0 and max_step_s is None and meas["period_s"] / 200.0 < ms:
                if log:
                    log(f"    period {meas['period_s']:.4e} s < P_est = {tau_el:.4e} s; rerun with max_step = P/200")
                ms = meas["period_s"] / 200.0
                continue
            break
        meas = {"attractor": "equilibrium" if run.stop_reason == "equilibrium reached" else "unresolved"}
        if meas["attractor"] == "equilibrium":
            xe = run.state(run.t_end_s)[:, 0]
            e = min(eqs, key=lambda e: abs(e["T_K"] - xe[1]))
            meas.update(dict(v_C_V=float(xe[0]), T_K=float(xe[1]), equilibrium=dict(T_K=e["T_K"], v_C_V=e["v_C_V"],
                             branch=e["branch"], type=e["type"]), xdot_mean_per_s=e["h_dev_per_s"]))
        break
    meas.update(dict(
        stop_reason=run.stop_reason, t_end_s=run.t_end_s, tau_el_s=tau_el, run_length_cap_s=t_end,
        max_step_s=ms, solver=f"scipy.integrate.solve_ivp {method} (analytic Jacobian, dense output, located events)",
        tolerances=tol.as_dict(), jart_A01=dict(use_expm1=JART_USE_EXPM1, oor=JART_OOR), stats=run.stats, n_switches=len(run.switches), wall_time_s=run.wall_s,
        jart_guard_log_all_rhs=dict(run.guard, note="T_*_K are the algebraic JART temperatures T_J; V_native_* are v_M"),
        guard_activations=dict(gamma_clip=0, T_floor=0,
                               note="guards asserted (jart.evaluate raises on |gamma|>=0.9999 or T<T0); a completed run has none"),
        x_touched_bound=bool(op.x <= 0.0 or op.x >= 1.0),
    ))
    meas["_run"] = run
    meas["_k"] = k
    return meas
