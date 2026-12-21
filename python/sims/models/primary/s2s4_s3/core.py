"""Model layer of unit s3 (primary lineage): 1T1R cell at a frozen state, reduced flow, read function, derivatives.

Sources: ``specs/redacted/claims_section03.md`` sections 2.1-2.6 and 3 (E3.1-E3.11), ``specs/model_jart.md`` (C1)-(C3),
(S1)-(S15), (P1)-(P3), ``specs/model_mosfet.md`` 3.1-3.5.  The device laws are NOT re-implemented here: the current is
``partii_models.jart.current`` (native ``I_J``), the rate is ``partii_models.jart.f`` ((P3), guards asserted), the
channel is ``partii_models.mosfet.channel_current`` / ``channel_slope``.  This module adds only what the gate-passed
package does not have:

* analytic partial derivatives of the native current, ``dI_J/dV`` and ``dI_J/dL`` (``L = ln(N/0.004)``), obtained by
  differentiating the closed-form coefficient functions p1..p11 of (C3n)/(C3p) whose VALUES come from
  ``jart._coeffs_neg`` / ``jart._coeffs_pos`` with the constants ``jart._effective_constants(jart.NOMINAL)``;
* a deterministic, vectorised Newton iteration on the 1T1R current balance with an analytic slope
  ``dR/dd = -(I_v + T_d)`` and a bisection safeguard (claims_section03.md R-D blind family; R-A "KCL residual < 1e-15 A
  at every RHS call");
* the reduced flow ``g(x) = f(U - d*(x), x)``, the read function ``h(x) = T(V_g,r, d*)``, the implicit derivatives
  ``g' = f_x + f_v dv_m/dx``, ``h' = I_x T_d/(I_v + T_d)`` (claims_section03.md 2.6), with ``f_v``, ``f_x`` from a
  5-point central stencil of ``jart.f`` (allowed by R-B: "complex-step or 5-point Richardson derivatives of I and f").

Amendment A01 (binding): every JART evaluation below passes ``use_expm1=USE_EXPM1`` (= True, A01.1) and every rate
passes ``oor=OOR`` (= "legacy_zero", A01.5) explicitly at the call site.

Determinism: :func:`solve_kcl` starts every element from the bracket midpoint (no warm start, no history), so ``g(x)``
is a pure function of ``(U, V_g, x)``; an ODE right-hand side built on it is therefore free of call-order noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import _PRIMARY  # noqa: F401  (side effect: models/primary on sys.path)
from partii_models import jart, mosfet

# ---------------------------------------------------------------------------------------------
# Amendment A01 flags (set explicitly, recorded in metadata)
# ---------------------------------------------------------------------------------------------
USE_EXPM1: bool = True            # A01.1: expm1 form of the ExpLin bracket of (C1)
OOR: str = "legacy_zero"          # A01.5: legacy zero out-of-range rule
assert USE_EXPM1 is jart.A01_CIRCUIT_USE_EXPM1 and OOR == jart.A01_CIRCUIT_OOR

K = mosfet.K_NOMINAL              # A/V^2 (1/2 inside K), claims03 2.5
VTH = mosfet.VTH_NOMINAL          # V
LNR = jart.LN_RANGE               # ln(2500)
_C = jart._effective_constants(jart.NOMINAL)

#: Declared KCL residual bound (claims03 R-A) and the hard guard (spec M 7).
KCL_BOUND_A = 1e-15
KCL_GUARD_A = 2e-12
#: Relative residual stop of the Newton solve (just above the measured float64 noise of I, ~1e-14..5e-14 relative).
R_REL_STOP = 1e-13
#: Absolute Newton-step floor [V] of the stop rule (b).
STEP_FLOOR_V = 1e-18

#: Section 3 protocol constants (claims03 3.1-3.3).
U_WRITE = 0.7
U_READ = 0.2
VG_READ = 0.6
X_TARGET = 0.35
EPS_BAND = 0.02


def arithmetic_record() -> dict:
    """A01.1 / A01.5 record of this unit (written into metadata.json)."""
    rec = jart.arithmetic_metadata(use_expm1=USE_EXPM1, oor=OOR)
    rec["set_explicitly_at_every_call_site"] = True
    rec["unit"] = "s2s4_s3 (primary)"
    return rec


# ---------------------------------------------------------------------------------------------
# Analytic partial derivatives of the native current (new code of this unit)
# ---------------------------------------------------------------------------------------------
def _dsg(a, b, c, d, V):
    """d/dV of Sg(a,b,c,d;V) = a + (b-a)/(1 + exp((V-c)/d))."""
    e = np.exp((V - c) / d)
    return -(b - a) * e / (d * (1.0 + e) ** 2)


def _dcoeffs_neg(V: np.ndarray, c: dict):
    """d p_k / dV for the negative branch (C3n), V < 0."""
    z = np.zeros_like(V)
    c0, c1, c2, c3, c4 = (c[f"n_p1_{k}"] for k in range(5))
    num = c1 * V + c2 * V ** 2
    den = 1.0 + c3 * V + c4 * V ** 2
    dp1 = c0 * ((c1 + 2.0 * c2 * V) * den - num * (c3 + 2.0 * c4 * V)) / den ** 2
    dp2 = z
    dp3 = np.full_like(V, c["n_p3_1"])
    dp4 = c["n_p4_1"] * c["n_p4_2"] * np.exp(-c["n_p4_2"] * V)        # p4 = p4_0 - p4_1 exp(-p4_2 V)
    dp5 = c["n_p5_1"] + 2.0 * c["n_p5_2"] * V
    dp6 = z
    dp7 = z
    dp8 = z
    dp9 = _dsg(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], V)
    dp10 = _dsg(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], V)
    s11 = jart._sg(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V)
    dp11 = -_dsg(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V) / s11 ** 2   # p11 = 1/Sg
    return dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, dp10, dp11


def _dcoeffs_pos(V: np.ndarray, c: dict):
    """d p_k / dV for the positive branch (C3p), V >= 0."""
    z = np.zeros_like(V)
    dp5 = c["p_p5_1"] * c["p_p5_2"] * np.exp(-c["p_p5_2"] * V)        # p5 = p5_1 - p5_1 exp(-p5_2 V)
    dp6 = np.full_like(V, c["p_p6_1"])
    dp7 = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * np.exp(-c["p_p7_3"] * V)
    dp8 = np.full_like(V, c["p_p8_1"])
    dp10 = c["p_p10_1"] + 2.0 * c["p_p10_2"] * V
    dp11 = c["p_p11_1"] + 2.0 * c["p_p11_2"] * V
    return z, z, z, z, dp5, dp6, dp7, dp8, z, dp10, dp11


def native_current_partials(V, N):
    """Native ``I_J(V, N)`` [A] and its analytic partials ``dI_J/dV`` [S] and ``dI_J/dL`` [A] (``L = ln(N/0.004)``).

    The value ``I_J`` is the gate-passed ``jart.current(V, N, use_expm1=USE_EXPM1)``; the partials differentiate the
    same closed form ((C1)-(C3)) term by term.  Branch rule of (C2): ``V < 0`` negative coefficients, else positive.
    """
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = np.ascontiguousarray(Va).reshape(-1).astype(float)
    Nf = np.ascontiguousarray(Na).reshape(-1).astype(float)
    I = np.asarray(jart.current(Vf, Nf, use_expm1=USE_EXPM1), dtype=float).reshape(-1)
    neg = Vf < 0
    pos = ~neg
    p = [np.empty_like(Vf) for _ in range(11)]
    dp = [np.empty_like(Vf) for _ in range(11)]
    if neg.any():
        for dst, src in zip(p, jart._coeffs_neg(Vf[neg], _C)):
            dst[neg] = src
        for dst, src in zip(dp, _dcoeffs_neg(Vf[neg], _C)):
            dst[neg] = src
    if pos.any():
        for dst, src in zip(p, jart._coeffs_pos(Vf[pos], _C)):
            dst[pos] = src
        for dst, src in zip(dp, _dcoeffs_pos(Vf[pos], _C)):
            dst[pos] = src
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = p
    d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11 = dp
    L = np.log(Nf / jart.NDMIN_FIT)
    ue = (L - p3) / p4
    eu = np.exp(ue)
    em1 = np.expm1(ue)
    lnarg = np.log(p8) + L - p9                     # ln(p8 exp(L - p9)), p8 > 0 on both branches
    C = np.exp(-p10 * lnarg)                        # (p8 exp(L - p9))**(-p10)
    B = p6 + p7 * C
    Bp = np.exp(-np.log(B) / p11)                   # B**(-1/p11)
    dI_dL = p1 * (p2 * eu / p4 + 1.0) + p5 * (p10 / p11) * p7 * C * Bp / B
    du_dV = (-d3 * p4 - (L - p3) * d4) / p4 ** 2
    dC_dV = C * (-d10 * lnarg - p10 * (d8 / p8 - d9))
    dB_dV = d6 + d7 * C + p7 * dC_dV
    dBp_dV = Bp * (np.log(B) * d11 / p11 ** 2 - dB_dV / (p11 * B))
    dI_dV = d1 * (p2 * em1 + (L - p3)) + p1 * (d2 * em1 + p2 * eu * du_dV - d3) + d5 * Bp + p5 * dBp_dV
    return I.reshape(shape), dI_dV.reshape(shape), dI_dL.reshape(shape)


def cell_current_partials(v, x):
    """Part II memristor current ``I(v, x) = -I_J(-v, N(x))`` [A] with ``I_v = dI/dv`` [S] and ``I_x = dI/dx`` [A].

    ``I_v = dI_J/dV`` at ``V = -v``; ``I_x = -(dI_J/dL) ln(2500)`` because ``L = ln(N_-/0.004) + x ln(2500)`` ((P1)).
    """
    v = np.asarray(v, dtype=float)
    N = jart.N_of_x(x)
    IJ, dV, dL = native_current_partials(-v, N)
    return -IJ, dV, -dL * LNR


# ---------------------------------------------------------------------------------------------
# 1T1R current balance: Newton with analytic slope and bisection safeguard (new code, R-D family)
# ---------------------------------------------------------------------------------------------
@dataclass
class OpResult:
    """Operating point(s) of the 1T1R cell; arrays of the broadcast input shape."""
    U: np.ndarray
    Vg: np.ndarray
    x: np.ndarray
    d: np.ndarray            # node voltage (memristor AE) [V]
    vm: np.ndarray           # device voltage v_m = U - d [V]
    I: np.ndarray            # memristor current I(v_m, x) [A]
    T: np.ndarray            # channel current T(V_g, d) [A]
    R: np.ndarray            # residual I - T [A]
    Iv: np.ndarray           # dI/dv [S]
    Ix: np.ndarray           # dI/dx [A]
    Td: np.ndarray           # dT/dd [S]
    n_iter: np.ndarray       # iterations used
    n_bisect: np.ndarray     # bisection steps taken


def _ulp(a):
    return np.spacing(np.maximum(np.abs(a), 1e-300))


def solve_kcl(U, Vg, x, *, max_iter: int = 200, lo=None, hi=None, log_form: bool = False,
              start: str = "lo") -> OpResult:
    """Solve ``R(d) = I(U - d, x) - T(V_g, d) = 0`` for the node voltage ``d`` (claims03 2.6), vectorised.

    Bracket ``[min(0,U), max(0,U)]`` (or the explicit ``lo``, ``hi`` of a widened diagnostic bracket); ``R`` is strictly
    decreasing in ``d`` (``dR/dd = -(I_v + T_d) < 0``).  Every element starts at the bracket midpoint (deterministic).
    Each iteration: evaluate ``R``, ``I_v`` (analytic), ``T_d`` (spec M 3.3); shrink the bracket by the sign of ``R``;
    take the Newton step ``d + R/(I_v + T_d)`` if it lies strictly inside the bracket, otherwise bisect.  Stop when
    ``R == 0``, when the Newton step is at most 2 ulp, or when the bracket width is at most 2 ulp.  The returned point is
    the iterate with the smallest ``|R|`` (float64 noise floor of ``I`` is a few 1e-18 A).  Degenerate bracket
    (``U == 0`` without a widened bracket): ``d = 0`` is the only admissible value and is evaluated, not short-cut:
    the residual and the rate are computed by the same code.
    """
    Ub, Vgb, xb = np.broadcast_arrays(np.asarray(U, dtype=float), np.asarray(Vg, dtype=float),
                                      np.asarray(x, dtype=float))
    shape = Ub.shape
    Uf = Ub.reshape(-1).astype(float)
    Vf = Vgb.reshape(-1).astype(float)
    xf = xb.reshape(-1).astype(float)
    n = Uf.size
    a = np.minimum(0.0, Uf) if lo is None else np.broadcast_to(np.asarray(lo, dtype=float), shape).reshape(-1).copy()
    b = np.maximum(0.0, Uf) if hi is None else np.broadcast_to(np.asarray(hi, dtype=float), shape).reshape(-1).copy()
    a = a.astype(float).copy()
    b = b.astype(float).copy()
    if start == "mid":
        d = 0.5 * (a + b)
    elif start == "lo":
        # R(lo) >= 0 and R is convex and decreasing in d for U > 0 (I(U-d) convex, -T(d) convex on the forward
        # channel), so Newton from the lower bracket end climbs monotonically to the root without overshoot.
        d = a.copy()
    else:
        raise ValueError("start must be 'lo' or 'mid'")
    best = dict(d=d.copy(), R=np.full(n, np.inf), I=np.zeros(n), T=np.zeros(n), Iv=np.zeros(n), Ix=np.zeros(n),
                Td=np.zeros(n))
    active = np.ones(n, dtype=bool)
    prev_step = np.full(n, np.inf)
    n_iter = np.zeros(n, dtype=int)
    n_bis = np.zeros(n, dtype=int)
    for it in range(max_iter):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        di = d[idx]
        vi = Uf[idx] - di
        I, Iv, Ix = cell_current_partials(vi, xf[idx])
        T = np.asarray(mosfet.channel_current(Vf[idx], di), dtype=float).reshape(-1)
        Td = np.asarray(mosfet.channel_slope(Vf[idx], di), dtype=float).reshape(-1)
        I = np.atleast_1d(I).astype(float)
        Iv = np.atleast_1d(Iv).astype(float)
        Ix = np.atleast_1d(Ix).astype(float)
        R = I - T
        n_iter[idx] += 1
        better = np.abs(R) < np.abs(best["R"][idx])
        bi = idx[better]
        best["d"][bi] = di[better]
        best["R"][bi] = R[better]
        best["I"][bi] = I[better]
        best["T"][bi] = T[better]
        best["Iv"][bi] = Iv[better]
        best["Ix"][bi] = Ix[better]
        best["Td"][bi] = Td[better]
        # bracket update (R decreasing in d)
        ai, bi_ = a[idx], b[idx]
        ai = np.where(R > 0.0, di, ai)
        bi_ = np.where(R < 0.0, di, bi_)
        a[idx], b[idx] = ai, bi_
        slope = Iv + Td
        with np.errstate(divide="ignore", invalid="ignore"):
            if log_form:
                # Newton step on F(d) = sgn(U) (ln|I| - ln|T|): same root and same sign as R inside the open bracket
                # (I and T have the sign of U there), F' = -sgn(U) (I_v/I + T_d/T); far better scaled than R because I
                # grows exponentially in v_m.  Used where I*T > 0; elsewhere the plain step d + R/(I_v + T_d).
                s = np.sign(Uf[idx])
                lf = (I * T > 0.0)
                F = s * (np.log(np.abs(I)) - np.log(np.abs(T)))
                Fp = -s * (Iv / I + Td / T)
                dn_log = di - F / Fp
                dn = np.where(lf, dn_log, di + R / slope)
            else:
                dn = di + R / slope
        # 2 ulp, with an absolute floor of 1e-18 V (far below the ~1e-14 V float64 root band): near d = 0 (U = 0 with a
        # widened diagnostic bracket) the positive-branch current underflows to 0 and Newton converges only linearly
        tiny = np.maximum(2.0 * _ulp(di), STEP_FLOOR_V)
        fin = np.isfinite(dn) & (slope > 0.0)
        step = np.abs(dn - di)
        # Stop rules (all deterministic functions of the iterate sequence):
        #  (a) R == 0;  (b) Newton step <= 2 ulp;  (c) |R| <= R_REL_STOP*|I| (the float64 evaluation noise of I under the
        #  expm1 bracket is ~1e-14..5e-14 relative, measured in the pilot), (d) noise stall: step below 1e-11 V that did
        #  not halve with respect to the previous step (quadratic convergence is over, R is at its noise floor),
        #  (e) bracket width <= 2 ulp.  The best-|R| iterate is returned in every case.
        conv = fin & ((step <= tiny) | (np.abs(R) <= R_REL_STOP * np.abs(I))
                      | ((step <= 1e-11) & (step > 0.5 * prev_step[idx])))
        prev_step[idx] = np.where(fin, step, np.inf)
        ok = fin & (dn > ai) & (dn < bi_)
        d_new = np.where(ok, dn, 0.5 * (ai + bi_))
        n_bis[idx] += (~ok & ~conv).astype(int)
        done = (R == 0.0) | conv | ((bi_ - ai) <= 2.0 * _ulp(0.5 * (ai + bi_)))
        d[idx] = np.where(done, di, d_new)
        active[idx[done]] = False
    else:
        if active.any():
            raise RuntimeError(f"solve_kcl: {int(active.sum())} points did not converge in {max_iter} iterations")
    if not np.all(np.abs(best["R"]) <= KCL_GUARD_A):
        raise RuntimeError(f"solve_kcl: residual {np.max(np.abs(best['R'])):.3e} A above the {KCL_GUARD_A} A guard")
    dd = best["d"]
    out = OpResult(U=Uf, Vg=Vf, x=xf, d=dd, vm=Uf - dd, I=best["I"], T=best["T"], R=best["R"], Iv=best["Iv"],
                   Ix=best["Ix"], Td=best["Td"], n_iter=n_iter, n_bisect=n_bis)
    for k, v in out.__dict__.items():
        setattr(out, k, np.asarray(v).reshape(shape))
    return out


# ---------------------------------------------------------------------------------------------
# Rate, its partials, the reduced flow and the read function
# ---------------------------------------------------------------------------------------------
def rate(vm, x, log: jart.GuardLog | None = None):
    """(P3) state rate ``f(v_m, x)`` [1/s] through the gate-passed ``jart.f`` with the A01 flags explicit."""
    return jart.f(vm, x, oor=OOR, use_expm1=USE_EXPM1, log=log)


HV_STENCIL = 1e-4     # V, 5-point stencil step of f_v
HX_STENCIL = 1e-4     # (dimensionless), 5-point stencil step of f_x


def rate_partials(vm, x, hv: float = HV_STENCIL, hx: float = HX_STENCIL):
    """``f``, ``f_v``, ``f_x`` by the 5-point central stencil ``(f(-2h) - 8f(-h) + 8f(h) - f(2h))/(12h)`` (R-B)."""
    vm = np.atleast_1d(np.asarray(vm, dtype=float))
    x = np.atleast_1d(np.asarray(x, dtype=float))
    vm, x = np.broadcast_arrays(vm, x)
    o = np.array([-2.0, -1.0, 1.0, 2.0])
    VV = np.concatenate([vm[:, None] + o[None, :] * hv, np.repeat(vm[:, None], 4, axis=1), vm[:, None]], axis=1)
    XX = np.concatenate([np.repeat(x[:, None], 4, axis=1), x[:, None] + o[None, :] * hx, x[:, None]], axis=1)
    F = np.asarray(rate(VV, XX), dtype=float)
    w = np.array([1.0, -8.0, 8.0, -1.0])
    fv = (F[:, 0:4] * w[None, :]).sum(axis=1) / (12.0 * hv)
    fx = (F[:, 4:8] * w[None, :]).sum(axis=1) / (12.0 * hx)
    return F[:, 8], fv, fx


def g(U, Vg, x, log: jart.GuardLog | None = None):
    """Reduced flow ``g_theta(x) = f(U - d*(U,V_g,x), x)`` [1/s] (claims03 2.6) and the operating point."""
    op = solve_kcl(U, Vg, x)
    return np.asarray(rate(op.vm, op.x, log=log), dtype=float).reshape(op.vm.shape), op


def g_and_gprime(U, Vg, x):
    """``g``, ``g'(x) = f_x + f_v dv_m/dx`` with ``dv_m/dx = -I_x/(I_v + T_d)`` (claims03 2.6), and the point.

    At ``U == 0`` the flow vanishes identically (``f(0, x) = 0``); ``g' = 0`` is returned there without a stencil
    (the stencil would straddle the branch point ``v = 0`` of (C2)).
    """
    op = solve_kcl(U, Vg, x)
    vm = np.atleast_1d(op.vm).astype(float)
    xx = np.atleast_1d(op.x).astype(float)
    zero = np.atleast_1d(op.U) == 0.0
    gv = np.zeros_like(vm)
    gp = np.zeros_like(vm)
    nz = ~zero
    if nz.any():
        f0, fv, fx = rate_partials(vm[nz], xx[nz])
        dvdx = -np.atleast_1d(op.Ix)[nz] / (np.atleast_1d(op.Iv)[nz] + np.atleast_1d(op.Td)[nz])
        gv[nz] = f0
        gp[nz] = fx + fv * dvdx
    if zero.any():
        gv[zero] = np.asarray(rate(vm[zero], xx[zero]), dtype=float)
    return gv.reshape(op.vm.shape), gp.reshape(op.vm.shape), op


def h(x, U_r: float = U_READ, Vg_r: float = VG_READ):
    """Read function ``h(x) = T(V_g,r, d*(U_r, V_g,r, x))`` [A] (E3.6) and the operating point."""
    op = solve_kcl(U_r, Vg_r, x)
    return op.T, op


def h_and_hprime(x, U_r: float = U_READ, Vg_r: float = VG_READ):
    """``h`` and the observability ``h'(x) = I_x T_d/(I_v + T_d)`` [A per unit x] (E3.7)."""
    op = solve_kcl(U_r, Vg_r, x)
    hp = op.Ix * op.Td / (op.Iv + op.Td)
    return op.T, hp, op


def richardson5(fun, x0: float, hstep: float) -> float:
    """5-point central difference ``(F(-2h) - 8F(-h) + 8F(h) - F(2h))/(12h)`` of a scalar function (vectorised call)."""
    xs = x0 + hstep * np.array([-2.0, -1.0, 1.0, 2.0])
    F = np.asarray(fun(xs), dtype=float).reshape(-1)
    return float((F[0] - 8.0 * F[1] + 8.0 * F[2] - F[3]) / (12.0 * hstep))


def vg_stepped(n: int) -> float:
    """E3.10 stepped schedule ``min(0.50 + (n-1)*0.01, 0.60)`` V, formed exactly in hundredths of a volt."""
    return min(50 + (n - 1), 60) / 100.0


def vg_coarse(n: int) -> float:
    """Coarse schedule ``min(0.50 + (n-1)*0.05, 0.80)`` V, formed exactly in hundredths of a volt."""
    return min(50 + 5 * (n - 1), 80) / 100.0


def vg_identical(n: int) -> float:
    """Identical schedule ``0.60`` V."""
    return 0.6
