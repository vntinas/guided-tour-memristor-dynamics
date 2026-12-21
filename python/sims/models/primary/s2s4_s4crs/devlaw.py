"""Device law of unit s4crs: thin explicit-A01 wrappers around the gate-passed JART API plus a NEW analytic dI/dv.

Model functions come from ``partii_models.jart`` (read-only, gate-passed):

* port current  ``I(v, x) = -I_J(-v, N(x))``      (model_jart.md (P2); ``jart.current`` / ``jart.i_m``)
* port rate     ``f(v, x)``                       (model_jart.md (P3); ``jart.f``)
* raw diagnostics ``T`` (S13, unfloored) and ``gamma`` (S11)  (``jart.evaluate``)

New in this unit (not a model change): the analytic voltage derivative of the conduction law (C1)-(C3),
``dI_J/dV``, differentiated branch by branch in the expm1 form of A01.1.  The coefficient VALUES p1..p11 are taken
from the gate-passed ``jart._coeffs_neg`` / ``jart._coeffs_pos`` with the gate-passed constants
``jart._effective_constants``; only their V-derivatives are written here.  The port derivative is
``dI/dv(v, x) = +dI_J/dV(V = -v, N(x))``.  Amendment A02.1: this derivative is reported (S4-A06 minimum), so it is
checked against a 50-digit ``mpmath.diff`` of the gate-passed extended-precision law (:func:`dIdv_mp_reference`).

Every call passes ``use_expm1=True`` and (for rates) ``oor='legacy_zero'`` explicitly (A01.1, A01.5).
"""
from __future__ import annotations

import mpmath as mp
import numpy as np

from .common import jart, gate_circuits, USE_EXPM1, OOR, ARITH

_C = jart._effective_constants(jart.NOMINAL)


# ---------------------------------------------------------------------------------------------
# Port functions (model functions, imported)
# ---------------------------------------------------------------------------------------------
def native_current(V, N):
    """(C1)-(C3) native current ``I_J(V, N)`` [A] (gate-passed ``jart.current``, expm1 form)."""
    return jart.current(V, N, use_expm1=USE_EXPM1)


def port_current(v, x):
    """``I(v, x) = -I_J(-v, N(x))`` [A] (gate-passed ``jart.i_m``, expm1 form)."""
    return jart.i_m(v, x, use_expm1=USE_EXPM1)


def port_rate(v, x, *, log=None, check=True):
    """``f(v, x)`` [1/s] (gate-passed ``jart.f``, expm1 form, legacy-zero policy, guards asserted)."""
    return jart.f(v, x, oor=OOR, check=check, log=log, use_expm1=USE_EXPM1)


def port_eval(v, x, *, check=True):
    """Full (S1)-(S15) evaluation at the port voltage ``v`` and state ``x`` (``jart.evaluate`` at ``V = -v``).

    Returns the gate-passed :class:`jart.JartEval`; ``.T`` is the raw (unfloored) algebraic temperature of (S13) and
    ``.gamma`` the raw (unclipped) barrier parameter of (S11) (the primary JART asserts the guards instead of flooring
    or clipping, so these ARE the paper's raw diagnostics).
    """
    v = np.asarray(v, dtype=float)
    return jart.evaluate(-v, jart.N_of_x(x), oor=OOR, check=check, use_expm1=USE_EXPM1)


# ---------------------------------------------------------------------------------------------
# NEW: analytic voltage derivative of (C1)-(C3)
# ---------------------------------------------------------------------------------------------
def _sg_and_d(a, b, c, d, V):
    """Sigmoid ``Sg = a + (b-a)/(1+exp((V-c)/d))`` and its V-derivative."""
    e = np.exp((V - c) / d)
    den = 1.0 + e
    return a + (b - a) / den, -(b - a) * e / (d * den * den)


def _dcoeffs_neg(V):
    """V-derivatives of p1..p11 on the negative branch (C3n); p11' is returned as the derivative of q = 1/p11."""
    c = _C
    a0, a1, a2, a3, a4 = (c[f"n_p1_{k}"] for k in range(5))
    num = a1 * V + a2 * V ** 2
    den = 1.0 + a3 * V + a4 * V ** 2
    dp1 = a0 * ((a1 + 2.0 * a2 * V) * den - num * (a3 + 2.0 * a4 * V)) / den ** 2
    dp2 = np.zeros_like(V)
    dp3 = np.full_like(V, c["n_p3_1"])
    dp4 = c["n_p4_1"] * c["n_p4_2"] * np.exp(-c["n_p4_2"] * V)          # p4 = p4_0 - p4_1 exp(-p4_2 V)
    dp5 = c["n_p5_1"] + 2.0 * c["n_p5_2"] * V
    dp6 = np.zeros_like(V)
    dp7 = np.zeros_like(V)
    dp8 = np.zeros_like(V)
    _, dp9 = _sg_and_d(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], V)
    _, dp10 = _sg_and_d(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], V)
    _, dq = _sg_and_d(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V)   # q = 1/p11 = Sg11
    return dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, dp10, dq


def _dcoeffs_pos(V):
    """V-derivatives of p1..p11 on the positive branch (C3p); the last entry is d(1/p11)/dV."""
    c = _C
    z = np.zeros_like(V)
    dp5 = c["p_p5_1"] * c["p_p5_2"] * np.exp(-c["p_p5_2"] * V)          # p5 = p5_1 - p5_1 exp(-p5_2 V)
    dp6 = np.full_like(V, c["p_p6_1"])
    dp7 = c["p_p7_1"] - c["p_p7_2"] * c["p_p7_3"] * np.exp(-c["p_p7_3"] * V)
    dp8 = np.full_like(V, c["p_p8_1"])
    dp10 = c["p_p10_1"] + 2.0 * c["p_p10_2"] * V
    p11 = c["p_p11_0"] + c["p_p11_1"] * V + c["p_p11_2"] * V ** 2
    dp11 = c["p_p11_1"] + 2.0 * c["p_p11_2"] * V
    dq = -dp11 / p11 ** 2
    return z, z.copy(), z.copy(), z.copy(), dp5, dp6, dp7, dp8, z.copy(), dp10, dq


def native_dIdV(V, N, *, branch_at_zero: str = "model"):
    """Analytic ``dI_J/dV`` [S] of (C1)-(C3) at native voltage ``V`` [V] and ``N`` [1e26 m^-3] (expm1 form).

    ``branch_at_zero``: at ``V = 0`` the law switches branch (C2: ``V >= 0`` positive).  ``"model"`` uses the model's
    own branch rule (positive branch at V = 0, i.e. the right derivative); ``"neg"`` forces the negative-branch
    (left) derivative at V = 0.
    """
    V = np.atleast_1d(np.asarray(V, dtype=float))
    N = np.atleast_1d(np.asarray(N, dtype=float))
    V, N = np.broadcast_arrays(V, N)
    V = np.ascontiguousarray(V, dtype=float).reshape(-1)
    N = np.ascontiguousarray(N, dtype=float).reshape(-1)
    neg = V < 0.0
    if branch_at_zero == "neg":
        neg = V <= 0.0
    pos = ~neg
    p = [np.empty_like(V) for _ in range(11)]
    dp = [np.empty_like(V) for _ in range(11)]
    if neg.any():
        for dst, src in zip(p, jart._coeffs_neg(V[neg], _C)):
            dst[neg] = src
        for dst, src in zip(dp, _dcoeffs_neg(V[neg])):
            dst[neg] = src
    if pos.any():
        for dst, src in zip(p, jart._coeffs_pos(V[pos], _C)):
            dst[pos] = src
        for dst, src in zip(dp, _dcoeffs_pos(V[pos])):
            dst[pos] = src
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = p
    d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, dq = dp
    L = np.log(N / jart.NDMIN_FIT)
    # ExpLin term  E = p1*(p2*expm1(u) + (L - p3)),  u = (L - p3)/p4
    u = (L - p3) / p4
    B1 = p2 * np.expm1(u) + (L - p3)
    du = -d3 / p4 - u * d4 / p4
    dE = d1 * B1 + p1 * (d2 * np.expm1(u) + p2 * np.exp(u) * du - d3)
    # logistic term  G = p5 * base**(-q),  base = p6 + p7*M,  M = (p8*exp(L - p9))**(-p10),  q = 1/p11
    q = 1.0 / p11
    lnZ = np.log(p8) + (L - p9)
    M = np.exp(-p10 * lnZ)
    dM = M * (-(d10 * lnZ) - p10 * (d8 / p8 - d9))
    base = p6 + p7 * M
    dbase = d6 + d7 * M + p7 * dM
    bq = base ** (-q)
    dG = d5 * bq + p5 * bq * (-(dq * np.log(base)) - q * dbase / base)
    return dE + dG


def port_dIdv(v, x, *, branch_at_zero: str = "model"):
    """``dI/dv(v, x) = +dI_J/dV(-v, N(x))`` [S].  At ``v = 0`` the model branch is the positive native branch
    (``V = -v = 0 >= 0``), i.e. the derivative for ``v -> 0-``; ``branch_at_zero='neg'`` gives the ``v -> 0+`` side."""
    v = np.asarray(v, dtype=float)
    out = native_dIdV(-v, jart.N_of_x(x), branch_at_zero=branch_at_zero)
    shape = np.broadcast(v, np.asarray(x, dtype=float)).shape
    out = out.reshape(shape)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------------------------
# 50-digit reference derivative (A02.1)
# ---------------------------------------------------------------------------------------------
def dIdv_mp_reference(v: float, x: float, *, side: int = 0):
    """``dI/dv`` of the gate-passed 50-digit law ``port_current_mp`` by ``mpmath.diff`` at the float64 inputs.

    ``N(x)`` is the float64 ``jart.N_of_x(x)`` taken as an exact input (as in the float64 code).  ``side = 0``
    central (only away from the v = 0 branch switch), ``+1`` / ``-1`` one-sided derivative.
    """
    N = float(jart.N_of_x(float(x)))
    fn = lambda vv: gate_circuits.port_current_mp(vv, N)  # noqa: E731
    if side == 0:
        return mp.diff(fn, mp.mpf(v))
    return mp.diff(fn, mp.mpf(v), direction=side)


def raw_diagnostics(v, x) -> dict:
    """Raw temperature (S13) and gamma (S11) at port voltage ``v`` and state ``x`` without asserting the guards
    (diagnostic evaluation; the trajectories themselves are integrated with the guards asserted)."""
    ev = port_eval(v, x, check=False)
    return dict(T=np.asarray(ev.T), gamma=np.asarray(ev.gamma), I_native=np.asarray(ev.I))
