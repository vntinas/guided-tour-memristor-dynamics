"""Wei Lu (Chang 2011) volatile WOx node with the Du 2017 parameter set (primary lineage).

Written from ``specs/model_weilu_du2017.md`` (authoritative) and ``specs/newspec_box5.md``
(sections 4, 5.2, 5.3, 6, 7) only.  Citations below read ``W:<section>`` for
``model_weilu_du2017.md`` and ``B5:<section>`` for ``newspec_box5.md``.

Model (W:3, B5:4)
-----------------
* conduction (C1, W:3.1)   ``I(x,V) = (1-x) alpha (1-exp(-beta V)) + x gamma sinh(delta V)``
* drift (W:3.2)            ``D(V) = lambda (exp(eta1 V) - exp(-eta2 V))``              [1/s]
* state law (S1, W:3.2)    ``dx/dt = D(V) - x/tau``  (variant WL-D17-I = DU_nat, the primary variant)
* bound rule (W:3.4)       velocity set to zero at x=1 when f>0 and at x=0 when f<0 (projected flow)
* loaded node (L1, W:3.6b, B5:5.2)   ``V_m + R_L I(x,V_m) = V_s`` solved by a bracketed Brent search

Units: voltages in V, currents in A, times in s, resistances in ohm, ``x`` dimensionless in [0, 1].

Conventions (W:3.3, W:4)
------------------------
``PI``      Part I table values (regression set).
``DU_nat``  Du values with the Part I form, ``lambda = lambda_Du/2 = 5e-4 1/s`` (Du's own drift; WL-D17-I).
``DU_lit``  ``lambda = 1e-3 1/s`` inserted literally (factor-2 negative control; no Box 5 label).
``DU``      conduction law only (``alpha..delta`` are common to DU_nat and DU_lit).

Numerical choices that are *not* physics
----------------------------------------
* ``expm1`` is used for ``1 - exp(-beta V)`` and for ``exp(a) - exp(-b)``.  These are the same
  functions written without cancellation; no smoothing, no clipping, no exponent limiting (W:7 item 3).
* The loaded-node root is bracketed Brent on ``[min(0,V_s), max(0,V_s)]`` (W:3.6b; B5:5.2 for V_s >= 0).
  Brent's result is polished with at most three Newton steps (accepted only inside the bracket and only
  when the residual decreases) so that the KVL residual is rounding-limited (about 1e-16 V) even for
  ``R_L dI/dV`` of several hundred.  The residual is asserted <= 1e-12 V on every solve (B5:7.2, B5:7).
* Integration is segment by segment (restart at every source edge, B5:7) with DOP853 and a terminal
  event at the bound (B5:7).

The JART guards of the other gates (|gamma| < 0.9999, T >= T0, fitted voltage bands) do not apply:
this model has no JART device.  The guards asserted here are listed in ``GUARDS``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

EPS = float(np.finfo(float).eps)

#: Guards asserted in this module (recorded in metadata.json).
GUARDS = [
    "all parameters finite and > 0",
    "state x within [0,1] (1e-9 slack for integrator output; 1e-15 for closed forms)",
    "KVL bracket valid: g(lo) <= 0 <= g(hi) on [min(0,V_s), max(0,V_s)]",
    "KVL residual |V_m + R_L I - V_s| <= 1e-12 V on every solve",
    "no exponent clipping (math.exp raises OverflowError instead)",
    "solve_ivp success on every stage; terminal event at the bound, then hold",
    "current-inversion bracket found or NO_SOLUTION returned (never a number)",
]

KVL_RESIDUAL_LIMIT_V = 1e-12     # B5:7.2 acceptance, asserted on every solve
W_REF = 0.1                      # B5:6.6 reference state of R_ref (both variants)
STIM_RANGE_V = (0.8, 1.8)        # B5:6.7 Du stimulation range (domain flag)


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WLParams:
    """One convention of the Wei Lu node (W:4)."""
    name: str
    alpha: float      # A       Schottky channel saturation current
    beta: float       # 1/V
    gamma: float      # A       tunnelling channel prefactor
    delta: float      # 1/V     conduction sinh coefficient
    lam: float        # 1/s     drift prefactor in the Part I form (S1)
    eta1: float       # 1/V
    eta2: float       # 1/V
    tau: float        # s       relaxation time

    def __post_init__(self):
        for k in ("alpha", "beta", "gamma", "delta", "lam", "eta1", "eta2", "tau"):
            v = getattr(self, k)
            assert math.isfinite(v) and v > 0.0, f"parameter {k}={v} must be finite and > 0"


#: Part I regression set (W:4 table, TEX:1282-1289).
PI = WLParams("PI", alpha=0.5e-6, beta=0.5, gamma=4e-6, delta=2.0, lam=4.5, eta1=4e-3, eta2=4e-3, tau=10.0)
#: Du 2017 SI Table 1 with Du's own drift, lambda_PI = lambda_Du / 2 (W:3.3, WL-D17-I of B5:4.2).
DU_NAT = WLParams("DU_nat", alpha=1e-8, beta=0.5, gamma=1e-5, delta=4.0, lam=5e-4, eta1=8.0, eta2=8.0, tau=0.05)
#: Du numbers inserted literally into the Part I form (negative control, W:3.3).
DU_LIT = WLParams("DU_lit", alpha=1e-8, beta=0.5, gamma=1e-5, delta=4.0, lam=1e-3, eta1=8.0, eta2=8.0, tau=0.05)

CONVENTIONS = {"PI": PI, "DU_nat": DU_NAT, "DU_lit": DU_LIT, "DU": DU_NAT}   # 'DU' = conduction only


@dataclass(frozen=True)
class VariantII:
    """Constants of the ODE surrogate WL-D17-II (B5:4.2).  NOT Du's SI form, NOT adopted (W:3.5)."""
    lam_du: float = 1e-3       # 1/s
    eta: float = 8.0           # 1/V
    tau: float = 0.05          # s
    w_min: float = 0.1
    k: float = 3.0             # exponent of R(w)
    w_max: float = 1.0


VARIANT_II = VariantII()


@dataclass(frozen=True)
class OperatingPoint:
    """Pulse protocol of B5:3.2 / B5:6.1 (R-each)."""
    name: str
    Vw: float          # V   write amplitude
    tw: float          # s   write width
    Vr: float = 0.6    # V   read amplitude
    tr: float = 0.5e-3  # s  read width
    tg1: float = 0.0   # s   gap write -> read


OP_A = OperatingPoint("OP-A", Vw=1.5, tw=1.0e-3)      # SI Table 2 pulse
OP_P = OperatingPoint("OP-P", Vw=1.4, tw=0.5e-3)      # Du Fig. 1b pulse
OPERATING_POINTS = {"OP-A": OP_A, "OP-P": OP_P}


@dataclass(frozen=True)
class OdeSettings:
    """Integrator settings (B5:7 common requirements)."""
    method: str = "DOP853"
    rtol: float = 1e-10
    atol: float = 1e-13
    max_step: float = math.inf     # s
    kvl_xtol: float = 1e-15        # V   Brent xtol inside the right-hand side

    def divided(self, k: float = 10.0) -> "OdeSettings":
        """Tolerances divided by ``k`` (the gate's rerun).  ``max_step`` is unchanged."""
        return replace(self, rtol=self.rtol / k, atol=self.atol / k, kvl_xtol=self.kvl_xtol / k)

    def as_dict(self) -> dict:
        return {"method": self.method, "rtol": self.rtol, "atol": self.atol,
                "max_step_s": None if math.isinf(self.max_step) else self.max_step,
                "kvl_brent_xtol_V": self.kvl_xtol, "kvl_brent_rtol": 4.0 * EPS}


# ---------------------------------------------------------------------------
# pointwise algebra
# ---------------------------------------------------------------------------
def conduction(x: float, V: float, p: WLParams) -> float:
    """Eq. (C1), W:3.1.  ``1-exp(-beta V)`` is evaluated as ``-expm1(-beta V)``.  [A]"""
    return (1.0 - x) * p.alpha * (-math.expm1(-p.beta * V)) + x * p.gamma * math.sinh(p.delta * V)


def dI_dV(x: float, V: float, p: WLParams) -> float:
    """dI/dV = (1-x) alpha beta exp(-beta V) + x gamma delta cosh(delta V) > 0 (W:3.1).  [S]"""
    return (1.0 - x) * p.alpha * p.beta * math.exp(-p.beta * V) + x * p.gamma * p.delta * math.cosh(p.delta * V)


def dI_dx(x: float, V: float, p: WLParams) -> float:
    """dI/dx = gamma sinh(delta V) - alpha (1 - exp(-beta V)) (W:3.1).  [A]"""
    return p.gamma * math.sinh(p.delta * V) - p.alpha * (-math.expm1(-p.beta * V))


def drift(V: float, p: WLParams) -> float:
    """D(V) = lambda (exp(eta1 V) - exp(-eta2 V)) (W:3.2), written with expm1.  [1/s]"""
    return p.lam * (math.expm1(p.eta1 * V) - math.expm1(-p.eta2 * V))


def d_drift_dV(V: float, p: WLParams) -> float:
    """dD/dV = lambda (eta1 exp(eta1 V) + eta2 exp(-eta2 V)).  [1/(s V)]"""
    return p.lam * (p.eta1 * math.exp(p.eta1 * V) + p.eta2 * math.exp(-p.eta2 * V))


def f_smooth(x: float, V: float, p: WLParams) -> float:
    """Smooth (unguarded) right-hand side of (S1): ``D(V) - x/tau``.  [1/s]"""
    return drift(V, p) - x / p.tau


def dxdt_partI(x: float, V: float, p: WLParams, win: bool = True) -> float:
    """Part I state derivative with window and guards, transcribed from W:3.4 (``ML:dxdt.m:21-33``).

    ``window`` multiplies the drift only; the two exact-equality guards zero the velocity at x == 1
    (dxdt > 0) and x == 0 (dxdt < 0).  Used for the pointwise vectors G2, G7, G8 and for the bound rule.
    """
    if win:
        window = min((1.0 if (V >= 0.0 and x <= 1.0) else 0.0) + (1.0 if (V < 0.0 and x >= 0.0) else 0.0), 1.0)
    else:
        window = 1.0
    d = window * drift(V, p) - x / p.tau
    if win and x == 1.0 and d > 0.0:
        d = 0.0
    elif win and x == 0.0 and d < 0.0:
        d = 0.0
    return d


def x_star(V: float, p: WLParams) -> float:
    """Interior equilibrium ``x*(V) = tau D(V)`` (W:3.7; ``2 lambda tau sinh(eta V)`` for eta1 = eta2).  [1]"""
    return p.tau * drift(V, p)


def v_sat(p: WLParams) -> float:
    """``V_sat = asinh(1/(2 lambda tau))/eta`` where ``x*(V_sat) = 1`` (W:3.4, W:3.7, B5:5.3).  [V]"""
    assert p.eta1 == p.eta2, "closed form requires eta1 == eta2"
    return math.asinh(1.0 / (2.0 * p.lam * p.tau)) / p.eta1


def window_R(w: float, vp: VariantII = VARIANT_II) -> float:
    """Du SI window ``R(w) = 1 - exp(3 w)/exp(3 w_max)`` (W:3.5 (SI-4), TV-W1 group G10).

    Evaluated as ``-expm1(k (w - w_max))`` (identical function, no cancellation near w_max).
    """
    return -math.expm1(vp.k * (w - vp.w_max))


def dwindow_R(w: float, vp: VariantII = VARIANT_II) -> float:
    """R'(w) = -3 exp(3 (w - 1)) (B5:4.2)."""
    return -vp.k * math.exp(vp.k * (w - vp.w_max))


def f_II(w: float, V: float, vp: VariantII = VARIANT_II) -> float:
    """ODE surrogate of Du's SI model (B5:4.2): ``lam_du sinh(eta V) R(w) - (w - w_min)/tau``.

    Labelled: NOT Du's SI form (W:3.5, D12) and NOT adopted (DEC-WL-VARIANT).  Algebra only.  [1/s]
    """
    return vp.lam_du * math.sinh(vp.eta * V) * window_R(w, vp) - (w - vp.w_min) / vp.tau


def df_II_dw(w: float, V: float, vp: VariantII = VARIANT_II) -> float:
    """Partial derivative of ``f_II`` with respect to w at fixed V.  [1/s]"""
    return vp.lam_du * math.sinh(vp.eta * V) * dwindow_R(w, vp) - 1.0 / vp.tau


def r_m(x: float, V: float, p: WLParams) -> float:
    """Chord resistance ``R_m = V/I(x,V)`` (TV-W1 group G9).  [ohm]"""
    return V / conduction(x, V, p)


def r_ref(op: OperatingPoint, p: WLParams = DU_NAT) -> float:
    """``R_ref = V_w / I(w_ref, V_w)`` with ``w_ref = 0.1`` (B5:6.6).  [ohm]"""
    return op.Vw / conduction(W_REF, op.Vw, p)


# ---------------------------------------------------------------------------
# implicit equations
# ---------------------------------------------------------------------------
def inverse_voltage(x: float, i_in: float, p: WLParams, xtol: float = 1e-15) -> Optional[float]:
    """Voltage ``V`` with ``I(x,V) = i_in`` (W:3.6a); ``None`` means NO_SOLUTION.

    A root exists for every ``i_in`` when ``x > 0``; at ``x == 0`` the current is bounded above by
    ``alpha``, so ``i_in >= alpha`` has no solution (W:3.6a, W:7 item 5).  The bracket starts at
    ``[0, 1]`` (or ``[-1, 0]``) and is doubled until the residual changes sign, then Brent (W:3.6a
    "recommended for re-implementation").  Never returns 0.0 silently.  [V]
    """
    assert 0.0 <= x <= 1.0 and math.isfinite(i_in)
    if i_in == 0.0:
        return 0.0
    if x == 0.0 and i_in >= p.alpha:
        return None
    def res(V):
        return conduction(x, V, p) - i_in
    sgn = 1.0 if i_in > 0 else -1.0
    edge = 1.0
    r_edge = res(sgn * edge)
    while sgn * r_edge < 0.0:                    # residual still has the sign of its value at V = 0
        edge *= 2.0
        if p.delta * edge > 600.0:
            return None                          # no sign change before sinh overflows
        r_edge = res(sgn * edge)
    lo, hi = (0.0, sgn * edge) if sgn > 0 else (sgn * edge, 0.0)
    return brentq(res, lo, hi, xtol=xtol, rtol=4.0 * EPS, maxiter=500)


def kvl_residual(w: float, Vs: float, Vm: float, RL: float, p: WLParams) -> float:
    """``g = V_m + R_L I(w, V_m) - V_s`` (B5:5.2; the negative of (L1) in W:3.6b).  [V]"""
    return Vm + RL * conduction(w, Vm, p) - Vs


def solve_kvl(w: float, Vs: float, RL: float, p: WLParams, xtol: float = 1e-15) -> tuple[float, float]:
    """Device voltage of the series-loaded node (L1) and its residual ``|g|`` [V].

    The unique root lies in ``[min(0,V_s), max(0,V_s)]`` (W:3.6b, B5:5.2).  Brent on that bracket,
    ``xtol`` and ``rtol = 4 eps``, then up to three safeguarded Newton polishing steps.
    ``R_L == 0`` or ``V_s == 0`` are exact (``g(V_s) = 0`` resp. ``g(0) = 0``).
    """
    assert RL >= 0.0 and math.isfinite(Vs) and math.isfinite(w)
    if RL == 0.0 or Vs == 0.0:
        return Vs, 0.0
    lo, hi = min(0.0, Vs), max(0.0, Vs)

    def g(V):
        return V + RL * conduction(w, V, p) - Vs

    glo, ghi = g(lo), g(hi)
    assert glo <= 0.0 <= ghi, f"KVL bracket invalid: g({lo})={glo}, g({hi})={ghi} (w={w}, Vs={Vs}, RL={RL})"
    V = brentq(g, lo, hi, xtol=xtol, rtol=4.0 * EPS, maxiter=500)
    gv = g(V)
    for _ in range(3):
        Vn = V - gv / (1.0 + RL * dI_dV(w, V, p))
        gn = g(Vn)
        if lo <= Vn <= hi and abs(gn) < abs(gv):
            V, gv = Vn, gn
        else:
            break
    assert abs(gv) <= KVL_RESIDUAL_LIMIT_V, f"KVL residual {gv} V exceeds {KVL_RESIDUAL_LIMIT_V}"
    return V, abs(gv)


def dVm_dw(w: float, Vm: float, RL: float, p: WLParams) -> float:
    """``dV_m/dw = - R_L dI/dw / (1 + R_L dI/dV)`` (B5:5.2); <= 0 for V_s >= 0.  [V]"""
    return -RL * dI_dx(w, Vm, p) / (1.0 + RL * dI_dV(w, Vm, p))


# ---------------------------------------------------------------------------
# loaded-node state laws (algebra only, used by TV-W2 and the integrator)
# ---------------------------------------------------------------------------
def loaded_F_I(w: float, Vs: float, RL: float, p: WLParams, xtol: float = 1e-15) -> dict:
    """Variant I loaded state law ``F = f_I(w, V_m)`` and ``dF/dw`` (B5:5.2).

    ``dF/dw = D'(V_m) dV_m/dw - 1/tau`` (``= 2 lambda eta cosh(eta V_m) dV_m/dw - 1/tau`` for eta1 = eta2).
    Also returns the bound-guarded value ``F_guarded`` (B5:4.2 bound rule, W:3.4).
    """
    Vm, res = solve_kvl(w, Vs, RL, p, xtol)
    dvm = dVm_dw(w, Vm, RL, p)
    F = drift(Vm, p) - w / p.tau
    dF = d_drift_dV(Vm, p) * dvm - 1.0 / p.tau
    Fg = F
    if w >= 1.0 and F > 0.0:
        Fg = 0.0
    elif w <= 0.0 and F < 0.0:
        Fg = 0.0
    return {"V_m": Vm, "residual": res, "dVm_dw": dvm, "F": F, "dF_dw": dF, "F_guarded": Fg}


def loaded_F_II(w: float, Vs: float, RL: float, p: WLParams, vp: VariantII = VARIANT_II,
                xtol: float = 1e-15) -> dict:
    """Variant II (ODE surrogate, algebra only) loaded law and ``dF/dw`` (B5:5.2)."""
    Vm, res = solve_kvl(w, Vs, RL, p, xtol)
    dvm = dVm_dw(w, Vm, RL, p)
    F = f_II(w, Vm, vp)
    dF = (vp.lam_du * vp.eta * math.cosh(vp.eta * Vm) * dvm * window_R(w, vp)
          + vp.lam_du * math.sinh(vp.eta * Vm) * dwindow_R(w, vp) - 1.0 / vp.tau)
    return {"V_m": Vm, "residual": res, "dVm_dw": dvm, "F": F, "dF_dw": dF}


def w_dc_bare_I(Vs: float, p: WLParams) -> float:
    """Bare variant I DC operating point ``min(1, 2 lambda tau sinh(eta V_s))`` (B5:5.3), V_s >= 0."""
    assert Vs >= 0.0
    return min(1.0, x_star(Vs, p))


def w_dc_numeric(F: Callable[[float], float]) -> tuple[float, str]:
    """Zero of a strictly decreasing ``F(w)`` on [0,1], or the bound (B5:5.3, B5:5.4 consequence 1).

    Returns ``(w_dc, kind)`` with kind in ``interior``, ``bound_upper`` (F(1) >= 0), ``bound_lower`` (F(0) <= 0).
    """
    F0, F1 = F(0.0), F(1.0)
    if F1 >= 0.0:
        return 1.0, "bound_upper"
    if F0 <= 0.0:
        return 0.0, "bound_lower"
    return brentq(F, 0.0, 1.0, xtol=1e-16, rtol=4.0 * EPS, maxiter=500), "interior"


def vs_sat_closed_form(RL: float, p: WLParams) -> float:
    """Loaded variant I saturation source voltage ``V_sat + R_L I(1, V_sat)`` (B5:5.3 item 1).

    At w = 1 the Schottky weight ``(1-w)`` vanishes, so ``I(1, V) = gamma sinh(delta V)``.  [V]
    """
    vs = v_sat(p)
    return vs + RL * p.gamma * math.sinh(p.delta * vs)


def central_diff4(fun: Callable[[float], float], x: float, h: float) -> float:
    """Fourth-order central difference (Richardson of two second-order stencils)."""
    return (-fun(x + 2 * h) + 8.0 * fun(x + h) - 8.0 * fun(x - h) + fun(x - 2 * h)) / (12.0 * h)


# ---------------------------------------------------------------------------
# closed-form segments and trains (bare node)
# ---------------------------------------------------------------------------
def segment_closed_form(x0: float, V: float, dt: float, p: WLParams) -> tuple[float, dict]:
    """Exact state after a constant-V segment of the bare node with the bound rule (W:3.7, B5:5.5).

    ``x(dt) = x_inf + (x0 - x_inf) exp(-dt/tau)``, ``x_inf = tau D(V)`` (E1), written as
    ``x0 e^{-dt/tau} - x_inf expm1(-dt/tau)``.  If ``x_inf > 1`` the state reaches 1 at
    ``t_hit = tau ln((x_inf - x0)/(x_inf - 1))`` and holds there; if ``x_inf < 0`` it reaches 0 at
    ``t_hit = tau ln((x0 - x_inf)/(-x_inf))`` and holds (W:3.7).  Returns ``(x_end, info)``.
    """
    assert -1e-15 <= x0 <= 1.0 + 1e-15 and dt >= 0.0
    xinf = p.tau * drift(V, p)
    if xinf > 1.0:                                     # f(1,V) = (xinf - 1)/tau > 0: upper bound active
        if x0 >= 1.0:
            return 1.0, {"clamp": "upper", "t_hit": 0.0}
        t_hit = p.tau * math.log((xinf - x0) / (xinf - 1.0))
        if t_hit < dt:
            return 1.0, {"clamp": "upper", "t_hit": t_hit}
    elif xinf < 0.0:                                   # f(0,V) = xinf/tau < 0: lower bound active
        if x0 <= 0.0:
            return 0.0, {"clamp": "lower", "t_hit": 0.0}
        t_hit = p.tau * math.log((x0 - xinf) / (-xinf))
        if t_hit < dt:
            return 0.0, {"clamp": "lower", "t_hit": t_hit}
    x_end = x0 * math.exp(-dt / p.tau) - xinf * math.expm1(-dt / p.tau)
    assert -1e-15 <= x_end <= 1.0 + 1e-15, f"closed-form state {x_end} left [0,1]"
    return x_end, {"clamp": None, "t_hit": None}


@dataclass(frozen=True)
class Protocol:
    """Rate-controlled pulse train (B5:6.1 R-each; ``read=False`` gives R-none / TV-W1 G5)."""
    Vw: float
    tw: float
    T: float
    Vr: float = 0.6
    tr: float = 0.5e-3
    tg1: float = 0.0
    read: bool = True

    @property
    def tz(self) -> float:
        """Recovery time ``T - t_w - t_g1 - t_r`` (B5:6.1); ``T - t_w`` without a read."""
        z = self.T - self.tw - (self.tg1 + self.tr if self.read else 0.0)
        assert z >= -1e-15, "pulse does not fit into the period"
        return max(z, 0.0)

    def stages(self) -> list[tuple[str, float, float]]:
        """``[(name, source voltage, duration)]`` in order W, G1, R, Z; zero-length stages are omitted."""
        st = [("W", self.Vw, self.tw)]
        if self.read:
            if self.tg1 > 0.0:
                st.append(("G1", 0.0, self.tg1))
            st.append(("R", self.Vr, self.tr))
        if self.tz > 0.0:
            st.append(("Z", 0.0, self.tz))
        return st

    @property
    def max_step(self) -> float:
        """B5:7 common requirement: ``max_step <= min(t_w, t_r)/20``."""
        return min(self.tw, self.tr if self.read else self.tw) / 20.0


def op_protocol(op: OperatingPoint, T: float, read: bool = True) -> Protocol:
    return Protocol(Vw=op.Vw, tw=op.tw, T=T, Vr=op.Vr, tr=op.tr, tg1=op.tg1, read=read)


def train_closed_form(p: WLParams, proto: Protocol, n_periods: int, x0: float = 0.0) -> dict:
    """Closed-form chain of the segment solution (E1) over ``n_periods`` periods (bare node).

    Records, for pulse n = 1..n_periods: ``x_before`` (start of period), ``x_after_write``,
    ``x_end_read`` (if a read is present), ``x_end_period``, the per-stage clamp info and the
    first pulse index with upper-bound contact.
    """
    out = {"x_before": [], "x_after_write": [], "x_end_read": [], "x_end_period": [], "clamp": [],
           "first_clamp_pulse": None}
    x = x0
    for n in range(1, n_periods + 1):
        out["x_before"].append(x)
        stage_clamps = {}
        for name, V, dt in proto.stages():
            x, info = segment_closed_form(x, V, dt, p)
            if info["clamp"]:
                stage_clamps[name] = info
                if out["first_clamp_pulse"] is None and info["clamp"] == "upper":
                    out["first_clamp_pulse"] = n
            if name == "W":
                out["x_after_write"].append(x)
            elif name == "R":
                out["x_end_read"].append(x)
        out["x_end_period"].append(x)
        out["clamp"].append(stage_clamps)
    return out


def pulse_map_E2(x: float, p: WLParams, Vw: float, tw: float, T: float) -> float:
    """Unclamped period map (E2, W:3.7) for write + rest (no read): valid while no bound is reached."""
    return (math.exp(-T / p.tau) * x
            + p.tau * drift(Vw, p) * (-math.expm1(-tw / p.tau)) * math.exp(-(T - tw) / p.tau))


# ---------------------------------------------------------------------------
# ODE integration (bare or series-loaded node), segment by segment
# ---------------------------------------------------------------------------
class Node:
    """Device plus optional series resistor; counts right-hand-side work and the worst KVL residual."""

    def __init__(self, p: WLParams, RL: float = 0.0, settings: OdeSettings = OdeSettings()):
        self.p, self.RL, self.settings = p, float(RL), settings
        self.max_kvl_residual = 0.0
        self.n_kvl_solves = 0
        self.n_rhs = 0

    def vm(self, w: float, Vs: float) -> float:
        V, res = solve_kvl(w, Vs, self.RL, self.p, self.settings.kvl_xtol)
        self.n_kvl_solves += 1
        if res > self.max_kvl_residual:
            self.max_kvl_residual = res
        return V

    def f(self, w: float, Vs: float) -> float:
        """Unguarded state law at the device voltage given by the KVL: ``D(V_m) - w/tau``."""
        return f_smooth(w, self.vm(w, Vs), self.p)

    def current(self, w: float, Vs: float) -> float:
        return conduction(w, self.vm(w, Vs), self.p)


@dataclass
class StageResult:
    w_end: float
    int_I: float            # A s   integral of the device current over the stage
    int_Vm: float           # V s   integral of the device voltage over the stage
    clamp: Optional[str]    # None | 'upper' | 'lower'
    t_hit: Optional[float]  # s     time of bound contact inside the stage
    dt: float
    Vm_start: float
    Vm_end: float
    nfev: int
    _w_of_t: Callable[[float], float]

    def w_at(self, t: float) -> float:
        return self._w_of_t(t)


def integrate_stage(node: Node, w0: float, Vs: float, dt: float) -> StageResult:
    """Integrate one constant-source stage with the bound rule (W:3.4, B5:7).

    Terminal event ``w - 1 = 0`` (increasing) when ``f(1, V_m(1)) > 0``; ``w - 0 = 0`` (decreasing) when
    ``f(0, V_m(0)) < 0``.  After the event the state is held at the bound until the stage ends (the source
    is constant inside a stage, so the sign of ``f`` at the bound cannot change).  A stage that starts at
    the bound with ``f`` pointing outward is held from the start.  The augmented integrals
    ``int I dt`` and ``int V_m dt`` are carried as scaled states.
    """
    p, st = node.p, node.settings
    assert dt >= 0.0 and -1e-9 <= w0 <= 1.0 + 1e-9, f"stage start state {w0} outside [0,1]"
    Vm0 = node.vm(w0, Vs)
    if dt == 0.0:
        return StageResult(w0, 0.0, 0.0, None, None, 0.0, Vm0, Vm0, 0, lambda t: w0)
    f_up, f_lo = node.f(1.0, Vs), node.f(0.0, Vs)

    def hold(bound: float, kind: str, t_hit: float, int_I0=0.0, int_V0=0.0, nfev=0):
        Vm_b = node.vm(bound, Vs)
        I_b = conduction(bound, Vm_b, p)
        return StageResult(bound, int_I0 + I_b * (dt - t_hit), int_V0 + Vm_b * (dt - t_hit), kind, t_hit, dt,
                           Vm0, Vm_b, nfev, lambda t, b=bound: b)

    if w0 >= 1.0 and f_up > 0.0:
        return hold(1.0, "upper", 0.0)
    if w0 <= 0.0 and f_lo < 0.0:
        return hold(0.0, "lower", 0.0)

    I_scale = abs(conduction(w0, Vm0, p)) or 1.0
    V_scale = abs(Vs) or 1.0

    def rhs(t, y):
        w = y[0]
        Vm = node.vm(w, Vs)
        node.n_rhs += 1
        return [drift(Vm, p) - w / p.tau, conduction(w, Vm, p) / I_scale, Vm / V_scale]

    events = []
    if f_up > 0.0 and w0 < 1.0:
        ev = lambda t, y: y[0] - 1.0            # noqa: E731
        ev.terminal, ev.direction = True, 1.0
        events.append(ev)
    if f_lo < 0.0 and w0 > 0.0:
        ev2 = lambda t, y: y[0]                 # noqa: E731
        ev2.terminal, ev2.direction = True, -1.0
        events.append(ev2)
    sol = solve_ivp(rhs, (0.0, dt), [w0, 0.0, 0.0], method=st.method, rtol=st.rtol,
                    atol=[st.atol, st.atol, st.atol], max_step=st.max_step, events=events or None,
                    dense_output=True)
    assert sol.success, f"solve_ivp failed: {sol.message}"
    if sol.status == 1:
        k = next(i for i, te in enumerate(sol.t_events) if len(te))
        t_hit, y_hit = float(sol.t_events[k][0]), sol.y_events[k][0]
        kind = "upper" if events[k].direction > 0 else "lower"
        bound = 1.0 if kind == "upper" else 0.0

        def w_of_t(t, sol=sol, t_hit=t_hit, bound=bound):
            return bound if t >= t_hit else float(sol.sol(t)[0])
        res = hold(bound, kind, t_hit, y_hit[1] * I_scale, y_hit[2] * V_scale, sol.nfev)
        res._w_of_t = w_of_t
        return res
    w_end = float(sol.y[0, -1])
    assert -1e-9 <= w_end <= 1.0 + 1e-9, f"integrated state {w_end} left [0,1]"
    Vm_end = node.vm(w_end, Vs)
    return StageResult(w_end, float(sol.y[1, -1]) * I_scale, float(sol.y[2, -1]) * V_scale, None, None, dt,
                       Vm0, Vm_end, sol.nfev, lambda t, sol=sol: float(sol.sol(t)[0]))


def time_outside_range(res: StageResult, node: Node, Vs: float, lo: float, hi: float) -> float:
    """Fraction of the stage in which ``V_m`` is outside ``[lo, hi]`` (B5:6.7 domain flag).

    ``V_m(t)`` is monotone inside a constant-source stage (w is monotone; dV_m/dw has one sign), so the
    outside set is a union of at most two end intervals whose boundaries are found by Brent.
    """
    if res.dt == 0.0:
        return 0.0
    vm_t = lambda t: node.vm(res.w_at(t), Vs)     # noqa: E731
    v0, v1 = vm_t(0.0), vm_t(res.dt)

    def crossing(level):
        return brentq(lambda t: vm_t(t) - level, 0.0, res.dt, xtol=1e-15, rtol=4.0 * EPS)

    meas = 0.0
    # below lo
    if v0 < lo and v1 < lo:
        meas += res.dt
    elif (v0 - lo) * (v1 - lo) < 0.0:
        tc = crossing(lo)
        meas += tc if v0 < lo else res.dt - tc
    # above hi (disjoint from "below lo" because lo < hi)
    if v0 > hi and v1 > hi:
        meas += res.dt
    elif (v0 - hi) * (v1 - hi) < 0.0:
        tc = crossing(hi)
        meas += tc if v0 > hi else res.dt - tc
    return meas / res.dt


def run_train(node: Node, proto: Protocol, n_periods: int, w0: float = 0.0) -> dict:
    """Segmented ODE train over ``n_periods`` periods (B5:6.1, B5:6.2 sampling indices).

    Per period n: ``w_before`` (``w_n``), ``w_after_write`` (``w_n^+``), ``w_end_read``, ``w_end_period``
    (= ``w_{n+1}``), the read-window average current ``y_bar`` (and start / mid / end / frozen), the
    write and read device-voltage ranges, bound contacts and the fraction of write time outside the
    Du stimulation range.
    """
    out = {k: [] for k in ("w_before", "w_after_write", "w_end_read", "w_end_period", "y_bar", "y_start",
                           "y_mid", "y_end", "y_frozen", "Vm_write_start", "Vm_write_end", "Vm_write_avg",
                           "Vm_read_avg", "Vm_read_start", "Vm_read_end", "frac_write_outside_stim_range",
                           "clamp", "clamp_t_hit_s")}
    w = w0
    for n in range(1, n_periods + 1):
        out["w_before"].append(w)
        clamps, hits = {}, {}
        for name, Vs, dt in proto.stages():
            res = integrate_stage(node, w, Vs, dt)
            if res.clamp:
                clamps[name], hits[name] = res.clamp, res.t_hit
            if name == "W":
                out["w_after_write"].append(res.w_end)
                out["Vm_write_start"].append(res.Vm_start)
                out["Vm_write_end"].append(res.Vm_end)
                out["Vm_write_avg"].append(res.int_Vm / dt)
                out["frac_write_outside_stim_range"].append(
                    time_outside_range(res, node, Vs, *STIM_RANGE_V))
                w_plus = res.w_end
            elif name == "R":
                out["w_end_read"].append(res.w_end)
                out["y_bar"].append(res.int_I / dt)
                out["y_start"].append(conduction(w, node.vm(w, Vs), node.p))
                out["y_mid"].append(conduction(res.w_at(0.5 * dt), node.vm(res.w_at(0.5 * dt), Vs), node.p))
                out["y_end"].append(conduction(res.w_end, res.Vm_end, node.p))
                out["y_frozen"].append(conduction(w_plus, node.vm(w_plus, Vs), node.p))
                out["Vm_read_avg"].append(res.int_Vm / dt)
                out["Vm_read_start"].append(res.Vm_start)
                out["Vm_read_end"].append(res.Vm_end)
            w = res.w_end
        out["w_end_period"].append(w)
        out["clamp"].append(clamps)
        out["clamp_t_hit_s"].append(hits)
    out["first_clamp_pulse"] = next((n + 1 for n, c in enumerate(out["clamp"])
                                     if any(v == "upper" for v in c.values())), None)
    out["max_kvl_residual_V"] = node.max_kvl_residual
    out["n_kvl_solves"] = node.n_kvl_solves
    out["n_rhs_evaluations"] = node.n_rhs
    return out


def reference_read(node: Node, proto: Protocol, w_rest: float = 0.0) -> dict:
    """Reference read ``y_bar_0`` of the rest state (B5:6.2): the read stage applied before pulse 1."""
    assert proto.read
    res = integrate_stage(node, w_rest, proto.Vr, proto.tr)
    return {"y_bar_0": res.int_I / proto.tr, "w_end_read": res.w_end,
            "y_start": conduction(w_rest, node.vm(w_rest, proto.Vr), node.p)}
