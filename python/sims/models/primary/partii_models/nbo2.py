"""Messaris et al. 2021 NbO2-Mott threshold switch -- primary (Python) implementation.

Specification: ``PartII_sims/specs/model_nbo2.md`` (spec version 1, 2026-10-31), cited below as
[M §x].  Circuit equations are restated in ``newspec_section06.md`` §3 ([S6 §x]) and in
``newspec_b10_hybrid.md`` §2.1 / §3.1 ([B10 §x]); they were reconciled line by line with [M §5]
before coding (no equation difference found).

Device M* = memristive core M in series with the electrode resistance R_e [M §3.1].

* PRIMARY core: simplified generic memristor, Messaris Eqs. (21)-(24) [M §3.2], with the exact
  closed-form electrode split (no implicit solve) [M §3.2].
* OPTIONAL core: full 3D Poole-Frenkel law, Eqs. (1)-(7) [M §3.3]; implicit electrode split
  solved by bracketed root finding.  Used for acceptance checks only.
* Thermal resistance R_th(T) [M §3.4], named as frozen by DEC-NBO2-FORM:
    Form A  literal step, Eq. (8)                (primary; alias NbO2-PW)
    Form B  two-sigmoid slope 10 1/K, Eq. (11)   (mandatory twin; alias NbO2-L10)
    Form C  legacy 25 K logistic (not in paper)  (legacy explanation only; alias NbO2-L25)

Units: SI everywhere (V, A, Ohm, S, F, K, W, J/K, K/W, s).  Inside the Arrhenius exponents
E_a is in eV, k_B in eV/K and beta in eV*sqrt(m/V) [M §3, notation].

Form A branch convention.  Every function that needs R_th takes ``metallic``:
``None`` applies Eq. (8) literally (insulating for T <= T_C, metallic for T > T_C);
``True`` / ``False`` force the metallic / insulating branch.  The forced branch is what the
event-resolved integrator [M §7.3] uses inside a segment, and ``True`` at T = T_C is the
metallic-side limit "T_C+" of test-vector row NB142.  For Forms B and C ``metallic`` is ignored.

No clipping, flooring or smoothing is applied anywhere beyond the declared R_th form.
k_B = 8.62e-5 eV/K (Table I; DEC-NBO2-KB); the legacy 8.617e-5 is available only through an
explicit ``NbO2Params(kB=8.617e-5)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

FORMS = ("A", "B", "C")
FORM_ALIASES = {"A": "NbO2-PW", "B": "NbO2-L10", "C": "NbO2-L25"}  # DEC-NBO2-FORM, [B10 §2.1]


# --------------------------------------------------------------------------------------------
# Parameters  [M §4]
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NbO2Params:
    """Device parameters of [M §4] (Messaris Table I plus text values).

    Attribute (unit)            value        source [M §4]
    A      (m^2)                5.02e-15     Table I
    d      (m)                  8e-9         Table I
    Ea     (eV)                 0.301        Table I (printed unit eV/K is a misprint, D3)
    kB     (eV/K)               8.62e-5      Table I (DEC-NBO2-KB; legacy 8.617e-5, D2)
    Cth    (J/K)                1e-16        Table I
    sigma0 (S/m)                1.55e4       Table I
    TC     (K)                  1070         Table I
    beta   (eV sqrt(m/V))       2.5e-6       Table I (full PF core only)
    Tamb   (K)                  300          Table I
    Rins   (K/W)                1.27e6       Table I, R_th,ins
    Rmet   (K/W)                1.91e6       Table I, R_th,met
    Re     (Ohm)                300          Fig. 1 caption / text above Eq. (9)
    g      (1)                  0.986        text after Eq. (23)
    c      (1)                  1.008        text after Eq. (20)
    a0     (1)                  0.12         Fig. 3(a) annotation
    a1     (1)                  0.05         Fig. 3(a) annotation (unused by the simplified core)
    kB_slope (1/K)              10           Eq. (11), Form B slope
    w      (K)                  25           Form C width (legacy helper, not in the paper)
    """

    A: float = 5.02e-15
    d: float = 8e-9
    Ea: float = 0.301
    kB: float = 8.62e-5
    Cth: float = 1e-16
    sigma0: float = 1.55e4
    TC: float = 1070.0
    beta: float = 2.5e-6
    Tamb: float = 300.0
    Rins: float = 1.27e6
    Rmet: float = 1.91e6
    Re: float = 300.0
    g: float = 0.986
    c: float = 1.008
    a0: float = 0.12
    a1: float = 0.05
    kB_slope: float = 10.0
    w: float = 25.0

    @property
    def G0(self) -> float:
        """G0 = sigma0*(2*a0 + 1)*c*A/(2*d)  [S], Messaris Eq. (23) [M §3.2]."""
        return self.sigma0 * (2.0 * self.a0 + 1.0) * self.c * self.A / (2.0 * self.d)

    @property
    def gamma(self) -> float:
        """gamma = g*E_a/(2*k_B)  [K], exponent of Eq. (22) as used in Eqs. (33)-(34) [M §3.2]."""
        return self.g * self.Ea / (2.0 * self.kB)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["G0_derived_S"] = self.G0
        d["gamma_derived_K"] = self.gamma
        return d


DEFAULT = NbO2Params()


def _check_form(form: str) -> None:
    if form not in FORMS:
        raise ValueError(f"unknown R_th form {form!r}; expected one of {FORMS}")


def _assert_positive_T(T) -> None:
    """Eqs. (4), (5), (22) require T > 0 [M §2]."""
    if np.any(np.asarray(T) <= 0.0):
        raise ValueError("temperature must be > 0 K (Messaris Eqs. (4), (5), (22))")


# --------------------------------------------------------------------------------------------
# Simplified core  [M §3.2]
# --------------------------------------------------------------------------------------------
def G(T, p: NbO2Params = DEFAULT):
    """Core memductance G(T) = G0*exp(-gamma/T)  [S], Eq. (22) [M §3.2]."""
    _assert_positive_T(T)
    return p.G0 * np.exp(-p.gamma / np.asarray(T, dtype=float))


def dG_dT(T, p: NbO2Params = DEFAULT):
    """G'(T) = G0*gamma/T^2*exp(-gamma/T)  [S/K], Eq. (39) [M §3.6]."""
    T = np.asarray(T, dtype=float)
    return G(T, p) * p.gamma / T**2


# --------------------------------------------------------------------------------------------
# Thermal resistance, Forms A/B/C  [M §3.4]
# --------------------------------------------------------------------------------------------
def _is_metallic(T, p: NbO2Params, metallic: Optional[bool]):
    """Form A branch: Eq. (8) (T > T_C is metallic, T = T_C insulating) unless forced."""
    if metallic is None:
        return np.asarray(T, dtype=float) > p.TC
    return np.full(np.shape(T), bool(metallic))


def Rth(T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """Thermal resistance R_th(T)  [K/W]  [M §3.4].

    Form A: Eq. (8) step (R_ins for T <= T_C, R_met for T > T_C, or forced by ``metallic``).
    Form B: Eq. (11) in the stable identity form R_ins + (R_met - R_ins)*sigma(10*(T - T_C))
            [M §3.4 "Equivalent, numerically stable form"; S6 §2.1].
    Form C: R_ins + (R_met - R_ins)/(1 + exp(-(T - T_C)/w)), w = 25 K (legacy).
    """
    _check_form(form)
    T = np.asarray(T, dtype=float)
    if form == "A":
        return np.where(_is_metallic(T, p, metallic), p.Rmet, p.Rins)
    if form == "B":
        s = expit(p.kB_slope * (T - p.TC))
    else:
        s = expit((T - p.TC) / p.w)
    return p.Rins + (p.Rmet - p.Rins) * s


def dRth_dT(T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """dR_th/dT  [K/(W K)]  [M §3.4].

    Form A: 0 (piecewise constant; valid away from T = T_C, which the event procedure never
            evaluates inside a segment [M §5.2, §7.3]).
    Form B: Eq. (40) in the stable form 10*(R_met - R_ins)*s*(1 - s), s = sigma(10*(T - T_C)),
            with s*(1 - s) evaluated as sigma(x)*sigma(-x) so that it does not underflow to 0
            through 1 - s (row NB055).
    Form C: (R_met - R_ins)/w * s*(1 - s), s = sigma((T - T_C)/w).
    """
    _check_form(form)
    T = np.asarray(T, dtype=float)
    if form == "A":
        return np.zeros_like(T)
    if form == "B":
        x = p.kB_slope * (T - p.TC)
        return p.kB_slope * (p.Rmet - p.Rins) * expit(x) * expit(-x)
    x = (T - p.TC) / p.w
    return (p.Rmet - p.Rins) / p.w * expit(x) * expit(-x)


def Rth_formB_literal(T, p: NbO2Params = DEFAULT):
    """Literal two-sigmoid Eq. (11) [M §3.4] (for the identity test only; overflows for
    |T - T_C| > ~71 K in float64, giving 1/(1+inf) = 0, which is harmless here)."""
    T = np.asarray(T, dtype=float)
    with np.errstate(over="ignore"):
        return (p.Rins / (1.0 + np.exp(-p.kB_slope * (p.TC - T)))
                + p.Rmet / (1.0 + np.exp(-p.kB_slope * (T - p.TC))))


def dRth_formB_literal(T, p: NbO2Params = DEFAULT):
    """Literal Eq. (40) [M §3.4] (identity test only; NaN for large |T - T_C| in float64)."""
    T = np.asarray(T, dtype=float)
    k = p.kB_slope
    with np.errstate(over="ignore", invalid="ignore"):
        e1 = np.exp(k * (p.TC - T))
        e2 = np.exp(k * (T - p.TC))
        return k * p.Rmet * e1 / (1.0 + e1) ** 2 - k * p.Rins * e2 / (1.0 + e2) ** 2


def formA_jump(p: NbO2Params = DEFAULT) -> float:
    """dT/dt jump f_met - f_ins at T = T_C  [K/s] = (T_C - T_amb)*(1/R_ins - 1/R_met)/C_th,
    independent of V  [M §7.3 item 4; S6 §3.7]."""
    return (p.TC - p.Tamb) * (1.0 / p.Rins - 1.0 / p.Rmet) / p.Cth


# --------------------------------------------------------------------------------------------
# Full Poole-Frenkel core  [M §3.3]  (optional cross-check only)
# --------------------------------------------------------------------------------------------
def pf_b(T, v, p: NbO2Params = DEFAULT):
    """b(T, v) = beta*sqrt(|v|/d)/(k_B*T)  [1], Eq. (5) [M §3.3]."""
    _assert_positive_T(T)
    return p.beta * np.sqrt(np.abs(np.asarray(v, dtype=float)) / p.d) / (p.kB * np.asarray(T, dtype=float))


def _pf_bracket_scalar(b: float) -> float:
    """(1/b)^2*[1 + (b/2 - 1)*exp(b/2)] of Eq. (3) [M §3.3].

    For b < 2 the exact series sum_{n>=2} x^(n-2)*(n-1)/(4*n!), x = b/2 [M §3.3, limit at v -> 0],
    is summed until the term is below 1e-18 of the sum (no truncation at b^2, cf. [M §7.2]).
    For b >= 2 the closed form is used (no cancellation there).
    """
    if b < 2.0:
        x = 0.5 * b
        total = 0.0
        xpow = 1.0          # x^(n-2)
        fact = 2.0          # n!
        n = 2
        while True:
            term = xpow * (n - 1) / (4.0 * fact)
            total += term
            if term < 1e-18 * total or n > 60:
                break
            n += 1
            xpow *= x
            fact *= n
        return total
    return (1.0 + (0.5 * b - 1.0) * math.exp(0.5 * b)) / (b * b)


def pf_bracket(b):
    """Vectorised Eq. (3) bracket (see ``_pf_bracket_scalar``)."""
    b = np.asarray(b, dtype=float)
    out = np.vectorize(_pf_bracket_scalar, otypes=[float])(b)
    return out if out.ndim else float(out)


def s0(T, p: NbO2Params = DEFAULT):
    """s0(T) = sigma0*exp(-E_a/(2*k_B*T))  [S/m], Eq. (4) [M §3.3]."""
    _assert_positive_T(T)
    return p.sigma0 * np.exp(-p.Ea / (2.0 * p.kB * np.asarray(T, dtype=float)))


def G_full(T, v, p: NbO2Params = DEFAULT):
    """Full PF memductance G(T, v) = (A/d)*s0(T)*{bracket(b) + 1/2}  [S], Eq. (3) [M §3.3].
    At v = 0 this is (A/d)*s0(T)*5/8 (finite, Eq. (1))."""
    return (p.A / p.d) * s0(T, p) * (pf_bracket(pf_b(T, v, p)) + 0.5)


# --------------------------------------------------------------------------------------------
# Electrode algebra  [M §3.2 closed form; §3.3 implicit]
# --------------------------------------------------------------------------------------------
def electrode_split(v_m, T, p: NbO2Params = DEFAULT):
    """Closed-form split for the simplified core (Eqs. (9), (10), (21)) [M §3.2]:
    v = v_m/(1 + R_e*G(T)) (core voltage, V), i = G(T)*v_m/(1 + R_e*G(T)) (terminal = core
    current, A).  Returns (v_core_V, i_A)."""
    g_ = G(T, p)
    v_m = np.asarray(v_m, dtype=float)
    den = 1.0 + p.Re * g_
    return v_m / den, g_ * v_m / den


def electrode_split_full(v_m: float, T: float, p: NbO2Params = DEFAULT, xtol: float = 1e-17):
    """Implicit split for the full PF core [M §3.3]: solve h(v) = v*(1 + R_e*G(T, v)) - v_m = 0.

    h is strictly increasing, so the unique root has the sign of v_m and |v| in [0, |v_m|];
    it is bracketed and solved with brentq.  Returns (v_core_V, i_A)."""
    v_m = float(v_m)
    if v_m == 0.0:
        return 0.0, 0.0
    sgn = math.copysign(1.0, v_m)
    mag = abs(v_m)

    def h(u):
        return u * (1.0 + p.Re * float(G_full(T, u, p))) - mag

    u = brentq(h, 0.0, mag, xtol=xtol, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    v = sgn * u
    return v, float(G_full(T, v, p)) * v


# --------------------------------------------------------------------------------------------
# Thermal state equation  [M §3.2 Eq. (24); §3.5]
# --------------------------------------------------------------------------------------------
def dTdt_core(v_core, T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """dT/dt = G(T)*v^2/C_th - (T - T_amb)/(R_th(T)*C_th)  [K/s], Eq. (24), v = CORE voltage
    (core-only Joule heating [M §3.2])."""
    v_core = np.asarray(v_core, dtype=float)
    return (G(T, p) * v_core**2 - (np.asarray(T, dtype=float) - p.Tamb) / Rth(T, form, p, metallic)) / p.Cth


def dTdt_terminal(v_m, T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """Device state equation at terminal voltage v_m [M §3.5]:
    dT/dt = [G*v_m^2/(1 + R_e*G)^2 - (T - T_amb)/R_th(T)]/C_th  [K/s]."""
    g_ = G(T, p)
    v_m = np.asarray(v_m, dtype=float)
    heat = g_ * v_m**2 / (1.0 + p.Re * g_) ** 2
    return (heat - (np.asarray(T, dtype=float) - p.Tamb) / Rth(T, form, p, metallic)) / p.Cth


# --------------------------------------------------------------------------------------------
# DC curve of the bare core (Eqs. (25)-(26)) and of M* (terminal)  [M §3.6; S6 §3.7; B10 §2.1]
# --------------------------------------------------------------------------------------------
def dc_curve_core(T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """Core DC curve, parametric in T (R_e = 0) [M §3.6]:
    V = sqrt((T - T_amb)/(R_th(T)*G(T))) (Eq. 25), I = G(T)*V (Eq. 26).  Returns (V_V, I_A)."""
    T = np.asarray(T, dtype=float)
    g_ = G(T, p)
    V = np.sqrt((T - p.Tamb) / (Rth(T, form, p, metallic) * g_))
    return V, g_ * V


def dc_curve_terminal(T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """DC curve of M* = R_e + M (terminal voltage), parametric in T [S6 §3.2 N_T, §3.7; B10 §2.1]:
    v = sqrt((T - T_amb)/(R_th*G)), i = G*v, v_m = v*(1 + R_e*G).  Returns (v_m_V, i_A, v_core_V)."""
    v, i = dc_curve_core(T, form, p, metallic)
    return v * (1.0 + p.Re * G(T, p)), i, v


def dc_curve_terminal_dvm_dT(T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """d v_m/dT along the M* DC curve (analytic, including R_th' for Forms B/C)  [V/K].

    With u = (T - T_amb)/(R_th*G), v = sqrt(u), v_m = (1 + R_e*G)*v:
    u' = [R_th*G - (T - T_amb)*(R_th'*G + R_th*G')]/(R_th*G)^2,
    v_m' = R_e*G'*v + (1 + R_e*G)*u'/(2*v)."""
    T = np.asarray(T, dtype=float)
    g_, gp = G(T, p), dG_dT(T, p)
    R, Rp = Rth(T, form, p, metallic), dRth_dT(T, form, p, metallic)
    u = (T - p.Tamb) / (R * g_)
    up = (R * g_ - (T - p.Tamb) * (Rp * g_ + R * gp)) / (R * g_) ** 2
    v = np.sqrt(u)
    return p.Re * gp * v + (1.0 + p.Re * g_) * up / (2.0 * v)


def dc_landmarks_formA(p: NbO2Params = DEFAULT) -> dict:
    """B10 DC-curve landmarks of M* under Form A (NbO2-PW) [B10 §2.1] (TV-B2):
    upper fold (local max of v_m on the insulating branch), lower fold (local min), and the two
    end points T -> T_C- (R_ins) and T -> T_C+ (R_met).  Folds are roots of d v_m/dT = 0 on
    (T_amb, T_C) found by brentq on the sign changes of a 20001-point grid."""
    Tg = np.linspace(p.Tamb + 1e-3, p.TC, 20001)
    dv = dc_curve_terminal_dvm_dT(Tg, "A", p, metallic=False)
    folds = []
    for k in np.nonzero(np.sign(dv[:-1]) * np.sign(dv[1:]) < 0)[0]:
        Tf = brentq(lambda t: float(dc_curve_terminal_dvm_dT(t, "A", p, metallic=False)),
                    Tg[k], Tg[k + 1], xtol=1e-13, rtol=4.0 * np.finfo(float).eps)
        vm, i, v = dc_curve_terminal(Tf, "A", p, metallic=False)
        # second derivative sign by centred difference of the analytic first derivative
        h = 1e-3
        curv = float(dc_curve_terminal_dvm_dT(Tf + h, "A", p, False) - dc_curve_terminal_dvm_dT(Tf - h, "A", p, False))
        folds.append({"T_K": Tf, "v_m_V": float(vm), "i_A": float(i), "v_core_V": float(v),
                      "kind": "local_max" if curv < 0 else "local_min"})
    out = {}
    maxima = [f for f in folds if f["kind"] == "local_max"]
    minima = [f for f in folds if f["kind"] == "local_min"]
    if len(maxima) != 1 or len(minima) != 1:
        raise RuntimeError(f"expected one local max and one local min on the insulating branch, got {folds}")
    out["upper_fold"] = maxima[0]
    out["lower_fold"] = minima[0]
    for name, met in (("TC_minus", False), ("TC_plus", True)):
        vm, i, v = dc_curve_terminal(p.TC, "A", p, metallic=met)
        out[name] = {"T_K": p.TC, "v_m_V": float(vm), "i_A": float(i), "v_core_V": float(v)}
    return out


# --------------------------------------------------------------------------------------------
# Small-signal chain of the bare core at a stationary state  [M §3.6]
# --------------------------------------------------------------------------------------------
def small_signal_core(V: float, T: float, form: str, p: NbO2Params = DEFAULT,
                      metallic: Optional[bool] = None) -> dict:
    """Messaris Eqs. (30)-(51) at Q = (V, T), core M alone (R_e = 0) [M §3.6].

    a11 = G'(T)*V, a12 = G(T), b11 = V^2*G'/C_th - [R_th*C_th - (T - T_amb)*R_th'*C_th]/(R_th*C_th)^2,
    b12 = 2*V*G0*exp(-gamma/T)/C_th, c0 = a11*b12 - a12*b11, R1 = -b11/c0,
    R2 = (c0 + a12*b11)/(a12*c0), L = (c0 + a12*b11)/c0^2 (printed "C(Q)" read as c0(Q), D7),
    p = -c0/a12, z = b11.

    R2 and L are evaluated with the exact algebraic identity c0 + a12*b11 = a11*b12 (it follows
    from Eq. (45)); the literal numerators are returned as ``R2_literal`` / ``L_literal`` so that
    the cancellation-free form can be checked against them.
    """
    g_, gp = float(G(T, p)), float(dG_dT(T, p))
    R, Rp = float(Rth(T, form, p, metallic)), float(dRth_dT(T, form, p, metallic))
    a11 = gp * V
    a12 = g_
    b11 = V * V * gp / p.Cth - (R * p.Cth - (T - p.Tamb) * Rp * p.Cth) / (R * p.Cth) ** 2
    b12 = 2.0 * V * p.G0 * math.exp(-p.gamma / T) / p.Cth
    c0 = a11 * b12 - a12 * b11
    num = a11 * b12                      # == c0 + a12*b11 exactly
    num_lit = c0 + a12 * b11
    return {
        "a11": a11, "a12": a12, "b11": b11, "b12": b12, "c0": c0,
        "R1_ohm": -b11 / c0,
        "R2_ohm": num / (a12 * c0),
        "L_H": num / c0**2,
        "R2_literal_ohm": num_lit / (a12 * c0),
        "L_literal_H": num_lit / c0**2,
        "pole_per_s": -c0 / a12,
        "zero_per_s": b11,
        "I_A": g_ * V,
    }


# --------------------------------------------------------------------------------------------
# Root enumeration helper (brentq on grid sign changes)  [S6 §5.2 "Root solving"]
# --------------------------------------------------------------------------------------------
def _grid_roots(func, grid: np.ndarray, xtol: float = 1e-12) -> list[float]:
    """All roots of a scalar function on ``grid`` (sign changes + exact zeros), brentq refined
    with xtol = 1e-12 K [S6 §5.2]."""
    vals = np.asarray(func(grid), dtype=float)
    roots = []
    for k in range(len(grid) - 1):
        a, b = vals[k], vals[k + 1]
        if a == 0.0:
            roots.append(float(grid[k]))
        elif a * b < 0.0:
            roots.append(brentq(lambda t: float(func(t)), grid[k], grid[k + 1],
                                xtol=xtol, rtol=4.0 * np.finfo(float).eps, maxiter=500))
    if vals[-1] == 0.0:
        roots.append(float(grid[-1]))
    return roots


def _T_grid(form: str, p: NbO2Params, T_lo: float, T_hi: float, n: int = 20001, n_band: int = 2001):
    """Grid of >= 20001 points on [T_lo, T_hi], plus >= 2001 points on [T_C - 2, T_C + 2] for
    the smooth forms [S6 §5.2]."""
    g = np.linspace(T_lo, T_hi, n)
    if form in ("B", "C"):
        g = np.union1d(g, np.linspace(p.TC - 2.0, p.TC + 2.0, n_band))
    return g


def stationary_T_core(V: float, form: str, p: NbO2Params = DEFAULT, T_hi: float = 2500.0) -> list[dict]:
    """All stationary temperatures of the bare core at applied core voltage V (R_e = 0):
    roots of f(T, V) = G(T)*V^2 - (T - T_amb)/R_th(T) = 0 (Eq. (24) = 0) [M §3.6, §8 G10].
    Form A is solved per branch ((T_amb, T_C] insulating, (T_C, T_hi] metallic)."""
    _check_form(form)
    out = []
    if form == "A":
        for met, lo, hi in ((False, p.Tamb, p.TC), (True, p.TC, T_hi)):
            f = lambda T, met=met: G(T, p) * V * V - (np.asarray(T) - p.Tamb) / Rth(T, "A", p, met)
            for r in _grid_roots(f, np.linspace(lo, hi, 20001)):
                if met and r <= p.TC:
                    continue
                if (not met) and r <= p.Tamb:
                    continue
                out.append({"T_K": r, "metallic": met})
    else:
        f = lambda T: G(T, p) * V * V - (np.asarray(T) - p.Tamb) / Rth(T, form, p)
        for r in _grid_roots(f, _T_grid(form, p, p.Tamb, T_hi)):
            if r > p.Tamb:
                out.append({"T_K": r, "metallic": None})
    return sorted(out, key=lambda d: d["T_K"])


# --------------------------------------------------------------------------------------------
# Single loaded cell  [M §5.2; S6 §3.1-§3.2; B10 §3.1 C-Yu with i_in = 0]
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    """Loaded cell V_in -- R_L -- node V_C -- [M* || C] -- ground [M §5.2].

    Vin (V) source voltage, RL (Ohm) series load, C (F) capacitor from the node to ground,
    in parallel with the whole M* (R_e + core)."""

    Vin: float
    RL: float
    C: float


PS1 = Cell(Vin=1.2, RL=1000.0, C=1e-10)   # S6 §2.4 PS-1 (pair adds Cc = 1e-11 F)
PSL = Cell(Vin=1.5, RL=1000.0, C=1e-10)   # S6 §2.4 PS-L (latch fallback; legacy nominal)


def device_current(V, T, p: NbO2Params = DEFAULT):
    """Terminal current into M* from the node, i(V, T) = G(T)*V/(1 + R_e*G(T))  [A] [M §5.1, §3.5]."""
    return electrode_split(V, T, p)[1]


def cell_rhs(V, T, cell: Cell, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """Single-cell state equations [M §5.2] (identical to S6 §3.1):
    C*dV_C/dt = (V_in - V_C)/R_L - G*V_C/(1 + R_e*G)                [V/s after division by C]
    C_th*dT/dt = G*V_C^2/(1 + R_e*G)^2 - (T - T_amb)/R_th(T)         [K/s after division by C_th]
    Returns (dV_dt [V/s], dT_dt [K/s])."""
    i = device_current(V, T, p)
    dV = ((cell.Vin - np.asarray(V, dtype=float)) / cell.RL - i) / cell.C
    return dV, dTdt_terminal(V, T, form, p, metallic)


def _YH(T, p: NbO2Params):
    """Helper terms of the Jacobian [M §5.2]: Y = G/(1+R_e G), Y' = G'/(1+R_e G)^2,
    H = G/(1+R_e G)^2, H' = G'(1 - R_e G)/(1+R_e G)^3."""
    g_, gp = G(T, p), dG_dT(T, p)
    den = 1.0 + p.Re * g_
    return g_ / den, gp / den**2, g_ / den**2, gp * (1.0 - p.Re * g_) / den**3


def thermal_dfdT(V, T, form: str, p: NbO2Params = DEFAULT, metallic: Optional[bool] = None):
    """d(dT/dt)/dT at fixed terminal voltage V  [1/s] = [H'*V^2 - (R_th - (T - T_amb)*R_th')/R_th^2]/C_th
    (J22 of [M §5.2]; R_th' kept for Forms B and C, D14)."""
    _, _, _, Hp = _YH(T, p)
    R, Rp = Rth(T, form, p, metallic), dRth_dT(T, form, p, metallic)
    V = np.asarray(V, dtype=float)
    return (Hp * V**2 - (R - (np.asarray(T, dtype=float) - p.Tamb) * Rp) / R**2) / p.Cth


def cell_jacobian(V: float, T: float, cell: Cell, form: str, p: NbO2Params = DEFAULT,
                  metallic: Optional[bool] = None) -> np.ndarray:
    """Jacobian d(dV_C/dt, dT/dt)/d(V_C, T) [M §5.2] (identical to S6 §3.2):
    J11 = -(1/R_L + Y)/C, J12 = -Y'*V_C/C, J21 = 2*H*V_C/C_th,
    J22 = [H'*V_C^2 - (R_th - (T - T_amb)*R_th')/R_th^2]/C_th.
    Units: [[1/s, V/(K s)], [K/(V s), 1/s]]."""
    Y, Yp, H, _ = _YH(T, p)
    return np.array([
        [-(1.0 / cell.RL + float(Y)) / cell.C, -float(Yp) * V / cell.C],
        [2.0 * float(H) * V / p.Cth, float(thermal_dfdT(V, T, form, p, metallic))],
    ])


def cell_equilibrium_residual(T, cell: Cell, form: str, p: NbO2Params = DEFAULT,
                              metallic: Optional[bool] = None):
    """Equilibrium residual in T [M §5.2; S6 §3.2]:
    R(T) = G*V_in^2/(1 + (R_L + R_e)*G)^2 - (T - T_amb)/R_th(T)  [W]."""
    g_ = G(T, p)
    return g_ * cell.Vin**2 / (1.0 + (cell.RL + p.Re) * g_) ** 2 - (np.asarray(T, dtype=float) - p.Tamb) / Rth(T, form, p, metallic)


def cell_equilibrium_residual_dT(T, cell: Cell, form: str, p: NbO2Params = DEFAULT,
                                 metallic: Optional[bool] = None):
    """dR/dT [W/K] = G'*V_in^2*(1 - k*G)/(1 + k*G)^3 - (R_th - (T - T_amb)*R_th')/R_th^2, k = R_L + R_e."""
    g_, gp = G(T, p), dG_dT(T, p)
    k = cell.RL + p.Re
    R, Rp = Rth(T, form, p, metallic), dRth_dT(T, form, p, metallic)
    return gp * cell.Vin**2 * (1.0 - k * g_) / (1.0 + k * g_) ** 3 - (R - (np.asarray(T, dtype=float) - p.Tamb) * Rp) / R**2


def cell_V_of_T(T, cell: Cell, p: NbO2Params = DEFAULT):
    """V-nullcline N_V(T) = V_in*(1 + R_e*G)/(1 + (R_L + R_e)*G)  [V] [M §5.2; S6 §3.2]."""
    g_ = G(T, p)
    return cell.Vin * (1.0 + p.Re * g_) / (1.0 + (cell.RL + p.Re) * g_)


def _classify(eigs: np.ndarray) -> str:
    re = np.real(eigs)
    if np.all(re < 0):
        return "stable"
    if np.all(re > 0):
        return "unstable"
    return "saddle"


def newton_refine_equilibrium(T0: float, cell: Cell, form: str, p: NbO2Params = DEFAULT,
                              metallic: Optional[bool] = None, iters: int = 8) -> float:
    """Newton polish of a bracketed root of R(T) [S6 §5.3 "Newton-refined equilibrium"].
    A Newton step is accepted only if it does not increase |R|."""
    T = float(T0)
    r = float(cell_equilibrium_residual(T, cell, form, p, metallic))
    for _ in range(iters):
        d = float(cell_equilibrium_residual_dT(T, cell, form, p, metallic))
        if d == 0.0:
            break
        Tn = T - r / d
        rn = float(cell_equilibrium_residual(Tn, cell, form, p, metallic))
        if abs(rn) > abs(r):
            break
        T, r = Tn, rn
        if r == 0.0:
            break
    return T


def cell_equilibria(cell: Cell, form: str, p: NbO2Params = DEFAULT, T_hi: float = 2500.0) -> list[dict]:
    """All DC equilibria of the loaded cell [M §5.2; S6 §3.2] in increasing T.

    Form A: roots of R(T) solved on each branch separately, (T_amb, T_C] with R_ins and
    (T_C, T_hi] with R_met; the step at T_C is not a root [M §8 indexing; S6 §3.2].
    Forms B, C: one grid on [T_amb, T_hi] with the extra band grid [S6 §5.2].
    Each entry: T_K, V_V, branch, residual_W, J (2x2, SI), trace, det, eigenvalues, type."""
    _check_form(form)
    found = []
    if form == "A":
        for met, lo, hi in ((False, p.Tamb, p.TC), (True, p.TC, T_hi)):
            f = lambda T, met=met: cell_equilibrium_residual(T, cell, "A", p, met)
            for r in _grid_roots(f, np.linspace(lo, hi, 20001)):
                if (met and r > p.TC) or ((not met) and p.Tamb < r <= p.TC):
                    found.append((r, met))
    else:
        f = lambda T: cell_equilibrium_residual(T, cell, form, p)
        for r in _grid_roots(f, _T_grid(form, p, p.Tamb, T_hi)):
            if r > p.Tamb:
                found.append((r, None))
    out = []
    for r, met in sorted(found):
        Tr = newton_refine_equilibrium(r, cell, form, p, met)
        Vr = float(cell_V_of_T(Tr, cell, p))
        J = cell_jacobian(Vr, Tr, cell, form, p, met)
        eig = np.linalg.eigvals(J)
        out.append({
            "T_K": Tr, "V_V": Vr,
            "branch": ("metallic" if met else "insulating") if form == "A" else None,
            "metallic": met,
            "residual_W": float(cell_equilibrium_residual(Tr, cell, form, p, met)),
            "J": J, "trace": float(np.trace(J)), "det": float(np.linalg.det(J)),
            "eigenvalues": eig, "type": _classify(eig),
        })
    return out


# --------------------------------------------------------------------------------------------
# Capacitively coupled pair  [M §5.3; S6 §3.4]
# --------------------------------------------------------------------------------------------
def pair_rhs(V1, V2, T1, T2, cell: Cell, Cc: float, form: str, p: NbO2Params = DEFAULT,
             metallic: tuple = (None, None)):
    """Pair of identical cells joined by the mutual capacitor C_c [M §5.3] (identical to S6 §3.4):
    (C + C_c)*dV1/dt - C_c*dV2/dt = r1,  -C_c*dV1/dt + (C + C_c)*dV2/dt = r2,
    r_j = (V_in - V_j)/R_L - i(V_j, T_j), solved explicitly:
    dV1/dt = ((C + C_c)*r1 + C_c*r2)/(C*(C + 2*C_c)), dV2/dt = (C_c*r1 + (C + C_c)*r2)/(C*(C + 2*C_c)),
    C_th*dT_j/dt = G(T_j)*V_j^2/(1 + R_e*G(T_j))^2 - (T_j - T_amb)/R_th(T_j).
    Returns (dV1_dt, dV2_dt, dT1_dt, dT2_dt) in V/s and K/s."""
    C = cell.C
    r1 = (cell.Vin - V1) / cell.RL - device_current(V1, T1, p)
    r2 = (cell.Vin - V2) / cell.RL - device_current(V2, T2, p)
    den = C * (C + 2.0 * Cc)
    dV1 = ((C + Cc) * r1 + Cc * r2) / den
    dV2 = (Cc * r1 + (C + Cc) * r2) / den
    return (dV1, dV2, dTdt_terminal(V1, T1, form, p, metallic[0]), dTdt_terminal(V2, T2, form, p, metallic[1]))


# --------------------------------------------------------------------------------------------
# n-node network in state order x = [V_1..V_n, T_1..T_n]  ([Pr]:36 ordering, M §5.3)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Network:
    """n = 1 (single cell, [M §5.2]) or n = 2 (pair, [M §5.3]) identical loaded cells.

    The capacitance matrix is C*I + C_c*L_graph with L_graph the Laplacian of the single edge
    (n = 2) [M §5.3: cap = C0*[[1+r, -r], [-r, 1+r]]]; for n = 1, C_c is ignored."""

    cell: Cell
    form: str
    n: int = 1
    Cc: float = 0.0
    p: NbO2Params = field(default=DEFAULT)

    def __post_init__(self):
        _check_form(self.form)
        if self.n not in (1, 2):
            raise ValueError("only the single cell (n=1) and the pair (n=2) are specified [M §5.2-5.3]")

    @property
    def cap_inverse(self) -> np.ndarray:
        """Inverse capacitance matrix [1/F]."""
        if self.n == 1:
            return np.array([[1.0 / self.cell.C]])
        C, Cc = self.cell.C, self.Cc
        den = C * (C + 2.0 * Cc)
        return np.array([[C + Cc, Cc], [Cc, C + Cc]]) / den

    def rhs(self, x: np.ndarray, metallic: tuple) -> np.ndarray:
        """dx/dt (SI) of [M §5.2] (n = 1) or [M §5.3] (n = 2); ``metallic`` is the per-node Form A
        branch tuple (ignored by Forms B, C)."""
        n, p = self.n, self.p
        V, T = x[:n], x[n:]
        out = np.empty(2 * n)
        r = (self.cell.Vin - V) / self.cell.RL - device_current(V, T, p)
        out[:n] = self.cap_inverse @ r
        for j in range(n):
            out[n + j] = dTdt_terminal(V[j], T[j], self.form, p, metallic[j])
        return out

    def jac(self, x: np.ndarray, metallic: tuple) -> np.ndarray:
        """Analytic Jacobian (SI) of ``rhs``: dV-rows = Cinv @ dr/dx with dr_j/dV_j = -(1/R_L + Y_j),
        dr_j/dT_j = -Y'_j*V_j; dT_j-row = [2*H_j*V_j/C_th, J22_j] [M §5.2]."""
        n, p = self.n, self.p
        V, T = x[:n], x[n:]
        Y, Yp, H, _ = _YH(T, p)
        dr = np.zeros((n, 2 * n))
        for j in range(n):
            dr[j, j] = -(1.0 / self.cell.RL + Y[j])
            dr[j, n + j] = -Yp[j] * V[j]
        J = np.zeros((2 * n, 2 * n))
        J[:n, :] = self.cap_inverse @ dr
        for j in range(n):
            J[n + j, j] = 2.0 * H[j] * V[j] / p.Cth
            J[n + j, n + j] = thermal_dfdT(V[j], T[j], self.form, p, metallic[j])
        return J

    def node_dTdt(self, x: np.ndarray, j: int, metallic_j: Optional[bool]) -> float:
        """dT_j/dt [K/s] for node j under a given branch (used for switching decisions [M §7.3])."""
        return float(dTdt_terminal(x[j], x[self.n + j], self.form, self.p, metallic_j))

    def core_voltage(self, x: np.ndarray) -> np.ndarray:
        """Core voltages v_j = V_j/(1 + R_e*G(T_j))  [V] [M §3.2]."""
        return electrode_split(x[: self.n], x[self.n:], self.p)[0]

    def kcl_residual(self, x: np.ndarray) -> float:
        """Current-balance residual max_j |I_j - G_j*(V_j - R_e*I_j)| [A] [S6 §5.3]."""
        V, T = x[: self.n], x[self.n:]
        g_ = G(T, self.p)
        I = device_current(V, T, self.p)
        return float(np.max(np.abs(I - g_ * (V - self.p.Re * I))))
