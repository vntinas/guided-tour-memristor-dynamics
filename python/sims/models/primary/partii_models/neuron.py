"""1M1T1R diffusive-memristor spiking neuron (Zhao et al., Nature Electronics 8, 1211 (2025)).

Primary (Python, float64) implementation for GATE-NEU (specs/inventory.md section 2.7).

Specs (the only sources used):

* ``M-NEU`` = specs/model_1m1t1r_neuron.md (authoritative for the core, SI Eqs. S1-S8, S12-S14,
  the variants N4 / N6C / LEG, the readouts ``printed`` / ``halfK`` and the parameter tables).
* ``S07``   = specs/newspec_section07.md (authoritative for FLR, JMP, N4L, GUARD, observers,
  events, integrator rules; App. A restates M-NEU for cross-checking).

Units: time s, voltages V, resistances ohm, capacitance F, currents A, rates 1/s.
``F`` (filament), ``R`` (residue) and ``x = F + R`` are dimensionless.

Hard rules honoured here (S07 section 0.3, decisions.md DEC-NEU-SCOPE): deterministic only,
no clipping and no smoothing of any law. A state that leaves its domain stops the run with a
recorded domain-exit event. The only non-physical devices are the ones the specs prescribe:
restarts at switching surfaces (S07 4.6), NaN on ``Rd <= 0`` trial states so that the implicit
solver rejects the step (S07 4.6, M-NEU 7), and the max-step retry ladder (S07 4.6).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import lambertw

# ---------------------------------------------------------------------------------------------
# 1. Parameters and profiles (M-NEU 4.1, 4.2; S07 0.2 and R6)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NeuronParams:
    """Core and readout parameters of one profile.

    Core (enter S1-S5): ``mu`` [1/(V s)], ``alpha`` [-], ``beta``, ``gamma1``, ``gamma2`` [1/s],
    ``lam`` [-], ``Ron``, ``Roff``, ``Rc`` [ohm], ``Cg`` [F]  (M-NEU 4.1, units inferred there).
    Readout/observer (S6-S8, S15; never enter the core, S07 R6): ``Vth`` [V], ``K`` [A/V^2],
    ``Rl`` [ohm], ``Vdd`` [V]. ``None`` means the source table gives no value.
    """

    name: str
    mu: float
    alpha: float
    beta: float
    gamma1: float
    gamma2: float
    lam: float
    Ron: float
    Roff: float
    Cg: float
    Rc: float
    Vth: Optional[float] = None
    K: Optional[float] = None
    Rl: Optional[float] = None
    Vdd: Optional[float] = None


_CORE_T1_T5 = dict(alpha=0.01, beta=20.0, gamma1=600.0, gamma2=5.0, lam=0.2,
                   Ron=1e6, Roff=1e12, Cg=10e-12, Rc=250e6)
_K_SI_P39 = 3.75e-4          # A V^-2, SI Note 4 text and Fig. S27 caption (M-NEU 4.2)

PROFILES: dict[str, NeuronParams] = {
    # Core-only profiles of the M-NEU section 8 test vectors (T7 and T1 rows of the CSV).
    "T7": NeuronParams("T7", mu=300.0, alpha=0.01, beta=20.0, gamma1=600.0, gamma2=5.0, lam=0.2,
                       Ron=1e6, Roff=1e12, Cg=10e-12, Rc=1e9),
    # T1 = SI Table S1 core (M-NEU 4.1) with the Table S1 readout (S07 R6: Rl 94 kOhm,
    # Vdd 1 V, Vth 0.2 V, K from SI p. 39).
    "T1": NeuronParams("T1", mu=150.0, **_CORE_T1_T5, Vth=0.2, K=_K_SI_P39, Rl=94e3, Vdd=1.0),
    "T2": NeuronParams("T2", mu=90.0, **_CORE_T1_T5, Vth=0.2, K=_K_SI_P39, Rl=47e3, Vdd=1.0),
    "T3": NeuronParams("T3", mu=85.0, **_CORE_T1_T5, Vth=0.2, K=_K_SI_P39, Rl=47e3, Vdd=1.0),
    "T4": NeuronParams("T4", mu=105.0, **_CORE_T1_T5, Vth=0.2, K=_K_SI_P39, Rl=47e3, Vdd=1.0),
    "T5": NeuronParams("T5", mu=85.0, **_CORE_T1_T5, Vth=0.2, K=_K_SI_P39, Rl=47e3, Vdd=1.0),
    # T7P = T7 core + observer Vth 0.22 V (S07 0.2) + Fig. S27 readout Rl 47 kOhm, Vdd 1 V,
    # K 3.75e-4 (S07 R6). This entry is the S07 (pre-A07) text and stays at 0.22 V so that the
    # GATE-NEU / A04 gate drivers and the S7-C0 3(d) rows (T7P V_half 0.458197 V) reproduce.
    # Section 7 runs under A07 must use :func:`profile_s7` and :func:`observers_s7` (A07.5):
    # T7P EV-OUT and EV-BIN primary at Vth 0.20 V, 0.22 V as the sensitivity row.
    "T7P": NeuronParams("T7P", mu=300.0, alpha=0.01, beta=20.0, gamma1=600.0, gamma2=5.0, lam=0.2,
                        Ron=1e6, Roff=1e12, Cg=10e-12, Rc=1e9,
                        Vth=0.22, K=_K_SI_P39, Rl=47e3, Vdd=1.0),
}


def profile(name: str, **overrides) -> NeuronParams:
    """Return profile ``name`` (M-NEU 4.1/4.2, S07 R6) with optional field overrides."""
    return replace(PROFILES[name], **overrides) if overrides else PROFILES[name]


# A07.5 (DECIDED, REC-9): "the Section 7 readout threshold of 0.20 V", for every profile, T7P
# included. 0.22 V (the printed SI Note 4 / Fig. S27 caption value) is a T7P sensitivity row, for
# EV-OUT and, by the OPEN-2 default (A07.12 item 2), for EV-BIN. DR-11: every T7P run locates both
# EV-BIN levels (0.20 and 0.22 V) and both EV-OUT levels (0.438197 and 0.458197 V).
S7_VTH = 0.20
S7_VTH_T7P_SENSITIVITY = 0.22
S7_SENSITIVITY_PROFILES = ("T7P",)


def profile_s7(name: str, **overrides) -> NeuronParams:
    """Profile ``name`` for Section 7 runs under A07: the readout threshold is ``Vth = 0.20 V``
    (A07.5, every profile). T1-T5 already list 0.2 V. T7P changes from 0.22 V (S07 text) to
    0.20 V, so its EV-OUT level is ``V_half = 0.20 + sqrt(Vdd/(K Rl)) = 0.438197 V`` (A07.5,
    S07 A.4). Core-only profiles (``Vth is None``, e.g. T7) are returned unchanged. The core
    (S1-S5) never depends on ``Vth`` (S07 R6, S7-C0 item 6)."""
    p = PROFILES[name]
    if p.Vth is not None:
        p = replace(p, Vth=S7_VTH)
    return replace(p, **overrides) if overrides else p


# ---------------------------------------------------------------------------------------------
# 2. Variants = field law + resistance/contact law (M-NEU 3.4; S07 0.2 variant table, A.2, A.3)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    """A declared model variant.

    ``field``: ``"G"`` gated (SI Eq. S3) or ``"U"`` ungated (SI Eq. S12).
    ``resistance``: ``"S4"`` printed, ``"H"`` legacy Heaviside, ``"FLR"`` floor ``max(S4, rho Ron)``.
    ``contact``: ``"stop"`` (stop at contact, the only float64-safe reading of bare S4, M-NEU 7),
    ``"JMP"`` (asymptotic layer map, S07 A.3), ``"through"`` (keep integrating, positive laws only),
    ``"guard"`` (S4 with a terminal event at ``Rd = R_guard``, S07 A.3 GUARD),
    ``"K4"`` (A07.1: Kim et al.'s published contact branch with four stated changes; hold mode at
    ``x = 1`` while ``H > 0``, see :func:`contact_H` and :func:`hold_rhs`).
    ``floor``: ``True`` for the U-floor sensitivity laws N6F-K4 and N6F-JMP (A07.4, DEC-NEU-SCOPE:
    ``dF/dt = max(0, f)`` at ``F = 0``, event-located floor mode, see :func:`floor_rhs`).
    """

    name: str
    field: str
    resistance: str
    rho: float = 1.0
    contact: str = "stop"
    R_guard: float = 1.0
    floor: bool = False


def variant(name: str, rho: float | None = None) -> Variant:
    """Variant table of S07 0.2 (N4, N6C, LEG, N4L, N4-FLR, N6C-FLR, N4-JMP, N6C-JMP, GUARD) and
    the A07 laws N4-K4 (A07.1), N6F-K4 and N6F-JMP (A07.4; names: OPEN-6 default, A07.12 item 6)."""
    table = {
        "N4": Variant("N4", "G", "S4", contact="stop"),
        "N6C": Variant("N6C", "U", "S4", contact="stop"),
        "LEG": Variant("LEG", "U", "H", contact="through"),
        "N4L": Variant("N4L", "G", "H", contact="through"),
        "N4-JMP": Variant("N4-JMP", "G", "S4", contact="JMP"),
        "N6C-JMP": Variant("N6C-JMP", "U", "S4", contact="JMP"),
        "GUARD": Variant("GUARD", "G", "S4", contact="guard", R_guard=1.0),
        "GUARD-U": Variant("GUARD-U", "U", "S4", contact="guard", R_guard=1.0),
        # A07.1.3: N4 below contact (G field, printed S4), Kim's contact branch past the touch.
        "N4-K4": Variant("N4-K4", "G", "S4", contact="K4"),
        # A07.4: U field (S07 A.2), the same contact law as the primary, plus the DEC-NEU-SCOPE floor.
        "N6F-K4": Variant("N6F-K4", "U", "S4", contact="K4", floor=True),
        # A07.4: "N6F-JMP is N6C-JMP with the same floor".
        "N6F-JMP": Variant("N6F-JMP", "U", "S4", contact="JMP", floor=True),
    }
    if name in ("N4-FLR", "N6C-FLR"):
        if rho is None or not (0.0 < rho <= 1.0):
            raise ValueError("FLR needs 0 < rho <= 1 (S07 A.3)")
        return Variant(f"{name}({rho:g})", "G" if name == "N4-FLR" else "U", "FLR", rho=rho,
                       contact="through")
    return table[name]


# ---------------------------------------------------------------------------------------------
# 3. Resistance laws (M-NEU Eq. S4 and 3.4; S07 A.3)
# ---------------------------------------------------------------------------------------------


def _E1(p: NeuronParams) -> float:
    """``expm1(1/lambda)`` (M-NEU 4.2: 147.41316 at lambda = 0.2)."""
    return math.expm1(1.0 / p.lam)


def rd_s4(x: float, p: NeuronParams) -> float:
    """Printed SI Eq. S4 [ohm]: ``Ron x + Roff expm1((1-x)/lam)/expm1(1/lam)`` (M-NEU 3.1, expm1 form
    recommended in M-NEU 7). Defined for every real x; negative for x > x* (M-NEU 3.6 item 3)."""
    return p.Ron * x + p.Roff * math.expm1((1.0 - x) / p.lam) / _E1(p)


def drd_s4_dx(x: float, p: NeuronParams) -> float:
    """dRd_S4/dx [ohm] = ``Ron - Roff exp((1-x)/lam)/(lam expm1(1/lam))`` (M-NEU 3.1)."""
    return p.Ron - p.Roff * math.exp((1.0 - x) / p.lam) / (p.lam * _E1(p))


def rd_h(x: float, p: NeuronParams) -> float:
    """Legacy law H (M-NEU 3.4, S07 A.3): tunnelling term multiplied by ``H(1-x)`` with ``H(0) = 0``,
    so ``Rd = Ron x`` for ``x >= 1``. Not in any source (a declared model change)."""
    if x < 1.0:
        return rd_s4(x, p)
    return p.Ron * x


def drd_h_dx(x: float, p: NeuronParams) -> float:
    """dRd_H/dx [ohm] (piecewise, the kink at x = 1 is handled by an EV-X restart)."""
    return drd_s4_dx(x, p) if x < 1.0 else p.Ron


def rd_flr(x: float, p: NeuronParams, rho: float) -> float:
    """Floor law FLR(rho) (S07 A.3): ``max(Rd_S4(x), rho Ron)``, 0 < rho <= 1."""
    return max(rd_s4(x, p), rho * p.Ron)


def resistance(x: float, p: NeuronParams, v: Variant) -> tuple[float, float, bool]:
    """Return ``(Rd [ohm], dRd/dx [ohm], floor_active)`` for the resistance law of variant ``v``."""
    if v.resistance == "S4":
        return rd_s4(x, p), drd_s4_dx(x, p), False
    if v.resistance == "H":
        return rd_h(x, p), drd_h_dx(x, p), False
    if v.resistance == "FLR":
        r4 = rd_s4(x, p)
        floor = v.rho * p.Ron
        if r4 >= floor:
            return r4, drd_s4_dx(x, p), False
        return floor, 0.0, True
    raise ValueError(v.resistance)


# ---------------------------------------------------------------------------------------------
# 4. Field laws (M-NEU Eq. S3 / S12; S07 A.2)
# ---------------------------------------------------------------------------------------------


def field_E(x: float, V: float, Vin: float, p: NeuronParams, law: str) -> float:
    """Electric field E [V] (a voltage over the dimensionless ``alpha + |1-x|``, M-NEU 4.1).

    G (SI S3, strict ``Vin > V``): ``(Vin - V)/(alpha + |1-x|)`` if ``Vin > V`` else 0.
    U (SI S12): the same expression for all signs of ``Vin - V``.
    """
    if law == "G" and not (Vin > V):
        return 0.0
    return (Vin - V) / (p.alpha + abs(1.0 - x))


def field_partials(x: float, V: float, Vin: float, p: NeuronParams, law: str) -> tuple[float, float]:
    """``(dE/dx, dE/dV)`` of :func:`field_E` on the current smooth piece (sign(1-x), gate state)."""
    if law == "G" and not (Vin > V):
        return 0.0, 0.0
    D = p.alpha + abs(1.0 - x)
    dD_dx = -1.0 if x < 1.0 else (1.0 if x > 1.0 else 0.0)
    return -(Vin - V) * dD_dx / (D * D), -1.0 / D


# ---------------------------------------------------------------------------------------------
# 5. Point evaluation of the deterministic core (M-NEU 3.1 N4 form, 3.3 N6C, 3.4 LEG; S07 A.1)
# ---------------------------------------------------------------------------------------------


def core_eval(Vin: float, F: float, R: float, V: float, p: NeuronParams, v: Variant) -> dict:
    """All M-NEU section 8 quantities at one state.

    Returns ``Rd_ohm, E_V, dFdt_per_s, dRdt_per_s, dVdt_V_per_s, Id_A, Ic_A, domain_ok, x``.
    Following M-NEU 8, ``dV/dt`` and ``Id`` are NaN and ``domain_ok = 0`` when ``Rd <= 0``
    (the state is outside the domain of the law); ``dF/dt`` and ``dR/dt`` do not depend on Rd.
    """
    x = F + R                                                    # M-NEU 2 (x = x1 + x2)
    Rd, _, _ = resistance(x, p, v)
    E = field_E(x, V, Vin, p, v.field)
    dF = -(p.gamma1 + p.beta) * F + p.mu * E                     # M-NEU 3.1 (S1, sigma1 = 0)
    dR = -p.gamma2 * R + p.beta * F                              # M-NEU 3.1 (S2, sigma2 = 0)
    ok = Rd > 0.0
    if ok:
        dV = (Vin - V) / (Rd * p.Cg) - V / (p.Rc * p.Cg)         # M-NEU 3.1 (S5)
        Id = (Vin - V) / Rd                                      # M-NEU 3.1 derived relations
    else:
        dV = math.nan
        Id = math.nan
    return dict(x=x, Rd_ohm=Rd, E_V=E, dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV, Id_A=Id,
                Ic_A=V / p.Rc, domain_ok=int(ok))


def note6_step(Vin_next: float, F: float, R: float, V: float, p: NeuronParams, dt: float,
               rd_at: str) -> tuple[float, float, float]:
    """One step of the deterministic Note 6 map (SI Eqs. S12-S14, M-NEU 3.3), N1 = N2 = 0.

    ``Vin_next`` is ``I(t+dt)``; ``rd_at`` is ``"old"`` (Rd at ``F(t)+R(t)``) or ``"new"``
    (Rd at ``F(t+dt)+R(t+dt)``, M-NEU D5). Rd uses printed S4 (Table S10 mapping). ``V1`` is NaN
    when that Rd is not positive (M-NEU 8).
    """
    F1 = (1.0 - p.gamma1 * dt - p.beta * dt) * F \
        + p.mu * dt * (Vin_next - V) / (p.alpha + abs(1.0 - F - R))              # S12
    R1 = R - p.gamma2 * dt * R + p.beta * dt * F                                 # S13
    Rd = rd_s4(F + R, p) if rd_at == "old" else rd_s4(F1 + R1, p)
    if Rd > 0.0:
        V1 = V + dt / (Rd * p.Cg) * (Vin_next - V) - dt / (p.Rc * p.Cg) * V    # S14 (Rs = Rc)
    else:
        V1 = math.nan
    return F1, R1, V1


# ---------------------------------------------------------------------------------------------
# 6. Jacobians (analytic, piecewise; S07 4.6 recommends an analytic Jacobian)
# ---------------------------------------------------------------------------------------------


def jacobian_full(Vin: float, F: float, R: float, V: float, p: NeuronParams, v: Variant) -> np.ndarray:
    """3x3 Jacobian of (dF/dt, dR/dt, dV/dt) w.r.t. (F, R, V) on the current smooth piece."""
    x = F + R
    Rd, dRd, _ = resistance(x, p, v)
    dE_dx, dE_dV = field_partials(x, V, Vin, p, v.field)
    J = np.zeros((3, 3))
    J[0, 0] = -(p.gamma1 + p.beta) + p.mu * dE_dx
    J[0, 1] = p.mu * dE_dx
    J[0, 2] = p.mu * dE_dV
    J[1, 0] = p.beta
    J[1, 1] = -p.gamma2
    dVdx = -(Vin - V) * dRd / (Rd * Rd * p.Cg)
    J[2, 0] = dVdx
    J[2, 1] = dVdx
    J[2, 2] = -1.0 / (Rd * p.Cg) - 1.0 / (p.Rc * p.Cg)
    return J


def jacobian_frozen_R(Vin: float, F: float, R0: float, V: float, p: NeuronParams,
                      v: Variant) -> np.ndarray:
    """2x2 Jacobian of the frozen-residue fast subsystem (S07 A.5) in the order (F, V).

    Entries (S07 A.5 with M-NEU 3.1): ``dFdot/dF = -(gamma1+beta) + mu dE/dx``,
    ``dFdot/dV = mu dE/dV``, ``dVdot/dF = -(Vin-V) Rd'/(Rd^2 Cg)``,
    ``dVdot/dV = -1/(Rd Cg) - 1/(Rc Cg)``. The ``-beta F`` loss is kept (S07 A.5 last line).
    """
    J3 = jacobian_full(Vin, F, R0, V, p, v)
    return np.array([[J3[0, 0], J3[0, 2]], [J3[2, 0], J3[2, 2]]])


# ---------------------------------------------------------------------------------------------
# 7. Transistor readout (M-NEU 3.2; S07 A.4) and the EV-OUT level V_half
# ---------------------------------------------------------------------------------------------


def readout_vds(Vgs: float, Vth: float, K: float, Rl: float, Vdd: float,
                convention: str) -> tuple[float, float, str]:
    """Drain readout ``(Vds [V], Ids [A], branch)`` from S6-S8 (M-NEU 3.2, S07 A.4).

    ``convention="printed"``: saturation ``Ids = K ov^2`` (SI S7 literally);
    ``convention="halfK"``  : saturation ``Ids = (K/2) ov^2`` (Fig. S27-consistent, M-NEU D7/D8).
    Triode is SI S6 + S8 in both: ``(a/2) Vds^2 - (a ov + 1) Vds + Vdd = 0``, smaller root,
    accepted only if ``Vds < ov``. Saturation accepted only if ``Vds >= ov``. Cutoff for ``ov <= 0``.
    Branch ``"none_self_consistent"`` (Vds = Ids = NaN) when neither branch is self-consistent.
    The smaller root is evaluated in the cancellation-free form ``2 Vdd / (b + sqrt(b^2 - 2 a Vdd))``
    with ``b = a ov + 1`` (algebraically identical to M-NEU 3.2's expression).
    """
    ov = Vgs - Vth
    if ov <= 0.0:
        return Vdd, 0.0, "cutoff"
    a = K * Rl
    ksat = K if convention == "printed" else 0.5 * K if convention == "halfK" else None
    if ksat is None:
        raise ValueError(convention)
    Ids_sat = ksat * ov * ov                                     # S7 (printed) or (K/2) ov^2
    Vds_sat = Vdd - Ids_sat * Rl                                 # S8
    if Vds_sat >= ov:
        return Vds_sat, Ids_sat, "saturation"
    b = a * ov + 1.0
    disc = b * b - 2.0 * a * Vdd
    if disc >= 0.0:
        Vds_tri = 2.0 * Vdd / (b + math.sqrt(disc))
        if Vds_tri < ov:
            return Vds_tri, K * (ov - 0.5 * Vds_tri) * Vds_tri, "triode"     # S6
    return math.nan, math.nan, "none_self_consistent"


def v_half(Vth: float, K: float, Rl: float, Vdd: float) -> tuple[float, bool]:
    """EV-OUT level (S07 A.4): ``V_half = Vth + sqrt(Vdd/(K Rl))`` [V], with the validity flag
    ``Vdd/2 >= sqrt(Vdd/(K Rl))`` (the Vdd/2 crossing lies on the halfK saturation branch)."""
    r = math.sqrt(Vdd / (K * Rl))
    return Vth + r, (0.5 * Vdd >= r)


# ---------------------------------------------------------------------------------------------
# 8. Contact constants and laws (M-NEU 3.6; S07 A.3)
# ---------------------------------------------------------------------------------------------


def xstar_minus_one(p: NeuronParams) -> float:
    """``s0 = x* - 1`` where ``x*`` is the first zero of printed S4 above 1 (M-NEU 3.6 item 3).

    Solved in the variable ``s = x - 1`` from ``Ron (1+s) + Roff expm1(-s/lam)/expm1(1/lam) = 0``
    so that ``s0`` is obtained to full relative precision (no ``x - 1`` cancellation).
    """
    E1 = _E1(p)
    h = lambda s: p.Ron * (1.0 + s) + p.Roff * math.expm1(-s / p.lam) / E1
    hp = lambda s: p.Ron - p.Roff * math.exp(-s / p.lam) / (p.lam * E1)
    s = brentq(h, 0.0, 1e-3, xtol=1e-300, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    for _ in range(3):                                           # Newton polish (well conditioned)
        s -= h(s) / hp(s)
    return s


def x_star(p: NeuronParams) -> float:
    """``x*`` (M-NEU 3.6: 1.0000294856745415 for lambda 0.2, Ron 1 Mohm, Roff 1 Tohm)."""
    return 1.0 + xstar_minus_one(p)


def layer_A(p: NeuronParams) -> float:
    """``A = Roff exp((1-x*)/lam)/expm1(1/lam)`` [ohm], so that, exactly (because S4(x*) = 0),
    ``Rd_S4(x* - s) = -Ron s + A expm1(s/lam)`` (identity derived from Eq. S4)."""
    return p.Roff * math.exp(-xstar_minus_one(p) / p.lam) / _E1(p)


def k_slope(p: NeuronParams) -> float:
    """``k = -dRd_S4/dx`` at ``x*`` [ohm per unit x] (M-NEU 3.6 item 3: 3.39123e10); ``k = A/lam - Ron``."""
    return layer_A(p) / p.lam - p.Ron


def rd_over_s(s: float, p: NeuronParams, A: float | None = None) -> float:
    """``Rd_S4(x* - s)/s`` [ohm] for ``s >= 0`` without forming ``x* - s`` (S07 C.5 smooth form).

    ``= -Ron + (A/lam) expm1(s/lam)/(s/lam)``; tends to ``k`` as ``s -> 0`` (no 0/0 when ``s``
    underflows).
    """
    A = layer_A(p) if A is None else A
    y = s / p.lam
    ratio = 1.0 + y * (0.5 + y / 6.0) if abs(y) < 1e-5 else math.expm1(y) / y
    return -p.Ron + (A / p.lam) * ratio


def s_rho(rho: float, p: NeuronParams) -> float:
    """``x* - x_rho`` where ``Rd_S4(x_rho) = rho Ron`` (S07 A.3, FLR switch point), solved on the
    identity of :func:`layer_A` so the small distance keeps full relative precision."""
    A = layer_A(p)
    target = rho * p.Ron
    g = lambda s: -p.Ron * s + A * math.expm1(s / p.lam) - target
    gp = lambda s: -p.Ron + (A / p.lam) * math.exp(s / p.lam)
    s0 = xstar_minus_one(p)
    s = brentq(g, 0.0, 2.0 * s0, xtol=1e-300, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    for _ in range(3):
        s -= g(s) / gp(s)
    return s


def x_rho(rho: float, p: NeuronParams) -> float:
    """Switch point ``x_rho`` of FLR(rho), the root of ``S4(x) = rho Ron`` (S07 A.3; ``x_1 = 1``)."""
    if rho == 1.0:
        return brentq(lambda x: rd_s4(x, p) - p.Ron, 1.0 - 1e-6, 1.0 + 1e-6, xtol=1e-300,
                      rtol=4.0 * np.finfo(float).eps)
    return 1.0 + (xstar_minus_one(p) - s_rho(rho, p))


JMP_W_UNDERFLOW_CUTOFF = 690.0     # A.3c step 3: 1 + Lambda > 690 -> w = 0 (same cutoff as WT1, WT5)
JMP_LAMBDA_SERIES_EPS = 0.1        # A.3c step 2: Lambda series for eps < 0.1
JMP_BRANCH_SERIES_LAMBDA = 1e-4    # A.3c step 5: branch-point series start for Lambda < 1e-4
JMP_POLISH_W0 = 0.5                # A.3c step 6: Newton polish mandatory whenever w0 > 0.5
JMP_NEWTON_MAX_STEPS = 3           # A.3c step 6: at most 3 steps
_JMP_NEWTON_STOP_REL = 2.0 ** -52  # A.3c step 6: stop when s = 0 or |s| <= 2^-52 delta


def _jmp_G_delta(delta: float) -> float:
    """``G(delta) = -delta - log1p(-delta)`` (A.3c step 6): the series ``sum_{k=2}^{20} delta^k/k``
    summed from ``k = 20`` down for ``delta < 0.1``, the direct form otherwise."""
    if delta < 0.1:
        g = 0.0
        for kk in range(20, 1, -1):
            g += delta ** kk / kk
        return g
    return -delta - math.log1p(-delta)


def jmp_w_solver(eps: float) -> dict:
    """Stand-alone ``w`` solver of the JMP map (S07 A.3c, inserted by A07.8; ``A07_q3_fix_plan.md``
    section 2), a function of ``eps = z - 1 > 0`` alone.

    ``w`` in (0, 1) is the small root of ``w - ln w = z - ln z``, i.e. ``w - ln w = 1 + Lambda``
    with ``Lambda = eps - log1p(eps)``; in closed form ``w = -W_0(-exp(-(1 + Lambda)))`` on the
    principal branch. Steps (A.3c 2-7):

    * ``Lambda``: ``sum_{k=2}^{19} (-1)^k eps^k/k`` (summed from ``k = 19`` down) for
      ``eps < 0.1``, else ``eps - log1p(eps)``.
    * Underflow cutoff: if ``1 + Lambda > 690`` return ``w = 0``, ``delta = 1``,
      ``ln_w = -(1 + Lambda)``, ``w_method = "underflow"``, ``newton_steps = 0``.
    * Start: ``Lambda < 1e-4``: branch-point series ``p = sqrt(2 Lambda)``,
      ``delta0 = p - p^2/3 + p^3/36``, ``w0 = 1 - delta0`` (``"series"``); otherwise
      ``w0 = -lambertw(x, 0).real`` with ``x = -exp(-(1 + Lambda))`` (``"lambertw"``, scipy).
    * Polish whenever ``w0 > 0.5``: Newton in ``delta = 1 - w`` on ``G(delta) = Lambda``,
      ``s = (G(delta) - Lambda)(1 - delta)/delta``, ``delta <- delta - s``, stop when ``s = 0`` or
      ``|s| <= 2^-52 delta``, at most 3 steps. The series start enters the polish as ``delta0``
      itself. ``newton_converged`` is False only if 3 steps were taken without meeting the stop
      rule (reaching the cap is not by itself a failure; WT1/WT2 decide accuracy); it is True
      otherwise, including when no polish is run (``newton_steps = 0``).
    * Outputs: after the polish ``w = 1 - delta``, ``ln_w = log1p(-delta)``; otherwise
      ``w = w0``, ``delta = 1 - w0``, ``ln_w = log(w0)``.

    Returns ``dict(w, delta, ln_w, Lambda, w_method, newton_steps, newton_converged)``.
    No fixed-point iteration is used (A.3c step 9).
    """
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"jmp_w_solver needs a finite eps > 0 (got {eps!r}); eps <= 0 is a tangency")
    # step 2: Lambda
    if eps < JMP_LAMBDA_SERIES_EPS:
        Lam = 0.0
        for kk in range(19, 1, -1):
            Lam += (-1.0) ** kk * eps ** kk / kk
    else:
        Lam = eps - math.log1p(eps)
    # step 3: underflow cutoff
    if 1.0 + Lam > JMP_W_UNDERFLOW_CUTOFF:
        return dict(w=0.0, delta=1.0, ln_w=-(1.0 + Lam), Lambda=Lam, w_method="underflow",
                    newton_steps=0, newton_converged=True)
    # steps 4-5: starting value
    if Lam < JMP_BRANCH_SERIES_LAMBDA:
        pp = math.sqrt(2.0 * Lam)
        delta = pp - pp * pp / 3.0 + pp * pp * pp / 36.0
        w0 = 1.0 - delta
        method = "series"
    else:
        x = -math.exp(-(1.0 + Lam))
        w0 = -float(lambertw(x, 0).real)
        delta = 1.0 - w0
        method = "lambertw"
    # step 6: polish
    steps, converged = 0, True
    if w0 > JMP_POLISH_W0:
        converged = False
        while steps < JMP_NEWTON_MAX_STEPS:
            if delta == 0.0:          # Lambda underflowed to 0: delta = 0 is the root, s = 0
                s = 0.0
            else:
                s = (_jmp_G_delta(delta) - Lam) * (1.0 - delta) / delta
            delta = delta - s
            steps += 1
            if s == 0.0 or abs(s) <= _JMP_NEWTON_STOP_REL * delta:
                converged = True
                break
        # step 7 (after the polish)
        return dict(w=1.0 - delta, delta=delta, ln_w=math.log1p(-delta), Lambda=Lam, w_method=method,
                    newton_steps=steps, newton_converged=converged)
    # step 7 (no polish)
    return dict(w=w0, delta=1.0 - w0, ln_w=math.log(w0), Lambda=Lam, w_method=method,
                newton_steps=0, newton_converged=True)


def jmp_map(Fc: float, Rc_res: float, Vc: float, Vin: float, p: NeuronParams) -> dict:
    """JMP asymptotic contact-layer map (S07 A.3, with the A.3c ``w`` solver), applied at an upward
    EV-X crossing.

    Inputs: contact state ``(F_c, R_c, V_c)`` (``R_c`` = residue at contact, not the control
    resistor) and the constant input ``Vin`` [V]. Frozen quantities: ``u0 = Vin - V_c`` [V],
    ``d = gamma1 F_c + gamma2 R_c`` [1/s], ``c = mu/alpha`` [1/(V s)], ``eps = (c u0 - d)/d``,
    ``z = 1 + eps`` (A.3c step 1). Returns ``z``, ``Lambda = z - 1 - ln z`` (A.3c step 2),
    ``a = 1/(k Cg d)``, ``w`` (small root of ``w - ln w = z - ln z``, from :func:`jmp_w_solver`)
    with ``delta = 1 - w``, ``ln_w``, ``w_method``, ``newton_steps``, ``newton_converged``,
    ``u_plus = Vin (x*-1)/((1+a) Rc Cg d) + (d/c) w`` [V], ``V_plus = Vin - u_plus``,
    ``F_plus = 1 - R_c``, ``R_plus = R_c`` and ``valid`` (``eps > 0``; otherwise there is no
    transversal crossing and the map is not applied). On the A.3c underflow branch ``w = 0`` and
    the ``(d/c) w`` term is 0.
    """
    s0 = xstar_minus_one(p)
    k = k_slope(p)
    u0 = Vin - Vc
    d = p.gamma1 * Fc + p.gamma2 * Rc_res
    c = p.mu / p.alpha
    eps = (c * u0 - d) / d
    z = 1.0 + eps
    out = dict(u0=u0, d=d, c=c, z=z, k=k, s0=s0)
    if not (eps > 0.0):
        out.update(valid=False)
        return out
    ws = jmp_w_solver(eps)
    Lam = ws["Lambda"]
    a = 1.0 / (k * p.Cg * d)
    w = ws["w"]
    term_rc = Vin * s0 / ((1.0 + a) * p.Rc * p.Cg * d)
    term_w = (d / c) * w
    u_plus = term_rc + term_w
    out.update(valid=True, Lambda=Lam, a=a, w=w, delta=ws["delta"], ln_w=ws["ln_w"],
               w_method=ws["w_method"], newton_steps=ws["newton_steps"],
               newton_converged=ws["newton_converged"], u_plus_Rc_term=term_rc, u_plus_w_term=term_w,
               u_plus=u_plus, V_plus=Vin - u_plus, F_plus=1.0 - Rc_res, R_plus=Rc_res,
               ln_sturn_over_s0_firstintegral=-k * p.Cg * d * Lam)
    return out


def layer_iva(Fc: float, Rc_res: float, Vc: float, Vin: float, p: NeuronParams, *,
              method: str = "DOP853", rtol: float = 2.5e-14, atol_sigma: float = 1e-13,
              atol_u: float = 1e-24, max_step_tau: float = 0.05) -> dict:
    """IV-A: frozen-(F, R) inner contact layer with the exact S4, exact ``c`` and the ``V/Rc`` term
    (S07 S7-C3 'Layer check', 4.9 IV-A), in the smooth form ``sigma = ln s``, ``dtau = dt/s``::

        dsigma/dtau = d - c(s) u,           c(s) = mu/(alpha + (x* - 1) - s)   (|1-x| = x - 1 > 0)
        du/dtau     = -u/(Cg Rd/s) + s (Vin - u)/(Rc Cg)

    started at ``s0 = x* - 1`` (``x = 1``), ``u0 = Vin - V_c`` and stopped when ``s`` returns to
    ``s0`` (upward root of ``sigma - sigma0``, located by the solver). ``Rd/s`` uses
    :func:`rd_over_s`, so ``s = exp(sigma)`` may underflow to 0 without a 0/0.
    Returns the exit ``u`` and the turn (``dsigma/dtau = 0``) diagnostics.
    ``max_step_tau`` bounds the step in tau so that no trial stage jumps far past the exit surface
    (sigma grows at rate ~d ~ 600 per unit tau on the return; an unbounded smooth-phase step would
    evaluate exp(sigma) at sigma >> 0). It does not change the solution, only the step sequence.
    """
    s0 = xstar_minus_one(p)
    sigma0 = math.log(s0)
    A = layer_A(p)
    d = p.gamma1 * Fc + p.gamma2 * Rc_res
    u0 = Vin - Vc

    def rhs(tau, y):
        sig, u = y
        s = math.exp(sig)
        c = p.mu / (p.alpha + (s0 - s))
        return [d - c * u, -u / (p.Cg * rd_over_s(s, p, A)) + s * (Vin - u) / (p.Rc * p.Cg)]

    def ev_turn(tau, y):
        s = math.exp(y[0])
        return d - p.mu / (p.alpha + (s0 - s)) * y[1]
    ev_turn.direction = 1.0

    def ev_exit(tau, y):
        return y[0] - sigma0
    ev_exit.direction = 1.0
    ev_exit.terminal = True

    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, 100.0), [sigma0, u0], method=method, rtol=rtol,
                    atol=[atol_sigma, atol_u], events=[ev_turn, ev_exit], dense_output=False,
                    max_step=max_step_tau)
    wall = time.perf_counter() - t0
    if sol.status != 1 or len(sol.t_events[1]) != 1:
        raise RuntimeError(f"IV-A layer did not exit: status {sol.status}, {sol.message}")
    tau_turn = float(sol.t_events[0][0])
    sig_turn, u_turn = (float(v_) for v_ in sol.y_events[0][0])
    tau_exit = float(sol.t_events[1][0])
    u_exit = float(sol.y_events[1][0][1])
    # Inbound first integral (S07 A.3, V/Rc dropped, c = mu/alpha) evaluated on the IV-A turn state:
    k = k_slope(p)
    c0 = p.mu / p.alpha
    FI = (sig_turn - sigma0) - k * p.Cg * (c0 * (u_turn - u0) - d * math.log(u_turn / u0))
    return dict(method=f"scipy solve_ivp {method}", rtol=rtol, atol=[atol_sigma, atol_u],
                max_step_tau=max_step_tau,
                sigma0=sigma0, s0=s0, d=d, u0=u0, tau_turn=tau_turn, sigma_min=sig_turn,
                ln_sturn_over_s0=sig_turn - sigma0, u_turn=u_turn, tau_exit=tau_exit, u_exit=u_exit,
                V_exit=Vin - u_exit, first_integral_residual_at_turn=FI, nfev=int(sol.nfev),
                wall_time_s=wall)


# ---------------------------------------------------------------------------------------------
# 8b. N4-K4 contact law past the touch and the U floor (A07.1.3, A07.1.5, A07.1.6, A07.4)
# ---------------------------------------------------------------------------------------------
#
# Written from the A07 text only (A07.1.3 "The law N4-K4", A07.1.5, A07.1.6, A07.4 "The floor").
# N4-K4 is labelled "a tutorial reduction: Kim et al.'s published contact branch with four stated
# changes" (A07.1.1): the shrink noise is off, the line-12 rate cap is not carried, Zhao's gated
# field S3 replaces the code's abs(v) field (for N6F-K4: Zhao's ungated S12 field, A07.4 / OPEN-6),
# and the touch is event-located at x = 1. Modes: "free" (S07 A.1 with the variant's field and S4),
# "hold" (K4 laws only: x = 1 while H > 0) and "floor" (N6F laws only: F = 0 while f < 0).

MODE_FREE = "free"
MODE_HOLD = "hold"
MODE_FLOOR = "floor"
MODE_CODE = {MODE_FREE: 0, MODE_HOLD: 1, MODE_FLOOR: 2}

#: A07.1.5 / DR-18: a hold state with ``F <= 1e-12`` is a (non-terminal) domain record EV-K4C.
K4C_F_LEVEL = 1e-12
#: DR-6: ``abs(F + R - 1) <= 1e-12`` in hold when the three states are integrated.
HOLD_X_AUDIT_LIMIT = 1e-12


def contact_d(F: float, R: float, p: NeuronParams) -> float:
    """``d = gamma1 F + gamma2 R`` [1/s] (A07.1.3 symbols, M-NEU 3.1)."""
    return p.gamma1 * F + p.gamma2 * R


def contact_b(F: float, R: float, p: NeuronParams) -> float:
    """``b = beta F - gamma2 R`` [1/s] (A07.1.3 symbols)."""
    return p.beta * F - p.gamma2 * R


def contact_H(F: float, R: float, V: float, Vin: float, p: NeuronParams, field: str = "G") -> float:
    """``H(F, R, V, Vin) = mu E(1, V, Vin) - (gamma1 F + gamma2 R)`` [1/s] (A07.1.3).

    ``field="G"``: ``E_G(1, V, Vin) = (Vin - V)/alpha`` if ``Vin > V`` else 0 (N4-K4).
    ``field="U"``: ``H_U = mu E_U(1, V, Vin) - d`` (A07.4, N6F-K4). ``H_U > 0`` needs ``Vin > V``,
    where ``E_U = E_G``, so touch, hold and release are identical under the two fields.
    At ``x = 1`` the free flow has ``dx/dt = H``. Evaluated literally at ``x = 1`` (``abs(1 - 1) = 0``).
    """
    return p.mu * field_E(1.0, V, Vin, p, field) - (p.gamma1 * F + p.gamma2 * R)


def contact_H_rate(V: float, Vin: float, dF: float, dR: float, dV: float, p: NeuronParams,
                   field: str = "G") -> float:
    """``dH/dt = mu (dE/dV) dV/dt - gamma1 dF/dt - gamma2 dR/dt`` along a given right-hand side
    (A07.1.6 records ``dH/dt`` at every touch and release). ``dE/dV`` at ``x = 1`` on the current
    smooth piece (0 for the closed G gate)."""
    _, dE_dV = field_partials(1.0, V, Vin, p, field)
    return p.mu * dE_dV * dV - p.gamma1 * dF - p.gamma2 * dR


def hold_rhs(Vin: float, F: float, R: float, V: float, p: NeuronParams) -> tuple[float, float, float]:
    """Hold-mode right-hand side of N4-K4 (A07.1.3), the contact branch of Kim's lines 15-16 with
    S5 at ``Rd = Rd_S4(1) = Ron``::

        dF/dt = -(beta F - gamma2 R)   if F > 0, else 0      (Kim's guard, A07.1.5)
        dR/dt = +(beta F - gamma2 R)   if F > 0, else 0      =>  dx/dt = 0
        dV/dt = (Vin - V)/(Ron Cg) - V/(Rc Cg)

    A pure function of the state: "in hold" is a mode label, not a condition on the state
    (A07.9 vector 3(f)(v)). The same hold flow applies under N6F-K4 (A07.4).
    """
    b = p.beta * F - p.gamma2 * R
    if F > 0.0:
        dF, dR = -b, b
    else:
        dF, dR = 0.0, 0.0
    dV = (Vin - V) / (p.Ron * p.Cg) - V / (p.Rc * p.Cg)
    return dF, dR, dV


def floor_rate(R: float, V: float, Vin: float, p: NeuronParams, field: str = "U") -> float:
    """``f(0, R, V, Vin)``: the F-rate of the free contact rule at ``F = 0`` (A07.4, DR-9),
    ``f = mu E(R, V, Vin)`` (the ``-(gamma1 + beta) F`` term vanishes at ``F = 0``; ``x = R``).
    Under U its sign is the sign of ``Vin - V``."""
    return p.mu * field_E(R, V, Vin, p, field)


def floor_rhs(Vin: float, F: float, R: float, V: float, p: NeuronParams,
              v: Variant) -> tuple[float, float, float, float]:
    """Floor-mode right-hand side of N6F-K4 / N6F-JMP (A07.4): ``F`` stays at 0 with ``dF/dt = 0``,
    ``dR/dt = -gamma2 R``, ``dV/dt`` from S5 with ``Rd = Rd_S4(R)``. Returns ``(dF, dR, dV, Rd)``;
    ``dV`` is NaN when ``Rd <= 0`` (M-NEU 8 domain convention; unreachable, ``x = R <= 0.8``)."""
    Rd = resistance(R, p, v)[0]
    dV = (Vin - V) / (Rd * p.Cg) - V / (p.Rc * p.Cg) if Rd > 0.0 else math.nan
    return 0.0, -p.gamma2 * R, dV, Rd


def mode_rhs(Vin: float, F: float, R: float, V: float, p: NeuronParams, v: Variant,
             mode: str = MODE_FREE) -> tuple[float, float, float, float]:
    """Right-hand side ``(dF, dR, dV, Rd)`` of variant ``v`` in ``mode`` (used by :func:`simulate`
    and by the S7-C0 vectors, so both evaluate the same code).

    ``free``: S07 A.1 with the variant's field and resistance law, the same arithmetic as
    :func:`core_eval` (``dV`` is NaN when ``Rd <= 0``). ``hold``: :func:`hold_rhs` (K4 laws only).
    ``floor``: :func:`floor_rhs` (N6F laws only).
    """
    if mode == MODE_HOLD:
        if v.contact != "K4":
            raise ValueError(f"hold mode is defined for the K4 laws only, not {v.name}")
        dF, dR, dV = hold_rhs(Vin, F, R, V, p)
        return dF, dR, dV, p.Ron
    if mode == MODE_FLOOR:
        if not v.floor:
            raise ValueError(f"floor mode is defined for the N6F laws only, not {v.name}")
        return floor_rhs(Vin, F, R, V, p, v)
    if mode != MODE_FREE:
        raise ValueError(mode)
    x = F + R
    Rd = resistance(x, p, v)[0]
    E = field_E(x, V, Vin, p, v.field)
    dF = -(p.gamma1 + p.beta) * F + p.mu * E
    dR = -p.gamma2 * R + p.beta * F
    dV = (Vin - V) / (Rd * p.Cg) - V / (p.Rc * p.Cg) if Rd > 0.0 else math.nan
    return dF, dR, dV, Rd


def k4_mode_at_touch(F: float, R: float, V: float, Vin: float, p: NeuronParams, v: Variant) -> str:
    """Mode entered at a located upward root of ``x - 1`` (A07.1.3 touch): ``hold`` if ``H > 0``,
    otherwise ``free`` (``H = 0`` is a tangency: the run stays free and the tangency is recorded)."""
    return MODE_HOLD if contact_H(F, R, V, Vin, p, v.field) > 0.0 else MODE_FREE


def k4_mode_after_edge(F: float, R: float, V: float, Vin_new: float, p: NeuronParams, v: Variant,
                       mode: str) -> str:
    """Hold at an EV-EDGE (A07.1.6): ``H`` is evaluated with the new ``Vin``; ``H <= 0`` releases."""
    if mode == MODE_HOLD and not (contact_H(F, R, V, Vin_new, p, v.field) > 0.0):
        return MODE_FREE
    return mode


def floor_mode_at_F0(R: float, V: float, Vin: float, p: NeuronParams, v: Variant, mode: str) -> str:
    """Floor rule at ``F = 0`` (A07.4, DR-7/DR-9): ``f < 0`` gives floor mode, ``f > 0`` free mode,
    and at ``f = 0`` the mode does not change. Equivalent to ``dF/dt = max(0, f)`` at ``F = 0``."""
    f = floor_rate(R, V, Vin, p, v.field)
    if f < 0.0:
        return MODE_FLOOR
    if f > 0.0:
        return MODE_FREE
    return mode


def law_eval(Vin: float, F: float, R: float, V: float, p: NeuronParams, v: Variant,
             mode: str | None = None) -> dict:
    """Point evaluation of a variant in a given or resolved mode (S7-C0 vectors, A07.9).

    ``mode=None`` resolves the mode from the state alone, as a run arriving there would:
    K4 laws are ``free`` for ``x < 1`` (``hold`` exists only at ``x = 1``, entered at a touch with
    ``H > 0``, so at ``x >= 1`` the touch rule :func:`k4_mode_at_touch` is used); N6F laws use
    :func:`floor_mode_at_F0` at ``F = 0`` (default ``free``) and ``free`` for ``F > 0``.
    Returns ``mode, dFdt_per_s, dRdt_per_s, dVdt_V_per_s, Rd_ohm, domain_ok`` and, for K4 / N6F,
    ``H`` and ``f`` (``f`` only at ``F = 0``).
    """
    if mode is None:
        mode = MODE_FREE
        if v.contact == "K4" and F + R >= 1.0:
            mode = k4_mode_at_touch(F, R, V, Vin, p, v)
        if v.floor and F == 0.0 and mode == MODE_FREE:
            mode = floor_mode_at_F0(R, V, Vin, p, v, MODE_FREE)
    dF, dR, dV, Rd = mode_rhs(Vin, F, R, V, p, v, mode)
    out = dict(mode=mode, dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV, Rd_ohm=Rd,
               domain_ok=int(Rd > 0.0))
    if v.contact == "K4":
        out["H"] = contact_H(F, R, V, Vin, p, v.field)
    if v.floor and F == 0.0:
        out["f"] = floor_rate(R, V, Vin, p, v.field)
    return out


def hold_closed_form(tau: float, R_c: float, V_c: float, Vin: float, p: NeuronParams) -> dict:
    """Closed form of a hold segment (A07.1.3, DERIVED; a check, not a law), ``tau = t - t_c``::

        R(t) = R_h + (R_c - R_h) exp(-(beta + gamma2) tau),   R_h = beta/(beta + gamma2),  F = 1 - R
        V(t) = V_h + (V_c - V_h) exp(-tau/tau_h),   V_h = Vin Rc/(Rc + Ron),  1/tau_h = (1/Ron + 1/Rc)/Cg

    with constant ``Vin`` and ``R_c < 1``. It describes the hold flow only while ``H > 0``.
    Evaluated in the ``expm1`` form ``R = R_c + (R_h - R_c)(1 - e^{-k tau})`` (algebraically equal).
    """
    kR = p.beta + p.gamma2
    R_h = p.beta / kR
    inv_tau_h = (1.0 / p.Ron + 1.0 / p.Rc) / p.Cg
    V_h = Vin * p.Rc / (p.Rc + p.Ron)
    R = R_c + (R_h - R_c) * (-math.expm1(-kR * tau))
    V = V_c + (V_h - V_c) * (-math.expm1(-tau * inv_tau_h))
    return dict(R=R, F=1.0 - R, V=V, R_h=R_h, V_h=V_h, tau_h=1.0 / inv_tau_h)


def jacobian_mode(Vin: float, F: float, R: float, V: float, p: NeuronParams, v: Variant,
                  mode: str = MODE_FREE) -> np.ndarray:
    """3x3 Jacobian of :func:`mode_rhs` on the current smooth piece of ``mode``."""
    if mode == MODE_FREE:
        return jacobian_full(Vin, F, R, V, p, v)
    J = np.zeros((3, 3))
    if mode == MODE_HOLD:
        if F > 0.0:
            J[0, 0], J[0, 1] = -p.beta, p.gamma2
            J[1, 0], J[1, 1] = p.beta, -p.gamma2
        J[2, 2] = -1.0 / (p.Ron * p.Cg) - 1.0 / (p.Rc * p.Cg)
        return J
    if mode == MODE_FLOOR:
        Rd, dRd, _ = resistance(R, p, v)
        J[1, 1] = -p.gamma2
        J[2, 1] = -(Vin - V) * dRd / (Rd * Rd * p.Cg)
        J[2, 2] = -1.0 / (Rd * p.Cg) - 1.0 / (p.Rc * p.Cg)
        return J
    raise ValueError(mode)


# ---------------------------------------------------------------------------------------------
# 9. Input protocols (S07 4.1, R3)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Protocol:
    """``DC(A)``: Vin = A for t >= 0. ``PT(A, T, D, N)``: pulse k on for ``[kT, kT + D T)`` and off
    (0 V, ideal source) for ``[kT + D T, (k+1) T)``, k = 0..N-1, then 0 V hold (S07 R3, 4.1)."""

    kind: str
    A: float
    T: float = 0.0
    D: float = 0.0
    N: int = 0

    def segments(self, t_end: float) -> list[tuple[float, float, float, int, str]]:
        """Piecewise-constant input as ``(t0, t1, Vin, pulse_index, phase)``; edges are hard stops."""
        if self.kind == "DC":
            return [(0.0, t_end, self.A, -1, "dc")]
        segs = []
        for k in range(self.N):
            t_on, t_off, t_next = k * self.T, k * self.T + self.D * self.T, (k + 1) * self.T
            for (a, b, vin, ph) in ((t_on, t_off, self.A, "on"), (t_off, t_next, 0.0, "off")):
                if a < t_end:
                    segs.append((a, min(b, t_end), vin, k, ph))
        if self.N * self.T < t_end:
            segs.append((self.N * self.T, t_end, 0.0, self.N, "hold"))
        return segs

    def describe(self) -> str:
        return f"DC({self.A} V)" if self.kind == "DC" else \
            f"PT({self.A} V, {self.T} s, {self.D}, {self.N})"


# ---------------------------------------------------------------------------------------------
# 10. Event-driven integrator (S07 4.4 events, 4.6 integrator, 4.7 stop rules, R4 audit)
# ---------------------------------------------------------------------------------------------

#: R4 audit margins (S07 R4: -1e-9 V <= V <= Vmax + 1e-9 V, F >= -1e-12, R >= -1e-12, Rd > 0).
AUDIT_V_MARGIN = 1e-9
AUDIT_FR_MARGIN = 1e-12


@dataclass
class SolverSettings:
    """solve_ivp settings (S07 4.6). Defaults are the reference level."""

    method: str = "Radau"
    rtol: float = 1e-11
    atol: tuple = (1e-14, 1e-14, 1e-14)        # F, R [-], V [V]
    max_step: float = 12.5e-6                  # s
    first_step: float = 1e-9                   # s (used at every restart)
    retry_factors: tuple = (1.0, 0.25, 0.0625)  # max_step ladder on failure (S07 4.6)

    def scaled(self, tol_factor: float) -> "SolverSettings":
        return replace(self, rtol=self.rtol * tol_factor,
                       atol=tuple(a * tol_factor for a in self.atol))

    def as_dict(self) -> dict:
        return dict(method=self.method, rtol=self.rtol, atol_F=self.atol[0], atol_R=self.atol[1],
                    atol_V_volt=self.atol[2], max_step_s=self.max_step, first_step_s=self.first_step,
                    retry_max_step_factors=list(self.retry_factors), jacobian="analytic (piecewise)")


PILOT = SolverSettings(method="LSODA", rtol=1e-9, atol=(1e-12, 1e-12, 1e-12), max_step=25e-6)
REFERENCE = SolverSettings()


@dataclass
class Observers:
    """Observer levels (S07 4.4): EV-OUT at ``V_half`` (re-arm at ``V_half - h``), EV-BIN at ``Vth``.

    ``sensitivity``: extra threshold rows ``(tag, Vth_s, V_half_s)`` located during integration
    beside the primary levels (A07.5, DR-11: the T7P 0.22 V row). Each row adds the codes
    ``EV-BIN-<tag>`` (level ``Vth_s``) and ``EV-OUT-<tag>`` (level ``V_half_s``, re-armed at the same
    level, ``h = 0``). The primary codes ``EV-BIN``, ``EV-OUT`` and ``EV-OUT-h<h>mV`` are unchanged.
    Observer events are non-terminal records, so they never change the trajectory.
    """

    Vth: float
    V_half: float
    h_values: tuple = (0.0, 0.005, 0.02)       # V; h = 0 primary, 5 and 20 mV sensitivity
    sensitivity: tuple = ()                    # ((tag, Vth_s, V_half_s), ...)

    def levels(self) -> list[tuple[str, float]]:
        """All ``(event code, level [V])`` pairs located during integration, primary first."""
        lv = [("EV-BIN", self.Vth)]
        for h in self.h_values:
            lv.append(("EV-OUT" if h == 0.0 else f"EV-OUT-h{h * 1e3:g}mV", self.V_half - h))
        for tag, vth_s, vh_s in self.sensitivity:
            lv.append((f"EV-BIN-{tag}", vth_s))
            lv.append((f"EV-OUT-{tag}", vh_s))
        return lv

    def as_dict(self) -> dict:
        return dict(Vth_primary_V=self.Vth, V_half_primary_V=self.V_half,
                    h_values_V=list(self.h_values),
                    sensitivity=[dict(tag=t, Vth_V=a, V_half_V=b) for (t, a, b) in self.sensitivity],
                    levels=[dict(code=c, level_V=lv) for (c, lv) in self.levels()])


def observers_for(p: NeuronParams) -> Observers:
    """Observers from the profile readout (S07 R6, A.4), at the profile's own ``Vth``.

    Pre-A07 entry point (GATE-NEU, A04 protocol drivers): for ``profile("T7P")`` it gives the S07
    0.22 V levels. Section 7 runs under A07 use :func:`observers_s7`."""
    vh, ok = v_half(p.Vth, p.K, p.Rl, p.Vdd)
    if not ok:
        raise ValueError("V_half outside the halfK saturation branch")
    return Observers(Vth=p.Vth, V_half=vh)


def observers_s7(p: NeuronParams) -> Observers:
    """Observers for Section 7 runs under A07 (A07.5, A07.12 item 2, DR-11).

    Primary: EV-BIN at ``Vth = 0.20 V`` and EV-OUT at ``V_half = 0.20 + sqrt(Vdd/(K Rl))`` (halfK,
    S07 A.4), with the S07 4.4 ``h`` re-arm variants. For T7P the 0.22 V sensitivity row is added:
    ``EV-BIN-Vth0.22`` at 0.22 V and ``EV-OUT-Vth0.22`` at ``V_half = 0.458197 V``, both located in
    every T7P run. ``p`` must carry ``Vth = 0.20 V`` (use :func:`profile_s7`); a profile at any
    other ``Vth`` is refused, so a pre-A07 T7P profile cannot silently give 0.22 V primary levels.
    """
    if p.Vth is None or p.K is None or p.Rl is None or p.Vdd is None:
        raise ValueError(f"profile {p.name} has no readout block (S07 R6)")
    if p.Vth != S7_VTH:
        raise ValueError(f"Section 7 runs under A07 use Vth = {S7_VTH} V (A07.5), profile {p.name} "
                         f"carries {p.Vth} V; use profile_s7()")
    vh, ok = v_half(S7_VTH, p.K, p.Rl, p.Vdd)
    if not ok:
        raise ValueError("V_half outside the halfK saturation branch")
    sens = ()
    if p.name in S7_SENSITIVITY_PROFILES:
        vh_s, ok_s = v_half(S7_VTH_T7P_SENSITIVITY, p.K, p.Rl, p.Vdd)
        if not ok_s:
            raise ValueError("sensitivity V_half outside the halfK saturation branch")
        sens = ((f"Vth{S7_VTH_T7P_SENSITIVITY:.2f}", S7_VTH_T7P_SENSITIVITY, vh_s),)
    return Observers(Vth=S7_VTH, V_half=vh, sensitivity=sens)


# A07.14 (DECIDED (J) "jump_crossing", Vasilis 27 Nov 2026; verify/amendments/A07_14_jmp_observer_events.md,
# Text block normative). Observer events at a JMP map: root finding on the continuous segments is
# unchanged (S07 4.4), and at each JMP map every observer level that the map's jump carries the gate
# voltage across gets one event, stamped at the map time and flagged ``at_jump = True``. The switch
# ``observer_jump_events`` of :func:`simulate` has no default: "jump_crossing" is the decided
# convention (J); "root_only" is the literal S07 4.4 reading (R), under which a JMP map records no
# observer event (the convention of every run made before A07.14).
OBSERVER_JUMP_EVENTS_CHOICES = ("jump_crossing", "root_only")


def jump_crossing_events(levels, y_before: float, y_after: float) -> list[dict]:
    """Observer events of one JMP map under A07.14 (J) "jump_crossing" (pure function).

    ``levels``: ``(code, L)`` pairs, the observer levels located during integration
    (:meth:`Observers.levels`: EV-BIN, EV-OUT and its ``h`` re-arm levels, and the T7P 0.22 V
    sensitivity rows). ``y_before`` / ``y_after``: the observed voltage (the gate voltage ``V``) just
    before and just after the map. For each level, in the order given:

    * one **upward** event (``direction = +1``) if ``y_before < L`` and ``y_after >= L``;
    * one **downward** event (``direction = -1``) if ``y_before > L`` and ``y_after <= L``;
    * otherwise none. The two tests exclude each other, so there is at most one event per level per
      map. The inequalities are applied literally, with no tolerance: ``y_before == L`` gives no
      event, and ``y_after == L`` (landing exactly on the level) gives one.

    Returns ``[dict(code, level, direction, exact_landing)]``; ``exact_landing`` is
    ``y_after == L``, for which :func:`simulate` arms the restart guard of that level so that the
    root finder does not record the same crossing again at the map time (an event function that is
    exactly 0 at the start of a ``solve_ivp`` call is reported as an event there).
    """
    out = []
    for code, L in levels:
        if y_before < L and y_after >= L:
            drn = 1
        elif y_before > L and y_after <= L:
            drn = -1
        else:
            continue
        out.append(dict(code=code, level=float(L), direction=drn, exact_landing=bool(y_after == L)))
    return out


@dataclass
class _Ev:
    """Event specification: root function g(t, y), its time derivative along the flow, flags."""

    code: str
    g: Callable
    rate: Callable
    direction: float
    terminal: bool
    action: str          # "record", "restart", "stop", "contact"


class _WallTimeExceeded(Exception):
    pass


def _stop_after_observer_brackets(functions, seen, t_start):
    """A terminal solver event at the step that brackets the last requested crossing."""
    seen = set(seen)
    previous = None
    cutoff = None

    def stop(tt, yy):
        nonlocal previous, cutoff
        if cutoff is not None:
            # Root refinement can call this again at either side of the bracket.
            return cutoff - tt
        values = {code: g(tt, yy) for code, g in functions.items()}
        if previous is not None:
            earlier, old = previous
            for code, value in values.items():
                prior = old[code]
                if earlier == t_start and prior == 0:
                    continue
                if (prior <= 0 <= value) or (value <= 0 <= prior):
                    seen.add(code)
            if seen.issuperset(functions):
                cutoff = tt
                return 0.0
        previous = tt, values
        return 1.0

    stop.terminal = True
    stop.direction = -1
    return stop


def simulate(p: NeuronParams, v: Variant, protocol: Protocol, y0, t_end: float, *,
             observer_jump_events: str,
             settings: SolverSettings = REFERENCE, observers: Observers | None = None,
             stop_at_contact: bool = True, grid_dt: float = 40e-6, wall_cap_s: float = 240.0,
             max_restarts: int | None = 100000, t_start: float = 0.0,
             start_on_contact_exit: bool = False, wall_deadline: float | None = None,
             keep_dense: bool = False, stop_after_observers=()) -> dict:
    """Integrate the deterministic core (S07 A.1) under ``protocol`` from ``y0 = (F, R, V)``.

    Event detection is explicit: every event of S07 4.4 is a root function handed to
    ``solve_ivp`` and located by its root finder on the dense output (never from samples).
    Switching surfaces (EV-X, EV-GATE, EV-FLR) and pulse edges (EV-EDGE) are hard restarts
    (S07 4.6). Domain exits (EV-DOM, with the R4 audit margins) stop the run (S07 0.3 rule 1).
    ``stop_at_contact`` stops at the first upward EV-X (pre-contact runs RT-U1..RT-U3); bare S4
    (contact ``"stop"``) always stops there (M-NEU 7). K4 and JMP runs past the touch need
    ``stop_at_contact=False``.

    A07 laws (modes ``free`` / ``hold`` / ``floor``; written from A07.1.3, A07.1.6 and A07.4):

    * **K4** (N4-K4, N6F-K4). At a located upward EV-X the run enters ``hold`` if ``H > 0``
      (:func:`contact_H`); at ``H = 0`` it stays free and the tangency is recorded. In hold
      ``(R, V)`` are integrated with ``F = 1 - R`` (A07.1.6, first option) under :func:`hold_rhs`;
      the ``x - 1`` residual of the located touch is recorded (``x_minus_1_at_root``) and not carried
      into the hold. EV-X is disarmed, EV-REL (downward root
      of ``H``) and the EV-K4C record (``F <= 1e-12``, non-terminal, DR-18) are armed, and
      EV-EDGE, EV-GATE, EV-OUT, EV-BIN, EV-PK and EV-DOM stay active. A hold ends at EV-REL or at
      an EV-EDGE after which ``H <= 0`` (every pulse-off edge). After a release EV-X is re-armed
      with the restart guard (a zero of ``x - 1`` at the release time is not an event).
      ``abs(F + R - 1)`` is still audited at every accepted hold step against 1e-12 (DR-6 binds
      the three-state form; here it measures rounding only and is reported).
    * **Floor** (N6F-K4, N6F-JMP). In free mode EV-DOM's ``F`` component is replaced by EV-F0
      (downward root of ``F``, terminal); at the root the run enters ``floor`` if
      ``f = mu E(R, V, Vin) < 0`` (:func:`floor_rate`). In floor mode ``dF/dt = 0``,
      ``dR/dt = -gamma2 R``, S5 with ``Rd_S4(R)`` (:func:`floor_rhs`); EV-DOM's ``F`` component is
      disarmed and the exit is the located upward root of ``Vin - V`` (code EV-GATE, recorded as
      EV-FLOOR-EXIT) or an EV-EDGE after which ``f > 0``. At ``f = 0`` the mode does not change.
      Floor mode integrates ``(R, V)`` with ``F = 0`` identically (A07.4: "F stays at 0, with
      dF/dt = 0"), so the ``F`` residual of the located EV-F0 root (of the order of the root
      finder's time tolerance times ``|dF/dt|``) is recorded (``F_residual_dropped``) and not
      carried into the floor. (Changed 2026-11-26 after the pre-S7-C3 mode check: the first
      version integrated three states with ``dF/dt = 0`` and carried that residual, up to
      ``-2.3e-14``, through the floor.)
    * The state is never modified at a mode change (no projection, no clipping), except that in
      hold ``F`` is ``1 - R`` by the A07.1.6 ``(R, V)`` form, which drops the touch residual
      ``x - 1`` (recorded; of the order of the root finder's tolerance times ``dx/dt``), and in
      floor ``F`` is 0 by the same ``(R, V)`` form (the EV-F0 root residual is recorded).

    **Observer events at a JMP map** (A07.14). ``observer_jump_events`` is required and has no
    default (omitting it raises ``TypeError``; a value outside :data:`OBSERVER_JUMP_EVENTS_CHOICES`
    raises ``ValueError`` before anything is integrated):

    * ``"jump_crossing"`` (A07.14 (J), DECIDED 27 Nov 2026): at every applied JMP map (N4-JMP,
      N6C-JMP, N6F-JMP) the levels of ``observers.levels()`` are tested by
      :func:`jump_crossing_events` with ``y_before`` = ``V`` of the located EV-X state and
      ``y_after`` = the map's ``V_plus``. Each event is recorded after the EV-JMP record, at the
      map time, with the post-map state, ``direction`` +1 or -1, and the fields ``at_jump=True``,
      ``level``, ``V_before``, ``V_after`` and ``exact_landing``. For an exact landing
      (``V_plus == L``) the restart guard of that level is armed, so the crossing is not found a
      second time by the root finder at the map time.
    * ``"root_only"`` (the literal S07 4.4, A07.14 (R)): a JMP map records no observer event.

    In both settings root finding on the continuous segments is unchanged, root-found records carry
    no ``at_jump`` field, and the trajectory (accepted steps, grid, every non-observer event) does
    not depend on the setting: jump events are records only. The setting has no effect on laws
    without a JMP map, on a map that is not applied (``z <= 1``), or when ``observers is None``.
    The returned dict echoes it as ``observer_jump_events``.

    **Start time and seeded starts** (added 2026-11-28 for A07.15, the IV-A-seeded outer run of
    S7-C3 acceptance 3; both default to the earlier behaviour, which they leave unchanged):

    * ``t_start`` (default 0): the run starts at ``t = t_start`` from ``y0``, on the same protocol
      clock (``0 <= t_start < t_end``). Protocol segments that end at or before ``t_start`` are
      skipped, and the segment that contains ``t_start`` starts there. The start is not an edge:
      no EV-EDGE record and no strobe is made for a segment that starts before ``t_start`` (later
      edges are recorded as usual; the same holds for a segment that starts exactly at
      ``t_start``). ``Vmax`` of the R4 audit starts at the largest input of every
      segment that began before ``t_start`` (S07 R5: "the largest input applied so far"). Grid
      points before ``t_start`` are not part of the run (the returned grid starts at the first grid
      point at or after ``t_start``), and the first stored step is ``(t_start, y0)``. The mode rules
      at a restart point (``resolve_at_restart``) apply at ``t_start`` as at every segment start.
      With ``t_start = 0`` the segment list, the grid, the steps and every record are those of the
      code before this change.
    * ``start_on_contact_exit`` (default False; JMP laws only): ``y0`` is a contact-layer exit state
      on ``x = 1`` (A07.15 item 2: ``x = 1``, ``V = Vin - u_exit``, ``R`` as at the contact). The
      EV-X restart guard is then armed for the first solver call exactly as after an applied JMP
      map (side -1, value ``x0 - 1``), so the start on the surface is not found as a root. ``y0``
      must have ``abs(F + R - 1) <= 1e-12``. No observer event is recorded at the start (no map is
      applied there).

    Both keys are echoed in the returned dict (``t_start``, ``start_on_contact_exit``) only when a
    non-default value is passed, so the returned dict of a default call is unchanged.

    Returned dict: ``events`` (list), ``stop_reason``, ``t_final``, ``y_final``, ``grid``
    (uniform ``grid_dt`` samples of t, F, R, V), ``steps`` (accepted steps, with ``mode`` codes
    :data:`MODE_CODE`), ``audit``, ``stats``, ``strobes``, ``contact`` (``t_touch1`` for every law;
    touches, releases, holds, total hold time, the hold audit and the mode immediately before every
    pulse-off edge), ``floor`` (N6F laws), ``mode_final`` and ``observer_jump_events``.
    A finite wall cap is checked inside the solver. ``wall_deadline`` optionally supplies an
    absolute perf_counter deadline shared with other calls. ``keep_dense`` retains the continuous
    interpolants and segment metadata for Section 7 output sampling.
    ``stop_after_observers`` ends a seeded run as soon as an accepted step brackets every requested
    observer crossing strictly after its start. The ordinary event functions locate the crossings.

    **Event-bracket repair** (S7-C3 repair round, 29 Nov 2026; ``reports/s7/c3repair_primary.md``).
    If a ``solve_ivp`` call raises brentq's ``"f(a) and f(b) must have different signs"`` from its
    event root finder (the step states show a sign change that the dense output does not, e.g.
    EV-X and EV-FLR at rho = 1, where both surfaces are ``x = 1``), the call is repeated unchanged
    under :class:`partii_models.event_bracket.BracketRepair`: scipy's root is used wherever scipy
    finds one, and the failing root is the step node where the step state and the dense output
    disagree in sign (:func:`partii_models.event_bracket.decide_repair`), accepted only if the
    event is one-signed on the dense output inside the step and the dense-output and step states
    at the node agree within the solver's ``rtol``/``atol``; otherwise the original error is raised.
    Only then do ``stats`` carry ``n_event_bracket_reruns``, ``n_event_bracket_repairs``,
    ``n_event_bracket_repairs_dropped`` and ``n_event_bracket_repairs_discarded``, and the returned
    dict ``event_bracket_repairs`` (repairs of accepted attempts whose root ``solve_ivp`` returned)
    and ``event_bracket_repairs_dropped`` (repaired roots ``solve_ivp`` dropped behind an earlier or
    tied terminal root, as it drops natural roots; not an error). Repairs of an attempt that the
    ``max_step`` retry loop discards are only counted. A run in which no call raises is unchanged.

    **Graze guard** (A07.19.11, Vasilis 29 Nov 2026; :mod:`partii_models.graze_guard`). After every
    accepted ``solve_ivp`` call the accepted steps are scanned for a crossing of an armed switching
    surface that starts and ends inside one step: EV-X and EV-FLR (extremum function ``dx/dt``)
    and the N6F floor entry EV-F0 (``dF/dt``) in free mode, EV-REL (``dH/dt``) in hold mode. Where
    the extremum, located by scipy's ``solve_event_equation`` on the step's dense output, lies on the
    far side of the surface, the first crossing on ``[t_old, t_extremum]`` is located the same way
    and the call is truncated there exactly as ``solve_ivp`` truncates at a terminal root: the
    accepted steps up to ``t_old`` plus ``(t_cross, dense output at t_cross)``, the grid and dense
    segment only up to ``t_cross``, the call's records up to ``t_cross`` (ties in event-table order),
    then the crossing is processed by the same code as the event's own located root (record, mode
    switch, JMP map with its ``at_jump`` records, restart guard). The record carries one extra field
    ``graze_guard`` (step ends, extremum time and value). ``stats["n_graze_guard_crossings"]`` and
    the returned list ``graze_guard_crossings`` exist only when a crossing was handled (scan
    diagnostics ``stats["graze_guard_dropped_candidates"]`` and the list ``graze_guard_dropped`` of
    candidates the scan could not resolve only when there is one, see
    :func:`partii_models.graze_guard.find_graze`), so a run without either returns the same dict as
    before. The scan runs outside ``solve_ivp`` and changes
    none of its arguments, event functions or results: if it finds nothing, every accepted step,
    event and statistic is bit-identical to the code before A07.19.11.

    ``max_restarts``: the restart limit per input segment (``stop_reason = "restart_limit"``).
    ``None`` means no limit (A07.19.11 (ii): S7-C3 full and S7-E runs, where the S07 4.7 wall cap
    governs); the default 100000 is the limit of every run made before A07.19.11.
    """
    t_wall0 = time.perf_counter()
    deadline = t_wall0 + wall_cap_s if wall_deadline is None else min(
        t_wall0 + wall_cap_s, wall_deadline)

    def check_wall():
        if time.perf_counter() >= deadline:
            raise _WallTimeExceeded

    if observer_jump_events not in OBSERVER_JUMP_EVENTS_CHOICES:     # A07.14: no default, no guessing
        raise ValueError(f"observer_jump_events must be one of {OBSERVER_JUMP_EVENTS_CHOICES} "
                         f"(A07.14), got {observer_jump_events!r}")
    t_start = float(t_start)
    if not (math.isfinite(t_start) and 0.0 <= t_start < t_end):
        raise ValueError(f"t_start must satisfy 0 <= t_start < t_end, got t_start={t_start!r}, "
                         f"t_end={t_end!r}")
    if start_on_contact_exit:
        if v.contact != "JMP":
            raise ValueError("start_on_contact_exit is defined for JMP laws only (A07.15 seeded outer "
                             f"run), not for {v.name}")
        if not (abs(float(y0[0]) + float(y0[1]) - 1.0) <= 1e-12):
            raise ValueError("start_on_contact_exit needs a start state on x = 1 "
                             f"(|F + R - 1| <= 1e-12), got F + R - 1 = {float(y0[0]) + float(y0[1]) - 1.0!r}")
    y = np.array(y0, dtype=float)
    t = t_start
    events: list[dict] = []
    stats = dict(nfev=0, njev=0, nlu=0, n_solve_calls=0, n_restarts=0, n_retries=0,
                 n_domain_nan_rhs=0, n_accepted_steps=0)
    is_k4 = v.contact == "K4"
    is_floor = bool(v.floor)
    mode = MODE_FREE
    mode_initial = MODE_FREE
    steps_t, steps_y = [np.array([t_start])], [y.reshape(3, 1).copy()]
    steps_m: list[np.ndarray] = []
    n_grid = int(math.floor(t_end / grid_dt + 1e-9)) + 1
    grid_t = np.arange(n_grid) * grid_dt
    if t_start > 0.0:
        grid_t = grid_t[grid_t >= t_start]          # grid points of the run only (t_start, above)
    grid_y = np.full((3, grid_t.size), np.nan)
    if grid_t.size and grid_t[0] == t_start:
        grid_y[:, 0] = y
    audit = dict(min_F=y[0], min_R=y[1], min_V=y[2], max_V_minus_Vmax=-math.inf, min_Rd=math.inf,
                 first_violation=None, n_violations=0)
    contact_log = dict(t_touch1=None, touches=[], releases=[], tangencies=[], n_holds=0,
                       total_hold_time_s=0.0, mode_before_pulse_off_edges=[],
                       hold_audit=dict(limit=HOLD_X_AUDIT_LIMIT, n_steps=0, max_abs_x_minus_1=0.0,
                                       n_violations=0, first_violation=None),
                       k4c=dict(level=K4C_F_LEVEL, n_steps=0, first=None))
    floor_log = dict(entries=[], exits=[], total_floor_time_s=0.0)
    mode_t0 = {MODE_HOLD: None, MODE_FLOOR: None}
    Vmax = 0.0
    stop_reason = "t_end"
    strobes = []
    dense_segments = []

    def rd_law(x):
        return resistance(x, p, v)[0]

    # A07.19.11 graze guard: the crossing being processed (its record gets the audit field)
    graze_pending: dict = {}
    graze_log: list[dict] = []
    graze_dropped: list[dict] = []
    _gzm = _graze_guard_module()

    def record(code, t_ev, y_ev, direction, Vin, k_pulse, phase, **extra):
        ev = dict(code=code, t=float(t_ev), direction=int(direction), F=float(y_ev[0]),
                  R=float(y_ev[1]), V=float(y_ev[2]), x=float(y_ev[0] + y_ev[1]), Vin=Vin,
                  pulse_index=k_pulse, phase=phase)
        ev.update(extra)
        if graze_pending and graze_pending["code"] == code and graze_pending["t"] == ev["t"]:
            ev["graze_guard"] = graze_pending["info"]             # A07.19.11 audit field
            graze_pending.clear()
        events.append(ev)
        return ev

    def set_mode(new, tt):
        nonlocal mode
        if new == mode:
            return
        if mode == MODE_HOLD and mode_t0[MODE_HOLD] is not None:
            contact_log["total_hold_time_s"] += tt - mode_t0[MODE_HOLD]
        if mode == MODE_FLOOR and mode_t0[MODE_FLOOR] is not None:
            floor_log["total_floor_time_s"] += tt - mode_t0[MODE_FLOOR]
        mode_t0[mode] = None
        if new == MODE_HOLD:
            contact_log["n_holds"] += 1
        if new in mode_t0:
            mode_t0[new] = tt
        mode = new

    def h_and_rates(yy, Vin, m_before, m_after):
        """H at the state, and dH/dt along the right-hand sides before and after the switch."""
        F_, R_, V_ = (float(c) for c in yy)
        H = contact_H(F_, R_, V_, Vin, p, v.field)
        out = dict(H=H)
        for tag, m in (("dHdt_before", m_before), ("dHdt_after", m_after)):
            dF_, dR_, dV_, _ = mode_rhs(Vin, F_, R_, V_, p, v, m)
            out[tag] = contact_H_rate(V_, Vin, dF_, dR_, dV_, p, v.field)
        return out

    def resolve_at_restart(tt, yy, Vin, k_pulse, phase, shifts):
        """Mode rules at a restart point that is not a located root (t = 0 and every EV-EDGE):
        hold releases if ``H <= 0`` (A07.1.3, A07.1.6), floor exits if ``f > 0`` (A07.4), a free
        N6F run at ``F <= 0`` with ``f < 0`` enters floor, and a free K4 run found at ``x >= 1`` with
        ``H > 0`` enters hold (flagged: not a located EV-X)."""
        F_, R_, V_ = (float(c) for c in yy)
        if mode == MODE_HOLD:
            if not (contact_H(F_, R_, V_, Vin, p, v.field) > 0.0):
                hr = h_and_rates(yy, Vin, MODE_HOLD, MODE_FREE)
                rel = dict(t=float(tt), F=F_, R=R_, V=V_, Vin=Vin, at="edge", pulse_index=k_pulse,
                           phase=phase, **hr)
                contact_log["releases"].append(rel)
                record("EV-REL", tt, yy, -1, Vin, k_pulse, phase, at="edge", mode_change="hold->free",
                       **hr)
                set_mode(MODE_FREE, tt)
                shifts["EV-X"] = (-1.0, F_ + R_ - 1.0)          # restart guard (A07.1.6)
        elif mode == MODE_FLOOR:
            f = floor_rate(R_, V_, Vin, p, v.field)
            if f > 0.0:
                ex = dict(t=float(tt), F=F_, R=R_, V=V_, Vin=Vin, f=f, at="edge", pulse_index=k_pulse)
                floor_log["exits"].append(ex)
                record("EV-FLOOR-EXIT", tt, yy, 1, Vin, k_pulse, phase, at="edge", f=f,
                       mode_change="floor->free")
                set_mode(MODE_FREE, tt)
                shifts["EV-F0"] = (1.0, F_)
        if mode == MODE_FREE:
            if is_floor and F_ <= 0.0:
                f = floor_rate(R_, V_, Vin, p, v.field)
                if f < 0.0:
                    floor_log["entries"].append(dict(t=float(tt), F=F_, R=R_, V=V_, Vin=Vin, f=f,
                                                     at="restart", F_residual_dropped=F_))
                    record("EV-F0", tt, yy, -1, Vin, k_pulse, phase, at="restart", f=f,
                           mode_change="free->floor", F_residual_dropped=F_)
                    set_mode(MODE_FLOOR, tt)
            if is_k4 and not stop_at_contact and F_ + R_ >= 1.0 and \
                    contact_H(F_, R_, V_, Vin, p, v.field) > 0.0:
                hr = h_and_rates(yy, Vin, MODE_FREE, MODE_HOLD)
                contact_log["touches"].append(dict(t=float(tt), F=F_, R=R_, V=V_, Vin=Vin,
                                                   at="restart (x >= 1, not a located EV-X)", **hr))
                if contact_log["t_touch1"] is None:
                    contact_log["t_touch1"] = float(tt)
                record("EV-TOUCH-RESTART", tt, yy, 1, Vin, k_pulse, phase, mode_change="free->hold", **hr)
                set_mode(MODE_HOLD, tt)

    segments = protocol.segments(t_end)
    if t_start > 0.0:
        # Start inside the protocol (A07.15 seeded run): inputs applied before t_start enter Vmax
        # (S07 R5); segments that end at or before t_start are skipped; the segment containing
        # t_start starts there and is not an edge.
        Vmax = max([Vmax] + [vin_ for (a_, _b, vin_, *_r) in segments if a_ < t_start])
        segments = [(max(a_, t_start), b_, vin_, k_, ph_) for (a_, b_, vin_, k_, ph_) in segments
                    if b_ > t_start]
    done = False
    for (ts, te, Vin, k_pulse, phase) in segments:
        if done:
            break
        Vmax = max(Vmax, Vin)
        if phase in ("on", "dc") and not (t_start > 0.0 and ts == t_start):
            strobes.append(dict(t=ts, pulse_index=k_pulse, F=float(y[0]), R=float(y[1]),
                                V=float(y[2])))
        if ts > t_start:
            if phase in ("off", "hold"):
                # A07.1.6 / A07.6: the mode immediately before every pulse-off edge (left limit)
                contact_log["mode_before_pulse_off_edges"].append(
                    dict(t=float(ts), pulse_index=k_pulse, phase_after=phase, mode_left=mode))
            if is_k4 or is_floor:
                record("EV-EDGE", ts, y, 0, Vin, k_pulse, phase, mode_left=mode)
            else:
                record("EV-EDGE", ts, y, 0, Vin, k_pulse, phase)
        t = ts
        shifts: dict[str, tuple] = {}
        n_restart_seg = 0
        if start_on_contact_exit and ts == t_start:
            # A07.15 seeded start on x = 1: the same EV-X restart guard as after an applied JMP map
            # (the outer flow leaves x = 1 inward, S07 A.3), so the start is not found as a root.
            shifts["EV-X"] = (-1.0, float(y[0] + y[1] - 1.0))
        if is_k4 or is_floor:
            resolve_at_restart(ts, y, Vin, k_pulse, phase, shifts)
        if ts == t_start:
            mode_initial = mode

        while t < te and not done:
            if max_restarts is not None and n_restart_seg > max_restarts:
                stop_reason = "restart_limit"
                done = True
                break
            if time.perf_counter() >= deadline:
                stop_reason = "budget"
                done = True
                break
            cur = mode

            def fun(tt, yy, Vin=Vin, m=cur):
                dF, dR, dV, Rd = mode_rhs(Vin, yy[0], yy[1], yy[2], p, v, m)
                if not (Rd > 0.0):
                    stats["n_domain_nan_rhs"] += 1
                    return np.array([math.nan, math.nan, math.nan])   # forces step rejection (S07 4.6)
                return np.array([dF, dR, dV])

            def jac(tt, yy, Vin=Vin, m=cur):
                return jacobian_mode(Vin, yy[0], yy[1], yy[2], p, v, m)

            def dVdt(yy, Vin=Vin):
                return fun(0.0, yy, Vin)[2]

            # ---- event table for this call (S07 4.4; A07.1.6 and A07.4 by mode) ---------------
            def make_events(Vin=Vin, Vmax=Vmax, m=cur) -> list[_Ev]:
                fx = lambda tt, yy: fun(tt, yy)
                evs = []
                if m == MODE_FREE:
                    evs.append(_Ev("EV-X", lambda tt, yy: yy[0] + yy[1] - 1.0,
                                   lambda tt, yy: fx(tt, yy)[0] + fx(tt, yy)[1], 0.0, True, "contact"))
                if m == MODE_HOLD or (m == MODE_FREE and not is_floor):
                    evs.append(_Ev("EV-DOM-F", lambda tt, yy: yy[0] + AUDIT_FR_MARGIN, None, -1.0, True,
                                   "stop"))
                evs += [
                    _Ev("EV-DOM-R", lambda tt, yy: yy[1] + AUDIT_FR_MARGIN, None, -1.0, True, "stop"),
                    _Ev("EV-DOM-V0", lambda tt, yy: yy[2] + AUDIT_V_MARGIN, None, -1.0, True, "stop"),
                    _Ev("EV-DOM-VMAX", lambda tt, yy: Vmax + AUDIT_V_MARGIN - yy[2], None, -1.0, True,
                        "stop"),
                ]
                if is_floor and m == MODE_FREE:
                    evs.append(_Ev("EV-F0", lambda tt, yy: yy[0], None, -1.0, True, "floor_entry"))
                elif not (is_floor and m == MODE_FLOOR):
                    evs.append(_Ev("EV-F0", lambda tt, yy: yy[0], None, -1.0, False, "record"))
                evs += [
                    _Ev("EV-R0", lambda tt, yy: yy[1], None, -1.0, False, "record"),
                    _Ev("EV-PK", lambda tt, yy: dVdt(yy), None, -1.0, False, "record"),
                ]
                if v.field == "G":
                    evs.append(_Ev("EV-GATE", lambda tt, yy: Vin - yy[2], lambda tt, yy: -fx(tt, yy)[2],
                                   0.0, True, "restart"))
                if is_floor and m == MODE_FLOOR:
                    evs.append(_Ev("EV-GATE", lambda tt, yy: Vin - yy[2], None, 1.0, True, "floor_exit"))
                if m == MODE_HOLD:
                    evs.append(_Ev("EV-REL", lambda tt, yy: contact_H(yy[0], yy[1], yy[2], Vin, p, v.field),
                                   None, -1.0, True, "release"))
                    evs.append(_Ev("EV-K4C", lambda tt, yy: yy[0] - K4C_F_LEVEL, None, -1.0, False,
                                   "record"))
                if v.resistance == "FLR":
                    rho_ron = v.rho * p.Ron
                    evs.append(_Ev("EV-FLR", lambda tt, yy: rd_s4(yy[0] + yy[1], p) - rho_ron,
                                   lambda tt, yy: drd_s4_dx(yy[0] + yy[1], p) * (fx(tt, yy)[0] + fx(tt, yy)[1]),
                                   0.0, True, "restart"))
                if v.resistance == "S4":
                    rg = v.R_guard if v.contact == "guard" else 0.0
                    evs.append(_Ev("EV-DOM-RD" if rg == 0.0 else "EV-GUARD",
                                   lambda tt, yy, rg=rg: rd_s4(yy[0] + yy[1], p) - rg, None, -1.0, True,
                                   "stop"))
                if observers is not None:
                    # primary levels first (unchanged order), then the A07.5 / DR-11 sensitivity rows
                    for code, lev in observers.levels():
                        evs.append(_Ev(code, lambda tt, yy, lev=lev: yy[2] - lev,
                                       lambda tt, yy: fx(tt, yy)[2], 0.0, False, "record"))
                return evs

            evs = make_events()
            # Hold mode integrates (R, V) with F = 1 - R (A07.1.6, first option), so x = 1 holds to
            # rounding and the x - 1 residual of the located touch (up to |dx/dt| times the root
            # finder's time tolerance) is not carried into the hold. Every other mode integrates
            # (F, R, V). ``to3`` maps the integrated vector to (F, R, V) for events, audit and storage.
            if cur == MODE_HOLD:
                def to3(zz):
                    return np.array([1.0 - zz[0], zz[0], zz[1]])

                def to3_cols(zm):
                    zm = np.atleast_2d(zm)
                    return np.vstack([1.0 - zm[0], zm[0], zm[1]])

                def fun_s(tt, zz, Vin=Vin):
                    _dF, dR_, dV_ = hold_rhs(Vin, 1.0 - zz[0], zz[0], zz[1], p)
                    return np.array([dR_, dV_])

                def jac_s(tt, zz):
                    Js = np.zeros((2, 2))
                    if 1.0 - zz[0] > 0.0:
                        Js[0, 0] = -(p.beta + p.gamma2)
                    Js[1, 1] = -1.0 / (p.Ron * p.Cg) - 1.0 / (p.Rc * p.Cg)
                    return Js

                y_start = np.array([y[1], y[2]])
                atol_s = list(settings.atol[1:])
            elif cur == MODE_FLOOR:
                # Floor mode integrates (R, V) with F = 0 identically (A07.4: "F stays at 0, with
                # dF/dt = 0"); the F residual of the located EV-F0 root is recorded at the entry and
                # not carried into the floor (the hold precedent above).
                def to3(zz):
                    return np.array([0.0, zz[0], zz[1]])

                def to3_cols(zm):
                    zm = np.atleast_2d(zm)
                    return np.vstack([np.zeros_like(zm[0]), zm[0], zm[1]])

                def fun_s(tt, zz, Vin=Vin):
                    _dF, dR_, dV_, Rd_ = floor_rhs(Vin, 0.0, zz[0], zz[1], p, v)
                    if not (Rd_ > 0.0):
                        stats["n_domain_nan_rhs"] += 1
                        return np.array([math.nan, math.nan])           # step rejection (S07 4.6)
                    return np.array([dR_, dV_])

                def jac_s(tt, zz, Vin=Vin):
                    J3 = jacobian_mode(Vin, 0.0, zz[0], zz[1], p, v, MODE_FLOOR)
                    return np.array([[J3[1, 1], J3[1, 2]], [J3[2, 1], J3[2, 2]]])

                y_start = np.array([y[1], y[2]])
                atol_s = list(settings.atol[1:])
            else:
                to3 = None
                to3_cols = None
                fun_s, jac_s, y_start, atol_s = fun, jac, y, list(settings.atol)

            def guarded_rhs(tt, yy):
                check_wall()
                return fun_s(tt, yy)
            # Restart guard: an event whose surface we have just crossed is evaluated relative to
            # its value at the restart state, so the root just found is not detected again (the
            # surface moves by |g0| <= a few ulps; the state is never modified).
            ev_funcs = []
            for e in evs:
                g0 = shifts.get(e.code)
                gg = e.g if to3 is None else (lambda tt, zz, g=e.g: g(tt, to3(zz)))
                if g0 is None:
                    fn = (lambda tt, yy, g=gg: g(tt, yy))
                else:
                    side, gval = g0
                    fn = (lambda tt, yy, g=gg, side=side, gval=gval: g(tt, yy) - gval + side * 1e-300)
                fn.direction = e.direction
                fn.terminal = e.terminal
                ev_funcs.append(fn)
            sol = None
            call_repairs = []          # event-bracket repairs recorded for this call (graze truncation)
            requested = {e.code: fn for e, fn in zip(evs, ev_funcs) if e.code in stop_after_observers}
            arm_stop = bool(requested) and len(requested) == len(stop_after_observers)
            seen = [e["code"] for e in events if e["code"] in requested and e["t"] > t_start
                    and not e.get("at_jump", False)] if arm_stop else []
            for fac in settings.retry_factors:
                solver_events = ev_funcs
                if arm_stop:
                    solver_events = [*ev_funcs, _stop_after_observer_brackets(requested, seen, t_start)]
                kw = dict(method=settings.method, rtol=settings.rtol, atol=atol_s,
                          max_step=settings.max_step * fac, first_step=min(settings.first_step, te - t),
                          dense_output=True, events=solver_events)
                if settings.method in ("Radau", "BDF", "LSODA"):
                    kw["jac"] = jac_s
                stats["n_solve_calls"] += 1
                try:
                    sol = solve_ivp(guarded_rhs, (t, te), y_start, **kw)
                except _WallTimeExceeded:
                    stop_reason = "budget"
                    done = True
                    break
                except ValueError as exc:
                    # S7-C3 repair round (29 Nov 2026, reports/s7/c3repair_primary.md). Entered only
                    # when solve_ivp raised brentq's "f(a) and f(b) must have different signs" from
                    # its event root finder (the step states show a sign change, the dense output
                    # does not). Any other ValueError is raised unchanged. The call is repeated,
                    # unchanged, with event_bracket.BracketRepair active, which returns scipy's own
                    # root wherever scipy finds one and repairs only the failing root.
                    _eb = _event_bracket_module()
                    if not _eb.is_bracket_error(exc):
                        raise
                    guard_ok, guard_problems = _eb.scipy_guard()
                    if not guard_ok:
                        exc.add_note("event-bracket repair not applied: " + "; ".join(guard_problems))
                        raise
                    if "n_event_bracket_reruns" not in stats:     # first repeat of this simulate call
                        eb_log = dict(recorded=[], dropped=[], keys=set(), discarded=0)
                        # counts present even if the repeated call stops on the wall-clock budget
                        stats.update(n_event_bracket_repairs=0, n_event_bracket_repairs_dropped=0,
                                     n_event_bracket_repairs_discarded=0)
                    if arm_stop:          # the stop event keeps state: a fresh one for the repeat
                        solver_events = [*ev_funcs, _stop_after_observer_brackets(requested, seen, t_start)]
                        kw["events"] = solver_events
                    codes = [e.code for e in evs] + ([_eb.STOP_EVENT_CODE] if arm_stop else [])
                    stats["n_solve_calls"] += 1
                    stats["n_event_bracket_reruns"] = stats.get("n_event_bracket_reruns", 0) + 1
                    repair = _eb.BracketRepair(solver_events, codes, rtol=kw["rtol"], atol=kw["atol"])
                    try:
                        with repair:
                            sol = solve_ivp(guarded_rhs, (t, te), y_start, **kw)
                    except _WallTimeExceeded:
                        stop_reason = "budget"
                        done = True
                        break
                    if sol.status >= 0:
                        # Accepted attempt. A repair counts only if solve_ivp returned its root for
                        # that event; a repaired root that solve_ivp dropped (an earlier, or tied,
                        # terminal root in the same step truncates handle_events' list, as it does
                        # for natural roots) is listed separately and is not an error.
                        for rep in repair.log:
                            rep.update(t_call_start=float(t), mode=cur, Vin=Vin, pulse_index=k_pulse,
                                       phase=phase, solver=str(settings.method),
                                       call_status=int(sol.status), call_t_final=float(sol.t[-1]))
                            if rep["root"] in [float(r) for r in sol.t_events[rep["index"]]]:
                                key = (rep["code"], rep["root"])
                                if key in eb_log["keys"]:   # backstop: a recorded root repaired twice
                                    raise RuntimeError(f"event-bracket repair repeated for {key!r} "
                                                       "(restart loop)")
                                eb_log["keys"].add(key)
                                eb_log["recorded"].append(rep)
                                call_repairs.append(rep)
                            else:
                                rep["dropped_reason"] = (
                                    "tied with the terminal root that ended the call" if sol.status == 1
                                    and rep["root"] == float(sol.t[-1]) else
                                    "after the terminal root that ended the call" if sol.status == 1
                                    else "not returned by solve_ivp")
                                eb_log["dropped"].append(rep)
                    else:                 # the max_step retry loop discards this attempt
                        eb_log["discarded"] += len(repair.log)
                    stats["n_event_bracket_repairs"] = len(eb_log["recorded"])
                    stats["n_event_bracket_repairs_dropped"] = len(eb_log["dropped"])
                    stats["n_event_bracket_repairs_discarded"] = eb_log["discarded"]
                stats["nfev"] += int(sol.nfev)
                stats["njev"] += int(sol.njev)
                stats["nlu"] += int(sol.nlu)
                if sol.status >= 0:
                    break
                stats["n_retries"] += 1
            if done:
                break
            if sol.status < 0:
                stop_reason = f"solver_failure: {sol.message}"
                done = True
                break
            # ---- A07.19.11 graze guard: scan the call's accepted steps (solve_ivp is untouched) ------
            gz_hit = None
            gz_surf = _gzm.surfaces_for_call(evs, ev_funcs, cur, Vin=Vin, p=p, v=v, free=MODE_FREE, hold=MODE_HOLD)
            if gz_surf and len(sol.t) > 1:
                gz_rates = {k_: (lambda F_, R_, V_, f_=f_, Vin=Vin: f_(F_, R_, V_, Vin, p, v))
                            for k_, f_ in _gzm.RATE_FUNCTIONS.items()}
                gz_hit, gz_diag = _gzm.find_graze(sol.t, sol.y, sol.sol.interpolants, gz_surf, gz_rates,
                                                  to3_cols)
                if gz_diag["dropped"]:                 # listed, never silent (only when present)
                    gd = stats.setdefault("graze_guard_dropped_candidates", {})
                    for k_, n_ in gz_diag.items():
                        if k_ != "dropped":
                            gd[k_] = gd.get(k_, 0) + n_
                    for row in gz_diag["dropped"]:
                        graze_dropped.append(dict(row, mode=cur, Vin=Vin, pulse_index=k_pulse, phase=phase,
                                                  solver=str(settings.method), t_call_start=float(t)))
            # ---- accepted steps: audit (S07 R4; DR-6 hold audit; DR-18 EV-K4C) and storage --------
            if gz_hit is None:
                st, sy = sol.t, (sol.y if to3_cols is None else to3_cols(sol.y))
            else:
                # truncate the call at the crossing, as solve_ivp truncates at a terminal root: the
                # steps up to t_old, then (t_cross, dense output at t_cross)
                k_gz = gz_hit["step"]
                st = np.append(sol.t[:k_gz + 1], gz_hit["t"])
                z_gz = np.column_stack([sol.y[:, :k_gz + 1], gz_hit["z"]])
                sy = z_gz if to3_cols is None else to3_cols(z_gz)
            steps_t.append(st[1:])
            steps_y.append(sy[:, 1:])
            steps_m.append(np.full(max(len(st) - 1, 0), MODE_CODE[cur], dtype=np.int8))
            stats["n_accepted_steps"] += max(len(st) - 1, 0)
            for j in range(1, len(st)):
                F_, R_, V_ = sy[:, j]
                if cur == MODE_HOLD:
                    Rd_ = p.Ron
                elif cur == MODE_FLOOR:
                    Rd_ = resistance(R_, p, v)[0]
                else:
                    Rd_ = rd_law(F_ + R_)
                audit["min_F"] = min(audit["min_F"], F_)
                audit["min_R"] = min(audit["min_R"], R_)
                audit["min_V"] = min(audit["min_V"], V_)
                audit["max_V_minus_Vmax"] = max(audit["max_V_minus_Vmax"], V_ - Vmax)
                audit["min_Rd"] = min(audit["min_Rd"], Rd_)
                bad = (V_ < -AUDIT_V_MARGIN or V_ > Vmax + AUDIT_V_MARGIN or F_ < -AUDIT_FR_MARGIN
                       or R_ < -AUDIT_FR_MARGIN or not (Rd_ > 0.0))
                if bad:
                    audit["n_violations"] += 1
                    if audit["first_violation"] is None:
                        audit["first_violation"] = dict(t=float(st[j]), F=F_, R=R_, V=V_, Rd=Rd_,
                                                        Vmax=Vmax, mode=cur)
                if cur == MODE_HOLD:
                    ha = contact_log["hold_audit"]
                    dev = abs(F_ + R_ - 1.0)
                    ha["n_steps"] += 1
                    ha["max_abs_x_minus_1"] = max(ha["max_abs_x_minus_1"], float(dev))
                    if dev > HOLD_X_AUDIT_LIMIT:
                        ha["n_violations"] += 1
                        if ha["first_violation"] is None:
                            ha["first_violation"] = dict(t=float(st[j]), F=float(F_), R=float(R_),
                                                         V=float(V_), abs_x_minus_1=float(dev))
                    if F_ <= K4C_F_LEVEL:
                        kc = contact_log["k4c"]
                        kc["n_steps"] += 1
                        if kc["first"] is None:
                            kc["first"] = dict(t=float(st[j]), F=float(F_), R=float(R_), V=float(V_))
            # ---- uniform grid from the dense output -----------------------------------------
            t_a, t_b = float(st[0]), float(st[-1])
            if keep_dense:
                dense_segments.append((t_a, t_b, sol.sol, cur, Vin, Vmax))
            idx = np.nonzero((grid_t > t_a) & (grid_t <= t_b) & np.isnan(grid_y[0]))[0]
            if idx.size:
                dense = sol.sol(grid_t[idx])
                grid_y[:, idx] = dense if to3_cols is None else to3_cols(dense)
            # ---- events found in this call ---------------------------------------------------
            found = []
            for e, tev, yev in zip(evs, sol.t_events, sol.y_events):
                for tt, yy in zip(tev, yev):
                    found.append((float(tt), e, yy if to3 is None else to3(yy)))
            found.sort(key=lambda r: r[0])
            if gz_hit is not None:
                # A07.19.11: the call ends at the graze crossing. Records after it are dropped, as
                # solve_ivp drops roots after a terminal root; a record tied with it is kept only if
                # it precedes the guarded surface in the event table (the stable order used above).
                t_gz, i_gz = gz_hit["t"], gz_hit["index"]
                found = [r for r in found if r[0] < t_gz or
                         (r[0] == t_gz and next(i for i, e_ in enumerate(evs) if e_ is r[1]) < i_gz)]
                kept = {(r[1].code, r[0]) for r in found}
                for rep in [r for r in call_repairs if (r["code"], r["root"]) not in kept]:
                    eb_log["recorded"].remove(rep)
                    eb_log["keys"].discard((rep["code"], rep["root"]))
                    rep["dropped_reason"] = "after the A07.19.11 graze-guard crossing that ended the call"
                    eb_log["dropped"].append(rep)
                    stats["n_event_bracket_repairs"] = len(eb_log["recorded"])
                    stats["n_event_bracket_repairs_dropped"] = len(eb_log["dropped"])
            terminal_hit = None
            for tt, e, yy in found:
                if e.terminal:
                    terminal_hit = (tt, e, yy)
                    break
                drn = e.direction if e.direction != 0.0 else math.copysign(1.0, e.rate(tt, yy))
                record(e.code, tt, yy, drn, Vin, k_pulse, phase)
            gz_drn = None
            if gz_hit is not None and terminal_hit is not None:
                # cannot happen: the call's terminal root ends its last step, after the extremum
                raise RuntimeError(f"graze-guard crossing at t = {gz_hit['t']!r} after the terminal root "
                                   f"{terminal_hit[1].code} at t = {terminal_hit[0]!r}")
            if gz_hit is not None:
                e_gz = evs[gz_hit["index"]]
                y_gz = gz_hit["z"] if to3 is None else to3(gz_hit["z"])
                terminal_hit = (gz_hit["t"], e_gz, y_gz)
                gz_drn = float(gz_hit["direction"])
                y3_ext = gz_hit["z_extremum"] if to3 is None else to3(gz_hit["z_extremum"])
                info = dict(t_step_old=gz_hit["t_old"], t_step_new=gz_hit["t_new"],
                            t_extremum=gz_hit["t_extremum"], extremum_function=gz_hit["rate"],
                            g_at_extremum=gz_hit["g_at_extremum"], g_at_t_old=gz_hit["g_at_t_old"],
                            state_at_extremum=[float(c) for c in y3_ext])
                graze_pending.update(code=e_gz.code, t=float(gz_hit["t"]), info=info)
                graze_log.append(dict(code=e_gz.code, t=float(gz_hit["t"]), direction=int(gz_drn), mode=cur,
                                      Vin=Vin, pulse_index=k_pulse, phase=phase, solver=str(settings.method),
                                      t_call_start=float(t), t_call_end=float(sol.t[-1]),
                                      n_steps_call=int(len(sol.t) - 1), n_steps_kept=int(gz_hit["step"] + 1),
                                      **info))
                stats["n_graze_guard_crossings"] = len(graze_log)
            if terminal_hit is None:
                t, y = t_b, sy[:, -1].copy()
                if arm_stop and len(sol.t_events[-1]):
                    stop_reason = "post-contact observer crossings bracketed"
                    done = True
                continue
            tt, e, yy = terminal_hit
            if gz_drn is not None:                     # A07.19.11: the direction of the bracket
                drn = gz_drn
            else:
                drn = e.direction if e.direction != 0.0 else math.copysign(1.0, e.rate(tt, yy))
            n_restart_seg += 1
            stats["n_restarts"] += 1
            t, y = tt, np.array(yy, dtype=float)
            if e.action == "stop":
                record(e.code, tt, yy, drn, Vin, k_pulse, phase)
                stop_reason = f"domain_exit:{e.code}" if e.code.startswith("EV-DOM") else e.code
                done = True
                break
            if e.code == "EV-X":
                der = core_eval(Vin, yy[0], yy[1], yy[2], p, v)
                rec = record("EV-X", tt, yy, drn, Vin, k_pulse, phase,
                             dFdt=der["dFdt_per_s"], dRdt=der["dRdt_per_s"], dVdt=der["dVdt_V_per_s"],
                             dxdt=der["dFdt_per_s"] + der["dRdt_per_s"], Rd=der["Rd_ohm"])
                if drn > 0 and contact_log["t_touch1"] is None:
                    contact_log["t_touch1"] = float(tt)            # A07.3: first located upward root
                if drn > 0 and (stop_at_contact or v.contact == "stop"):
                    stop_reason = "contact (first upward EV-X)"
                    done = True
                    break
                if drn > 0 and v.contact == "JMP":
                    jm = jmp_map(yy[0], yy[1], yy[2], Vin, p)
                    edge_near = any(abs(tt - b) < 1e-6 for (a, b, *_r) in segments)
                    if not jm["valid"]:
                        rec["jmp"] = dict(applied=False, reason="z <= 1 (tangency)", z=jm["z"])
                    else:
                        V_before = float(yy[2])                        # located EV-X state (A07.14)
                        y = np.array([jm["F_plus"], jm["R_plus"], jm["V_plus"]])
                        record("EV-JMP", tt, y, 0, Vin, k_pulse, phase, z=jm["z"],
                               Lambda=jm["Lambda"], u_plus=jm["u_plus"], edge_within_1us=edge_near,
                               delta=jm["delta"], ln_w=jm["ln_w"], w_method=jm["w_method"],
                               newton_steps=jm["newton_steps"],
                               newton_converged=jm["newton_converged"])
                        side_after = -1.0     # outer flow leaves x = 1 inward (S07 A.3)
                        shifts["EV-X"] = (side_after, y[0] + y[1] - 1.0)
                        if observer_jump_events == "jump_crossing" and observers is not None:
                            # A07.14 (J): one event per observer level crossed by the jump, at the
                            # map time, flagged at_jump (records only; the state is not touched).
                            V_after = float(y[2])
                            for je in jump_crossing_events(observers.levels(), V_before, V_after):
                                record(je["code"], tt, y, je["direction"], Vin, k_pulse, phase,
                                       at_jump=True, level=je["level"], V_before=V_before,
                                       V_after=V_after, exact_landing=je["exact_landing"])
                                if je["exact_landing"]:
                                    # restart guard: the level's root function is exactly 0 at the
                                    # restart, which solve_ivp would report as a second crossing
                                    shifts[je["code"]] = (float(je["direction"]), 0.0)
                        continue
                if drn > 0 and is_k4:
                    hr = h_and_rates(yy, Vin, MODE_FREE, MODE_HOLD)
                    rec.update(hr)
                    F_, R_, V_ = (float(c) for c in yy)
                    entry = dict(t=float(tt), F=F_, R=R_, V=V_, Vin=Vin, at="root", pulse_index=k_pulse,
                                 phase=phase, x_minus_1_at_root=F_ + R_ - 1.0, **hr)
                    if hr["H"] > 0.0:                                # A07.1.3 touch: hold if H > 0
                        rec["mode_change"] = "free->hold"
                        contact_log["touches"].append(entry)
                        set_mode(MODE_HOLD, tt)
                        continue
                    entry["note"] = "H = 0: tangency, the run stays free" if hr["H"] == 0.0 else \
                        "H < 0 at an upward root (numerical), the run stays free"
                    contact_log["tangencies"].append(entry)
            elif e.action == "release":                              # EV-REL (hold mode only)
                hr = h_and_rates(yy, Vin, MODE_HOLD, MODE_FREE)
                F_, R_, V_ = (float(c) for c in yy)
                contact_log["releases"].append(dict(t=float(tt), F=F_, R=R_, V=V_, Vin=Vin, at="root",
                                                    pulse_index=k_pulse, phase=phase, **hr))
                record("EV-REL", tt, yy, drn, Vin, k_pulse, phase, at="root", mode_change="hold->free",
                       **hr)
                set_mode(MODE_FREE, tt)
                shifts["EV-X"] = (-1.0, F_ + R_ - 1.0)              # restart guard (A07.1.6)
                continue
            elif e.action == "floor_entry":                          # EV-F0 (N6F, free mode)
                f = floor_rate(float(yy[1]), float(yy[2]), Vin, p, v.field)
                if f < 0.0:
                    floor_log["entries"].append(dict(t=float(tt), F=float(yy[0]), R=float(yy[1]),
                                                     V=float(yy[2]), Vin=Vin, f=f, at="root",
                                                     F_residual_dropped=float(yy[0])))
                    record("EV-F0", tt, yy, drn, Vin, k_pulse, phase, at="root", f=f,
                           mode_change="free->floor", F_residual_dropped=float(yy[0]))
                    set_mode(MODE_FLOOR, tt)
                    continue
                record("EV-F0", tt, yy, drn, Vin, k_pulse, phase, at="root", f=f,
                       note="f >= 0 at the root: no floor entry")
            elif e.action == "floor_exit":                           # upward root of Vin - V in floor
                f = floor_rate(float(yy[1]), float(yy[2]), Vin, p, v.field)
                floor_log["exits"].append(dict(t=float(tt), F=float(yy[0]), R=float(yy[1]),
                                               V=float(yy[2]), Vin=Vin, f=f, at="root (EV-GATE)"))
                record("EV-FLOOR-EXIT", tt, yy, drn, Vin, k_pulse, phase, at="root (EV-GATE)", f=f,
                       mode_change="floor->free")
                set_mode(MODE_FREE, tt)
                shifts["EV-F0"] = (1.0, float(yy[0]))               # F = 0 at the exit is not an entry
                continue
            else:
                record(e.code, tt, yy, drn, Vin, k_pulse, phase)
            # restart on the new side of the surface just crossed
            shifts[e.code] = (drn, e.g(tt, yy))
    # final bookkeeping ------------------------------------------------------------------------
    t_final = t
    if mode == MODE_HOLD and mode_t0[MODE_HOLD] is not None:
        contact_log["total_hold_time_s"] += t_final - mode_t0[MODE_HOLD]
    if mode == MODE_FLOOR and mode_t0[MODE_FLOOR] is not None:
        floor_log["total_floor_time_s"] += t_final - mode_t0[MODE_FLOOR]
    steps_t = np.concatenate(steps_t)
    steps_y = np.concatenate(steps_y, axis=1)
    steps_mode = np.concatenate([np.array([MODE_CODE[mode_initial]], dtype=np.int8)] + steps_m)
    keep = grid_t <= t_final + 1e-15
    grid = dict(t=grid_t[keep], F=grid_y[0, keep], R=grid_y[1, keep], V=grid_y[2, keep])
    audit["max_V_minus_Vmax"] = float(audit["max_V_minus_Vmax"])
    out = dict(events=events, stop_reason=stop_reason, t_final=float(t_final),
               y_final=[float(c) for c in y], grid=grid,
               steps=dict(t=steps_t, y=steps_y, mode=steps_mode),
               audit=audit, stats=stats, strobes=strobes, contact=contact_log, mode_final=mode,
               wall_time_s=time.perf_counter() - t_wall0, observer_jump_events=observer_jump_events)
    if is_floor:
        out["floor"] = floor_log
    if keep_dense:
        out["dense_segments"] = dense_segments
    if t_start != 0.0 or start_on_contact_exit:           # echoed only when not the default
        out["t_start"] = t_start
        out["start_on_contact_exit"] = bool(start_on_contact_exit)
    if "n_event_bracket_reruns" in stats:                  # S7-C3 repair round: failure path only
        out["event_bracket_repairs"] = eb_log["recorded"]
        out["event_bracket_repairs_dropped"] = eb_log["dropped"]
    if graze_log:                                          # A07.19.11: only when a graze was handled
        out["graze_guard_crossings"] = graze_log
    if graze_dropped:                                      # A07.19.11: unresolved candidates, listed
        out["graze_guard_dropped"] = graze_dropped
    return out


def _event_bracket_module():
    """The repair module, imported only on the failure path (S7-C3 repair round)."""
    try:
        from . import event_bracket
    except ImportError:                                    # neuron.py loaded outside the package
        import partii_models.event_bracket as event_bracket
    return event_bracket


def _graze_guard_module():
    """The A07.19.11 graze guard (pure functions; :mod:`partii_models.graze_guard`)."""
    try:
        from . import graze_guard
    except ImportError:                                    # neuron.py loaded outside the package
        import partii_models.graze_guard as graze_guard
    return graze_guard


def spike_times(events: list[dict], code_up: str, code_rearm: str) -> list[float]:
    """Observer spikes (S07 4.4): upward crossings of ``code_up`` counted only when armed; armed at
    start and re-armed by a downward crossing of ``code_rearm`` (h = 0: the same level)."""
    armed, out = True, []
    for ev in sorted((e for e in events if e["code"] in (code_up, code_rearm)), key=lambda e: e["t"]):
        if ev["code"] == code_up and ev["direction"] > 0 and armed:
            out.append(ev["t"])
            armed = False
        if ev["code"] == code_rearm and ev["direction"] < 0:
            armed = True
    return out
