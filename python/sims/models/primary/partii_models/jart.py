"""JART VCM v1b, explicit-fit form ("JART-TUD"): primary Python implementation.

Implements ``PartII_sims/specs/model_jart.md`` and nothing else.  Equation tags
(C1)-(C4), (S1)-(S15), (S14'), (P1)-(P3), (V1) and section numbers below refer to
that file.  Every function states the equation it implements.

Conventions
-----------
* Native JART convention (spec 5): ``V = V(AE) - V(OE)``; ``V < 0`` is SET, ``V > 0`` is RESET.
  ``I_J`` is the current flowing from AE to OE.
* Part II convention (spec 3.6, 5): ``v_m = -V`` and ``i_m = -I_J``; ``v_m > 0`` is SET.
* Units: V in volts, I in amperes, ``N`` in 1e26 m^-3 (multiplied by 1e26 only in (S4), (S7)),
  ``lvar``/``ldet``/``lcell`` in **nm** (multiplied by 1e-9 in (S4), (S8), (S15)), ``rvar``/``rdet``/``a`` in m,
  ``dWa`` in eV, temperatures in K, time in s.  The state rate ``dN/dt`` is in 1e26 m^-3 s^-1.
* Part II normalised state ``x = ln(N/0.008)/ln(20/0.008)`` (P1); ``dx/dt`` in 1/s.

Guards (decisions.md DEC-JART-OOR / Q2 of spec 9.2)
----------------------------------------------------
There is no clipping and no floor anywhere.  Instead :func:`check_guards` *asserts*
``|gamma| < 0.9999`` and ``T >= T0`` on every evaluation (raising :class:`JartGuardError`), and
``N <= 0`` raises ``ValueError`` (the log in (C1) is undefined).  The directional early exit (S6) is part of
the model (spec 7, "Part of the model") and sets the rate to exactly zero.  Five named out-of-range policies
for ``N`` outside ``[N_-, N_+]`` are available through ``oor=`` so the choice can be settled by declaration
(see :func:`evaluate`); the library default is ``"model"`` = (S6) only.

Amendment A01 (verify/amendments/A01_arithmetic_and_declarations.md)
-------------------------------------------------------------------
Two explicit switches, both keyword-only and both with a default that leaves every pre-A01 output bit-identical:

* **A01.1 arithmetic of (C1)**, ``use_expm1: bool = False`` on every public function that evaluates the current, the rate or
  the Part II port (:func:`current`, :func:`evaluate`, :func:`I_J`, :func:`F_J`, :func:`dNdt_factorized`,
  :func:`i_m_from_N`, :func:`dxdt_from_N`, :func:`i_m`, :func:`f`).  ``False`` is the literal ExpLin bracket
  ``p2*(exp(u) - 1) + (L - p3)`` of (C1), the arithmetic of the GATE-JART reproduction of TV-J1.  ``True`` is the
  algebraically identical ``p2*expm1(u) + (L - p3)``; it is the production form of **every circuit-level evaluation**
  (GATE-1T1R, GATE-NODE, GATE-HYB and later experiments).  The flag reaches the bracket in :func:`_current`; everything
  downstream of ``I`` ((S2)-(S15)) is then evaluated from the expm1 current.  On the positive branch ``p1 = p2 = 0``, so
  the flag changes nothing there (bit-identical); only ``V < 0`` (SET) moves, by up to 7.9e-11 relative in ``I`` on TV-J1
  (8.2e-11 on the 401 x 401 TV-J3 grid; ~1.4e-9 in ``dN/dt``), see
  ``data/gates/jart/primary_A01/expm1_vs_literal.json``.  Circuit drivers must pass the flag explicitly
  (:data:`A01_CIRCUIT_USE_EXPM1`) and record :func:`arithmetic_metadata` in their metadata.
* **A01.5 out-of-range policy**, ``oor="legacy_zero"`` (:data:`A01_CIRCUIT_OOR`): the rate is exactly 0 for ``N`` outside
  ``[0.008(1-1e-4), 20(1+1e-4)]`` in either direction, in addition to the (S6) directional exit.  It is the mask of
  claims_section02.md 3.3 item 1 and the policy of every Section 2-4 and B10 driver.  Standalone model analysis may use
  ``"model"`` ((S6) only) with the policy recorded.  The library default stays ``"model"``.

Both switches are explicit arguments, never module-level state, so a driver cannot inherit them by accident.

Nothing here is solved implicitly (spec 3.0).
"""
from __future__ import annotations

import math
import platform
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

# ---------------------------------------------------------------------------------------------
# Constants (spec 4.1, 4.2).  e and kb are the frozen values of DEC-JART-CONST.
# ---------------------------------------------------------------------------------------------
E_CHARGE = 1.602e-19        # C                      spec 4.2
KB = 1.3807e-23             # J/K                    spec 4.2
PI = math.pi
T0 = 293.0                  # K                      spec 4.1
UN = 4e-6                   # m^2/(V s)              spec 4.1
NPLUG = 20.0                # 1e26 m^-3              spec 4.1
A_HOP = 0.25e-9             # m (hopping distance)   spec 4.1
NY0 = 2e13                  # Hz                     spec 4.1
DWA = 1.35                  # eV                     spec 4.1
RTH0 = 15.72e6              # K/W (SET)              spec 4.1
RTH_EFF_SCALING = 0.27      # RESET scaling          spec 4.1
RDET = 45e-9                # m                      spec 4.1
LCELL = 3.0                 # nm                     spec 4.1
LDET = 0.4                  # nm                     spec 4.1
R_TIOX = 650.0              # Ohm                    spec 4.1
R0 = 719.2437               # Ohm                    spec 4.1
RTH_LINE = 90471.47         # K/W                    spec 4.1
ALPHA_LINE = 3.92e-3        # 1/K                    spec 4.1
ZVO = 2                     # -                      spec 4.1
NDMIN_FIT = 4e-3            # 1e26 m^-3, fit reference of L in (C1), fixed (D6)
DELTA_R = 0.1               # spec 3.1 / 4.1
DELTA_L = 0.1

#: Part II physical bounds (DEC-JART-BOUNDS): N_- = 0.008, N_+ = 20 (1e26 m^-3).
N_MIN = 0.008
N_MAX = 20.0
#: ln(N_+/N_-) = ln 2500 = 7.824046010856292 (spec 3.6 / 4.7).
LN_RANGE = math.log(N_MAX / N_MIN)

#: Guard thresholds (decisions.md; spec 7, 9.2 Q2).
GAMMA_GUARD = 0.9999

#: Amendment A01 values that circuit-level drivers pass explicitly (A01.1, A01.5).  They are NOT library defaults:
#: the defaults (``use_expm1=False``, ``oor="model"``) reproduce the GATE-JART outputs bit for bit.
A01_CIRCUIT_USE_EXPM1 = True
A01_CIRCUIT_OOR = "legacy_zero"

#: Fitted kinetic bands on the Part II axis v_m = -V (DEC-VOLT-CONV; spec 6 native SET -1.1..-0.6, RESET +0.9..+1.2).
SET_BAND_VM = (0.6, 1.1)
RESET_BAND_VM = (-1.2, -0.9)


class JartGuardError(AssertionError):
    """Raised when an inactive guard of the model becomes active (|gamma| >= 0.9999, T < T0, non-finite)."""


# ---------------------------------------------------------------------------------------------
# Fit coefficients, as written in the tables of spec 4.3-4.5 (rounded S2 set, DEC-JART-COEF).
# ---------------------------------------------------------------------------------------------
#: positive branch V >= 0, base values (spec 4.3)
_POS = dict(
    p5_1=1.3769e-03, p5_2=8.1819e-02,
    p6_0=1.9687e-01, p6_1=-2.1833e-02,
    p7_0=-9.7606e+01, p7_1=7.8250e+00, p7_2=9.9296e+01, p7_3=7.1092e-02,
    p8_0=1.1713e-01, p8_1=8.1370e-02,
    p10_0=9.7733e-01, p10_1=3.5214e-02, p10_2=1.2856e-02,
    p11_0=9.4207e-01, p11_1=3.8953e-02, p11_2=2.3436e-02,
)
#: negative branch V < 0, base values (spec 4.4)
_NEG = dict(
    p1_0=1.1830e+00, p1_1=-2.7034e-03, p1_2=-4.5379e-06, p1_3=9.9115e-01, p1_4=4.4093e-01,
    p2_0=-2.5955e+03,
    p3_0=6.8845e+00, p3_1=-5.8995e-01,
    p4_0=2.5890e+03, p4_1=-2.9537e+00, p4_2=-5.4031e-01,
    p5_1=6.4705e-04, p5_2=5.1529e-05,
    p7_0=1.1708e-01,
    p9_0=3.9052e+00, p9_1=9.6130e+00, p9_2=-4.5637e-01, p9_3=1.4310e+00,
    p10_0=4.6925e-01, p10_1=3.4731e+00, p10_2=-1.1871e+00, p10_3=5.6947e-01,
    p11_0=1.0667e+01, p11_1=1.2812e-01, p11_2=7.4414e-01, p11_3=4.2381e-01,
)
#: variability coefficients (spec 4.5); they multiply d_r, d_l and vanish identically in Part II (d_r = d_l = 0)
_D = dict(
    # positive branch
    Dp5_1_r_p=2.3087e-04, Dp5_1_l_p=1.3293e-07, Dp6_0_r_p=2.6129e-02,
    Dp7_0_r_p=-7.4338e-01, Dp7_0_r2_p=1.1713e-01, Dp7_2_r_p=6.9547e-01, Dp7_2_r2_p=-1.3724e-01,
    Dp7_2_l_r_p=-9.0456e-03, Dp7_2_l_r2_p=-1.2221e-03, Dp7_0_l_p=2.4377e+00, Dp7_2_l_p=-2.3728e+00,
    Dp8_0_l_p=-3.8320e-03, Dp10_0_l_p=5.9623e-05, Dp11_0_l_p=-6.7239e-04,
    # negative branch
    Dp1_0_r_n=-6.2246e-02, Dp1_1_r_n=-1.8077e-04, Dp1_2_r_n=1.7313e-04, Dp1_3_r_n=5.7155e-03, Dp1_4_r_n=-9.7198e-04,
    Dp1_0_l_n=1.1419e-01, Dp1_1_l_n=-2.0831e-04, Dp1_2_l_n=-8.9677e-05, Dp1_3_l_n=-2.3237e-02, Dp1_4_l_n=-1.8507e-03,
    Dp3_0_r_n=1.2536e-01, Dp3_1_r_n=6.5498e-02, Dp3_0_l_n=2.5983e-01, Dp3_1_l_n=8.5666e-02,
    Dp4_1_r_n=8.2522e-02, Dp4_1_l_n=-7.2255e-02,
    Dp5_1_r_n=1.5169e-05, Dp5_2_r_n=6.7042e-07, Dp5_2_r2_n=1.0756e-06, Dp5_1_l_n=1.3260e-06,
    Dp7_0_r_n=4.8662e-04, Dp7_0_l_n=3.7351e-03,
    Dp9_0_r_n=-5.4723e-01, Dp9_3_r_n=3.6000e-01, Dp9_0_l_n=3.6802e-02,
    Dp10_1_r_n=1.1444e-02, Dp11_0_r_n=3.6290e-01,
)


@dataclass(frozen=True)
class JartParams:
    """Instance parameters of one device.

    Part II uses the nominal deterministic device ``rvar = rdet = 45e-9 m``, ``lvar = ldet = 0.4 nm`` (so
    ``d_r = d_l = 0``, spec 3.1) with state bounds ``N_- = 0.008``, ``N_+ = 20`` (spec 4.1, DEC-JART-BOUNDS).
    The other two settings exist only to exercise the optional variability rows of the test vectors.
    """
    rvar: float = RDET            # m
    lvar: float = LDET            # nm
    Ndiscmin: float = N_MIN       # 1e26 m^-3, used in (S6) and (S10)
    Ndiscmax: float = N_MAX       # 1e26 m^-3, used in (S6) and (S10)

    @property
    def d_r(self) -> float:
        """(V1): d_r = (rvar - rdet)/(delta_r*rdet)."""
        return (self.rvar - RDET) / (DELTA_R * RDET)

    @property
    def d_l(self) -> float:
        """(V1): d_l = (lvar - ldet)/(delta_l*ldet)."""
        return (self.lvar - LDET) / (DELTA_L * LDET)


NOMINAL = JartParams()


@lru_cache(maxsize=16)
def _effective_constants(prm: JartParams) -> dict:
    """Base values plus the (C4) variability terms.  For ``d_r = d_l = 0`` every ``D...*d`` term is exactly 0."""
    d_r, d_l = prm.d_r, prm.d_l
    D = _D
    c = {}
    # ---- negative branch (C4, V<0) ----
    n = _NEG
    for k in range(5):
        c[f"n_p1_{k}"] = n[f"p1_{k}"] + D[f"Dp1_{k}_r_n"] * d_r + D[f"Dp1_{k}_l_n"] * d_l
    for k in (0, 1):
        c[f"n_p3_{k}"] = n[f"p3_{k}"] + D[f"Dp3_{k}_r_n"] * d_r + D[f"Dp3_{k}_l_n"] * d_l
    c["n_p2_0"] = n["p2_0"]
    c["n_p4_0"] = n["p4_0"]
    c["n_p4_1"] = n["p4_1"] + D["Dp4_1_r_n"] * d_r + D["Dp4_1_l_n"] * d_l
    c["n_p4_2"] = n["p4_2"]
    c["n_p5_1"] = n["p5_1"] + D["Dp5_1_r_n"] * d_r + D["Dp5_1_l_n"] * d_l
    c["n_p5_2"] = n["p5_2"] + D["Dp5_2_r_n"] * d_r + D["Dp5_2_r2_n"] * d_r ** 2
    c["n_p7_0"] = n["p7_0"] + D["Dp7_0_r_n"] * d_r + D["Dp7_0_l_n"] * d_l
    c["n_p9_0"] = n["p9_0"] + D["Dp9_0_r_n"] * d_r + D["Dp9_0_l_n"] * d_l
    c["n_p9_1"], c["n_p9_2"] = n["p9_1"], n["p9_2"]
    c["n_p9_3"] = n["p9_3"] + D["Dp9_3_r_n"] * d_r
    c["n_p10_0"] = n["p10_0"]
    c["n_p10_1"] = n["p10_1"] + D["Dp10_1_r_n"] * d_r
    c["n_p10_2"], c["n_p10_3"] = n["p10_2"], n["p10_3"]
    c["n_p11_0"] = n["p11_0"] + D["Dp11_0_r_n"] * d_r
    c["n_p11_1"], c["n_p11_2"], c["n_p11_3"] = n["p11_1"], n["p11_2"], n["p11_3"]
    # ---- positive branch (C4, V>=0) ----
    p = _POS
    c["p_p5_1"] = p["p5_1"] + D["Dp5_1_r_p"] * d_r + D["Dp5_1_l_p"] * d_l       # also p5_0 (p5_0 = p5_1)
    c["p_p5_2"] = p["p5_2"]
    c["p_p6_0"] = p["p6_0"] + D["Dp6_0_r_p"] * d_r
    c["p_p6_1"] = p["p6_1"]
    c["p_p7_0"] = p["p7_0"] + D["Dp7_0_r_p"] * d_r + D["Dp7_0_r2_p"] * d_r ** 2 + D["Dp7_0_l_p"] * d_l
    c["p_p7_1"] = p["p7_1"]
    c["p_p7_2"] = (p["p7_2"] + D["Dp7_2_r_p"] * d_r + D["Dp7_2_r2_p"] * d_r ** 2
                   + (D["Dp7_2_l_p"] + D["Dp7_2_l_r_p"] * d_r + D["Dp7_2_l_r2_p"] * d_r ** 2) * d_l)
    c["p_p7_3"] = p["p7_3"]
    c["p_p8_0"] = p["p8_0"] + D["Dp8_0_l_p"] * d_l
    c["p_p8_1"] = p["p8_1"]
    c["p_p10_0"] = p["p10_0"] + D["Dp10_0_l_p"] * d_l
    c["p_p10_1"], c["p_p10_2"] = p["p10_1"], p["p10_2"]
    c["p_p11_0"] = p["p11_0"] + D["Dp11_0_l_p"] * d_l
    c["p_p11_1"], c["p_p11_2"] = p["p11_1"], p["p11_2"]
    return c


# ---------------------------------------------------------------------------------------------
# Conduction law
# ---------------------------------------------------------------------------------------------
def _sg(a, b, c, d, V):
    """Sigmoid Sg(a,b,c,d;V) = a + (b - a)/(1 + exp((V - c)/d))   (C3n, S10 Eq. (15))."""
    return a + (b - a) / (1.0 + np.exp((V - c) / d))


def _coeffs_neg(V: np.ndarray, c: dict):
    """(C3n): coefficient functions p1..p11 for the negative branch V < 0."""
    p1 = c["n_p1_0"] * (c["n_p1_1"] * V + c["n_p1_2"] * V ** 2) / (1.0 + c["n_p1_3"] * V + c["n_p1_4"] * V ** 2)
    p2 = np.full_like(V, c["n_p2_0"])
    p3 = c["n_p3_0"] + c["n_p3_1"] * V
    p4 = c["n_p4_0"] - c["n_p4_1"] * np.exp(-c["n_p4_2"] * V)
    p5 = 0.0 + c["n_p5_1"] * V + c["n_p5_2"] * V ** 2                     # p5_0 = 0
    p6 = np.ones_like(V)
    p7 = np.full_like(V, c["n_p7_0"])
    p8 = np.ones_like(V)
    p9 = _sg(c["n_p9_0"], c["n_p9_1"], c["n_p9_2"], c["n_p9_3"], V)
    p10 = _sg(c["n_p10_0"], c["n_p10_1"], c["n_p10_2"], c["n_p10_3"], V)
    p11 = 1.0 / _sg(c["n_p11_0"], c["n_p11_1"], c["n_p11_2"], c["n_p11_3"], V)   # reciprocal (D4)
    return p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11


def _coeffs_pos(V: np.ndarray, c: dict):
    """(C3p): coefficient functions p1..p11 for the positive branch V >= 0 (p1=p2=p3=p9=0, p4=1)."""
    zero = np.zeros_like(V)
    p1, p2, p3, p9 = zero, zero.copy(), zero.copy(), zero.copy()
    p4 = np.ones_like(V)
    p5 = c["p_p5_1"] - c["p_p5_1"] * np.exp(-c["p_p5_2"] * V)             # p5_0 = p5_1 (S1:179-180, 209)
    p6 = c["p_p6_0"] + c["p_p6_1"] * V
    p7 = c["p_p7_0"] + c["p_p7_1"] * V + c["p_p7_2"] * np.exp(-c["p_p7_3"] * V)
    p8 = c["p_p8_0"] + c["p_p8_1"] * V
    p10 = c["p_p10_0"] + c["p_p10_1"] * V + c["p_p10_2"] * V ** 2
    p11 = c["p_p11_0"] + c["p_p11_1"] * V + c["p_p11_2"] * V ** 2
    return p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11


def _flag(use_expm1) -> bool:
    """Validate the A01.1 switch: a real ``bool`` (or ``numpy.bool_``); a truthy string or a number is a driver bug."""
    if isinstance(use_expm1, (bool, np.bool_)):
        return bool(use_expm1)
    raise TypeError(f"use_expm1 must be a bool, got {use_expm1!r}")


def _current(V: np.ndarray, N: np.ndarray, prm: JartParams, *, use_expm1: bool = False) -> np.ndarray:
    """(C1)-(C3): device current I_J(V, N) in A for 1-D float arrays V, N of equal shape.

    Branch (C2): V < 0 -> negative coefficients, V >= 0 -> positive coefficients.

    Arithmetic of the ExpLin bracket (Amendment A01.1), the only place where ``use_expm1`` acts:

    * ``use_expm1=False`` (default) evaluates ``p2*(exp(u) - 1) + (L - p3)`` literally as written in (C1).  This is the
      arithmetic of the GATE-JART reproduction of TV-J1 (1e-12 on I is a bit-reproduction tolerance, gate_jart.md S-2).
    * ``use_expm1=True`` evaluates the algebraically identical ``p2*expm1(u) + (L - p3)``.  The literal bracket cancels by a
      factor of 1e2-1e3, so its float64 value carries a rounding staircase of up to ~1e-10 relative; the expm1 form removes
      most of it.  It is the form of every circuit-level evaluation (A01.1).

    On the positive branch ``p1 = p2 = 0``: the bracket vanishes in both forms and the flag changes no bit.
    """
    c = _effective_constants(prm)
    neg = V < 0
    pos = ~neg
    p = [np.empty_like(V) for _ in range(11)]
    if neg.any():
        for dst, src in zip(p, _coeffs_neg(V[neg], c)):
            dst[neg] = src
    if pos.any():
        for dst, src in zip(p, _coeffs_pos(V[pos], c)):
            dst[pos] = src
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = p
    L = np.log(N / NDMIN_FIT)                                              # (C1) L = ln(N/Ndmin), Ndmin = 0.004
    u = (L - p3) / p4
    exp_lin = p1 * (p2 * ((np.expm1(u)) if use_expm1 else (np.exp(u) - 1.0)) + (L - p3))
    base = p6 + p7 * (p8 * np.exp(L - p9)) ** (-p10)
    return exp_lin + p5 / base ** (1.0 / p11)


def current(V, N, prm: JartParams = NOMINAL, *, use_expm1: bool = False):
    """(C1)-(C3) only: native device current ``I_J(V, N)`` [A], vectorised, without the (S1)-(S15) chain and without guards.

    This is the cheap public entry point for circuit solvers that need only the I-V law (node and loop residuals).  It
    broadcasts ``V`` [V] against ``N`` [1e26 m^-3], requires finite ``V``, ``N`` with ``N > 0`` (``ValueError`` otherwise)
    and returns exactly the value of ``evaluate(V, N, prm, use_expm1=use_expm1).I``.  ``use_expm1`` selects the arithmetic of
    the ExpLin bracket (Amendment A01.1, see :func:`_current`); circuit drivers pass ``use_expm1=True`` explicitly.
    """
    use_expm1 = _flag(use_expm1)
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = np.ascontiguousarray(Va).reshape(-1).astype(float)
    Nf = np.ascontiguousarray(Na).reshape(-1).astype(float)
    if not (np.all(np.isfinite(Vf)) and np.all(np.isfinite(Nf))):
        raise ValueError("non-finite V or N")
    if np.any(Nf <= 0.0):
        raise ValueError("N <= 0: L = ln(N/Ndmin) is undefined")
    return _scalarise(_current(Vf, Nf, prm, use_expm1=use_expm1).reshape(shape))


# ---------------------------------------------------------------------------------------------
# Full evaluation: current, auxiliary quantities and state rate
# ---------------------------------------------------------------------------------------------
class JartEval(NamedTuple):
    """All quantities of (C1) and (S1)-(S15) at (V, N).  Arrays share the shape of the broadcast inputs."""
    V: np.ndarray            # native voltage [V]
    N: np.ndarray            # [1e26 m^-3]
    I: np.ndarray            # (C1) [A]
    Rseries: np.ndarray      # (S2) [Ohm]
    Vseries: np.ndarray      # (S3) [V]
    Rdisc: np.ndarray        # (S4) [Ohm]
    Vdisc: np.ndarray        # (S5) [V]
    E_ion: np.ndarray        # (S8) [V/m]
    Rth_eff: np.ndarray      # (S9) [K/W]
    Flim: np.ndarray         # (S10) [-]
    gamma: np.ndarray        # (S11) [-]
    dWmin_eV: np.ndarray     # (S12) [eV]
    dWmax_eV: np.ndarray     # (S12) [eV]
    T: np.ndarray            # (S13) [K]
    cvo: np.ndarray          # (S7) [m^-3]
    I_ion: np.ndarray        # (S14) [A]
    dNdt: np.ndarray         # (S15) after the selected out-of-range policy [1e26 m^-3/s]
    early_exit: np.ndarray   # (S6) fired (bool)
    dNdt_raw: np.ndarray     # (S15) formula value before (S6) / out-of-range handling [1e26 m^-3/s]


class GuardLog:
    """Accumulates guard statistics (max |gamma|, T range, device-voltage range) over many evaluations."""

    def __init__(self) -> None:
        self.n_eval = 0
        self.gamma_abs_max = 0.0
        self.T_min = math.inf
        self.T_max = -math.inf
        self.V_min = math.inf
        self.V_max = -math.inf

    def update(self, V, gamma, T) -> None:
        self.n_eval += int(np.size(V))
        self.gamma_abs_max = max(self.gamma_abs_max, float(np.max(np.abs(gamma))))
        self.T_min = min(self.T_min, float(np.min(T)))
        self.T_max = max(self.T_max, float(np.max(T)))
        self.V_min = min(self.V_min, float(np.min(V)))
        self.V_max = max(self.V_max, float(np.max(V)))

    def as_dict(self) -> dict:
        return dict(n_evaluations=self.n_eval, gamma_abs_max=self.gamma_abs_max, T_min_K=self.T_min,
                    T_max_K=self.T_max, V_native_min_V=self.V_min, V_native_max_V=self.V_max)


def check_guards(gamma, T) -> None:
    """Assert the inactive guards: finite values, ``|gamma| < 0.9999`` and ``T >= T0`` (decisions.md; spec 7, Q2)."""
    gamma = np.asarray(gamma)
    T = np.asarray(T)
    if not (np.all(np.isfinite(gamma)) and np.all(np.isfinite(T))):
        raise JartGuardError("non-finite gamma or T")
    gmax = float(np.max(np.abs(gamma)))
    if gmax >= GAMMA_GUARD:
        raise JartGuardError(f"|gamma| = {gmax} >= {GAMMA_GUARD}")
    Tmin = float(np.min(T))
    if Tmin < T0:
        raise JartGuardError(f"T = {Tmin} K < T0 = {T0} K")


#: Out-of-range policies of the state rate (see :func:`evaluate`).  ``"legacy_zero"`` is the Amendment A01.5 name of the
#: legacy mask; ``"legacy_1e-4"`` is the pre-A01 name (GATE-JART TV-J2 column) and shares its code path for N > 0.
OOR_POLICIES = ("model", "strict", "s1_nan", "legacy_1e-4", "legacy_zero")


def oor_regions(N, prm: JartParams = NOMINAL) -> dict:
    """Flags of the out-of-range regions that the different implementations treat differently (spec 7, 9.1 D8).

    ``in_S1_nan_region``: N outside ``[N_-(1-1e-8), N_+(1+1e-8)]`` (official S1 returns NaN / raises, S1:90-93, 224-225).
    ``in_S14_zero_region``: N outside ``[N_-(1-1e-4), N_+(1+1e-4)]`` (MATLAB/legacy helper returns 0, spec 7 table).
    """
    N = np.asarray(N, dtype=float)
    s1 = (N < prm.Ndiscmin * (1.0 - 1e-8)) | (N > prm.Ndiscmax * (1.0 + 1e-8))
    s14 = (N < prm.Ndiscmin * (1.0 - 1e-4)) | (N > prm.Ndiscmax * (1.0 + 1e-4))
    return dict(in_S1_nan_region=s1, in_S14_zero_region=s14)


def _apply_oor(oor: str, Nf, early, dNdt_raw, prm: JartParams):
    """Apply the out-of-range policy ``oor`` to the formula rate ``dNdt_raw`` of (S15); ``Nf`` is the *true* state.

    Shared by :func:`evaluate` and :func:`dNdt_factorized` so that both apply one rule.  ``early`` is the (S6) mask.
    """
    reg = oor_regions(Nf, prm)
    if oor == "model":
        return np.where(early, 0.0, dNdt_raw)
    if oor == "strict":
        if np.any(reg["in_S1_nan_region"]):
            raise ValueError("N outside [N_-(1-1e-8), N_+(1+1e-8)] (oor='strict')")
        return np.where(early, 0.0, dNdt_raw)
    if oor == "s1_nan":
        return np.where(reg["in_S1_nan_region"], np.nan, np.where(early, 0.0, dNdt_raw))
    return np.where(reg["in_S14_zero_region"] | early, 0.0, dNdt_raw)      # "legacy_1e-4" / "legacy_zero"


def evaluate(V, N, prm: JartParams = NOMINAL, *, oor: str = "model", check: bool = True,
             log: GuardLog | None = None, use_expm1: bool = False) -> JartEval:
    """Evaluate (C1) and (S1)-(S15) at native voltage ``V`` [V] and state ``N`` [1e26 m^-3].

    ``V`` and ``N`` may be scalars or broadcastable arrays.  Order of evaluation follows (S1)-(S15).

    Arithmetic (Amendment A01.1): ``use_expm1=False`` (default) is the literal ExpLin bracket of (C1) (GATE-JART TV-J1);
    ``use_expm1=True`` is the algebraically identical expm1 form used by every circuit-level evaluation.  The flag is
    applied to ``I`` in (C1); (S2)-(S15) are then evaluated from that current.  See :func:`_current`.

    Out-of-range policy ``oor`` (only the rate ``dNdt`` is affected; spec 7, 9.1 D8, 9.2 Q1; A01.5):

    * ``"model"`` (library default): only the directional early exit (S6), a part of the model; inward motion beyond a
      bound is evaluated with the unclipped formula.  Allowed for standalone model analysis, policy to be recorded.
    * ``"strict"``: raise ``ValueError`` outside ``[N_-(1-1e-8), N_+(1+1e-8)]`` (the S1 class check as an assertion).
    * ``"s1_nan"``: official S1 reading, ``NaN`` outside ``[N_-(1-1e-8), N_+(1+1e-8)]``.
    * ``"legacy_zero"`` (Amendment A01.5, policy of every Section 2-4 and B10 circuit driver): the rate is exactly 0 for N
      outside ``[N_-(1-1e-4), N_+(1+1e-4)]`` in either direction, in addition to (S6) inside.  This is the mask of
      claims_section02.md 3.3 item 1.  Quantities other than ``dNdt`` are unaffected for ``N > 0``.  The mask is
      ``N < 0.008(1-1e-4)`` or ``N > 20(1+1e-4)`` (strict), which includes ``N <= 0``: there the rate is 0 and every
      quantity that needs ``L = ln(N/Ndmin)`` is NaN (``I`` is undefined), so the bounds of a driver that integrates in
      ``N`` need no special case.
    * ``"legacy_1e-4"``: the pre-A01 name of the same rule (GATE-JART TV-J2 column).  Identical to ``"legacy_zero"`` for
      ``N > 0`` (bit for bit); ``N <= 0`` raises ``ValueError`` as it did when GATE-JART was judged.

    ``N <= 0`` raises ``ValueError`` under every policy except ``"legacy_zero"``.  With ``check=True`` the guards are
    asserted (:func:`check_guards`); entries with ``N <= 0`` (``"legacy_zero"`` only) are excluded from the guards.
    """
    if oor not in OOR_POLICIES:
        raise ValueError(f"oor must be one of {OOR_POLICIES}")
    use_expm1 = _flag(use_expm1)
    Va, Na = np.broadcast_arrays(np.asarray(V, dtype=float), np.asarray(N, dtype=float))
    shape = Va.shape
    Vf = np.ascontiguousarray(Va).reshape(-1).astype(float)
    Nf = np.ascontiguousarray(Na).reshape(-1).astype(float)
    if not (np.all(np.isfinite(Vf)) and np.all(np.isfinite(Nf))):
        raise ValueError("non-finite V or N")
    nonpos = Nf <= 0.0
    live = None                      # mask of entries with a defined (C1); None = all of them (every policy but legacy_zero)
    Nc, Vc = Nf, Vf                  # state and voltage used inside the formulas
    if np.any(nonpos):
        if oor != "legacy_zero":
            raise ValueError("N <= 0: L = ln(N/Ndmin) is undefined")
        # A01.5: rate := 0 by the legacy mask.  (V, N) = (0, N_MIN) is a placeholder that keeps every formula finite and
        # warning-free; every quantity that depends on it is overwritten with NaN below, and these entries are left out of
        # the guards.  (S6), the policy mask and the reported V, N use the true values.
        live = ~nonpos
        Nc = np.where(nonpos, N_MIN, Nf)
        Vc = np.where(nonpos, 0.0, Vf)

    rvar, lvar = prm.rvar, prm.lvar
    I = _current(Vc, Nc, prm, use_expm1=use_expm1)                                 # (C1)
    A = PI * rvar ** 2                                                             # (S1)
    Rseries = R_TIOX + R0 * (1.0 + R0 * ALPHA_LINE * I ** 2 * RTH_LINE)            # (S2)
    Vseries = I * Rseries                                                          # (S3)
    Rdisc = (lvar * 1e-9) / (Nc * 1e26 * ZVO * E_CHARGE * UN * A)                  # (S4)
    Vdisc = I * Rdisc                                                              # (S5)
    is_set = Vc < 0.0
    early = ((Nf < prm.Ndiscmin) & (Vf > 0.0)) | ((Nf > prm.Ndiscmax) & (Vf < 0.0))   # (S6)
    cvo = (NPLUG + Nc) / 2.0 * 1e26                                                # (S7)
    E_ion = np.where(is_set, Vdisc / (lvar * 1e-9), (Vc - Vseries) / (LCELL * 1e-9))   # (S8)
    Rth_eff = np.where(is_set, RTH0 * (RDET / rvar) ** 2,
                       RTH0 * RTH_EFF_SCALING * (RDET / rvar) ** 2)                 # (S9)
    Flim = np.where(is_set, 1.0 - (Nc / prm.Ndiscmax) ** 10, 1.0 - (prm.Ndiscmin / Nc) ** 10)   # (S10)
    gamma = ZVO * E_ion * A_HOP / (PI * DWA)                                       # (S11)
    if check and (live is None or live.any()):
        # |gamma| >= 1 would make (S12) undefined; assert before the sqrt / asin are evaluated.
        gl = gamma if live is None else gamma[live]
        if not np.all(np.isfinite(gl)) or float(np.max(np.abs(gl))) >= GAMMA_GUARD:
            raise JartGuardError(f"|gamma| = {float(np.max(np.abs(gl)))} >= {GAMMA_GUARD}")
    root = np.sqrt(1.0 - gamma ** 2)
    asg = np.arcsin(gamma)
    dWmin = DWA * E_CHARGE * (root - gamma * PI / 2.0 + gamma * asg)               # (S12) [J]
    dWmax = DWA * E_CHARGE * (root + gamma * PI / 2.0 + gamma * asg)               # (S12) [J]
    T = I * (Vc - Vseries) * Rth_eff + T0                                          # (S13)
    if check and (live is None or live.any()):
        check_guards(gamma if live is None else gamma[live], T if live is None else T[live])
    if log is not None and (live is None or live.any()):
        log.update(Vf if live is None else Vf[live], gamma if live is None else gamma[live],
                   T if live is None else T[live])
    I_ion = (ZVO * E_CHARGE * cvo * A_HOP * NY0 * A
             * (np.exp(-dWmin / (KB * T)) - np.exp(-dWmax / (KB * T))) * Flim)      # (S14)
    dNdt_raw = -I_ion / (A * lvar * 1e-9 * E_CHARGE * ZVO) / 1e26                   # (S15)

    dNdt = _apply_oor(oor, Nf, early, dNdt_raw, prm)
    vals = dict(V=Vf, N=Nf, I=I, Rseries=Rseries, Vseries=Vseries, Rdisc=Rdisc, Vdisc=Vdisc, E_ion=E_ion,
                Rth_eff=Rth_eff, Flim=Flim, gamma=gamma, dWmin_eV=dWmin / E_CHARGE, dWmax_eV=dWmax / E_CHARGE,
                T=T, cvo=cvo, I_ion=I_ion, dNdt=dNdt, early_exit=early, dNdt_raw=dNdt_raw)
    if live is not None:
        for k in vals:
            if k not in ("V", "N", "dNdt", "early_exit"):
                vals[k] = np.where(nonpos, np.nan, vals[k])
    return JartEval(**{k: np.asarray(v).reshape(shape) for k, v in vals.items()})


def _scalarise(a):
    a = np.asarray(a)
    return float(a) if a.ndim == 0 else a


def I_J(V, N, prm: JartParams = NOMINAL, *, use_expm1: bool = False):
    """(C1)-(C3): native device current [A]; ``V`` [V], ``N`` [1e26 m^-3].

    ``use_expm1`` selects the arithmetic of the ExpLin bracket (Amendment A01.1): ``False`` = literal (TV-J1), ``True`` =
    expm1 form (circuit-level evaluation).  Guards are asserted as in :func:`evaluate`; for the bare I-V law without them
    use :func:`current`.
    """
    return _scalarise(evaluate(V, N, prm, use_expm1=use_expm1).I)


def F_J(V, N, prm: JartParams = NOMINAL, *, oor: str = "model", check: bool = True, log: GuardLog | None = None,
        use_expm1: bool = False):
    """(S1)-(S15): native state rate ``dN/dt`` [1e26 m^-3 s^-1] (negative V: dN/dt > 0).

    ``oor`` is the out-of-range policy (A01.5; circuit drivers pass ``"legacy_zero"``), ``use_expm1`` the arithmetic of
    (C1) (A01.1; circuit drivers pass ``True``).  Both are explained in :func:`evaluate`.
    """
    return _scalarise(evaluate(V, N, prm, oor=oor, check=check, log=log, use_expm1=use_expm1).dNdt)


def dNdt_factorized(V, N, prm: JartParams = NOMINAL, *, oor: str = "model", use_expm1: bool = False):
    """(S14') factorised form of (S14)-(S15): ``2 exp(-B/kT) sinh(zvo e E a/(2kT))``; cross-check only (spec 3.3).

    ``use_expm1`` and ``oor`` are those of :func:`evaluate`; the rate is zeroed by the same policy (:func:`_apply_oor`),
    so the cross-check can be made under any policy.  The default (``oor="model"``: (S6) only) is the pre-A01 behaviour.
    """
    ev = evaluate(V, N, prm, oor=oor, use_expm1=use_expm1)
    g = ev.gamma
    B = DWA * E_CHARGE * (np.sqrt(1.0 - g ** 2) + g * np.arcsin(g))
    diff = 2.0 * np.exp(-B / (KB * ev.T)) * np.sinh(ZVO * E_CHARGE * ev.E_ion * A_HOP / (2.0 * KB * ev.T))
    A = PI * prm.rvar ** 2
    I_ion = ZVO * E_CHARGE * ev.cvo * A_HOP * NY0 * A * diff * ev.Flim
    raw = -I_ion / (A * prm.lvar * 1e-9 * E_CHARGE * ZVO) / 1e26
    return _scalarise(_apply_oor(oor, ev.N, ev.early_exit, raw, prm))


# ---------------------------------------------------------------------------------------------
# Part II normalised wrappers (P1)-(P3)
# ---------------------------------------------------------------------------------------------
def N_of_x(x):
    """(P1): N(x) = 0.008 exp(x ln(20/0.008)) [1e26 m^-3]."""
    return N_MIN * np.exp(np.asarray(x, dtype=float) * LN_RANGE)


def x_of_N(N):
    """(P1): x(N) = ln(N/0.008)/ln(20/0.008)."""
    return np.log(np.asarray(N, dtype=float) / N_MIN) / LN_RANGE


def i_m_from_N(v_m, N, prm: JartParams = NOMINAL, *, use_expm1: bool = False):
    """(P2): ``i_m(v_m, N) = -I_J(-v_m, N)`` [A], evaluated at the state ``N`` verbatim.

    ``use_expm1``: arithmetic of (C1), Amendment A01.1 (``False`` literal, ``True`` expm1; circuit drivers pass ``True``).
    """
    return -I_J(-np.asarray(v_m, dtype=float), N, prm, use_expm1=use_expm1)


def dxdt_from_N(v_m, N, prm: JartParams = NOMINAL, *, oor: str = "model", check: bool = True,
                log: GuardLog | None = None, use_expm1: bool = False):
    """(P3) at a given ``N`` verbatim: ``dx/dt = F_J(-v_m, N)/(N ln(20/0.008))`` [1/s].

    ``oor`` (A01.5) and ``use_expm1`` (A01.1) are those of :func:`evaluate`.  Under ``oor="legacy_zero"`` an entry with
    ``N <= 0`` has ``F_J = 0`` and the rate is returned as exactly 0 (the division by ``N`` is not evaluated).
    """
    Na = np.asarray(N, dtype=float)
    F = F_J(-np.asarray(v_m, dtype=float), Na, prm, oor=oor, check=check, log=log, use_expm1=use_expm1)
    if oor == "legacy_zero" and np.any(Na <= 0.0):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(Na <= 0.0, 0.0, F / (Na * LN_RANGE))
    return F / (Na * LN_RANGE)


def i_m(v_m, x, prm: JartParams = NOMINAL, *, use_expm1: bool = False):
    """(P2): Part II memristor current ``i_m(v_m, x) = -I_J(-v_m, N(x))`` [A]; passive: ``i_m v_m >= 0``.

    ``use_expm1``: arithmetic of (C1), Amendment A01.1 (``False`` literal, ``True`` expm1; circuit drivers pass ``True``).
    """
    return i_m_from_N(v_m, N_of_x(x), prm, use_expm1=use_expm1)


def f(v_m, x, prm: JartParams = NOMINAL, *, oor: str = "model", check: bool = True, log: GuardLog | None = None,
      use_expm1: bool = False):
    """(P3): ``dx/dt = f(v_m, x) = F_J(-v_m, N(x))/(N(x) ln(20/0.008))`` [1/s].

    ``oor`` is the out-of-range policy of the rate (A01.5: circuit drivers pass ``"legacy_zero"``, standalone model
    analysis may keep ``"model"`` and record it) and ``use_expm1`` the arithmetic of (C1) (A01.1: circuit drivers pass
    ``True``); both are explained in :func:`evaluate`.  The analytic zero below is applied on top of either.

    DEC-JART-BOUNDS: analytic zero at ``x = 1`` in the SET direction.  ``N(1) = 19.999999999999996 < 20`` in float64
    gives ``F_lim = 2.2e-15`` and a spurious tiny SET rate (spec 7); for ``v_m > 0`` and ``x >= 1`` the rate is
    therefore returned as exactly 0.  RESET at ``x = 1`` and every other state use the unmodified (P3).
    """
    xa = np.asarray(x, dtype=float)
    v = np.asarray(v_m, dtype=float)
    rate = dxdt_from_N(v, N_of_x(xa), prm, oor=oor, check=check, log=log, use_expm1=use_expm1)
    return _scalarise(np.where((xa >= 1.0) & (v > 0.0), 0.0, rate))


# ---------------------------------------------------------------------------------------------
# Provenance of the arithmetic (Amendment A01.1: "record which exp/expm1 is used")
# ---------------------------------------------------------------------------------------------
_OOR_RULES = {
    "model": "(S6) directional early exit only",
    "strict": "(S6); ValueError outside [N_-(1-1e-8), N_+(1+1e-8)]",
    "s1_nan": "(S6); NaN outside [N_-(1-1e-8), N_+(1+1e-8)]",
    "legacy_1e-4": "(S6); rate 0 outside [N_-(1-1e-4), N_+(1+1e-4)] (pre-A01 name; N <= 0 raises)",
    "legacy_zero": "(S6); rate 0 outside [N_-(1-1e-4), N_+(1+1e-4)], N <= 0 included (A01.5)",
}


def arithmetic_metadata(use_expm1: bool = False, oor: str = "model") -> dict:
    """JSON-ready record of the arithmetic of one evaluation setting (Amendment A01.1 / A01.5), for driver metadata.

    The record names the ExpLin form, the exponential routines, the library versions and the out-of-range rule; it does not
    assert that the platform ``exp``/``expm1`` is correctly rounded (``data/gates/jart/primary_A01/expm1_vs_literal.json``
    audits that on the TV-J1 arguments).  A circuit driver calls it with the values it actually passes, e.g.
    ``arithmetic_metadata(use_expm1=A01_CIRCUIT_USE_EXPM1, oor=A01_CIRCUIT_OOR)``.
    """
    use_expm1 = _flag(use_expm1)
    if oor not in OOR_POLICIES:
        raise ValueError(f"oor must be one of {OOR_POLICIES}")
    return dict(
        schema="partii_sims/jart_arithmetic/v1", amendment="A01.1, A01.5", module="partii_models/jart.py",
        use_expm1=use_expm1,
        explin_bracket=("p1*(p2*expm1(u) + (L - p3))" if use_expm1 else "p1*(p2*(exp(u) - 1) + (L - p3))"),
        exp_routine="numpy.exp (platform ufunc loop, float64)",
        expm1_routine="numpy.expm1 (platform ufunc loop, float64)" if use_expm1 else "not used",
        numpy=np.__version__, python=platform.python_version(), platform=platform.platform(),
        oor=oor, oor_rule=_OOR_RULES[oor])


# ---------------------------------------------------------------------------------------------
# Validity bookkeeping (DEC-VALIDITY-BANDS; spec 6)
# ---------------------------------------------------------------------------------------------
def band_status(v_m_min: float, v_m_max: float) -> dict:
    """Report whether a run's device voltage ``v_m`` (Part II axis) stayed in the fitted kinetic bands.

    SET band ``v_m in [+0.6, +1.1] V``, RESET band ``v_m in [-1.2, -0.9] V`` (DEC-VOLT-CONV).  A run is "in band" if
    every sampled ``v_m`` lies in one of the two bands (the band of the sign of the voltage); a read bias or a
    voltage in the gap is outside and must be labelled model extrapolation.
    """
    def in_band(v):
        return (SET_BAND_VM[0] <= v <= SET_BAND_VM[1]) or (RESET_BAND_VM[0] <= v <= RESET_BAND_VM[1])
    lo_ok, hi_ok = in_band(v_m_min), in_band(v_m_max)
    spans_gap = (v_m_min < RESET_BAND_VM[1]) and (v_m_max > SET_BAND_VM[0])  # passes through the gap between the bands
    return dict(v_m_min_V=v_m_min, v_m_max_V=v_m_max, set_band_vm_V=list(SET_BAND_VM),
                reset_band_vm_V=list(RESET_BAND_VM),
                inside_fitted_band=bool(lo_ok and hi_ok and not spans_gap),
                note=("device voltage inside the fitted kinetic band" if (lo_ok and hi_ok and not spans_gap)
                      else "device voltage OUTSIDE the fitted kinetic bands: model extrapolation"))


def calib_window(V_native: float) -> str:
    """Label of the calibration window of a native voltage (spec 6 table; labels as in the test-vector CSV)."""
    if -1.1 <= V_native <= -0.6:
        return "SET_delay_meas(-1.1..-0.6V)"
    if 0.9 <= V_native <= 1.2:
        return "RESET_kin_meas(0.9..1.2V)"
    if abs(V_native) <= 1.3:
        return "IV_sweep_only(absV<=1.3V)"
    return "Imem_fit_only(absV<=2V)"
