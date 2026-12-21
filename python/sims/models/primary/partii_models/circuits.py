"""Composite JART circuits of Part II Section 4: CRS anti-serial pair and IMPLY node (primary Python lineage).

Implements, from the specifications only:

* ``specs/model_jart.md`` (device law, authoritative after GATE-JART, decisions.md DEC-SPEC-AUTHORITY): the Part II
  port functions (P1)-(P3) and the wiring table of section 5 (CRS and IMPLY rows), through the lineage's JART API
  :mod:`partii_models.jart` (not modified here; its sha256 is recorded by the gate driver);
* ``specs/redacted/claims_section04.md`` section 3 (circuit equations, tags EQ-CRS-1..7, EQ-IMP-1..6, EQ-RD-1..2),
  section 8 recipes R1_node (node solve), R2_integrate / R8_crs_edge (two-state ODE in ``s = ln t`` with a first-order
  start), R3_events (threshold crossings by the solver's event mechanism), R4_read_map (isolated read map and its
  preimage by backward integration), and the IM-IMPLY path-parametrised cross-check;
* ``verify/amendments/A01_arithmetic_and_declarations.md`` (Amendment A01, binding): A01.1 arithmetic of (C1), A01.2
  extended-precision route for within-code exact identities, A01.5 out-of-range policy of circuit drivers.

Arithmetic and out-of-range policy (A01.1, A01.5)
-------------------------------------------------
Every function below that evaluates the device law takes a REQUIRED keyword argument ``arith`` (an :class:`Arith`) and
passes ``use_expm1=arith.use_expm1`` (and, for rates, ``oor=arith.oor``) explicitly to every :mod:`jart` call.  There is
no default, so no call can inherit an arithmetic by accident.  The two settings used by GATE-NODE are

* :data:`A01_CIRCUIT` = ``Arith(use_expm1=True, oor="legacy_zero")``: the production setting of every circuit-level
  evaluation (A01.1 expm1 form ``p2*expm1(u) + (L - p3)`` of (C1); A01.5 legacy zero rule, i.e. rate 0 for N outside
  [0.008(1-1e-4), 20(1+1e-4)], in addition to the (S6) directional early exit);
* :data:`LITERAL_DIAG` = ``Arith(use_expm1=False, oor="legacy_zero")``: the literal ``exp(u) - 1`` form, kept only as a
  diagnostic of the float64 rounding floor (A01.1: "The literal form stays available as a diagnostic").

The extended-precision route (A01.2) is :func:`solve_node_mp` / :func:`port_current_mp` / :func:`port_rate_mp`: the
exact value of the specified (C1) and (S1)-(S15) formulas at 50 significant digits (:mod:`jart_mpmath`), with the
float64 constants and the float64 ``N(x)`` as exact inputs.  In exact arithmetic ``exp(u) - 1 == expm1(u)``, so this is
the exact value of both float64 forms; :func:`port_rate_mp` applies the same masks as :func:`jart.f` ((S6), the
``arith.oor`` policy and the analytic zero at ``x >= 1`` under SET), so it is the same function as :func:`port_rate`.

Sign conventions (model_jart.md 5, claims_section04.md 2 "Terminals")
----------------------------------------------------------------------
Every device has an active electrode AE and an ohmic electrode OE.  The Part II device voltage is
``v = V(OE) - V(AE)``; ``I(v, x)`` is the current *entering the OE*; ``v > 0`` drives SET (x increases).  In both
circuits the sources drive the OEs and the AEs are joined at the shared node ``w``:

* CRS (EQ-CRS-1): OE_A at ``U``, OE_B at ground, no load:  ``v_A = U - w``, ``v_B = -w``.
* IMPLY (EQ-IMP-1): OE_P at ``V_P``, OE_Q at ``V_Q``, ``R_G`` from ``w`` to ground: ``v_P = V_P - w``, ``v_Q = V_Q - w``.

Both are instances of one network: two sources ``(V_1, V_2)`` on the OEs and a load resistance ``R_L`` from ``w`` to
ground (``R_L = inf`` for the CRS), with current balance

    g(w) = I(V_1 - w, x_1) + I(V_2 - w, x_2) - w / R_L = 0          (EQ-CRS-2 / EQ-IMP-2)

and the reduced two-state ODE ``dx_j/dt = f(V_j - w, x_j)`` (EQ-CRS-4 / EQ-IMP-3), no node capacitance (S4-A05).

Units: volts, amperes, ohms, seconds; ``x`` is dimensionless (P1); rates ``f`` in 1/s.

No clipping or smoothing is added here.  Device guards are asserted by :mod:`jart` (``|gamma| < 0.9999``,
``T >= T0``; DEC-JART-OOR) on every rate evaluation, and by :func:`port_rate_mp` on every extended-precision rate.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import jart
from . import jart_mpmath as jm

EPS = float(np.finfo(float).eps)

#: Node-solve settings (R1_node).  brentq is the Section 4 family (claims_section04.md 6 "Node solve"); the
#: tolerances are tightened to machine level so that the residual test |g| <= 1e-15 A can be met.
NODE_XTOL_V = 1e-17
NODE_RTOL = 4.0 * EPS
NODE_MAXITER = 200

#: Extended-precision route (A01.2: at least 40 decimal digits).  jart_mpmath sets mp.dps = 50 at import.
MP_MIN_DIGITS = 40
MP_ROOT_TOL_DIGITS = 40

#: Central finite-difference step of Amendment A01.3 (1e-4 in the perturbed variable's SI unit; here volts).
FD_STEP_V = 1e-4

#: Read protocol (claims_section04.md 6: isolated read amplitude / duration).
READ_V = 0.1          # V
READ_DURATION_S = 1e-6  # s


class NodeError(RuntimeError):
    """Raised when the node bracket sign test of R1_node fails (no sign change of g on the physical bracket)."""


# =============================================================================================
# Arithmetic of the device law (Amendment A01.1, A01.5)
# =============================================================================================
@dataclass(frozen=True)
class Arith:
    """Explicit arithmetic / out-of-range setting passed to every JART call (A01.1 ``use_expm1``, A01.5 ``oor``)."""
    use_expm1: bool
    oor: str

    def __post_init__(self):
        if not isinstance(self.use_expm1, (bool, np.bool_)):
            raise TypeError(f"Arith.use_expm1 must be a bool, got {self.use_expm1!r}")
        if self.oor not in jart.OOR_POLICIES:
            raise ValueError(f"Arith.oor must be one of {jart.OOR_POLICIES}, got {self.oor!r}")

    def metadata(self) -> dict:
        """JSON record of this setting from the JART API (:func:`jart.arithmetic_metadata`)."""
        return jart.arithmetic_metadata(use_expm1=bool(self.use_expm1), oor=self.oor)


#: Production setting of every circuit-level evaluation (A01.1 expm1 form, A01.5 legacy zero rule).
A01_CIRCUIT = Arith(use_expm1=jart.A01_CIRCUIT_USE_EXPM1, oor=jart.A01_CIRCUIT_OOR)
#: Literal (C1) form with the same out-of-range rule: diagnostic of the float64 rounding floor only (A01.1).
LITERAL_DIAG = Arith(use_expm1=False, oor=jart.A01_CIRCUIT_OOR)


# =============================================================================================
# Port functions (claims_section04.md 2 "Port functions"; model_jart.md (P1)-(P3))
# =============================================================================================
def port_current(v, x, *, arith: Arith):
    """Part II device current ``I(v, x) = -I_J(-v, N(x))`` [A], model_jart.md (P2), via :func:`jart.i_m`."""
    return jart.i_m(v, x, use_expm1=arith.use_expm1)


def port_rate(v, x, *, arith: Arith, log: jart.GuardLog | None = None):
    """Part II state rate ``f(v, x) = F_J(-v, N(x)) / (N(x) ln 2500)`` [1/s], model_jart.md (P3) via :func:`jart.f`.

    Guards are asserted (``check=True``); ``log`` accumulates max |gamma| and the T range of the evaluations.  The
    out-of-range rule is ``arith.oor`` ((S6) plus, for ``"legacy_zero"``, the A01.5 mask) and the analytic zero at
    ``x >= 1`` under SET (DEC-JART-BOUNDS) is applied inside :func:`jart.f`.
    """
    return jart.f(v, x, oor=arith.oor, check=True, log=log, use_expm1=arith.use_expm1)


def _currents_native(V_native: np.ndarray, N: np.ndarray, *, arith: Arith) -> np.ndarray:
    """(C1)-(C3) native currents ``I_J(V_native, N)`` [A] through the public :func:`jart.current` (the I-V law only).

    Used inside the node residual: it computes the current only, so the gamma / T guards (which concern the state
    law) are not involved; they are asserted wherever a rate is evaluated.  :func:`jart.current` returns exactly the
    ``I`` of :func:`jart.evaluate` (and hence of :func:`jart.i_m`), tested bit for bit in ``tests/test_node.py``.
    """
    return np.asarray(jart.current(V_native, N, use_expm1=arith.use_expm1), dtype=float)


def _mp_digits_ok() -> None:
    if mp.mp.dps < MP_MIN_DIGITS:
        raise RuntimeError(f"mpmath precision {mp.mp.dps} digits < {MP_MIN_DIGITS} (Amendment A01.2)")


def port_current_mp(v, N: float):
    """Extended-precision (P2) current ``I(v, N) = -I_J(-v, N)`` [A] as an ``mpf`` (A01.2 route).

    ``v`` is an ``mpf`` (or a float, taken exactly); ``N`` is the float64 state concentration, taken as an exact input.
    """
    _mp_digits_ok()
    return -jm.evaluate_mp(-mp.mpf(v), float(N))["I"]


def port_rate_mp(v, x: float, *, arith: Arith):
    """Extended-precision (P3) rate ``f(v, x)`` [1/s] as an ``mpf``: the same function as :func:`port_rate` (A01.2).

    ``F_J`` is the 50-digit (S15) formula value of :func:`jart_mpmath.evaluate_mp` at ``V = -v`` and the float64
    ``N(x)``; then the masks of :func:`jart.f` are applied in the same order: (S6) directional early exit, the
    ``arith.oor`` out-of-range rule on the true ``N``, and the analytic zero for ``x >= 1`` with ``v > 0``.  The guards
    ``|gamma| < 0.9999`` and ``T >= T0`` are asserted on the extended-precision values.  Only the policies used by
    circuit drivers (``"legacy_zero"``, ``"legacy_1e-4"``, ``"model"``) are supported.
    """
    _mp_digits_ok()
    if arith.oor not in ("legacy_zero", "legacy_1e-4", "model"):
        raise ValueError(f"port_rate_mp supports oor in legacy_zero, legacy_1e-4, model (got {arith.oor!r})")
    x = float(x)
    v = mp.mpf(v)
    N = float(jart.N_of_x(x))
    V = -v
    ev = jm.evaluate_mp(V, N)
    if not (abs(ev["gamma"]) < jart.GAMMA_GUARD):
        raise jart.JartGuardError(f"|gamma| = {ev['gamma']} >= {jart.GAMMA_GUARD} (extended precision)")
    if not (ev["T"] >= jart.T0):
        raise jart.JartGuardError(f"T = {ev['T']} K < T0 = {jart.T0} K (extended precision)")
    early = (N < jart.NOMINAL.Ndiscmin and V > 0) or (N > jart.NOMINAL.Ndiscmax and V < 0)        # (S6)
    if arith.oor in ("legacy_zero", "legacy_1e-4"):
        early = early or bool(jart.oor_regions(N)["in_S14_zero_region"])                        # A01.5 mask
    if early:
        return mp.mpf(0)
    if x >= 1.0 and v > 0:                                                                   # DEC-JART-BOUNDS
        return mp.mpf(0)
    return ev["dNdt_raw"] / (mp.mpf(N) * mp.mpf(jart.LN_RANGE))


# =============================================================================================
# Two-source network with a grounded load (EQ-CRS-1, EQ-IMP-1)
# =============================================================================================
@dataclass(frozen=True)
class Network:
    """Two JART devices whose OEs are driven by ``sources = (V_1, V_2)`` [V] and whose AEs meet at node ``w``.

    ``R_load_ohm`` is the resistor from ``w`` to ground (``math.inf``: no load, CRS).  Device 1 is A (CRS) or P (IMPLY),
    device 2 is B (CRS) or Q (IMPLY).
    """
    name: str
    sources: tuple[float, float]
    R_load_ohm: float = math.inf

    @property
    def bracket(self) -> tuple[float, float]:
        """Physical bracket of the node root, ``[min(0, V_1, V_2), max(0, V_1, V_2)]`` (EQ-CRS-2, EQ-IMP-2)."""
        V1, V2 = self.sources
        return (min(0.0, V1, V2), max(0.0, V1, V2))


def crs(U: float) -> Network:
    """CRS (EQ-CRS-1): source ``U`` on OE_A, ground on OE_B, floating node (no load)."""
    return Network("CRS", (float(U), 0.0), math.inf)


def imply(V_P: float, V_Q: float, R_G: float) -> Network:
    """IMPLY (EQ-IMP-1): ``V_P`` on OE_P, ``V_Q`` on OE_Q, ``R_G`` [Ohm] from ``w`` to ground."""
    return Network("IMPLY", (float(V_P), float(V_Q)), float(R_G))


def node_residual(net: Network, x: Sequence[float], w, *, arith: Arith):
    """Current balance ``g(w) = I(V_1-w, x_1) + I(V_2-w, x_2) - w/R_L`` [A] (EQ-CRS-2, EQ-IMP-2).

    ``w`` may be a scalar or a 1-D array (vectorised scan).  ``w/R_L`` is written as in EQ-IMP-2 (``w/inf = 0``).
    """
    V1, V2 = net.sources
    N1, N2 = (float(n) for n in jart.N_of_x(np.asarray(x, dtype=float)))
    wa = np.atleast_1d(np.asarray(w, dtype=float))
    n = wa.size
    # native voltage of device j: V_native = -(V_j - w) = w - V_j  (model_jart.md 5); exact negation of V_j - w
    Vn = np.concatenate([wa - V1, wa - V2])
    Nn = np.concatenate([np.full(n, N1), np.full(n, N2)])
    I = -_currents_native(Vn, Nn, arith=arith)                       # (P2) i_m = -I_J
    g = (I[:n] + I[n:]) - wa / net.R_load_ohm
    return float(g[0]) if np.ndim(w) == 0 else g


def node_residual_mp(net: Network, x: Sequence[float], w):
    """Extended-precision ``g(w)`` [A] (``mpf``) of the same residual, float64 ``N(x)`` as exact inputs (A01.2)."""
    V1, V2 = (mp.mpf(v) for v in net.sources)
    N1, N2 = (float(n) for n in jart.N_of_x(np.asarray(x, dtype=float)))
    w = mp.mpf(w)
    s = port_current_mp(V1 - w, N1) + port_current_mp(V2 - w, N2)
    return s if math.isinf(net.R_load_ohm) else s - w / mp.mpf(net.R_load_ohm)


@dataclass
class NodeSolution:
    """Result of :func:`solve_node` (R1_node)."""
    w: float                 # node voltage [V]
    g: float                 # residual g(w) [A]
    lo: float                # bracket [V]
    hi: float
    g_lo: float              # g at the bracket ends [A]
    g_hi: float
    bracket_sign_ok: bool    # g(lo) >= 0 >= g(hi) (g strictly decreasing, EQ-CRS-5 / EQ-IMP-4)
    n_iter: int
    n_fev: int
    polish_shift_ulp: int    # signed distance (in ulps of the brentq iterate) moved by the adjacent-double refinement


def _refine_to_adjacent_doubles(g, w: float, gw: float, lo: float, hi: float) -> tuple[float, float]:
    """From a brentq iterate ``w`` (``g(w) = gw``), find adjacent float64 voltages ``a, b`` with a sign change of the
    strictly decreasing ``g`` and return the one with the smaller ``|g|`` (and its ``g``).

    brentq stops once its bracket is below ``xtol + rtol |w|`` (a few ulps), not at a sign change of the float64
    residual.  This step makes the returned root an endpoint of an adjacent-double sign change, i.e. a point of the
    float64 determinacy band of :func:`node_determinacy_band`.  ``g > 0`` means the root lies above ``w``.  The search
    doubles its step (in ulps) until the sign flips, clamped to the physical bracket whose ends have the required signs,
    then bisects on the float64 lattice until the two points are adjacent doubles.
    """
    if gw == 0.0:
        return w, gw
    up = gw > 0.0
    a, ga = w, gw                                            # ga has the sign of gw
    step = float(np.spacing(abs(w))) if w != 0.0 else float(np.spacing(0.0))
    while True:
        b = min(a + step, hi) if up else max(a - step, lo)
        gb = g(b)
        if gb == 0.0 or (gb < 0.0) == up:                    # sign flipped (or exact zero) between a and b
            break
        if b == (hi if up else lo):                          # cannot happen after the bracket sign test
            raise NodeError(f"no sign change between the brentq iterate {w} and the bracket end {b}")
        a, ga, step = b, gb, 2.0 * step
    while True:                                              # bisection on the float64 lattice
        m = 0.5 * (a + b)
        if m == a or m == b:
            break
        gm = g(m)
        if gm == 0.0:
            return m, gm
        if (gm > 0.0) == (ga > 0.0):
            a, ga = m, gm
        else:
            b, gb = m, gm
    return (a, ga) if abs(ga) <= abs(gb) else (b, gb)


def solve_node(net: Network, x: Sequence[float], *, arith: Arith) -> NodeSolution:
    """Unique root of the node current balance on the physical bracket (R1_node; EQ-CRS-2/5, EQ-IMP-2/4).

    Method: scipy ``brentq`` (the Section 4 family) with ``xtol = 1e-17 V``, ``rtol = 4 eps``, after the bracket sign
    test ``g(lo) >= 0 >= g(hi)`` (``g`` is strictly decreasing, so this is the existence test; a failure raises
    :class:`NodeError`).  The brentq iterate is then refined to a pair of adjacent float64 voltages with a sign change
    of ``g`` and the one with the smaller ``|g|`` is returned (:func:`_refine_to_adjacent_doubles`), so the root is
    resolved to the last representable voltage and lies in the float64 determinacy band.  A degenerate bracket (all
    sources 0, e.g. CRS ``U = 0``) returns ``w = 0`` exactly (EQ-CRS-7); ``g(0) = 0`` holds exactly because
    ``I(0, x) = 0``.  ``arith`` is the arithmetic of (C1) (A01.1); production calls pass :data:`A01_CIRCUIT`.
    """
    lo, hi = net.bracket
    nfev = [0]

    def g(w: float) -> float:
        nfev[0] += 1
        return node_residual(net, x, w, arith=arith)

    g_lo, g_hi = g(lo), g(hi)
    if lo == hi:
        if g_lo != 0.0:
            raise NodeError(f"degenerate bracket [{lo}, {hi}] with g = {g_lo} != 0")
        return NodeSolution(lo, g_lo, lo, hi, g_lo, g_hi, True, 0, nfev[0], 0)
    if not (g_lo >= 0.0 >= g_hi):
        raise NodeError(f"bracket sign test failed: g({lo}) = {g_lo}, g({hi}) = {g_hi} ({net}, x = {tuple(x)})")
    if g_lo == 0.0:
        return NodeSolution(lo, 0.0, lo, hi, g_lo, g_hi, True, 0, nfev[0], 0)
    if g_hi == 0.0:
        return NodeSolution(hi, 0.0, lo, hi, g_lo, g_hi, True, 0, nfev[0], 0)
    w, info = brentq(g, lo, hi, xtol=NODE_XTOL_V, rtol=NODE_RTOL, maxiter=NODE_MAXITER, full_output=True)
    if not info.converged:
        raise NodeError(f"brentq did not converge: {info.flag}")
    w = float(w)
    w_best, g_best = _refine_to_adjacent_doubles(g, w, g(w), lo, hi)
    sp = float(np.spacing(abs(w))) if w != 0.0 else float(np.spacing(0.0))
    shift = int(round((w_best - w) / sp))
    return NodeSolution(w_best, g_best, lo, hi, g_lo, g_hi, True, int(info.iterations), nfev[0], shift)


def node_sign_changes(net: Network, x: Sequence[float], n_points: int = 2001, *, arith: Arith) -> int:
    """Number of sign changes of ``g`` on ``n_points`` equally spaced voltages of the bracket (uniqueness scan, S4-A02).

    Exact zeros are skipped (they are not a change of sign).  Returns 0 for a degenerate bracket.
    """
    lo, hi = net.bracket
    if lo == hi:
        return 0
    gw = node_residual(net, x, np.linspace(lo, hi, n_points), arith=arith)
    s = np.sign(gw)
    s = s[s != 0]
    return int(np.count_nonzero(s[1:] != s[:-1]))


def solve_node_mp(net: Network, x: Sequence[float], *, tol_digits: int = MP_ROOT_TOL_DIGITS):
    """Extended-precision root of the same residual (A01.2 route; R1_node reference).  Returns an ``mpmath.mpf``.

    Exact (C1) arithmetic at 50 digits with the float64 constants and the float64 ``N(x)`` (:func:`node_residual_mp`),
    solved by mpmath's bracketing Anderson-Bjoerck method on the physical bracket to ``10**-tol_digits``.  It is the
    exact root of both float64 forms of (C1) (``exp(u) - 1`` and ``expm1(u)`` are equal in real arithmetic).  It is
    not an independent model transcription.
    """
    _mp_digits_ok()
    lo, hi = net.bracket
    if lo == hi:
        return mp.mpf(lo)
    return mp.findroot(lambda w: node_residual_mp(net, x, w), (mp.mpf(lo), mp.mpf(hi)), solver="anderson",
                       tol=mp.mpf(10) ** (-tol_digits), maxsteps=500)


def node_determinacy_band(net: Network, x: Sequence[float], w_ref: float, *, arith: Arith, k0: int = 4096,
                          k_max: int = 1 << 18) -> dict:
    """Float64 determinacy band of the node root: sign changes of the float64 ``g`` around the exact root ``w_ref``.

    ``g`` is evaluated (arithmetic ``arith``) on the float64 lattice ``w_ref + k * ulp(w_ref)``, ``|k| <= K``.  Every
    adjacent pair with ``g_k * g_{k+1} <= 0`` is a place where a correct bracketing solver may stop, so the band
    half-width is the largest distance of such a pair's endpoints from ``w_ref``.  ``K`` starts at ``k0`` and is
    multiplied by 4 while the outermost change lies in the outer half of the window (up to ``k_max``).  Returns the
    half-width [V], the number of sign changes, the window half-width [V], whether the window was large enough, and
    ``candidates_V``: every float64 voltage a correct bracketing solver that ends on an adjacent-double sign change
    (as :func:`solve_node` does) may return, i.e. the endpoints of the sign-changing pairs, plus their float64
    neighbours as a one-ulp margin, inside the physical bracket.  The vectorised lattice evaluation is bit-identical
    to the scalar calls made by the solver.
    """
    lo, hi = net.bracket
    if lo == hi:
        return dict(halfwidth_V=0.0, n_sign_changes=0, window_halfwidth_V=0.0, window_ok=True, candidates_V=[float(lo)])
    w_ref = float(w_ref)
    step = float(np.spacing(abs(w_ref)))
    K = int(k0)
    while True:
        k = np.arange(-K, K + 1, dtype=float)
        lat = w_ref + step * k
        gk = node_residual(net, x, lat, arith=arith)
        idx = np.nonzero(gk[:-1] * gk[1:] <= 0.0)[0]
        if idx.size == 0:
            half = 0.0
        else:
            half = float(max(np.max(np.abs(lat[idx] - w_ref)), np.max(np.abs(lat[idx + 1] - w_ref))))
        window = float(step * K)
        ok = half <= 0.5 * window
        if ok or K >= k_max:
            ends = np.unique(np.concatenate([lat[idx], lat[idx + 1]]))
            cand = np.unique(np.concatenate([ends, np.nextafter(ends, -np.inf), np.nextafter(ends, np.inf)]))
            cand = cand[(cand >= lo) & (cand <= hi)]
            return dict(halfwidth_V=half, n_sign_changes=int(idx.size), window_halfwidth_V=window, window_ok=bool(ok),
                        candidates_V=[float(c) for c in cand])
        K *= 4


# =============================================================================================
# Electrical state and reduced rates (EQ-CRS-1..4, EQ-IMP-1..3)
# =============================================================================================
@dataclass
class Electrical:
    """Static circuit quantities at one state (all in SI units)."""
    w: float
    v: tuple[float, float]          # device voltages v_j = V_j - w [V]
    I: tuple[float, float]          # device currents I(v_j, x_j) into the OE [A]
    I_load: float                   # w / R_L [A]
    f: tuple[float, float]          # rates f(v_j, x_j) [1/s]
    node: NodeSolution


def electrical(net: Network, x: Sequence[float], *, arith: Arith, log: jart.GuardLog | None = None) -> Electrical:
    """Solve the node and evaluate voltages, currents (:func:`port_current`) and guarded rates (:func:`port_rate`).

    CRS cell current (EQ-CRS-3): ``i_cell = I[0] = -I[1]``.
    """
    sol = solve_node(net, x, arith=arith)
    V1, V2 = net.sources
    v = (V1 - sol.w, V2 - sol.w)
    xa = np.asarray(x, dtype=float)
    I = tuple(float(i) for i in port_current(np.array(v), xa, arith=arith))
    f = tuple(float(r) for r in port_rate(np.array(v), xa, arith=arith, log=log))
    return Electrical(sol.w, v, I, sol.w / net.R_load_ohm, f, sol)


@dataclass
class ElectricalMP:
    """Extended-precision static circuit quantities (``mpf``), A01.2 route."""
    w: object
    v: tuple
    I: tuple
    f: tuple


def electrical_mp(net: Network, x: Sequence[float], *, arith: Arith) -> ElectricalMP:
    """Extended-precision root, voltages, currents and rates at one state (A01.2; ``arith.oor`` masks the rates)."""
    w = solve_node_mp(net, x)
    V1, V2 = (mp.mpf(v) for v in net.sources)
    v = (V1 - w, V2 - w)
    N = [float(n) for n in jart.N_of_x(np.asarray(x, dtype=float))]
    I = tuple(port_current_mp(vj, Nj) for vj, Nj in zip(v, N))
    f = tuple(port_rate_mp(vj, float(xj), arith=arith) for vj, xj in zip(v, x))
    return ElectricalMP(w, v, I, f)


def _sym_rel(a, b):
    """``|a - b| / max(|a|, |b|)``; 0 when both are exactly 0 (an exact zero must be reproduced as an exact zero)."""
    m = max(abs(a), abs(b))
    return 0 if m == 0 else abs(a - b) / m


def crs_exchange_residuals(U: float, xA: float, xB: float, *, arith: Arith,
                           log: jart.GuardLog | None = None) -> dict:
    """Terminal-exchange symmetry EQ-CRS-6 in float64 (arithmetic ``arith``), by two independent node solves.

    ``i_cell(-U, x_B, x_A) = -i_cell(U, x_A, x_B)``; ``w(-U, x_B, x_A) = w(U, x_A, x_B) - U``;
    ``(f_A, f_B)(-U, x_B, x_A) = (f_B, f_A)(U, x_A, x_B)``.  Residuals are symmetric relative differences.
    Under A01.2 this float64 version is reported, not binding (see :func:`crs_exchange_residuals_mp`).
    """
    e = electrical(crs(U), (xA, xB), arith=arith, log=log)
    ex = electrical(crs(-U), (xB, xA), arith=arith, log=log)
    return dict(
        w=e.w, w_exchanged=ex.w, i_cell=e.I[0], i_cell_exchanged=ex.I[0],
        fA=e.f[0], fB=e.f[1], fA_exchanged=ex.f[0], fB_exchanged=ex.f[1],
        rel_i_cell=float(_sym_rel(ex.I[0], -e.I[0])),
        rel_w=float(_sym_rel(ex.w, e.w - U)),
        abs_w=abs(ex.w - (e.w - U)),
        rel_fA=float(_sym_rel(ex.f[0], e.f[1])),       # exchanged A' carries x_B
        rel_fB=float(_sym_rel(ex.f[1], e.f[0])),
    )


def crs_exchange_residuals_mp(U: float, xA: float, xB: float, *, arith: Arith) -> dict:
    """EQ-CRS-6 in the extended-precision route (A01.2, binding for TV-N2.symmetry): all four quantities.

    Two independent 50-digit node roots (at ``(U, x_A, x_B)`` and ``(-U, x_B, x_A)``), then ``i_cell``, ``w`` and the
    rate pair at those roots in 50 digits (:func:`electrical_mp`).  Residuals are symmetric relative differences
    evaluated in mpmath and returned as floats, together with the float-rounded mp quantities of the first state.
    """
    e = electrical_mp(crs(U), (xA, xB), arith=arith)
    ex = electrical_mp(crs(-U), (xB, xA), arith=arith)
    Um = mp.mpf(U)
    res = dict(rel_i_cell=_sym_rel(ex.I[0], -e.I[0]), rel_w=_sym_rel(ex.w, e.w - Um),
               rel_fA=_sym_rel(ex.f[0], e.f[1]), rel_fB=_sym_rel(ex.f[1], e.f[0]))
    out = {k: float(v) for k, v in res.items()}
    out.update(abs_w=float(abs(ex.w - (e.w - Um))), w=float(e.w), w_exchanged=float(ex.w), i_cell=float(e.I[0]),
               fA=float(e.f[0]), fB=float(e.f[1]), i_cell_exchanged=float(ex.I[0]), fA_exchanged=float(ex.f[0]),
               fB_exchanged=float(ex.f[1]), digits=int(mp.mp.dps))
    return out


# =============================================================================================
# IMPLY nullcline (EQ-IMP-5) and reference current (EQ-RD-2)
# =============================================================================================
def imply_nullcline(V_P: float, V_Q: float, R_G: float, *, arith: Arith) -> dict:
    """Zero-P-voltage nullcline ``x_Q*``: root of ``I(V_Q - V_P, x_Q) = V_P / R_G`` on ``x_Q in [0, 1]`` (EQ-IMP-5).

    ``I(V_Q - V_P, x)`` is increasing in ``x`` for ``V_Q > V_P``; brentq at machine tolerance after a bracket sign test,
    then a ``|h|`` polish over ``x`` and its two float64 neighbours.  Returns ``None`` for ``x_Q_star`` if the root is
    not inside [0, 1].
    """
    dv = float(V_Q) - float(V_P)
    target = float(V_P) / float(R_G)

    def h(xq: float) -> float:
        return float(port_current(dv, xq, arith=arith)) - target

    h0, h1 = h(0.0), h(1.0)
    if not (h0 <= 0.0 <= h1):
        return dict(x_Q_star=None, h0_A=h0, h1_A=h1, bracket_sign_ok=False, target_A=target, v_Q_V=dv)
    xs, info = brentq(h, 0.0, 1.0, xtol=1e-17, rtol=4 * EPS, maxiter=NODE_MAXITER, full_output=True)
    cands = [np.nextafter(xs, -np.inf), xs, np.nextafter(xs, np.inf)]
    xs = float(min(cands, key=lambda c: abs(h(float(c)))))
    return dict(x_Q_star=xs, residual_A=h(xs), h0_A=h0, h1_A=h1, bracket_sign_ok=True, target_A=target, v_Q_V=dv,
                n_iter=int(info.iterations))


def imply_nullcline_mp(V_P: float, V_Q: float, R_G: float, *, tol_digits: int = MP_ROOT_TOL_DIGITS):
    """Extended-precision :func:`imply_nullcline` (A01.2 route).  Returns an ``mpf``.

    ``x`` is the unknown, so ``N(x) = N_- exp(x ln 2500)`` is evaluated in mpmath with the float64 constants
    ``jart.N_MIN`` and ``jart.LN_RANGE`` as exact inputs (the same constants as the float64 :func:`jart.N_of_x`).
    """
    _mp_digits_ok()
    dv = mp.mpf(V_Q) - mp.mpf(V_P)
    target = mp.mpf(V_P) / mp.mpf(R_G)
    n_min, ln_range = mp.mpf(jart.N_MIN), mp.mpf(jart.LN_RANGE)

    def h(xq):
        return -jm.evaluate_mp(-dv, n_min * mp.exp(xq * ln_range))["I"] - target

    return mp.findroot(h, (mp.mpf(0), mp.mpf(1)), solver="anderson", tol=mp.mpf(10) ** (-tol_digits), maxsteps=500)


def j_r(x, *, arith: Arith):
    """Reference read current ``j_r(x) = I(0.1 V, x)`` [A] (EQ-RD-2)."""
    return port_current(READ_V, x, arith=arith)


def j_r_mp(x: float):
    """Extended-precision ``j_r(x)`` (``mpf``), float64 ``N(x)`` as exact input (A01.2 route)."""
    return port_current_mp(mp.mpf(READ_V), float(jart.N_of_x(float(x))))


# =============================================================================================
# Isolated read map R and its preimage (EQ-RD-1, R4_read_map)
# =============================================================================================
def read_increment(x0: float, duration_s: float = READ_DURATION_S, *, arith: Arith, backward: bool = False,
                   method: str = "Radau", rtol: float = 1e-12, atol: float = 1e-30,
                   log: jart.GuardLog | None = None) -> dict:
    """Increment ``d`` of the isolated read ODE ``dx/dt = f(0.1 V, x)`` over ``duration_s`` (EQ-RD-1).

    The read moves the state by ~1e-13, below what ``rtol`` on ``x`` itself resolves, so the ODE is integrated for the
    increment ``d = x - x0`` with ``dd/dt = +-f(0.1, x0 + d)``, ``d(0) = 0``.  ``backward=True`` integrates the read
    flow in reverse time (R4: preimage by backward integration from the target), so ``R^-1(x0) = x0 + d``.
    """
    sgn = -1.0 if backward else 1.0

    def rhs(t, y):
        return [sgn * float(port_rate(READ_V, x0 + y[0], arith=arith, log=log))]

    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (0.0, duration_s), [0.0], method=method, rtol=rtol, atol=atol)
    if sol.status != 0:
        raise RuntimeError(f"read integration failed: {sol.message}")
    return dict(increment=float(sol.y[0, -1]), method=method, rtol=rtol, atol=atol, nfev=int(sol.nfev),
                wall_time_s=time.perf_counter() - t0, backward=backward)


def read_map(x0: float, *, arith: Arith, **kw) -> float:
    """``R(x0)``: state after the 1 us isolated read at 0.1 V (EQ-RD-1)."""
    return x0 + read_increment(x0, arith=arith, **kw)["increment"]


def read_preimage(y: float, *, arith: Arith, **kw) -> dict:
    """``R^-1(y)`` by backward integration of the read ODE from ``y`` (R4_read_map), verified by the forward map.

    Returns the preimage, the shift ``R^-1(y) - y``, and ``R(R^-1(y)) - y`` (R4 requires ``|.| <= 1e-15``).
    """
    back = read_increment(y, arith=arith, backward=True, **kw)
    x_pre = y + back["increment"]
    fwd = read_increment(x_pre, arith=arith, backward=False, **kw)
    roundtrip = (x_pre + fwd["increment"]) - y
    return dict(target=y, preimage=x_pre, shift=back["increment"], forward_increment=fwd["increment"],
                roundtrip_error=roundtrip, backward=back, forward=fwd)


# =============================================================================================
# Two-state ODE (EQ-CRS-4, EQ-IMP-3) and its integration (R2_integrate, R8_crs_edge, R3_events)
# =============================================================================================
@dataclass(frozen=True)
class StateEvent:
    """Crossing of ``x[index] = level`` with ``direction`` (+1 rising, -1 falling, 0 both) (R3_events)."""
    name: str
    index: int
    level: float
    direction: float = 0.0
    terminal: bool = False


class CircuitODE:
    """Reduced two-state ODE ``dx_j/dt = f(V_j - w(x), x_j)`` of a :class:`Network` (EQ-CRS-4, EQ-IMP-3).

    Every right-hand-side evaluation solves the node (R1_node) and evaluates the guarded rates, both in the arithmetic
    ``arith``; ``nfev`` counts them, ``guard_log`` accumulates max |gamma| and the T range over all evaluations
    (including solver trial states), ``max_abs_g`` the largest node residual, and ``n_oor_region`` counts evaluations
    with a state in the A01.5 legacy zero region (where ``"legacy_zero"`` sets the rate to 0).
    """

    def __init__(self, net: Network, *, arith: Arith):
        self.net = net
        self.arith = arith
        self.nfev = 0
        self.guard_log = jart.GuardLog()
        self.max_abs_g = 0.0
        self.n_oor_region = 0

    def rates(self, x: Sequence[float]) -> np.ndarray:
        """``(f_1, f_2)`` [1/s] at the state ``x`` (node solved first)."""
        self.nfev += 1
        xa = np.asarray(x, dtype=float)
        sol = solve_node(self.net, xa, arith=self.arith)
        self.max_abs_g = max(self.max_abs_g, abs(sol.g))
        if np.any(jart.oor_regions(jart.N_of_x(xa))["in_S14_zero_region"]):
            self.n_oor_region += 1
        V1, V2 = self.net.sources
        v = np.array([V1 - sol.w, V2 - sol.w])
        return np.asarray(port_rate(v, xa, arith=self.arith, log=self.guard_log), dtype=float)

    def counters(self) -> dict:
        return dict(nfev_rhs=self.nfev, max_abs_kcl_residual_rhs_A=self.max_abs_g,
                    n_rhs_with_state_in_legacy_zero_region=self.n_oor_region, guards=self.guard_log.as_dict())


@dataclass
class SegmentResult:
    """One integrated constant-source segment."""
    method: str
    timevar: str
    rtol: float
    atol: float
    t_start_s: float
    t_end_s: float
    first_order_start_t0_s: float | None
    t: np.ndarray                    # accepted physical times [s]
    y: np.ndarray                    # states, shape (2, n)
    event_times_s: dict              # name -> list of physical crossing times
    event_states: dict               # name -> list of states at the crossings
    status: int
    message: str
    nfev_solver: int
    nfev_rhs: int
    njev: int
    nlu: int
    wall_time_s: float
    sol: object = field(repr=False, default=None)


def integrate_segment(ode: CircuitODE, x_start: Sequence[float], t_start: float, t_end: float, *,
                      timevar: str = "log", method: str = "Radau", rtol: float = 1e-11, atol: float = 1e-15,
                      events: Sequence[StateEvent] = (), first_order_t0: float | None = None,
                      dense_output: bool = False) -> SegmentResult:
    """Integrate one constant-source segment of the two-state ODE (R2_integrate / R8_crs_edge).

    ``timevar = "log"``: independent variable ``s = ln t`` with ``dx/ds = t f(x)`` (R2: log-time formulation).  If
    ``t_start == 0`` the run needs a start: the state at ``t0 = first_order_t0`` is the first-order (explicit Euler) start
    ``x(t0) = x(0) + t0 f(x(0))`` (R2 "tiny first-order start", R8 ``t0 = 1e-18 s``); the error of that start is
    O(t0^2 |f| |df/dx|) and is reported by the gate driver through a rerun with ``t0/10``.
    ``timevar = "linear"``: physical time ``t`` from ``t_start > 0`` or ``0``.

    Events are state crossings (they do not depend on the time variable); their times are returned in physical time.
    The arithmetic is the one of ``ode`` (:class:`CircuitODE`).
    """
    if timevar not in ("log", "linear"):
        raise ValueError("timevar must be 'log' or 'linear'")
    x_start = np.asarray(x_start, dtype=float)
    y0 = x_start.copy()
    a = t_start
    if timevar == "log" and t_start == 0.0:
        if first_order_t0 is None or not first_order_t0 > 0.0:
            raise ValueError("log-time integration from t = 0 needs first_order_t0 > 0")
        y0 = x_start + first_order_t0 * ode.rates(x_start)             # first-order start on [0, t0]
        for ev in events:                                              # no crossing may hide inside the start step
            if (x_start[ev.index] - ev.level) * (y0[ev.index] - ev.level) < 0.0:
                raise RuntimeError(f"event {ev.name} crossed inside the first-order start step")
        a = first_order_t0

    ev_funcs = []
    for ev in events:
        def fn(s, y, ev=ev):
            return y[ev.index] - ev.level
        fn.direction = ev.direction
        fn.terminal = ev.terminal
        ev_funcs.append(fn)

    if timevar == "log":
        def fun(s, y):
            return math.exp(s) * ode.rates(y)
        span = (math.log(a), math.log(t_end))
    else:
        def fun(t, y):
            return ode.rates(y)
        span = (a, t_end)

    n0 = ode.nfev
    w0 = time.perf_counter()
    sol = solve_ivp(fun, span, y0, method=method, rtol=rtol, atol=atol, events=ev_funcs or None,
                    dense_output=dense_output)
    wall = time.perf_counter() - w0
    to_t = (lambda s: np.exp(s)) if timevar == "log" else (lambda t: np.asarray(t))
    t_phys = to_t(sol.t)
    y_out = sol.y
    if timevar == "log":                                     # exact end points (avoid exp(log(t)) rounding)
        t_phys[0] = a
        if sol.status == 0:
            t_phys[-1] = t_end
        if t_start == 0.0:                                   # prepend the true initial state x(0) at t = 0
            t_phys = np.concatenate([[0.0], t_phys])
            y_out = np.hstack([x_start.reshape(2, 1), sol.y])
    ev_t, ev_y = {}, {}
    for ev, te, ye in zip(events, sol.t_events or [[] for _ in events], sol.y_events or [[] for _ in events]):
        ev_t[ev.name] = [float(v) for v in to_t(np.asarray(te))]
        ev_y[ev.name] = [list(map(float, yy)) for yy in ye]
    return SegmentResult(method, timevar, rtol, atol, t_start, t_end, first_order_t0 if (timevar == "log" and
                         t_start == 0.0) else None, t_phys, y_out, ev_t, ev_y, int(sol.status), str(sol.message),
                         int(sol.nfev), ode.nfev - n0, int(getattr(sol, "njev", 0)), int(getattr(sol, "nlu", 0)), wall,
                         sol)


def trajectory_diagnostics(net: Network, t: np.ndarray, y: np.ndarray, *, arith: Arith) -> dict:
    """Node, device voltages, KCL residual and fitted-band status along accepted samples (DEC-VALIDITY-BANDS).

    Device voltages are on the Part II axis ``v = V(OE) - V(AE)`` (DEC-VOLT-CONV); each device gets its own
    :func:`jart.band_status`.  ``fraction_in_fitted_band`` follows claims_section04.md 5 (sum of |dx| over sample
    intervals whose midpoint voltage lies in a band, divided by the total motion), per device.
    """
    n = y.shape[1]
    w = np.empty(n)
    g = np.empty(n)
    for k in range(n):
        s = solve_node(net, y[:, k], arith=arith)
        w[k], g[k] = s.w, s.g
    V1, V2 = net.sources
    v = np.vstack([V1 - w, V2 - w])
    out = dict(n_samples=int(n), max_abs_kcl_residual_A=float(np.max(np.abs(g))), w_min_V=float(w.min()),
               w_max_V=float(w.max()), devices=[])
    for j in range(2):
        vj = v[j]
        mid = 0.5 * (vj[1:] + vj[:-1])
        dx = np.abs(np.diff(y[j]))
        inband = ((mid >= jart.SET_BAND_VM[0]) & (mid <= jart.SET_BAND_VM[1])) | \
                 ((mid >= jart.RESET_BAND_VM[0]) & (mid <= jart.RESET_BAND_VM[1]))
        tot = float(dx.sum())
        st = jart.band_status(float(vj.min()), float(vj.max()))
        st.update(device=j + 1, x_min=float(y[j].min()), x_max=float(y[j].max()), total_abs_motion=tot,
                  fraction_in_fitted_band=(float(dx[inband].sum()) / tot) if tot > 0 else None)
        out["devices"].append(st)
    return out


# =============================================================================================
# Path-parametrised IMPLY cross-check (IM-IMPLY)
# =============================================================================================
def imply_path_parametrised(net: Network, x0: Sequence[float], q_end: float, *, arith: Arith, method: str = "DOP853",
                            rtol: float = 1e-12, atol_t: float = 1e-24, atol_x: float = 1e-16,
                            q_marks: Sequence[float] = ()) -> dict:
    """Time to reach ``x_Q = q_end`` with ``x_Q`` as independent variable (IM-IMPLY cross-check of R3/R5).

    ``x_Q`` is strictly increasing on IMPLY trajectories (``v_Q > 0``, S4-D05), so with ``q = x_Q`` and ``z = (t, x_P)``:
    ``dt/dq = 1/f_Q``, ``dx_P/dq = f_P/f_Q``.  The integration starts at ``q = x_Q(0)``, ``z = (0, x_P(0))``; a
    non-positive ``f_Q`` raises (the parametrisation would be invalid).  ``q_marks`` are intermediate levels whose
    times are read from the dense output.
    """
    ode = CircuitODE(net, arith=arith)
    xP0, xQ0 = float(x0[0]), float(x0[1])

    def fun(q, z):
        fP, fQ = ode.rates((z[1], q))
        if not fQ > 0.0:
            raise RuntimeError(f"f_Q = {fQ} <= 0 at x_Q = {q}: x_Q is not strictly increasing")
        return [1.0 / fQ, fP / fQ]

    w0 = time.perf_counter()
    sol = solve_ivp(fun, (xQ0, q_end), [0.0, xP0], method=method, rtol=rtol, atol=[atol_t, atol_x],
                    dense_output=bool(q_marks))
    wall = time.perf_counter() - w0
    if sol.status != 0:
        raise RuntimeError(f"path-parametrised integration failed: {sol.message}")
    marks = {repr(float(q)): float(sol.sol(q)[0]) for q in q_marks} if q_marks else {}
    return dict(route="path-parametrised: q = x_Q, dt/dq = 1/f_Q, dx_P/dq = f_P/f_Q", method=method, rtol=rtol,
                atol=[atol_t, atol_x], q_start=xQ0, q_end=q_end, t_at_q_end_s=float(sol.y[0, -1]),
                x_P_at_q_end=float(sol.y[1, -1]), t_at_marks_s=marks, nfev_solver=int(sol.nfev),
                wall_time_s=wall, **ode.counters())
