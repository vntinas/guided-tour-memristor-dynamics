"""Du 2017 SI pulse map, WL-D17-SI (Box 5 panel (a), the bare node), primary lineage (Python, float64).

Written from ``specs/model_weilu_du2017.md`` section 3.5 (SI-3, SI-4, SI-5, SI-R) and section 3.1 (C1),
``specs/newspec_box5.md`` section 4, and the Text blocks of amendment A08 (``verify/amendments/A08_box5.md``
A08.3b, A08.7, A08.8, A08.9, A08.12, A08.28), with the readings declared there (A08 DR4a, DR4b, DR4d, DR4g).
Citations read ``W:<section>`` for the model file, ``B5:<section>`` for the Box 5 spec and ``A08.<n>`` for a
Text block of the amendment.  ``weilu.py`` (WL-D17-I, DU_nat, Part I bound rule) is not changed and is not
used here; the SI map has its own constants below.

Model (A08.7, the declared readings)
------------------------------------
* write window factor  ``c(V_p, t_p) = t_p * lambda_Du * sinh(eta * V_p)``, lambda_Du = 1e-3, eta = 8.
  ``V_p <= 0`` or ``3c > 1`` is the status ``si_input_error`` (A08 DR4d); the guard sits in ``c`` itself,
  so every write call, and every request for ``c`` or ``3c``, carries it.
* write (V_p, t_p) at a slot start      ``w <- w + R(w) * c``,  ``R(w) = 1 - exp(3 (w - 1))``  (SI Eqs. 3-4).
* interval of length Delta, no write    ``w(t) = w_Min + (w0 - w_Min) exp(-t/tau)``, w_Min = 0.1, tau = 0.05
  (SI Eq. 5 read as a decay, A08 DR4a; SI-5 also holds during reads, A08 DR4g).
* Delta after a write = ``T - t_w``; Delta for a slot without a write = ``T`` (A08 DR4b).  A slot without a
  write never calls the write step, so it can never raise ``si_input_error`` (A08.7 "Slots without a write").
* R-each period map (OP-A)  ``P_T(w) = w_Min + (w + R(w) c - w_Min) exp(-(T - t_w)/tau)``,
  ``P_T'(w) = exp(-(T - t_w)/tau) (1 - 3 c exp(3 (w - 1)))``.
* read (no state change): frozen ``y = I(w(t_s), V_r)``; window average ``ybar = I(wbar, V_r)`` with
  ``wbar = w_Min + (w_s - w_Min) (tau/t_r) (1 - exp(-t_r/tau))``, w_s = state at read start (A08 DR4g).
  I is affine in w (B5:4.1), so ybar is exact (A08.7).
* conduction (C1, W:3.1)  ``I(w, V) = (1 - w) alpha (1 - exp(-beta V)) + w gamma sinh(delta V)`` with the SI
  Table 1 values alpha = 1e-8, beta = 0.5, gamma = 1e-5, delta = 4 (W:4).

Numerical choices that are not physics
--------------------------------------
* ``R(w)`` is evaluated as ``-expm1(3 (w - 1))`` and ``1 - exp(-beta V)`` as ``-expm1(-beta V)``; the
  read-window factor ``(tau/t_r)(1 - exp(-t_r/tau))`` as ``-(tau/t_r) expm1(-t_r/tau)``.  These are the same
  functions without cancellation.  No clipping, smoothing or exponent limiting.
* Every quantity here is a closed form.  No integrator, root finder, segmentation or event applies (A08.12).

Scope
-----
Function level only (the GATE-WL-SI rows, A08.3b).  Trains, the R-end schedule, fixed points, horizons and
read observables over a train belong to B5-E2 / B5-E3 (RB2, RB3a) and are not implemented in this module.

Units: voltages in V, currents in A, times in s; w is dimensionless.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

#: model label of this module (A08.2 label map)
MODEL_LABEL = "WL-D17-SI"

#: the only status code this module adds (A08.12, A08 DR4d)
SI_INPUT_ERROR = "si_input_error"

#: A08 readings this module implements (A08.7, A08.9, A08.28)
READINGS = {
    "DR4a": "SI Eq. (5) read as a decay toward w_Min = 0.1: w = w_Min + (w0 - w_Min) exp(-Delta/tau)",
    "DR4b": "Delta after a write = T - t_w; Delta for a slot without a write = T; a slot without a write "
            "does not call the write step",
    "DR4d": "V_p <= 0 or 3c > 1 -> si_input_error (guard inside c)",
    "DR4g": "SI-5 holds during reads; frozen read I(w(t_s), V_r); window average I(wbar, V_r), "
            "wbar = w_Min + (w_s - w_Min)(tau/t_r)(1 - exp(-t_r/tau))",
}

#: input-domain assertions (programming errors, raised as AssertionError; they are NOT status codes and
#: never fire on the GATE-WL-SI inputs)
GUARDS = [
    "every input finite",
    "state w within [0, 1] at every call",
    "pulse width t_p > 0, interval Delta >= 0, read width t_r > 0",
]


class SIInputError(ValueError):
    """Raised by ``c`` (and so by every write call) when ``V_p <= 0`` or ``3c > 1`` (A08 DR4d)."""
    status = SI_INPUT_ERROR

    def __init__(self, reason: str, V_p: float, t_p: float, c_unguarded: float | None):
        super().__init__(f"{SI_INPUT_ERROR}: {reason} (V_p={V_p!r} V, t_p={t_p!r} s)")
        self.reason, self.V_p, self.t_p, self.c_unguarded = reason, V_p, t_p, c_unguarded


@dataclass(frozen=True)
class SIParams:
    """Du 2017 SI Table 1 (SI p.11) and SI Eqs. (3)-(5) constants (W:3.5, W:4; A08.6, A08.7)."""
    lam_du: float = 1e-3     # 1/s   drift prefactor in the form lambda sinh(eta V) (SI Eqs. 2-3)
    eta: float = 8.0         # 1/V
    tau: float = 0.05        # s     relaxation time
    w_min: float = 0.1       # relaxation target and rest state (SI Eq. 5, SI p.15)
    w_max: float = 1.0       # SI Eq. (4)
    k: float = 3.0           # exponent of R(w), SI Eq. (4)
    alpha: float = 1e-8      # A     conduction law (C1)
    beta: float = 0.5        # 1/V
    gamma: float = 1e-5      # A
    delta: float = 4.0       # 1/V

    def __post_init__(self):
        for name, v in vars(self).items():
            assert math.isfinite(v) and v > 0.0, f"parameter {name}={v} must be finite and > 0"


DU_SI = SIParams()


@dataclass(frozen=True)
class SIPulse:
    """Write and read of the Box 5 protocol OP-A (SI Table 2, B5:3.2; A08.6)."""
    name: str
    V_p: float            # V   write amplitude
    t_w: float            # s   write width
    V_r: float = 0.6      # V   read amplitude
    t_r: float = 0.5e-3   # s   read width


OP_A = SIPulse("OP-A", V_p=1.5, t_w=1.0e-3)


def _finite(*xs: float) -> None:
    for x in xs:
        assert isinstance(x, (int, float)) and math.isfinite(x), f"input {x!r} is not a finite number"


def _state(w: float) -> None:
    _finite(w)
    assert 0.0 <= w <= 1.0, f"state w={w!r} outside [0, 1]"


# ---------------------------------------------------------------------------
# SI Eq. (4) and the write factor
# ---------------------------------------------------------------------------
def window_R(w: float, p: SIParams = DU_SI) -> float:
    """``R(w) = 1 - exp(3 w)/exp(3 w_Max) = 1 - exp(3 (w - w_Max))`` (SI Eq. 4, W:3.5).  [1]"""
    _state(w)
    return -math.expm1(p.k * (w - p.w_max))


def c_unguarded(V_p: float, t_p: float, p: SIParams = DU_SI) -> float:
    """``t_p lambda_Du sinh(eta V_p)`` without the DR4d guard (diagnostics only; never used by a write).  [1]"""
    _finite(V_p, t_p)
    return t_p * p.lam_du * math.sinh(p.eta * V_p)


def write_factor_c(V_p: float, t_p: float, p: SIParams = DU_SI) -> float:
    """``c(V_p, t_p) = t_p lambda_Du sinh(eta V_p)`` with the A08 DR4d guard.

    Raises ``SIInputError`` when ``V_p <= 0`` or ``3c > 1``.  [1]
    """
    _finite(V_p, t_p)
    assert t_p > 0.0, f"pulse width t_p={t_p!r} must be > 0"
    if V_p <= 0.0:
        raise SIInputError("V_p <= 0", V_p, t_p, c_unguarded(V_p, t_p, p))
    c = t_p * p.lam_du * math.sinh(p.eta * V_p)
    if 3.0 * c > 1.0:
        raise SIInputError("3c > 1", V_p, t_p, c)
    return c


def three_c(V_p: float, t_p: float, p: SIParams = DU_SI) -> float:
    """``3c``, the window bound of the write step (A08.3b S2; model W:3.5 upper-bound condition).  [1]"""
    return 3.0 * write_factor_c(V_p, t_p, p)


# ---------------------------------------------------------------------------
# SI Eqs. (3) and (5)
# ---------------------------------------------------------------------------
def write_step(w: float, V_p: float, t_p: float, p: SIParams = DU_SI) -> float:
    """One write at a slot start, ``w + R(w) c`` (SI Eq. 3; decay neglected during the pulse).

    Every call passes the DR4d guard of ``write_factor_c``.  [1]
    """
    _state(w)
    c = write_factor_c(V_p, t_p, p)
    return w + window_R(w, p) * c


def d_write_step_dw(w: float, V_p: float, t_p: float, p: SIParams = DU_SI) -> float:
    """``d(w + R(w) c)/dw = 1 - 3 c exp(3 (w - 1))`` (SI Eqs. 3-4).  [1]"""
    _state(w)
    c = write_factor_c(V_p, t_p, p)
    return 1.0 - p.k * c * math.exp(p.k * (w - p.w_max))


def relax(w0: float, Delta: float, p: SIParams = DU_SI) -> float:
    """State after an interval of length ``Delta`` without a write (SI Eq. 5 as a decay, A08 DR4a).

    ``w_Min + (w0 - w_Min) exp(-Delta/tau)``.  The write step is not called, so this never raises
    ``SIInputError`` (A08 DR4b).  It also holds during a read (A08 DR4g).  [1]
    """
    _state(w0)
    _finite(Delta)
    assert Delta >= 0.0, f"interval Delta={Delta!r} must be >= 0"
    return p.w_min + (w0 - p.w_min) * math.exp(-Delta / p.tau)


def no_write_slot(w: float, T: float, p: SIParams = DU_SI) -> float:
    """A slot without a write (b_k = 0, or train B's first slot): relaxation over ``Delta = T`` (A08 DR4b)."""
    return relax(w, T, p)


# ---------------------------------------------------------------------------
# R-each period map (A08.7)
# ---------------------------------------------------------------------------
def period_delta_after_write(T: float, t_w: float) -> float:
    """``Delta = T - t_w`` for a slot with a write (A08 DR4b).  [s]"""
    _finite(T, t_w)
    d = T - t_w
    assert d >= 0.0, f"write width t_w={t_w!r} longer than the period T={T!r}"
    return d


def period_map(w: float, T: float, V_p: float, t_w: float, p: SIParams = DU_SI) -> float:
    """``P_T(w) = w_Min + (w + R(w) c - w_Min) exp(-(T - t_w)/tau)`` (A08.7): write, then SI-5 over T - t_w."""
    return relax(write_step(w, V_p, t_w, p), period_delta_after_write(T, t_w), p)


def period_map_slope(w: float, T: float, V_p: float, t_w: float, p: SIParams = DU_SI) -> float:
    """``P_T'(w) = exp(-(T - t_w)/tau) (1 - 3 c exp(3 (w - 1)))`` (A08.7), analytic."""
    return math.exp(-period_delta_after_write(T, t_w) / p.tau) * d_write_step_dw(w, V_p, t_w, p)


# ---------------------------------------------------------------------------
# reads (SI-R, A08 DR4g)
# ---------------------------------------------------------------------------
def conduction(w: float, V: float, p: SIParams = DU_SI) -> float:
    """Eq. (C1) (W:3.1, SI Eq. 1) with the SI Table 1 conduction values.  [A]"""
    _state(w)
    _finite(V)
    return (1.0 - w) * p.alpha * (-math.expm1(-p.beta * V)) + w * p.gamma * math.sinh(p.delta * V)


def read_frozen(w_s: float, V_r: float, p: SIParams = DU_SI) -> float:
    """Frozen read ``I(w_s, V_r)``: the current at the state at read start; no state change (A08.7).  [A]"""
    return conduction(w_s, V_r, p)


def read_window_state(w_s: float, t_r: float, p: SIParams = DU_SI) -> float:
    """Time average of SI-5 over the read window, ``wbar = w_Min + (w_s - w_Min)(tau/t_r)(1 - exp(-t_r/tau))``."""
    _state(w_s)
    _finite(t_r)
    assert t_r > 0.0, f"read width t_r={t_r!r} must be > 0"
    return p.w_min + (w_s - p.w_min) * (-(p.tau / t_r) * math.expm1(-t_r / p.tau))


def read_window_average(w_s: float, V_r: float, t_r: float, p: SIParams = DU_SI) -> float:
    """Read-window average ``ybar = I(wbar, V_r)``; exact because I is affine in w (A08.7).  [A]"""
    return conduction(read_window_state(w_s, t_r, p), V_r, p)
