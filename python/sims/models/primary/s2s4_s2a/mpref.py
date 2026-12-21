"""50-digit references of unit s2a, built on the gate-passed transcription ``partii_models.jart_mpmath`` (A01.2,
A02.1).  Reference-only: nothing here produces a primary float64 value except where a claim value is explicitly
labelled ``precision = mp50``.

* ``I_mp(V, N)``, ``eval_mp(V, N)``: (C1)-(C3), (S1)-(S15) at 50 digits (float64 constants as exact inputs).
* ``dIdV_mp``, ``dIdL_mp``: derivatives by ``mpmath.diff`` at 50 digits (A02.1 Jacobian reference).
* ``rate_x_mp(v_m, x)``, ``T_x_mp``, ``E_x_mp``: Part II wrappers with ``N(x) = 0.008 exp(x ln2500)`` formed in mp
  (``ln 2500`` taken as the float64 ``jart.LN_RANGE`` used by ``jart.N_of_x``).
* ``dlog_rate_dx_mp``, ``dT_dx_mp``: x-derivatives of ln|f| and T for the peak refinement.

``mp.mp.dps`` is set to 50 by ``jart_mpmath`` at import; every function here runs under ``mp.workdps(DPS)``.
"""
from __future__ import annotations

import mpmath as mp

from . import common  # noqa: F401
from partii_models import jart, jart_mpmath

DPS = 50
_LN = mp.mpf(jart.LN_RANGE)
_NMIN = mp.mpf(jart.N_MIN)


def eval_mp(V, N) -> dict:
    with mp.workdps(DPS):
        return jart_mpmath.evaluate_mp(V, N)


def I_mp(V, N):
    with mp.workdps(DPS):
        return jart_mpmath.evaluate_mp(V, N)["I"]


def dIdV_mp(V: float, N: float):
    with mp.workdps(DPS):
        Nm = mp.mpf(N)
        return mp.diff(lambda v: jart_mpmath.evaluate_mp(v, Nm)["I"], mp.mpf(V))


def dIdL_mp(V: float, N: float):
    """dI_J/dL at fixed V, L = ln(N/0.004)."""
    with mp.workdps(DPS):
        Vm = mp.mpf(V)
        L0 = mp.log(mp.mpf(N) / mp.mpf(jart.NDMIN_FIT))
        return mp.diff(lambda L: jart_mpmath.evaluate_mp(Vm, mp.mpf(jart.NDMIN_FIT) * mp.exp(L))["I"], L0)


# internal versions WITHOUT a precision context: they run at the caller's precision, which mpmath.diff raises
def _N_x(x):
    return _NMIN * mp.exp(mp.mpf(x) * _LN)


def _ev_x(v_m, x):
    return jart_mpmath.evaluate_mp(-mp.mpf(v_m), _N_x(x))


def _rate_x(v_m, x):
    N = _N_x(x)
    return jart_mpmath.evaluate_mp(-mp.mpf(v_m), N)["dNdt_raw"] / (N * _LN)


def N_x_mp(x):
    with mp.workdps(DPS):
        return _N_x(x)


def rate_x_mp(v_m, x):
    """(P3) dx/dt at 50 digits, interior formula (no out-of-range or boundary override): F_J(-v_m, N)/(N ln2500)."""
    with mp.workdps(DPS):
        return _rate_x(v_m, x)


def FJ_x_mp(v_m, x):
    """Native dN/dt at the state x (1e26 m^-3/s), interior formula."""
    with mp.workdps(DPS):
        return _ev_x(v_m, x)["dNdt_raw"]


def T_x_mp(v_m, x):
    with mp.workdps(DPS):
        return _ev_x(v_m, x)["T"]


def gamma_x_mp(v_m, x):
    with mp.workdps(DPS):
        return _ev_x(v_m, x)["gamma"]


def i_x_mp(v_m, x):
    """(P2) i_m at 50 digits with N(x) formed in mp."""
    with mp.workdps(DPS):
        return -_ev_x(v_m, x)["I"]


def dlog_rate_dx_mp(v_m: float, x: float) -> float:
    with mp.workdps(DPS):
        return float(mp.diff(lambda z: mp.log(abs(_rate_x(v_m, z))), mp.mpf(x)))


def dlog_FJ_dx_mp(v_m: float, x: float) -> float:
    with mp.workdps(DPS):
        return float(mp.diff(lambda z: mp.log(abs(_ev_x(v_m, z)["dNdt_raw"])), mp.mpf(x)))


def dT_dx_mp(v_m: float, x: float) -> float:
    with mp.workdps(DPS):
        return float(mp.diff(lambda z: _ev_x(v_m, z)["T"], mp.mpf(x)))


def di_dx_mp(v_m: float, x: float):
    with mp.workdps(DPS):
        return mp.diff(lambda z: -_ev_x(v_m, z)["I"], mp.mpf(x))


def di_dv_mp(v_m: float, x: float):
    with mp.workdps(DPS):
        return mp.diff(lambda v: -_ev_x(v, x)["I"], mp.mpf(v_m))
