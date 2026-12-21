"""Isolated finite reads, preimages, predicates and decoders of unit s4imp (IM-READ, R4, R5; claims_section04.md 4-5).

Read map (EQ-RD-1): R(x) = state after dx/dt = f(0.1 V, x) for 1 us.  The read moves the state by ~1e-13, so the ODE
is integrated for the increment d = x - x0 (dd/dt = f(0.1, x0 + d), d(0) = 0) with explicit DOP853 (IM-READ; not the
original RK45/Radau).  Many reads are integrated in ONE call as a system of independent scalar equations (each
component is its own read; step-size control by the RMS norm over components, checked against scalar integrations in
the tests and self-checks).  Preimages R^-1(y): backward integration of the read flow from y (R4), checked by the forward
map R(R^-1(y)) - y.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .common import READ_V, READ_T, Q_LO, Q_HI, DELTA_P
from . import device as dev

READ_RTOL = 1e-13
READ_ATOL = 1e-30


def read_increment(x0, duration=READ_T, backward=False, rtol=READ_RTOL, atol=READ_ATOL, log=None):
    """Increments d of the isolated read for an array of start states ``x0`` (vectorised; DOP853)."""
    x0 = np.atleast_1d(np.asarray(x0, dtype=float))
    sgn = -1.0 if backward else 1.0
    n = x0.size
    if n == 0:
        return np.zeros(0), dict(nfev=0)
    vread = np.full(n, READ_V)

    def rhs(t, d):
        return sgn * dev.f_port(vread, x0 + d, log=log)

    sol = solve_ivp(rhs, (0.0, duration), np.zeros(n), method="DOP853", rtol=rtol, atol=atol)
    if sol.status != 0:
        raise RuntimeError(f"read integration failed: {sol.message}")
    return sol.y[:, -1].copy(), dict(nfev=int(sol.nfev), n_steps=int(sol.t.size - 1))


def read_map(x0, **kw):
    x0 = np.atleast_1d(np.asarray(x0, dtype=float))
    d, info = read_increment(x0, **kw)
    return x0 + d, d, info


def preimage(y, **kw):
    """R^-1(y) by backward integration from y; returns (preimage, shift, roundtrip R(R^-1(y)) - y)."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    db, _ = read_increment(y, backward=True, **kw)
    xp = y + db
    df, _ = read_increment(xp, backward=False, **kw)
    rt = (xp + df) - y
    return xp, db, rt


def read_current(s):
    """Sampled read current I(0.1 V, s) [A] at the end of the read."""
    return dev.I_port(np.full(np.shape(s), READ_V), s)


def j_r(x):
    return dev.I_port(np.full(np.shape(x), READ_V), x)


def expected_output(p, q):
    """Truth table Q_new = (not P) or Q (S4-E01)."""
    return int((not p) or q)


def classify_direct(sP, sQ, xP0, p, q):
    """IMPLY_direct_classification (claims_section04.md 5) on post-read states; vectorised over sP, sQ.

    code 3: P bit / drift failure; 0: success; 2: ambiguous output; 1: wrong output.  Boundaries inclusive.
    """
    sP = np.asarray(sP, dtype=float)
    sQ = np.asarray(sQ, dtype=float)
    exp_ = expected_output(p, q)
    qok = (sQ >= Q_HI) if exp_ else (sQ <= Q_LO)
    pbit = (sP >= Q_HI) if p else (sP <= Q_LO)
    pok = pbit & (np.abs(sP - xP0) <= DELTA_P)
    amb = (sQ > Q_LO) & (sQ < Q_HI)
    code = np.where(~pok, 3, np.where(qok, 0, np.where(amb, 2, 1)))
    return code.astype(int)


def classify_inverse(xP, xQ, p, q, pre):
    """Inverse form on operation-end states with read preimages ``pre`` = dict(q_lo, q_hi, p_lo, p_hi, d_lo, d_hi):
    s_Q >= 0.4 <=> x_Q >= R^-1(0.4) etc. (R strictly increasing).  d_lo/d_hi are R^-1(x_P0 -+ 0.02)."""
    xP = np.asarray(xP, dtype=float)
    xQ = np.asarray(xQ, dtype=float)
    exp_ = expected_output(p, q)
    qok = (xQ >= pre["q_hi"]) if exp_ else (xQ <= pre["q_lo"])
    pbit = (xP >= pre["q_hi"]) if p else (xP <= pre["q_lo"])
    pok = pbit & (xP >= pre["d_lo"]) & (xP <= pre["d_hi"])
    amb = (xQ > pre["q_lo"]) & (xQ < pre["q_hi"])
    return np.where(~pok, 3, np.where(qok, 0, np.where(amb, 2, 1))).astype(int)


def classify_current(IP, IQ, xP0, p, q, thr):
    """Current form of the decoder (S4-E05): output 0 iff I_Q <= j_r(0.2), 1 iff I_Q >= j_r(0.4); the P bit by the same
    currents and the drift allowance by j(x_P0 -+ 0.02) = I(0.1 V, x_P0 -+ 0.02) (j monotone).  ``thr`` = dict(j_lo,
    j_hi, jd_lo, jd_hi)."""
    IP = np.asarray(IP, dtype=float)
    IQ = np.asarray(IQ, dtype=float)
    exp_ = expected_output(p, q)
    qok = (IQ >= thr["j_hi"]) if exp_ else (IQ <= thr["j_lo"])
    pbit = (IP >= thr["j_hi"]) if p else (IP <= thr["j_lo"])
    pok = pbit & (IP >= thr["jd_lo"]) & (IP <= thr["jd_hi"])
    amb = (IQ > thr["j_lo"]) & (IQ < thr["j_hi"])
    return np.where(~pok, 3, np.where(qok, 0, np.where(amb, 2, 1))).astype(int)


def output_margin(IQ, p, q, jlo, jhi):
    """Selected-pulse output-current margin [A]: I_Q - j_r(0.4) if expected 1, j_r(0.2) - I_Q if expected 0."""
    return (np.asarray(IQ) - jhi) if expected_output(p, q) else (jlo - np.asarray(IQ))
