"""IMPLY node solve of unit s4imp (R1_node BLIND, IM-STATIC): safeguarded Newton with the analytic dI/dv.

Network (EQ-IMP-1/2): OE_P at V_1, OE_Q at V_2, AEs joined at w, R_L from w to ground:

    g(w)    = I(V_1 - w, x_1) + I(V_2 - w, x_2) - w/R_L
    g'(w)   = -I_v(V_1 - w, x_1) - I_v(V_2 - w, x_2) - 1/R_L      (EQ-IMP-4)

``g`` is evaluated with the gate-passed (C1)-(C3) law (jart.current, A01.1 expm1 form) in exactly the arithmetic of the
gate-passed residual ``circuits.node_residual`` (tested bit for bit); ``g'`` uses the new analytic derivative of
:mod:`device`.  Method: Newton iterates kept inside a bracket [lo, hi] with g(lo) >= 0 >= g(hi) that is updated by the
sign of every evaluated g; a Newton step leaving the open bracket is replaced by the bisection point.  Stop when the
Newton correction is <= 2 ulp(w), the bracket has collapsed to adjacent doubles, or g == 0.  This is not brentq,
TOMS748 or plain bisection (the original's families).

``bisect_reference`` is a 200-step bisection used ONLY as the accuracy reference of S4-M01.
"""
from __future__ import annotations

import math

import numpy as np
import mpmath as mp

from .common import jart, jm, USE_EXPM1
from . import device as dev

MAXIT = 100
#: residual accepted as converged [A]: below the measured float64 evaluation noise of g near the root (<= 1.4e-17 A on
#: random states, A01.1 expm1 form); the R1_node gate is |g| <= 1e-15 A.
G_TOL = 5e-18


def _I_native(V, N):
    return np.asarray(jart.current(V, N, use_expm1=USE_EXPM1), dtype=float)


def residual(V1, V2, RL, N1, N2, w):
    """g(w) [A] for arrays (broadcast), same arithmetic as circuits.node_residual: i_m = -I_J(w - V_j, N_j)."""
    w = np.asarray(w, dtype=float)
    I1 = -_I_native(w - V1, N1)
    I2 = -_I_native(w - V2, N2)
    return (I1 + I2) - w / RL


def residual_and_slope(V1, V2, RL, N1, N2, w):
    w = np.asarray(w, dtype=float)
    Vn = np.concatenate([np.atleast_1d(w - V1), np.atleast_1d(w - V2)])
    n = Vn.size // 2
    Nn = np.concatenate([np.broadcast_to(np.atleast_1d(N1), (n,)), np.broadcast_to(np.atleast_1d(N2), (n,))])
    I = -_I_native(Vn, Nn)
    dI = dev.dIJ_dV(Vn, Nn)               # d/dw of -I_J(w - V_j) is -I_J'(w - V_j)
    g = (I[:n] + I[n:]) - np.atleast_1d(w) / RL
    dg = -(dI[:n] + dI[n:]) - 1.0 / RL
    return g, dg


def solve(V1, V2, RL, x1, x2, w0=None, return_info=False):
    """Vectorised safeguarded Newton.  ``x1``, ``x2`` arrays (or scalars) of states; returns w (array) [V].

    ``w0``: optional initial guess (warm start).  Raises RuntimeError if the bracket sign test fails.
    """
    x1 = np.atleast_1d(np.asarray(x1, dtype=float))
    x2 = np.atleast_1d(np.asarray(x2, dtype=float))
    x1, x2 = np.broadcast_arrays(x1, x2)
    n = x1.size
    N1 = jart.N_of_x(x1)
    N2 = jart.N_of_x(x2)
    lo = np.full(n, min(0.0, V1, V2))
    hi = np.full(n, max(0.0, V1, V2))
    g_lo = residual(V1, V2, RL, N1, N2, lo)
    g_hi = residual(V1, V2, RL, N1, N2, hi)
    if not (np.all(g_lo >= 0.0) and np.all(g_hi <= 0.0)):
        bad = np.nonzero(~((g_lo >= 0.0) & (g_hi <= 0.0)))[0]
        raise RuntimeError(f"bracket sign test failed at {bad.size} states")
    if w0 is None:
        # secant point of the bracket as the start
        w = lo + (hi - lo) * g_lo / (g_lo - g_hi)
    else:
        w = np.clip(np.broadcast_to(np.asarray(w0, dtype=float), (n,)).copy(), lo, hi)
    done = (g_lo == 0.0) | (g_hi == 0.0)
    w = np.where(g_lo == 0.0, lo, np.where(g_hi == 0.0, hi, w))
    gw = np.where(g_lo == 0.0, 0.0, np.where(g_hi == 0.0, 0.0, np.nan))
    nit = np.zeros(n, dtype=int)
    nbis = np.zeros(n, dtype=int)
    act = ~done
    for it in range(MAXIT):
        if not act.any():
            break
        idx = np.nonzero(act)[0]
        wa = w[idx]
        g, dg = residual_and_slope(V1, V2, RL, N1[idx], N2[idx], wa)
        gw[idx] = g
        nit[idx] += 1
        # bracket update
        up = g > 0.0
        dn = g < 0.0
        lo[idx] = np.where(up, wa, lo[idx])
        hi[idx] = np.where(dn, wa, hi[idx])
        zero = g == 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            step = -g / dg
        wn = wa + step
        ulp = np.spacing(np.abs(wa))
        conv = (zero | ((dg < 0.0) & (np.abs(step) <= 2.0 * ulp)) | (np.abs(g) <= G_TOL)
                | (np.nextafter(lo[idx], np.inf) >= hi[idx]))
        bad = (~conv) & (~np.isfinite(wn) | (wn <= lo[idx]) | (wn >= hi[idx]) | ~(dg < 0.0))
        mid = 0.5 * (lo[idx] + hi[idx])
        wn = np.where(bad, mid, wn)
        nbis[idx] += bad.astype(int)
        # accept: converged entries keep wa (whose g is known); others move on
        w[idx] = np.where(conv, wa, wn)
        act[idx] = ~conv
    if act.any():
        raise RuntimeError(f"Newton node solve did not converge at {int(act.sum())} states")
    if return_info:
        return w, dict(g=gw, n_iter=nit, n_bisect=nbis, g_lo=g_lo, g_hi=g_hi)
    return w


class ScalarNode:
    """Warm-started scalar node solve for ODE right-hand sides (same algorithm as :func:`solve`)."""

    def __init__(self, V1, V2, RL):
        self.V1, self.V2, self.RL = float(V1), float(V2), float(RL)
        self.lo0 = min(0.0, V1, V2)
        self.hi0 = max(0.0, V1, V2)
        self.w_prev = None
        self.max_abs_g = 0.0
        self.n_solves = 0
        self.n_iter = 0
        self.n_bisect = 0

    def __call__(self, x1, x2):
        V1, V2, RL = self.V1, self.V2, self.RL
        N = jart.N_of_x(np.array([x1, x2], dtype=float))
        N1, N2 = N[0], N[1]
        lo, hi = self.lo0, self.hi0
        self.n_solves += 1
        # bracket ends only when needed: start from the warm guess
        if self.w_prev is None:
            g_lo = float(residual(V1, V2, RL, N1, N2, lo))
            g_hi = float(residual(V1, V2, RL, N1, N2, hi))
            if not (g_lo >= 0.0 >= g_hi):
                raise RuntimeError("bracket sign test failed")
            if g_lo == 0.0:
                return lo, 0.0
            if g_hi == 0.0:
                return hi, 0.0
            w = lo + (hi - lo) * g_lo / (g_lo - g_hi)
        else:
            w = min(max(self.w_prev, lo), hi)
        bracket_checked = self.w_prev is None
        for it in range(MAXIT):
            g, dg = residual_and_slope(V1, V2, RL, N1, N2, w)
            g = float(g[0])
            dg = float(dg[0])
            self.n_iter += 1
            if g == 0.0 or abs(g) <= G_TOL:
                break
            if g > 0.0:
                lo = w
            else:
                hi = w
            wn = w - g / dg
            if dg < 0.0 and abs(wn - w) <= 2.0 * np.spacing(abs(w)):
                break
            if not (math.isfinite(wn) and lo < wn < hi and dg < 0.0):
                if not bracket_checked:
                    g_lo = float(residual(V1, V2, RL, N1, N2, self.lo0))
                    g_hi = float(residual(V1, V2, RL, N1, N2, self.hi0))
                    if not (g_lo >= 0.0 >= g_hi):
                        raise RuntimeError("bracket sign test failed")
                    bracket_checked = True
                wn = 0.5 * (lo + hi)
                self.n_bisect += 1
                if wn == lo or wn == hi:
                    break
                w = wn
                continue
            w = wn
        else:
            raise RuntimeError("scalar Newton node solve did not converge")
        self.w_prev = w
        self.max_abs_g = max(self.max_abs_g, abs(g))
        return w, g


def bisect_reference(V1, V2, RL, x1, x2, steps=200):
    """S4-M01 accuracy reference: plain bisection on the physical bracket, up to ``steps`` halvings (stops when the
    midpoint equals an end, i.e. adjacent doubles).  Vectorised.  Returns the midpoint of the final bracket."""
    x1 = np.atleast_1d(np.asarray(x1, dtype=float))
    x2 = np.atleast_1d(np.asarray(x2, dtype=float))
    N1 = jart.N_of_x(x1)
    N2 = jart.N_of_x(x2)
    n = x1.size
    lo = np.full(n, min(0.0, V1, V2))
    hi = np.full(n, max(0.0, V1, V2))
    for k in range(steps):
        m = 0.5 * (lo + hi)
        if np.all((m == lo) | (m == hi)):
            break
        gm = residual(V1, V2, RL, N1, N2, m)
        lo = np.where(gm > 0.0, m, lo)
        hi = np.where(gm <= 0.0, m, hi)
    return 0.5 * (lo + hi), k + 1


# ---- extended-precision route (A01.2) -------------------------------------------------------------------------
def residual_mp(V1, V2, RL, x1, x2, w):
    """g(w) at >= 50 digits with the float64 N(x) as exact inputs (gate-passed jart_mpmath transcription)."""
    N1 = float(jart.N_of_x(float(x1)))
    N2 = float(jart.N_of_x(float(x2)))
    w = mp.mpf(w)
    I1 = -jm.evaluate_mp(w - mp.mpf(V1), N1)["I"]
    I2 = -jm.evaluate_mp(w - mp.mpf(V2), N2)["I"]
    return I1 + I2 - w / mp.mpf(RL)


def solve_mp(V1, V2, RL, x1, x2, w_guess, tol_digits=40):
    """Extended-precision node root by mpmath secant iteration from the float64 root (A01.2 reference)."""
    w0 = mp.mpf(w_guess)
    h = mp.mpf(10) ** -12
    return mp.findroot(lambda w: residual_mp(V1, V2, RL, x1, x2, w), (w0 - h, w0 + h), solver="secant",
                       tol=mp.mpf(10) ** (-2 * tol_digits), maxsteps=200)
