"""Variable-order (1-5), quasi-constant-step BDF integrator for the semi-explicit index-1 DAE  M y' = F(t, y),
M = diag(1, ..., 1, 0, ..., 0) (new code of unit s2a; used for claim S2-GEN-01).

Algorithm: the backward-difference (Shampine-Reichelt) form of BDF, with the classical BDF coefficients
(``kappa = 0``, i.e. pure BDF as in DASSL/IDA, not the NDF modification), step-size changes by re-interpolating the
difference array, order selection from the error estimates at orders k-1, k, k+1.  The corrector solves the FULL
system (differential and algebraic rows together) by a simplified Newton iteration with matrix ``M - c J``:

    c F(t_new, y) - M (psi + d) = 0,   d = y - y_pred,   c = h / alpha_k

so the algebraic rows impose ``F_alg(t_new, y) = 0`` at every step (no reduction to the state-space ODE).
``J`` is supplied by the caller (analytic or difference quotient; it only drives Newton's convergence).
The local error estimate ``err = d / (k + 1)`` includes every component (differential and algebraic), each scaled by
``atol_i + rtol |y_i|``.  Dense output: the interpolating polynomial of the difference array.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAX_ORDER = 5
NEWTON_MAXITER = 4
MIN_FACTOR = 0.2
MAX_FACTOR = 10.0
EPS = np.finfo(float).eps

_gamma = np.hstack((0.0, np.cumsum(1.0 / np.arange(1, MAX_ORDER + 1))))
_alpha = _gamma.copy()                                     # kappa = 0 (pure BDF)
_err_const = 1.0 / np.arange(1, MAX_ORDER + 2)


def _compute_R(order, factor):
    I = np.arange(1, order + 1)[:, None]
    J = np.arange(1, order + 1)
    Mx = np.zeros((order + 1, order + 1))
    Mx[1:, 1:] = (I - 1 - factor * J) / I
    Mx[0] = 1
    return np.cumprod(Mx, axis=0)


def _change_D(D, order, factor):
    R = _compute_R(order, factor)
    U = _compute_R(order, 1)
    RU = R.dot(U)
    D[:order + 1] = np.dot(RU.T, D[:order + 1])


def _rms(v):
    return float(np.linalg.norm(v) / math.sqrt(v.size))


@dataclass
class DaeResult:
    t: np.ndarray
    y: np.ndarray
    segments: list = field(default_factory=list)       # (t_old, t_new, h, order, D copy) for dense output
    n_steps: int = 0
    n_rejected: int = 0
    n_newton_fail: int = 0
    nfev: int = 0
    njev: int = 0
    max_alg_residual: float = 0.0

    def sol(self, tq):
        """Dense output at scalar tq (interpolant of the step containing tq)."""
        ts = self.t
        j = int(np.searchsorted(ts, tq, side="left"))
        j = min(max(j, 1), len(ts) - 1)
        t_old, t_new, h, order, D = self.segments[j - 1]
        x = (tq - (t_new - h * np.arange(order))) / (h * (1 + np.arange(order)))
        p = np.cumprod(x)
        return D[0] + np.dot(D[1:order + 1].T, p)


def integrate(F, J, t0, y0, yp0, t_end, *, n_diff: int, rtol: float, atol, first_step: float,
              max_step: float = np.inf, max_steps: int = 2_000_000, alg_res=None) -> DaeResult:
    """Integrate M y' = F(t, y) from consistent (y0, yp0) to t_end.

    ``F(t, y) -> array``, ``J(t, y) -> dF/dy``; the first ``n_diff`` components are differential, the rest algebraic.
    ``atol`` scalar or per-component.  ``alg_res(t, y)`` (optional) returns the algebraic residual used for the
    ``max_alg_residual`` bookkeeping at accepted steps.
    """
    y0 = np.asarray(y0, dtype=float)
    n = y0.size
    Mdiag = np.zeros(n)
    Mdiag[:n_diff] = 1.0
    Mm = np.diag(Mdiag)
    atol = np.full(n, atol, dtype=float) if np.ndim(atol) == 0 else np.asarray(atol, dtype=float)
    newton_tol = max(10 * EPS / rtol, min(0.03, rtol ** 0.5))
    t = float(t0)
    h_abs = float(first_step)
    order = 1
    D = np.zeros((MAX_ORDER + 3, n))
    D[0] = y0
    D[1] = np.asarray(yp0, dtype=float) * h_abs
    n_equal = 0
    res = DaeResult(t=[t], y=[y0.copy()])
    Jm = J(t, y0)
    res.njev += 1
    LU = None
    current_jac = True
    while t < t_end:
        if res.n_steps >= max_steps:
            raise RuntimeError("dae_bdf: max_steps reached")
        min_step = 10 * abs(np.nextafter(t, np.inf) - t)
        if h_abs > max_step:
            _change_D(D, order, max_step / h_abs)
            h_abs = max_step
            n_equal = 0
            LU = None
        accepted = False
        while not accepted:
            if h_abs < min_step:
                raise RuntimeError(f"dae_bdf: step size too small at t={t}")
            t_new = t + h_abs
            if t_new > t_end:
                t_new = t_end
                _change_D(D, order, (t_new - t) / h_abs)
                n_equal = 0
                LU = None
            h = t_new - t
            h_abs = h
            y_pred = np.sum(D[:order + 1], axis=0)
            scale = atol + rtol * np.abs(y_pred)
            psi = np.dot(D[1:order + 1].T, _gamma[1:order + 1]) / _alpha[order]
            c = h / _alpha[order]
            converged = False
            while not converged:
                if LU is None:
                    A = Mm - c * Jm
                    LU = np.linalg.inv(A)
                y = y_pred.copy()
                d = np.zeros(n)
                dy_old = None
                converged = False
                for k in range(NEWTON_MAXITER):
                    f = np.asarray(F(t_new, y), dtype=float)
                    res.nfev += 1
                    if not np.all(np.isfinite(f)):
                        break
                    dy = LU.dot(c * f - Mm.dot(psi + d))
                    dn = _rms(dy / scale)
                    rate = None if dy_old is None else dn / dy_old
                    if rate is not None and (rate >= 1 or rate ** (NEWTON_MAXITER - k) / (1 - rate) * dn > newton_tol):
                        break
                    y = y + dy
                    d = d + dy
                    if dn == 0 or (rate is not None and rate / (1 - rate) * dn < newton_tol):
                        converged = True
                        break
                    dy_old = dn
                n_iter = k + 1
                if not converged:
                    if current_jac:
                        break
                    Jm = J(t_new, y_pred)
                    res.njev += 1
                    LU = None
                    current_jac = True
            if not converged:
                res.n_newton_fail += 1
                factor = 0.5
                h_abs *= factor
                _change_D(D, order, factor)
                n_equal = 0
                LU = None
                continue
            safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter)
            scale = atol + rtol * np.abs(y)
            err = _err_const[order] * d
            en = _rms(err / scale)
            if en > 1:
                res.n_rejected += 1
                factor = max(MIN_FACTOR, safety * en ** (-1 / (order + 1)))
                h_abs *= factor
                _change_D(D, order, factor)
                n_equal = 0
            else:
                accepted = True
        res.n_steps += 1
        n_equal += 1
        t_old = t
        t = t_new
        current_jac = False
        D[order + 2] = d - D[order + 1]
        D[order + 1] = d
        for i in reversed(range(order + 1)):
            D[i] += D[i + 1]
        res.t.append(t)
        res.y.append(y.copy())
        res.segments.append((t_old, t, h, order, D[:order + 1].copy()))
        if alg_res is not None:
            res.max_alg_residual = max(res.max_alg_residual, float(np.max(np.abs(alg_res(t, y)))))
        if n_equal < order + 1:
            continue
        em = _rms(_err_const[order - 1] * D[order] / scale) if order > 1 else np.inf
        ep = _rms(_err_const[order + 1] * D[order + 2] / scale) if order < MAX_ORDER else np.inf
        norms = np.array([em, en, ep])
        with np.errstate(divide="ignore"):
            factors = norms ** (-1 / np.arange(order, order + 3))
        delta = int(np.argmax(factors)) - 1
        order += delta
        factor = min(MAX_FACTOR, safety * float(np.max(factors)))
        h_abs *= factor
        _change_D(D, order, factor)
        n_equal = 0
        LU = None
    res.t = np.array(res.t)
    res.y = np.array(res.y)
    return res
