"""Operating points of the Section 2 cells: Newton with analytic dI/dv and a Chandrupatla safeguard (new driver).

Family (inventory 1.1.1 cell, claims_section02.md 7.3): "Newton with analytic dI/dv (and dT/dd) in the device-voltage
variable with an Illinois/Chandrupatla safeguard; not bisection/Brent/TOMS748 on d".

Unknown: the device voltage ``s = v_m`` on ``[min(0,U), max(0,U)]``.  Residual (node current balance, A)::

    R(s) = i_m(s, x) - h(U - s),     dR/ds = di_m/dv(s, x) + h'(U - s) > 0

with ``h(d) = d/R_s`` (series resistor) or ``h(d) = T(V_g, d)`` (1T1R channel, mosfet.py).  ``i_m`` comes from the
gate-passed ``jart.current`` with ``use_expm1=True`` (A01.1, explicit), ``di_m/dv`` from :mod:`devderiv` (analytic),
``T`` and ``dT/dd`` from the gate-passed ``mosfet.channel_current`` / ``mosfet.channel_slope``.

Algorithm (vectorised over states x):
1. exact endpoint roots are returned as they are (the ideal selector in cutoff gives ``v_m = 0`` bitwise);
2. without a warm start: Chandrupatla (``scipy.optimize.elementwise.find_root``) on the bracket to ``xatol = 1e-11``;
   with a warm start: Newton directly;
3. Newton polish (analytic slope) with bracket maintenance; a Newton iterate that leaves the bracket, or a
   non-positive slope, sends that element back to Chandrupatla on its current bracket;
4. the iterate with the smallest ``|R|`` is returned (float64 noise floor of ``R`` is a few 1e-18 A).
The state rate is the gate-passed ``jart.f(v_m, x, oor='legacy_zero', use_expm1=True)`` (A01.1, A01.5 explicit).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import elementwise

from . import common
from .common import USE_EXPM1, OOR
from .devderiv import im_and_slope, im_and_slope_scalar
from partii_models import jart, mosfet


@dataclass(frozen=True)
class Circuit:
    """Section 2 cell: 'iso' (v_m = U), 'R' (series resistor R_s), 'T' (1T1R: V_g, K, V_th)."""
    kind: str
    U: float = common.U_WRITE
    Rs: float = common.RS_NOM
    vg: float = common.VG_NOM
    K: float = common.K0
    vth: float = common.VTH

    def label(self) -> str:
        if self.kind == "iso":
            return f"iso_U{self.U:g}"
        if self.kind == "R":
            return f"R_U{self.U:g}_Rs{self.Rs:.10g}"
        return f"T_U{self.U:g}_Vg{self.vg:.10g}_K{self.K:.10g}"

    def h(self, d):
        if self.kind == "R":
            return np.asarray(d, dtype=float) / self.Rs
        return np.asarray(mosfet.channel_current(self.vg, d, self.K, self.vth), dtype=float)

    def hp(self, d):
        if self.kind == "R":
            return np.full_like(np.asarray(d, dtype=float), 1.0 / self.Rs)
        return np.asarray(mosfet.channel_slope(self.vg, d, self.K, self.vth), dtype=float)

    def as_dict(self) -> dict:
        return dict(kind=self.kind, U=self.U, Rs=self.Rs if self.kind == "R" else None,
                    vg=self.vg if self.kind == "T" else None, K=self.K if self.kind == "T" else None,
                    vth=self.vth if self.kind == "T" else None)


@dataclass
class OpStats:
    n_solves: int = 0
    n_points: int = 0
    n_chandrupatla_points: int = 0
    n_newton_iter: int = 0
    max_abs_residual_A: float = 0.0
    vm_min: float = math.inf
    vm_max: float = -math.inf
    x_min_eval: float = math.inf
    x_max_eval: float = -math.inf
    n_x_outside_01: int = 0
    guard: jart.GuardLog = field(default_factory=jart.GuardLog)

    def as_dict(self) -> dict:
        return dict(n_solves=self.n_solves, n_points=self.n_points, n_chandrupatla_points=self.n_chandrupatla_points,
                    n_newton_iter=self.n_newton_iter, max_abs_kcl_residual_A=self.max_abs_residual_A,
                    vm_min_V=self.vm_min, vm_max_V=self.vm_max, x_min_evaluated=self.x_min_eval,
                    x_max_evaluated=self.x_max_eval, n_trial_states_outside_0_1=self.n_x_outside_01,
                    jart_guard=self.guard.as_dict())


def _residual(c: Circuit, s, x):
    i, iv = im_and_slope(s, x, use_expm1=USE_EXPM1)
    d = c.U - s
    return i - c.h(d), iv + c.hp(d), i, d


def _chandrupatla(c: Circuit, x, lo, hi, xatol=1e-11):
    def fun(s, xx):
        return im_and_slope(s, xx, use_expm1=USE_EXPM1)[0] - c.h(c.U - s)
    res = elementwise.find_root(fun, (lo, hi), args=(x,), tolerances=dict(xatol=xatol, xrtol=0.0, fatol=0.0, frtol=0.0))
    s = np.asarray(res.x, dtype=float)
    blo, bhi = (np.asarray(b, dtype=float) for b in res.bracket)
    return s, np.minimum(blo, bhi), np.maximum(blo, bhi)


def solve_op(c: Circuit, x, s0=None, *, max_newton: int = 8, stats: OpStats | None = None) -> dict:
    """Operating points of circuit ``c`` at states ``x`` (array).  Returns a dict of arrays."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    n = x.size
    if c.kind == "iso":
        vm = np.full(n, float(c.U))
        i = -np.asarray(jart.current(-vm, jart.N_of_x(x), use_expm1=USE_EXPM1), dtype=float)
        return dict(vm=vm, d=np.zeros(n), I=i, R=np.zeros(n), n_newton=0, n_chand=0)
    U = float(c.U)
    if U == 0.0:
        return dict(vm=np.zeros(n), d=np.zeros(n), I=np.zeros(n), R=np.zeros(n), n_newton=0, n_chand=0)
    lo = np.full(n, min(0.0, U))
    hi = np.full(n, max(0.0, U))
    R_lo = _residual(c, lo, x)[0]
    R_hi = _residual(c, hi, x)[0]
    if np.any(R_lo > 0.0) or np.any(R_hi < 0.0):
        raise RuntimeError("operating point not bracketed")
    done = (R_lo == 0.0) | (R_hi == 0.0)
    s = np.where(R_lo == 0.0, lo, np.where(R_hi == 0.0, hi, 0.5 * (lo + hi)))
    live = ~done
    n_chand = 0
    if s0 is not None:
        s0 = np.broadcast_to(np.asarray(s0, dtype=float), (n,))
        ok = live & (s0 > lo) & (s0 < hi)
        s = np.where(ok, s0, s)
        need = live & ~ok
    else:
        need = live.copy()
    if need.any():
        sc, bl, bh = _chandrupatla(c, x[need], lo[need], hi[need])
        s[need], lo[need], hi[need] = sc, bl, bh
        n_chand += int(need.sum())
    best_s = s.copy()
    best_R = np.full(n, np.inf)
    best_R[done] = 0.0
    n_newton = 0
    retried = np.zeros(n, dtype=bool)
    act = live.copy()
    step_tol = 2e-14 * max(1.0, abs(U))
    for it in range(max_newton):
        if not act.any():
            break
        idx = np.nonzero(act)[0]
        R, dR, _, _ = _residual(c, s[idx], x[idx])
        n_newton += 1
        better = np.abs(R) < best_R[idx]
        best_R[idx[better]] = np.abs(R[better])
        best_s[idx[better]] = s[idx[better]]
        zero = R == 0.0
        neg = R < 0.0
        pos = R > 0.0
        lo[idx[neg]] = s[idx[neg]]
        hi[idx[pos]] = s[idx[pos]]
        pos_slope = dR > 0.0
        step = np.where(pos_slope, R / np.where(pos_slope, dR, 1.0), np.nan)
        s_new = s[idx] - step
        conv = zero | (np.abs(step) <= step_tol)
        ok = np.isfinite(s_new) & (s_new > lo[idx]) & (s_new < hi[idx])
        move = ok & ~conv
        s[idx[move]] = s_new[move]
        act[idx[conv]] = False
        bad = ~ok & ~conv
        if bad.any():
            jb = idx[bad & ~retried[idx]]          # first failure: Chandrupatla on the current bracket, then Newton
            if jb.size:
                sc, bl, bh = _chandrupatla(c, x[jb], lo[jb], hi[jb])
                s[jb], lo[jb], hi[jb] = sc, bl, bh
                n_chand += jb.size
                retried[jb] = True
            jstop = idx[bad & retried[idx]]
            jstop = np.setdiff1d(jstop, jb)         # second failure: bracket at float resolution, keep the best point
            act[jstop] = False
    s = best_s
    R, dR, i, d = _residual(c, s, x)
    if stats is not None:
        stats.n_solves += 1
        stats.n_points += n
        stats.n_chandrupatla_points += n_chand
        stats.n_newton_iter += n_newton
        stats.max_abs_residual_A = max(stats.max_abs_residual_A, float(np.max(np.abs(R))))
        stats.vm_min = min(stats.vm_min, float(np.min(s)))
        stats.vm_max = max(stats.vm_max, float(np.max(s)))
    return dict(vm=s, d=d, I=i, R=R, dRds=dR, n_newton=n_newton, n_chand=n_chand)


def solve_op_scalar(c: Circuit, x: float, s0: float, *, max_newton: int = 8,
                    stats: OpStats | None = None) -> dict | None:
    """Warm-started scalar Newton (analytic slope) for the BDF right-hand side.

    Returns ``None`` when the Newton iterate leaves the bracket or does not converge, so that the caller falls back to
    the vectorised Chandrupatla-safeguarded :func:`solve_op`.  Same residual and same functions as :func:`solve_op`.
    """
    U = float(c.U)
    if c.kind == "iso" or U <= 0.0:
        return None
    lo, hi = 0.0, U
    h_sc = (lambda d: d / c.Rs) if c.kind == "R" else (lambda d: mosfet.channel_current_scalar(c.vg, d, c.K, c.vth))
    hp_sc = (lambda d: 1.0 / c.Rs) if c.kind == "R" else (lambda d: float(mosfet.channel_slope(c.vg, d, c.K, c.vth)))
    if h_sc(U) == 0.0:                       # R(0) = i_m(0) - h(U) = -h(U): exact endpoint root (ideal cutoff)
        return None
    if not (lo < s0 < hi):
        return None
    s = float(s0)
    best = (math.inf, s)
    step_tol = 2e-14 * max(1.0, U)
    n_it = 0
    conv = False
    for n_it in range(1, max_newton + 1):
        i, iv = im_and_slope_scalar(s, x, use_expm1=USE_EXPM1)
        d = U - s
        R = i - h_sc(d)
        dR = iv + hp_sc(d)
        if abs(R) < best[0]:
            best = (abs(R), s)
        if R == 0.0:
            conv = True
            break
        if R < 0.0:
            lo = s
        else:
            hi = s
        if not (dR > 0.0):
            return None
        step = R / dR
        if abs(step) <= step_tol:
            conv = True
            break
        s_new = s - step
        if not (lo < s_new < hi):
            return None
        s = s_new
    if not conv:
        return None
    s = best[1]
    i, iv = im_and_slope_scalar(s, x, use_expm1=USE_EXPM1)
    d = U - s
    R = i - h_sc(d)
    if stats is not None:
        stats.n_solves += 1
        stats.n_points += 1
        stats.n_newton_iter += n_it
        stats.max_abs_residual_A = max(stats.max_abs_residual_A, abs(R))
        stats.vm_min = min(stats.vm_min, s)
        stats.vm_max = max(stats.vm_max, s)
    return dict(vm=np.array([s]), d=np.array([d]), I=np.array([i]), R=np.array([R]), dRds=np.array([iv + hp_sc(d)]),
                n_newton=n_it, n_chand=0)


def rate(vm, x, *, log: jart.GuardLog | None = None):
    """State rate f(v_m, x) [1/s], gate-passed jart.f with A01.1 / A01.5 explicit; -0.0 returned as +0.0."""
    return np.asarray(jart.f(vm, x, oor=OOR, use_expm1=USE_EXPM1, log=log), dtype=float) + 0.0


def profile(c: Circuit, x, *, stats: OpStats | None = None) -> dict:
    """Operating points and reduced-flow rates F(x) on a state grid (vectorised)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    op = solve_op(c, x, stats=stats)
    log = stats.guard if stats is not None else None
    if stats is not None:
        stats.x_min_eval = min(stats.x_min_eval, float(x.min()))
        stats.x_max_eval = max(stats.x_max_eval, float(x.max()))
        stats.n_x_outside_01 += int(np.sum((x < 0.0) | (x > 1.0)))
        if c.kind == "iso":
            stats.vm_min = min(stats.vm_min, float(c.U))
            stats.vm_max = max(stats.vm_max, float(c.U))
    op["F"] = rate(op["vm"], x, log=log)
    op["x"] = x
    return op


class ScalarFlow:
    """Scalar reduced flow x -> F(x) for the BDF drivers, with warm-started Newton and run statistics."""

    def __init__(self, c: Circuit, stats: OpStats | None = None):
        self.c = c
        self.stats = stats if stats is not None else OpStats()
        self.s_prev = None
        self.n_calls = 0

    def op(self, x: float) -> dict:
        r = None
        if self.s_prev is not None:
            r = solve_op_scalar(self.c, x, self.s_prev, stats=self.stats)
        if r is None:
            r = solve_op(self.c, np.array([x]), stats=self.stats)
        if self.c.kind != "iso":
            self.s_prev = float(r["vm"][0])
        return r

    def __call__(self, x: float) -> float:
        self.n_calls += 1
        x = float(x)
        st = self.stats
        st.x_min_eval = min(st.x_min_eval, x)
        st.x_max_eval = max(st.x_max_eval, x)
        if x < 0.0 or x > 1.0:
            st.n_x_outside_01 += 1
        if self.c.kind == "iso":
            vm = float(self.c.U)
            st.vm_min = min(st.vm_min, vm)
            st.vm_max = max(st.vm_max, vm)
        else:
            vm = float(self.op(x)["vm"][0])
        return float(rate(vm, x, log=st.guard))
