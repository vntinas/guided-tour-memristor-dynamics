"""Integration and time-of-flight drivers of unit s3 (claims_section03.md section 6, blind families R-A, R-B, R-C, R-F).

Route (i), physical time: ``scipy.integrate.solve_ivp`` with Radau (rtol 1e-12, atol 1e-14) and DOP853 (rtol 1e-13,
atol 1e-15), one solve per piecewise-constant segment (restart at every source/gate edge), right-hand side on the EXACT
circuit rate ``core.g`` (KCL solved at every call, residual monitored).  Every segment integrates the INCREMENT
``z = x - x_start`` (``z' = g(x_start + z)``, ``z(0) = 0``) so that small increments are resolved relative to themselves
(no subtraction of absolute states); the endpoint is ``x_start + z``.

Route (ii), time of flight: composite Gauss-Legendre (16 nodes per panel, panel count doubled until two successive
estimates agree to 1e-12 relative) of ``1/g`` on the exact rate, and a bracketed Ridders root (``scipy.optimize.ridder``,
xtol 1e-15) of ``T(y) - T(x) - tau``.

None of the original families (PCHIP surrogate, QUADPACK ``quad``, ``brentq`` endpoint, LSODA) is used.  The primary
gate driver ``partii_models.t1r_transients`` is not imported.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import ridder

from . import core
from partii_models import jart

#: Declared integrator settings (R-A, R-E): method, rtol, atol.
RADAU = dict(method="Radau", rtol=1e-12, atol=1e-14)
DOP853 = dict(method="DOP853", rtol=1e-13, atol=1e-15)
INTEGRATORS = {"Radau": RADAU, "DOP853": DOP853}
#: tol/10 reruns (scipy clips DOP853 rtol below 100*eps = 2.22e-14 to that value; recorded in metadata)
RADAU_TOL10 = dict(method="Radau", rtol=1e-13, atol=1e-15)
DOP853_TOL10 = dict(method="DOP853", rtol=1e-14, atol=1e-16)
#: settings for increment-type claims (S3-009 local increments, S3-023 reads, S3-007 flow differences): relative
#: control on z only
TINY_ATOL = 1e-30
#: Absolute tolerance of the eta component of the variational system (amendment 2 of the declarations): g' carries a
#: float64 noise of a few 1e-12 relative to its individual terms f_x and f_v dv/dx (5-point stencil of f), which cancel
#: near the rate maximum; with rtol 1e-13 on eta that noise collapsed the DOP853 step size (measured: up to 2e5 RHS
#: calls for one 5-us state).  atol 1e-10 on eta (eta = O(0.1 .. 10)) keeps eta to ~1e-10 relative, 1e5 below the
#: 1e-5 map-derivative gate.  The z component keeps the declared pair.
VAR_ATOL_ETA = 1e-10
#: Absolute tolerances of the S3-008 remainder variables (w, e) for the same reason (amendment 2): g itself carries a
#: float64 noise of up to ~5e-12 relative (noise_floor.json), which DOP853's error estimate sees on w' = g - g0; the
#: smallest remainders are R1 ~ 4e-9 and |R2| ~ 3e-8 at tau = 5e-10 s, so these give <= 3e-6 relative on every
#: remainder (the slope test needs ~1e-3).  Checked by a rerun with both tolerances divided by 10.
REM_ATOL = (1e-15, 1e-13)

#: Gauss-Legendre rule (R-A: >= 16 nodes per panel)
GL_N = 16
_GL_X, _GL_W = np.polynomial.legendre.leggauss(GL_N)
GL_REL = 1e-12
#: Amendment 3 of the declarations: maximum step of every fixed-duration segment = duration/16 (prevents trial steps
#: across the whole segment whose intermediate stages leave [0, 1]; measured at x0 = 0.148: a stage at x = -0.648), and
#: trial stages outside [0, 1] return NaN so that solve_ivp rejects the step (counted; accepted states never leave
#: [0, 1]).  A guard activation at an in-domain state is NOT caught and still stops the run.
MAX_STEP_FRACTION = 1.0 / 16.0
RIDDERS_XTOL = 1e-15
RIDDERS_RTOL = 4.0 * np.finfo(float).eps


@dataclass
class Monitor:
    """Accumulates per-run statistics over every right-hand-side call (KCL residual, voltages, guards)."""
    n_calls: int = 0
    max_abs_R: float = 0.0
    n_R_ge_bound: int = 0
    vm_min: float = math.inf
    vm_max: float = -math.inf
    x_min: float = math.inf
    x_max: float = -math.inf
    max_newton_iter: int = 0
    n_trial_rejected: int = 0
    guard: jart.GuardLog = field(default_factory=jart.GuardLog)

    def record(self, op) -> None:
        R = np.abs(np.atleast_1d(op.R))
        vm = np.atleast_1d(op.vm)
        x = np.atleast_1d(op.x)
        self.n_calls += int(R.size)
        self.max_abs_R = max(self.max_abs_R, float(R.max()))
        self.n_R_ge_bound += int(np.sum(~(R < core.KCL_BOUND_A)))
        self.vm_min = min(self.vm_min, float(vm.min()))
        self.vm_max = max(self.vm_max, float(vm.max()))
        self.x_min = min(self.x_min, float(x.min()))
        self.x_max = max(self.x_max, float(x.max()))
        self.max_newton_iter = max(self.max_newton_iter, int(np.max(op.n_iter)))

    def merge(self, other: "Monitor") -> None:
        self.n_calls += other.n_calls
        self.max_abs_R = max(self.max_abs_R, other.max_abs_R)
        self.n_R_ge_bound += other.n_R_ge_bound
        self.vm_min = min(self.vm_min, other.vm_min)
        self.vm_max = max(self.vm_max, other.vm_max)
        self.x_min = min(self.x_min, other.x_min)
        self.x_max = max(self.x_max, other.x_max)
        self.max_newton_iter = max(self.max_newton_iter, other.max_newton_iter)
        self.n_trial_rejected += other.n_trial_rejected
        g = self.guard
        o = other.guard
        g.n_eval += o.n_eval
        g.gamma_abs_max = max(g.gamma_abs_max, o.gamma_abs_max)
        g.T_min = min(g.T_min, o.T_min)
        g.T_max = max(g.T_max, o.T_max)
        g.V_min = min(g.V_min, o.V_min)
        g.V_max = max(g.V_max, o.V_max)

    def as_dict(self) -> dict:
        return dict(n_rhs_calls=self.n_calls, max_abs_kcl_residual_A=self.max_abs_R,
                    kcl_bound_A=core.KCL_BOUND_A, n_calls_residual_not_below_bound=self.n_R_ge_bound,
                    kcl_bound_met_at_every_call=bool(self.n_R_ge_bound == 0),
                    vm_min_V=self.vm_min, vm_max_V=self.vm_max, x_min=self.x_min, x_max=self.x_max,
                    max_newton_iterations=self.max_newton_iter, n_trial_stages_outside_0_1=self.n_trial_rejected,
                    jart_guard=self.guard.as_dict())


# ---------------------------------------------------------------------------------------------
# Route (i): physical-time segments in the increment variable
# ---------------------------------------------------------------------------------------------
def _outside(x: float, mon: Monitor | None) -> bool:
    if 0.0 <= x <= 1.0:
        return False
    if mon is not None:
        mon.n_trial_rejected += 1
    return True


def _rhs_factory(U: float, Vg: float, x0: float, mon: Monitor | None, scale: float = 1.0):
    def rhs(t, z):
        if _outside(x0 + z[0], mon):
            return [math.nan]
        gv, op = core.g(U, Vg, x0 + z[0], log=None if mon is None else mon.guard)
        if mon is not None:
            mon.record(op)
        return [float(gv) * scale]
    return rhs


@dataclass
class SegmentResult:
    x_end: float
    z_end: float
    nfev: int
    njev: int
    nsteps: int
    status: int
    wall_s: float
    sol: object = None


def integrate_segment(U: float, Vg: float, x0: float, tau: float, *, integ: str = "DOP853",
                      opts: dict | None = None, mon: Monitor | None = None, dense: bool = False,
                      atol: float | None = None) -> SegmentResult:
    """Integrate ``z' = g_(U,Vg)(x0 + z)`` on ``[0, tau]`` from ``z = 0`` (one segment, fresh solver start)."""
    o = dict(INTEGRATORS[integ] if opts is None else opts)
    if atol is not None:
        o["atol"] = atol
    o.setdefault("max_step", tau * MAX_STEP_FRACTION)
    t0 = time.perf_counter()
    sol = solve_ivp(_rhs_factory(U, Vg, x0, mon), (0.0, tau), [0.0], dense_output=dense, **o)
    if sol.status != 0:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    z = float(sol.y[0, -1])
    return SegmentResult(x_end=x0 + z, z_end=z, nfev=int(sol.nfev), njev=int(sol.njev), nsteps=int(sol.t.size - 1),
                         status=int(sol.status), wall_s=time.perf_counter() - t0, sol=sol if dense else None)


def flow_map(U: float, Vg: float, x0: float, tau: float, *, integ: str = "DOP853", opts: dict | None = None,
             mon: Monitor | None = None) -> float:
    """Endpoint ``Phi^tau_(U,Vg)(x0)`` by route (i)."""
    return integrate_segment(U, Vg, x0, tau, integ=integ, opts=opts, mon=mon).x_end


def integrate_variational(U: float, Vg: float, x0: float, tau: float, *, integ: str = "DOP853",
                          opts: dict | None = None, mon: Monitor | None = None):
    """Variational system (R-B): ``z' = g(x0 + z)``, ``eta' = g'(x0 + z) eta``, ``z(0) = 0``, ``eta(0) = 1``.

    ``g'`` is the implicit derivative of ``core.g_and_gprime`` (analytic I_v, I_x, T_d; 5-point stencil f_v, f_x).
    Returns ``(Phi, eta(tau), nfev)``.
    """
    o = dict(INTEGRATORS[integ] if opts is None else opts)
    o["atol"] = [o["atol"], VAR_ATOL_ETA]
    o.setdefault("max_step", tau * MAX_STEP_FRACTION)

    def rhs(t, y):
        if _outside(x0 + y[0], mon):
            return [math.nan, math.nan]
        gv, gp, op = core.g_and_gprime(U, Vg, x0 + y[0])
        if mon is not None:
            mon.record(op)
        return [float(gv), float(gp) * y[1]]
    sol = solve_ivp(rhs, (0.0, tau), [0.0, 1.0], **o)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return x0 + float(sol.y[0, -1]), float(sol.y[1, -1]), int(sol.nfev)


def integrate_remainders(U: float, Vg: float, x0: float, tau: float, g0: float, gp0: float, *,
                         integ: str = "DOP853", rtol: float = 1e-13):
    """S3-008 remainders as integrated variables (no cancellation by subtraction):

    ``w' = g(x0 + z) - g0`` with ``z = w + t g0`` gives ``R1 = w(tau) = Phi - x0 - tau g(x0)``;
    ``e' = g'(x) eta - g'(x0)`` with ``eta = 1 + t g'(x0) + e`` gives ``R2 = e(tau) = Phi' - 1 - tau g'(x0)``.
    """
    def rhs(t, y):
        w, e = y
        x = x0 + w + t * g0
        if _outside(x, None):
            return [math.nan, math.nan]
        gv, gp, _ = core.g_and_gprime(U, Vg, x)
        eta = 1.0 + t * gp0 + e
        return [float(gv) - g0, float(gp) * eta - gp0]
    sol = solve_ivp(rhs, (0.0, tau), [0.0, 0.0], method=integ, rtol=rtol, atol=list(REM_ATOL),
                    max_step=tau * MAX_STEP_FRACTION)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return float(sol.y[0, -1]), float(sol.y[1, -1]), int(sol.nfev)


def integrate_to_level(U: float, Vg: float, x0: float, x_stop: float, *, integ: str = "DOP853",
                       opts: dict | None = None, mon: Monitor | None = None, t_max: float = 1.0):
    """Physical-time integration from ``x0`` with a terminal event ``x = x_stop`` and dense output (clock route (i))."""
    o = dict(INTEGRATORS[integ] if opts is None else opts)

    def ev(t, z):
        return x0 + z[0] - x_stop
    ev.terminal = True
    ev.direction = 1.0 if x_stop > x0 else -1.0
    sol = solve_ivp(_rhs_factory(U, Vg, x0, mon), (0.0, t_max), [0.0], dense_output=True, events=ev, **o)
    if sol.status != 1:
        raise RuntimeError(f"level {x_stop} not reached: {sol.message}")
    return sol


def arrival_times_from_dense(sol, x0: float, levels) -> np.ndarray:
    """Times at which the dense output of a monotone run first reaches each level (Ridders on the dense interpolant).

    The bracket is taken from the dense-output values at the step times (for Radau the collocation polynomial need not
    reproduce the stored step value to the last bit, so brackets are formed from the interpolant itself)."""
    ts = sol.t
    zd = np.array([float(sol.sol(t)[0]) for t in ts])
    out = np.empty(len(levels))
    for k, lev in enumerate(levels):
        zl = lev - x0

        def F(t):
            return float(sol.sol(t)[0]) - zl
        i = int(np.argmax(zd >= zl)) if np.any(zd >= zl) else ts.size - 1
        i = max(i, 1)
        a, b = ts[i - 1], ts[i]
        fa, fb = F(a), F(b)
        if fa == 0.0:
            out[k] = a
            continue
        if fb == 0.0:
            out[k] = b
            continue
        if fa * fb > 0:
            raise RuntimeError(f"level {lev} not bracketed in dense step [{a}, {b}]")
        out[k] = ridder(F, a, b, xtol=1e-30, rtol=RIDDERS_RTOL, maxiter=200)
    return out


def integrate_scaled_clock_to_level(U: float, Vg: float, x0: float, x_stop: float, *, integ: str = "DOP853",
                                    rtol: float = 1e-12, atol: float = 1e-14, mon: Monitor | None = None,
                                    theta_max: float = 10.0):
    """R-F route 1: ``dz/dtheta = g(x0 + z)/g(x0)``, terminal event ``x0 + z = x_stop``; returns ``t_b = theta_b/g(x0)``."""
    g0 = float(core.g(U, Vg, x0)[0])

    def ev(t, z):
        return x0 + z[0] - x_stop
    ev.terminal = True
    ev.direction = 1.0
    sol = solve_ivp(_rhs_factory(U, Vg, x0, mon, scale=1.0 / g0), (0.0, theta_max), [0.0], events=ev,
                    method=integ, rtol=rtol, atol=atol)
    if sol.status != 1:
        raise RuntimeError(f"scaled clock: level not reached ({sol.message})")
    theta_b = float(sol.t_events[0][0])
    return theta_b / g0, theta_b, g0, int(sol.nfev)


# ---------------------------------------------------------------------------------------------
# Route (ii): composite Gauss-Legendre time of flight + Ridders
# ---------------------------------------------------------------------------------------------
def region_breaks(U: float, Vg: float, a: float, b: float, n_scan: int = 65) -> list:
    """States in (a, b) where the channel changes region (forward channel: d*(x) = V_g - V_th, the C1 kink of g).

    Located by a vectorised scan and Ridders roots of d*(x) - (V_g - V_th) (amendment 5).  The reverse branch (U < 0)
    is always triode for V_g > V_th, and U = 0 has no channel current, so no break is returned there."""
    if U <= 0.0 or a == b:
        return []
    lo, hi = (a, b) if a < b else (b, a)
    xs = np.linspace(lo, hi, n_scan)
    level = Vg - core.VTH
    s = np.asarray(core.solve_kcl(U, Vg, xs).d, dtype=float) - level
    out = []
    for i in np.nonzero(np.sign(s[:-1]) * np.sign(s[1:]) < 0)[0]:
        out.append(float(ridder(lambda x: float(core.solve_kcl(U, Vg, x).d) - level, xs[i], xs[i + 1], xtol=1e-15,
                                rtol=RIDDERS_RTOL, maxiter=200)))
    return out if a < b else out[::-1]


def _gl_piece(U, Vg, a, b, panels, mon):
    if a == b:
        return 0.0
    edges = np.linspace(a, b, panels + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half = 0.5 * (edges[1:] - edges[:-1])
    nodes = (mid[:, None] + half[:, None] * _GL_X[None, :]).reshape(-1)
    gv, op = core.g(U, Vg, nodes, log=None if mon is None else mon.guard)
    if mon is not None:
        mon.record(op)
    vals = 1.0 / np.asarray(gv, dtype=float).reshape(panels, GL_N)
    return float(np.sum(half * (vals @ _GL_W)))


def gl_fixed(U: float, Vg: float, a: float, b: float, panels: int, mon: Monitor | None = None,
             breaks: list | None = None) -> float:
    """Composite 16-node Gauss-Legendre of ``1/g`` on ``[a, b]`` (signed), ``panels`` equal panels on each piece between
    the channel-region breaks (computed if not given)."""
    if a == b:
        return 0.0
    br = region_breaks(U, Vg, a, b) if breaks is None else [x for x in breaks if min(a, b) < x < max(a, b)]
    pts = [a] + br + [b]
    return float(sum(_gl_piece(U, Vg, p, q, panels, mon) for p, q in zip(pts[:-1], pts[1:])))


#: Noise-stall acceptance of the panel doubling (amendment 4 of the declarations): the integrand 1/g carries the float64
#: noise of g (up to ~5e-12 relative, largest where g is small), so successive doubling differences plateau; a
#: difference that did not halve, at P >= 8 and below GL_STALL_REL |Q|, is accepted as the noise floor (flagged).
GL_STALL_REL = 1e-11
#: Amendment 5: the time-of-flight bracket is capped to [0, 0.65] (the working interval's upper edge; the 2001-point
#: scans on [0.04, 0.65] are guard-clean): an uncapped doubling reached x ~ 0.7-0.8, where the series drop exceeds the
#: device voltage and the T >= T0 guard fires.  Every Section 3 endpoint lies below 0.4.
GL_X_CAP = 0.65
GL_X_FLOOR = 0.0
GL_STATS = dict(n_calls=0, n_stalled=0, max_stalled_rel_diff=0.0)


def gl_adaptive(U: float, Vg: float, a: float, b: float, rel: float = GL_REL, p0: int = 1, p_max: int = 4096,
                mon: Monitor | None = None, info: dict | None = None):
    """Panel doubling until ``|Q_P - Q_{P/2}| <= rel |Q_P|`` (or a noise stall, see GL_STALL_REL); returns
    ``(Q, P, |Q_P - Q_{P/2}|)``.  ``info`` (optional dict) receives ``stalled`` and the list of differences."""
    GL_STATS["n_calls"] += 1
    br = region_breaks(U, Vg, a, b)
    if br:
        GL_STATS["n_split"] = GL_STATS.get("n_split", 0) + 1
    P = p0
    q_prev = gl_fixed(U, Vg, a, b, P, mon, breaks=br)
    diffs = []
    while True:
        P *= 2
        q = gl_fixed(U, Vg, a, b, P, mon, breaks=br)
        err = abs(q - q_prev)
        diffs.append(err)
        stalled = (P >= 8 and len(diffs) >= 2 and err > 0.5 * diffs[-2] and err <= GL_STALL_REL * abs(q))
        if err <= rel * abs(q) or stalled:
            if stalled and not err <= rel * abs(q):
                GL_STATS["n_stalled"] += 1
                GL_STATS["max_stalled_rel_diff"] = max(GL_STATS["max_stalled_rel_diff"], err / abs(q))
            else:
                stalled = False
            if info is not None:
                info.update(stalled=stalled, diffs=diffs, panels=P, breaks=br)
            return q, P, err
        if P >= p_max:
            raise RuntimeError(f"GL did not converge on [{a},{b}] with {P} panels (diffs {diffs[-4:]})")
        q_prev = q


def endpoint_tof(U: float, Vg: float, x0: float, tau: float, *, rel: float = GL_REL,
                 mon: Monitor | None = None) -> dict:
    """Route (ii): ``y`` with ``int_x0^y ds/g = tau`` (Ridders, xtol 1e-15) on a bracket grown by doubling.

    The panel count is fixed (twice the count that converges on the final bracket) for every Ridders evaluation, so that
    ``F(y)`` is a smooth function of ``y``; the root is then re-checked with the adaptive rule.
    """
    g0 = float(core.g(U, Vg, x0)[0])
    sgn = 1.0 if g0 > 0 else -1.0
    w = max(2.0 * abs(g0) * tau, 1e-12)
    while True:
        hi = x0 + sgn * w
        capped = False
        if hi > GL_X_CAP:                       # amendment 5: never integrate beyond the working-interval edge
            hi, capped = GL_X_CAP, True
        elif hi < GL_X_FLOOR:
            hi, capped = GL_X_FLOOR, True
        q, _, _ = gl_adaptive(U, Vg, x0, hi, rel=1e-9, mon=mon)          # bracket test only
        if q >= tau * (1.0 + 1e-6):
            break
        if capped:
            raise RuntimeError(f"time-of-flight endpoint beyond [{GL_X_FLOOR}, {GL_X_CAP}] (x0={x0}, tau={tau})")
        w *= 2.0
    _, P, _ = gl_adaptive(U, Vg, x0, hi, rel=rel, mon=mon)                # panel count on the final bracket
    Pf = 2 * P

    def F(y):
        return gl_fixed(U, Vg, x0, y, Pf, mon) - tau
    lo_b, hi_b = (x0, hi) if sgn > 0 else (hi, x0)
    y = ridder(F, lo_b, hi_b, xtol=RIDDERS_XTOL, rtol=RIDDERS_RTOL, maxiter=200)
    inf = {}
    q_chk, P_chk, err_chk = gl_adaptive(U, Vg, x0, y, rel=rel, mon=mon, info=inf)
    return dict(x_end=float(y), panels_fixed=Pf, tof_check_s=q_chk, tof_check_rel_err=abs(q_chk / tau - 1.0),
                gl_panels_check=P_chk, gl_doubling_diff=err_chk, gl_check_stalled=inf.get("stalled"), g0=g0)
