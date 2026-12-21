"""IMPLY trajectories of unit s4imp (IM-IMPLY, R2 (a), R3, R6).

* Integrator: scipy ``solve_ivp`` DOP853 (explicit Runge-Kutta 8(5,3)) in s = ln t, dx/ds = t f(x), from a first-order
  start x(t0) = x0 + t0 f(x0) at t0 = 1e-15 s, dense output on.  Not Radau / LSODA / RK45 (the original's families).
* Node: the warm-started safeguarded Newton of :mod:`node` inside every right-hand side.
* Events: the solver's own event mechanism (R3 BLIND) on state levels and on node-derived quantities (v_P = 0, v_Q = 0.6,
  voltage-screen margins, local-rate margin).
* Cross-check: path parametrisation with q = x_Q (strictly increasing): dt/dq = 1/f_Q, dx_P/dq = f_P/f_Q, integrated by
  DOP853 in q and stopped exactly at each target level (no root finding: t(q*) is a solution value).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.integrate import solve_ivp

from .common import jart, V_P, V_Q, T_MAX, T0_START, V_LIMITS, RATE_LIMIT
from . import device as dev
from . import node as nd

RTOL = 1e-12       # production (rtol 1e-11 under-resolved one 35 kOhm case by 3.4e-7, see self_checks)
ATOL = 1e-15
X_OOR_LO = math.log(1.0 - 1e-4) / jart.LN_RANGE          # legacy-zero region in x (A01.5)
X_OOR_HI = 1.0 + math.log(1.0 + 1e-4) / jart.LN_RANGE


class ImplySystem:
    """Reduced two-state IMPLY ODE dx_j/dt = f(V_j - w(x), x_j) (EQ-IMP-3) with the Newton node."""

    def __init__(self, R, V1=V_P, V2=V_Q):
        self.R = float(R)
        self.V1, self.V2 = float(V1), float(V2)
        self.node = nd.ScalarNode(V1, V2, R)
        self.glog = jart.GuardLog()
        self.nrhs = 0
        self.n_elec = 0
        self._key = None
        self._val = None
        self.max_excursion = 0.0
        self.n_oor = 0
        self.n_guard_trial_rejects = 0

    def electrical(self, y):
        key = (float(y[0]), float(y[1]))
        if key == self._key:
            return self._val
        self.n_elec += 1
        w, g = self.node(key[0], key[1])
        v = np.array([self.V1 - w, self.V2 - w])
        x = np.array(key)
        try:
            f = dev.f_port(v, x, log=self.glog)
        except jart.JartGuardError:
            # A Runge-Kutta TRIAL stage outside the physical domain (|gamma| >= 0.9999): return a non-finite rate so
            # that the error estimate rejects the step (scipy then shrinks h).  Accepted and sampled states are always
            # re-evaluated with the guards asserted (electrical_vec), so a real violation would still raise there.
            self.n_guard_trial_rejects += 1
            f = np.array([np.nan, np.nan])
            self._key = None
            return (w, v, f)
        ex = max(0.0, -min(key), max(key) - 1.0)
        self.max_excursion = max(self.max_excursion, ex)
        if (min(key) < X_OOR_LO) or (max(key) > X_OOR_HI):
            self.n_oor += 1
        self._key = key
        self._val = (w, v, f)
        return self._val

    def rates(self, y):
        self.nrhs += 1
        return self.electrical(y)[2]

    def counters(self):
        return dict(nfev_rhs=self.nrhs, n_node_solves=self.node.n_solves, n_newton_iter=self.node.n_iter,
                    n_newton_bisect=self.node.n_bisect, max_abs_kcl_residual_rhs_A=self.node.max_abs_g,
                    max_state_excursion_beyond_01=self.max_excursion, n_states_in_legacy_zero_region=self.n_oor,
                    n_guard_trial_stage_rejections=self.n_guard_trial_rejects,
                    guards=self.glog.as_dict())


def make_events(sysm: ImplySystem, levels_Q: dict, levels_P: dict, skip=()):
    """Event functions in (s, y).  Returns (list of functions, list of names).  ``skip``: node-derived events left out."""
    funcs, names = [], []
    for nm, lv in levels_Q.items():
        def fq(s, y, lv=lv):
            return y[1] - lv
        funcs.append(fq)
        names.append("xQ:" + nm)
    for nm, lv in levels_P.items():
        def fp(s, y, lv=lv):
            return y[0] - lv
        funcs.append(fp)
        names.append("xP:" + nm)

    def e_vP0(s, y):
        return sysm.electrical(y)[1][0]

    def e_vQ06(s, y):
        return sysm.electrical(y)[1][1] - 0.6

    def e_vhi(s, y):
        v = sysm.electrical(y)[1]
        return V_LIMITS[1] - max(v[0], v[1])

    def e_vlo(s, y):
        v = sysm.electrical(y)[1]
        return min(v[0], v[1]) - V_LIMITS[0]

    def e_rate(s, y):
        f = sysm.electrical(y)[2]
        return RATE_LIMIT - max(abs(f[0]), abs(f[1]))

    for fn, nm in ((e_vP0, "vP=0"), (e_vQ06, "vQ=0.6"), (e_vhi, "vmax=1.1"), (e_vlo, "vmin=-1.2"),
                   (e_rate, "maxf=1e8")):
        if nm in skip:
            continue
        funcs.append(fn)
        names.append(nm)
    return funcs, names


def integrate(R, x0, levels_Q=None, levels_P=None, t_end=T_MAX, t0=T0_START, rtol=RTOL, atol=ATOL,
              with_events=True, restart_at_kink=True):
    """Integrate one IMPLY operation from x(0) = x0 to t_end.  Returns dict with the OdeSolution (in s = ln t)."""
    sysm = ImplySystem(R)
    x0 = np.asarray(x0, dtype=float)
    f0 = sysm.rates(x0)
    w0, v0, _ = sysm.electrical(x0)
    y0 = x0 + t0 * f0                                     # first-order start on [0, t0]
    levels_Q = levels_Q or {}
    levels_P = levels_P or {}
    for nm, lv in list(levels_Q.items()):
        if (x0[1] - lv) * (y0[1] - lv) < 0.0:
            raise RuntimeError(f"Q level {nm} crossed inside the first-order start")
    for nm, lv in list(levels_P.items()):
        if (x0[0] - lv) * (y0[0] - lv) < 0.0:
            raise RuntimeError(f"P level {nm} crossed inside the first-order start")
    def fun(s, y):
        return math.exp(s) * sysm.rates(y)

    def run(sa, sb, ya, lq, lp, terminal=None, skip=(), first_step=None):
        if with_events:
            evf, evn = make_events(sysm, lq, lp, skip=skip)
            if terminal is not None and terminal in evn:
                evf[evn.index(terminal)].terminal = True
        else:
            evf, evn = [], []
        kw = {} if first_step is None else dict(first_step=first_step)
        sol = solve_ivp(fun, (sa, sb), ya, method="DOP853", rtol=rtol, atol=atol, dense_output=True,
                        events=evf or None, **kw)
        if sol.status not in (0, 1):
            raise RuntimeError(f"DOP853 failed: {sol.message}")
        return sol, evn

    wt = time.perf_counter()
    s0, s1 = math.log(t0), math.log(t_end)
    # Segment 1 stops at the zero-P-voltage crossing x_Q = x_Q* (terminal state event): there the conduction law of P
    # switches branch, so the right-hand side has a derivative discontinuity; segment 2 restarts from the event state
    # (event-located restart, R8).  Without a crossing segment 1 runs to t_end.
    term = "xQ:xQstar" if (with_events and "xQstar" in levels_Q and restart_at_kink) else None
    sol1, evn1 = run(s0, s1, y0, levels_Q, levels_P, terminal=term)
    segs = [sol1]
    evlists = [(evn1, sol1)]
    restart = None
    if sol1.status == 1:
        k = evn1.index(term)
        s_e = float(sol1.t_events[k][-1])
        y_e = np.asarray(sol1.y_events[k][-1], dtype=float)
        lq2 = {a: b for a, b in levels_Q.items() if a != "xQstar"}
        # v_P = 0 and x_Q = x_Q* coincide with the restart point (their event functions are ~0 there), so segment 2
        # leaves both out; segment 1 has located both roots.
        # first step of segment 2: half the smallest of the last two accepted steps of segment 1 (the automatic
        # initial-step heuristic can take a trial stage far into the fast Q transition that follows the crossing)
        hs = np.diff(sol1.t)
        hs = hs[hs > 0]
        h2 = 0.5 * float(np.min(hs[-3:-1] if hs.size >= 3 else hs)) if hs.size else None
        h2 = min(h2, 0.5 * (s1 - s_e)) if h2 else None
        sol2, evn2 = run(s_e, s1, y_e, lq2, levels_P, skip=("vP=0",), first_step=h2)
        if sol2.status != 0:
            raise RuntimeError(f"DOP853 segment 2 failed: {sol2.message}")
        segs.append(sol2)
        evlists.append((evn2, sol2))
        restart = dict(t_restart_s=math.exp(s_e), state=y_e.tolist(), first_step_s_units=h2)
    wall = time.perf_counter() - wt
    ev = {}
    for evn, sol in evlists:
        for nm, te, ye in zip(evn, sol.t_events or [], sol.y_events or []):
            d = ev.setdefault(nm, dict(t=[], y=[]))
            for s_, yy in zip(te, ye):
                tt = float(math.exp(s_))
                if nm == term and restart is not None and sol is not sol1:
                    continue
                if d["t"] and abs(tt - d["t"][-1]) <= 1e-12 * tt:      # duplicate root at the restart point
                    continue
                d["t"].append(tt)
                d["y"].append([float(a) for a in yy])
    t_acc = np.exp(np.concatenate([segs[0].t] + [sg.t[1:] for sg in segs[1:]]))
    y_acc = np.hstack([segs[0].y] + [sg.y[:, 1:] for sg in segs[1:]])
    t_acc[0] = t0
    t_acc[-1] = t_end
    psol = PiecewiseSol([(float(sg.t[0]), float(sg.t[-1]), sg.sol) for sg in segs])
    return dict(sol=psol, s0=s0, s1=s1, t0=t0, t_end=t_end, x0=x0.tolist(),
                y_start=y0.tolist(), f0=f0.tolist(), w0=float(w0), v0=v0.tolist(), t_acc=t_acc, y_acc=y_acc,
                events=ev, n_steps=int(t_acc.size - 1), nfev_solver=int(sum(sg.nfev for sg in segs)), wall_s=wall,
                rtol=rtol, atol=atol, counters=sysm.counters(), restart=restart, n_segments=len(segs))


class PiecewiseSol:
    """Dense output made of consecutive DOP853 segments in s = ln t (picklable)."""

    def __init__(self, segs):
        self.segs = segs

    def __call__(self, s):
        s = np.atleast_1d(np.asarray(s, dtype=float))
        out = np.empty((2, s.size))
        done = np.zeros(s.size, dtype=bool)
        for i, (a, b, sol) in enumerate(self.segs):
            last = i == len(self.segs) - 1
            m = (~done) & (s >= a) & ((s <= b) if last else (s < b))
            if i == 0:
                m |= (~done) & (s < a)
            if m.any():
                out[:, m] = sol(s[m]).reshape(2, -1)
                done |= m
        if not done.all():
            a, b, sol = self.segs[-1]
            out[:, ~done] = sol(s[~done]).reshape(2, -1)
        return out


def states_at(res, tau):
    """States x(tau) for an array of durations: x0 at 0, first-order start on (0, t0), dense output in ln t beyond."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    out = np.empty((2, tau.size))
    x0 = np.asarray(res["x0"])
    f0 = np.asarray(res["f0"])
    t0 = res["t0"]
    a = tau <= 0.0
    b = (tau > 0.0) & (tau < t0)
    c = tau >= t0
    out[:, a] = x0[:, None]
    out[:, b] = x0[:, None] + tau[b][None, :] * f0[:, None]
    if c.any():
        s = np.log(tau[c])
        s = np.clip(s, res["s0"], res["s1"])
        out[:, c] = res["sol"](s)
    return out


def electrical_vec(R, xP, xQ, w0=None):
    """Vectorised node + device quantities at arrays of states: w, v, I, f, gamma, raw T for P and Q, KCL residual."""
    xP = np.atleast_1d(np.asarray(xP, dtype=float))
    xQ = np.atleast_1d(np.asarray(xQ, dtype=float))
    w, info = nd.solve(V_P, V_Q, R, xP, xQ, w0=w0, return_info=True)
    vP = V_P - w
    vQ = V_Q - w
    evP = dev.evaluate_port(vP, xP)
    evQ = dev.evaluate_port(vQ, xQ)
    # Part II port: I = -I_J(native), f from dNdt of the evaluation
    IP = -evP.I
    IQ = -evQ.I
    fP = dev.f_port(vP, xP)
    fQ = dev.f_port(vQ, xQ)
    return dict(w=w, g=info["g"], vP=vP, vQ=vQ, IP=IP, IQ=IQ, fP=fP, fQ=fQ, gP=evP.gamma, gQ=evQ.gamma,
                TP=evP.T, TQ=evQ.T)


def path_parametrised(R, x0, q_targets, rtol=1e-12, atol_t=1e-24, atol_x=1e-16):
    """IM-IMPLY cross-check: integrate (t, x_P) against q = x_Q from x_Q(0) and stop exactly at each target level.

    Returns {target: dict(t, x_P)} for every target reached before f_Q vanishes; raises if f_Q <= 0 (the
    parametrisation would be invalid).  DOP853 in q.
    """
    sysm = ImplySystem(R)
    xP0, xQ0 = float(x0[0]), float(x0[1])

    def fun(q, z):
        f = sysm.rates((z[1], q))
        fP, fQ = float(f[0]), float(f[1])
        if not fQ > 0.0:
            raise RuntimeError(f"f_Q = {fQ} <= 0 at x_Q = {q}")
        return [1.0 / fQ, fP / fQ]

    out = {}
    q_prev, z = xQ0, [0.0, xP0]
    wt = time.perf_counter()
    nfev = 0
    for qt in sorted(q_targets):
        if qt <= q_prev:
            continue
        sol = solve_ivp(fun, (q_prev, qt), z, method="DOP853", rtol=rtol, atol=[atol_t, atol_x])
        if sol.status != 0:
            raise RuntimeError(f"path-parametrised integration failed: {sol.message}")
        nfev += int(sol.nfev)
        z = [float(sol.y[0, -1]), float(sol.y[1, -1])]
        q_prev = qt
        out[repr(float(qt))] = dict(q=float(qt), t=z[0], x_P=z[1])
    return dict(points=out, nfev=nfev, wall_s=time.perf_counter() - wt, rtol=rtol, atol=[atol_t, atol_x],
                counters=sysm.counters())


def golden_max(fun, a, b, n_iter=60):
    """Golden-section refinement of a local maximum of a scalar function on [a, b] (no derivative)."""
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = fun(c), fun(d)
    for _ in range(n_iter):
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = fun(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = fun(d)
        if abs(b - a) <= 1e-15 * max(1.0, abs(a)):
            break
    return (c, fc) if fc >= fd else (d, fd)
