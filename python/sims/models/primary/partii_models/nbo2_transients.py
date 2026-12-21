"""Time integration and long-time diagnostics for the NbO2 loaded cell and coupled pair.

Implements, for GATE-NBO2 (inventory.md §2.5), the numerical requirements of
``newspec_section06.md`` ([S6]) on top of the device/circuit equations in ``nbo2.py``
(``model_nbo2.md`` [M] §5.2-§5.3):

* Form A event-resolved integration [M §7.3; S6 §5.1]: terminal event T_j - T_C = 0 with
  direction +1 on the insulating and -1 on the metallic branch; branch flip at the event, plus
  any other node with |T - T_C| < 1e-6 K whose slope points into the other branch; restart from
  the event state; abort if the restart time does not advance or after 20000 switches; after
  every segment, sign(T_j - T_C) is asserted against the stored branch at all accepted points
  (tolerance 1e-6 K).
* Forms B, C: smooth integration with non-terminal level-crossing events T_j = T_C [S6 §5.1].
* Solver: scipy.integrate.solve_ivp, method Radau, analytic Jacobian, dense output [S6 §5.1],
  production tolerances of [S6 §5.2] (rtol 1e-9, atol 1e-10 V and 1e-6 K, max_step 2 ns).
  Internal scaling tau = t/1e-7 s, theta = T/1000 K [S6 §3.8]; all outputs are SI.
  (In scaled time SciPy's event root tolerance, 4*eps absolute in the integration variable,
  meets the [S6 §5.1] requirement of <= 1e-12 time units.)
* Diagnostics: E_T / E_V events, lags and the locking diagnostic LD [S6 §5.6]; regime tests of
  E6.06 (equilibrium / latch_hot / transient_oscillation / cycle with C1-C6); Floquet multiplier
  from variational equations with saltation [S6 §3.7], the planar closed form (Liouville) and a
  finite-difference return map; balance identities [S6 §3.8]; run checks [S6 §5.3].
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np
from scipy.integrate import quad_vec, solve_ivp

from . import nbo2 as nb

T_SCALE = 1000.0      # K per unit of theta  [S6 §3.8]
TIME_UNIT = 1e-7      # s per unit of tau    [S6 §3.8]
BRANCH_TOL_K = 1e-6   # branch / sign consistency and simultaneous-switch tolerance [M §7.3; S6 §5.1]
SAME_TIME_TAU = 1e-9  # "fired at the stop time" tolerance in scaled time [M §7.3 item 3]
MAX_SWITCHES = 20000  # [M §7.3 item 3; S6 §5.1]
GRAZING_FRACTION = 1e-6  # |f-_T| < 1e-6*jump is grazing [S6 §3.7]


# --------------------------------------------------------------------------------------------
# Tolerances
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Tolerances:
    """solve_ivp tolerances in SI terms (converted to scaled variables internally)."""

    rtol: float = 1e-9          # [S6 §5.2]
    atol_V: float = 1e-10       # V      [S6 §5.2]
    atol_T: float = 1e-6        # K      [S6 §5.2] (scaled 1e-9)
    max_step_s: float = 2e-9    # s      [S6 §5.2]

    def divided(self, k: float) -> "Tolerances":
        """rtol and both atols divided by k; max_step unchanged (gate rule: 'tolerances / 10')."""
        return replace(self, rtol=self.rtol / k, atol_V=self.atol_V / k, atol_T=self.atol_T / k)

    def as_dict(self) -> dict:
        return {"rtol": self.rtol, "atol_V": self.atol_V, "atol_T_K": self.atol_T,
                "atol_theta_scaled": self.atol_T / T_SCALE, "max_step_s": self.max_step_s}


PRODUCTION = Tolerances()
#: end of the rtol ladder of [S6 §5.2] (1e-11), atol scaled by the same factor 100.
LADDER_TIGHT = PRODUCTION.divided(100.0)


def _event(fun: Callable, terminal: bool, direction: float) -> Callable:
    fun.terminal = terminal
    fun.direction = direction
    return fun


# --------------------------------------------------------------------------------------------
# Trajectory container
# --------------------------------------------------------------------------------------------
@dataclass
class Segment:
    sol: object               # scipy OdeSolution in (tau, scaled y)
    tau0: float
    tau1: float
    metallic: tuple           # Form A branch per node during the segment (None for B, C)
    tau_acc: np.ndarray       # accepted step times (tau)
    y_acc: np.ndarray         # accepted states (scaled), shape (2n, N)


@dataclass
class Trajectory:
    net: nb.Network
    segments: list
    events: dict              # name -> list (per node) of lists of (t_s, x_SI)
    switches: list            # dicts: t_s, node, direction (+1 ins->met, -1 met->ins), f_minus, f_plus, grazing
    stats: dict
    tol: Tolerances
    t_start: float
    t_end: float
    wall_s: float
    scale: np.ndarray = field(repr=False, default=None)

    # -- evaluation -------------------------------------------------------------------------
    def _seg_index(self, t_s: float) -> int:
        tau = t_s / TIME_UNIT
        starts = self._starts
        k = int(np.searchsorted(starts, tau, side="right") - 1)
        return min(max(k, 0), len(self.segments) - 1)

    def __post_init__(self):
        self._starts = np.array([s.tau0 for s in self.segments])

    def x(self, t_s: float) -> np.ndarray:
        """SI state at time t_s from the dense output of the segment containing t_s."""
        seg = self.segments[self._seg_index(t_s)]
        return seg.sol(t_s / TIME_UNIT) * self.scale

    def metallic_at(self, t_s: float) -> tuple:
        return self.segments[self._seg_index(t_s)].metallic

    @property
    def x_end(self) -> np.ndarray:
        return self.segments[-1].y_acc[:, -1] * self.scale

    def accepted(self):
        """All accepted points (t_s, x_SI) concatenated over segments (segment end points repeated)."""
        t = np.concatenate([s.tau_acc for s in self.segments]) * TIME_UNIT
        x = np.concatenate([s.y_acc for s in self.segments], axis=1) * self.scale[:, None]
        return t, x

    def event_times(self, name: str, node: int = 0) -> np.ndarray:
        return np.array([e[0] for e in self.events[name][node]])

    def event_states(self, name: str, node: int = 0) -> np.ndarray:
        n2 = 2 * self.net.n
        return np.array([e[1] for e in self.events[name][node]]).reshape(-1, n2)

    def step_times_between(self, t_a: float, t_b: float) -> np.ndarray:
        t, _ = self.accepted()
        bounds = np.array([s.tau0 for s in self.segments] + [self.segments[-1].tau1]) * TIME_UNIT
        pts = np.union1d(t, bounds)
        return pts[(pts > t_a) & (pts < t_b)]


# --------------------------------------------------------------------------------------------
# Integrator  [M §7.3; S6 §5.1-§5.2]
# --------------------------------------------------------------------------------------------
def integrate(net: nb.Network, x0, t_end: float, tol: Tolerances = PRODUCTION, *,
              t_start: float = 0.0, metallic0: Optional[tuple] = None, V_star: Optional[float] = None,
              extrema: bool = True, stop_after_ETup: Optional[int] = None, event_delay_s: float = 0.0,
              max_switches: int = MAX_SWITCHES) -> Trajectory:
    """Integrate the n-node network from x0 = [V_1..V_n, T_1..T_n] (SI) over [t_start, t_end] s.

    Form A: event-resolved per [M §7.3]; initial branch metallic iff T_j(0) > T_C unless
    ``metallic0`` is given (used only for starts on the section T = T_C).
    Forms B, C: E_T up/down crossings recorded as non-terminal events.
    ``V_star``: also record E_V events (V_j crossing V_star upward) [S6 §5.6].
    ``stop_after_ETup``: stop at the k-th upward T_C crossing of node 0 (return maps).
    ``event_delay_s``: Forms B/C only, integrate the first ``event_delay_s`` without T_C events
    (a start exactly on T = T_C would otherwise register a spurious crossing at t_start).
    """
    t_wall = time.perf_counter()
    p, n, form = net.p, net.n, net.form
    if form != "A" and stop_after_ETup not in (None, 1):
        raise NotImplementedError("Forms B/C: only stop_after_ETup=1 is supported")
    scale = np.r_[np.ones(n), np.full(n, T_SCALE)]
    atol = np.r_[np.full(n, tol.atol_V), np.full(n, tol.atol_T / T_SCALE)]
    x0 = np.asarray(x0, dtype=float)
    if form == "A":
        metallic = tuple(bool(x0[n + j] > p.TC) for j in range(n)) if metallic0 is None else tuple(bool(m) for m in metallic0)
    else:
        metallic = (None,) * n
    tau, tau_end = t_start / TIME_UNIT, t_end / TIME_UNIT
    y = x0 / scale
    names_nodes = ["ETup", "ETdown", "Vmax", "Vmin", "Tmax", "Tmin", "EVup"]
    events = {k: [[] for _ in range(n)] for k in names_nodes}
    switches: list = []
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "n_steps": 0, "n_segments": 0}
    segments: list = []
    jump = nb.formA_jump(p)
    n_up0 = 0
    delay_until = (t_start + event_delay_s) / TIME_UNIT if (form != "A" and event_delay_s > 0) else None

    while True:
        m = metallic
        cache = {"tau": None, "y": None, "f": None}

        def f_scaled(tt, yy, m=m, cache=cache):
            if cache["tau"] == tt and cache["y"] is not None and np.array_equal(cache["y"], yy):
                return cache["f"].copy()
            out = TIME_UNIT * net.rhs(yy * scale, m) / scale
            cache["tau"], cache["y"], cache["f"] = tt, yy.copy(), out
            return out.copy()

        def j_scaled(tt, yy, m=m):
            return TIME_UNIT * net.jac(yy * scale, m) * scale[None, :] / scale[:, None]

        ev_funcs, ev_names = [], []
        in_delay = delay_until is not None and tau < delay_until
        seg_end = min(tau_end, delay_until) if in_delay else tau_end
        for j in range(n):
            gT = (lambda tt, yy, j=j: yy[n + j] * T_SCALE - p.TC)
            if form == "A":
                ev_funcs.append(_event(gT, True, -1.0 if m[j] else 1.0))
                ev_names.append(("switch", j))
            elif not in_delay:
                term_up = stop_after_ETup is not None and j == 0
                ev_funcs.append(_event(lambda tt, yy, j=j: yy[n + j] * T_SCALE - p.TC, term_up, 1.0))
                ev_names.append(("ETup", j))
                ev_funcs.append(_event(lambda tt, yy, j=j: yy[n + j] * T_SCALE - p.TC, False, -1.0))
                ev_names.append(("ETdown", j))
            if extrema:
                for nm, idx, d in (("Vmax", j, -1.0), ("Vmin", j, 1.0), ("Tmax", n + j, -1.0), ("Tmin", n + j, 1.0)):
                    ev_funcs.append(_event(lambda tt, yy, idx=idx: f_scaled(tt, yy)[idx], False, d))
                    ev_names.append((nm, j))
            if V_star is not None:
                ev_funcs.append(_event(lambda tt, yy, j=j: yy[j] - V_star, False, 1.0))
                ev_names.append(("EVup", j))

        res = solve_ivp(f_scaled, (tau, seg_end), y, method="Radau", jac=j_scaled, rtol=tol.rtol, atol=atol,
                        max_step=tol.max_step_s / TIME_UNIT, events=ev_funcs or None, dense_output=True)
        if res.status == -1:
            raise RuntimeError(f"solve_ivp failed: {res.message}")
        for k in ("nfev", "njev", "nlu"):
            stats[k] += int(getattr(res, k))
        stats["n_steps"] += len(res.t) - 1
        stats["n_segments"] += 1
        seg = Segment(res.sol, tau, float(res.t[-1]), m, res.t.copy(), res.y.copy())
        segments.append(seg)

        # branch / sign consistency at every accepted point [S6 §5.1]
        if form == "A":
            for j in range(n):
                Tj = res.y[n + j] * T_SCALE
                if m[j] and np.any(Tj < p.TC - BRANCH_TOL_K):
                    raise AssertionError(f"node {j}: metallic branch but T < T_C - 1e-6 K at an accepted point")
                if (not m[j]) and np.any(Tj > p.TC + BRANCH_TOL_K):
                    raise AssertionError(f"node {j}: insulating branch but T > T_C + 1e-6 K at an accepted point")
        if np.any(res.y[n:] * T_SCALE <= 0.0):
            raise AssertionError("T <= 0 K reached (Eqs. (4), (5), (22) require T > 0)")

        # record events
        fired_switch = []
        stop_now = False
        for (nm, j), te, ye in zip(ev_names, res.t_events or [], res.y_events or []):
            for tt, yy in zip(te, ye):
                xs = yy * scale
                if nm == "switch":
                    if res.status == 1 and abs(tt - res.t[-1]) <= SAME_TIME_TAU:
                        fired_switch.append(j)
                    continue  # switches are recorded below, at the restart
                events[nm][j].append((tt * TIME_UNIT, xs))
                if nm == "ETup" and j == 0 and stop_after_ETup is not None:
                    n_up0 += 1
                    if n_up0 >= stop_after_ETup and res.status == 1:
                        stop_now = True

        if form == "A" and res.status == 1:
            tau_ev, y_ev = float(res.t[-1]), res.y[:, -1].copy()
            if not tau_ev > tau:
                raise RuntimeError("Form A restart time did not advance [M §7.3 item 3]")
            x_ev = y_ev * scale
            flips = set(fired_switch)
            for j in range(n):
                if j in flips:
                    continue
                if abs(x_ev[n + j] - p.TC) < BRANCH_TOL_K:
                    s = net.node_dTdt(x_ev, j, m[j])
                    if (not m[j] and s > 0) or (m[j] and s < 0):
                        flips.add(j)
            if not flips:
                raise RuntimeError("terminal event without any branch switch [M §7.3 item 3]")
            new_m = list(m)
            for j in sorted(flips):
                f_minus = net.node_dTdt(x_ev, j, m[j])
                f_plus = net.node_dTdt(x_ev, j, not m[j])
                direction = -1 if m[j] else +1
                sw = {"t_s": tau_ev * TIME_UNIT, "node": j, "direction": direction, "f_minus_K_per_s": f_minus,
                      "f_plus_K_per_s": f_plus, "grazing": bool(abs(f_minus) < GRAZING_FRACTION * jump),
                      "V_V": float(x_ev[j]), "T_K": float(x_ev[n + j])}
                switches.append(sw)
                events["ETup" if direction > 0 else "ETdown"][j].append((tau_ev * TIME_UNIT, x_ev.copy()))
                new_m[j] = not m[j]
                if direction > 0 and j == 0 and stop_after_ETup is not None:
                    n_up0 += 1
                    if n_up0 >= stop_after_ETup:
                        stop_now = True
            if len(switches) > max_switches:
                raise RuntimeError(f"more than {max_switches} switches [M §7.3 item 3]")
            metallic = tuple(new_m)
            tau, y = tau_ev, y_ev
            if stop_now:
                break
            continue

        if stop_now:
            break
        if in_delay and res.status == 0 and res.t[-1] < tau_end:
            tau, y = float(res.t[-1]), res.y[:, -1].copy()
            if abs(y[n] * T_SCALE - p.TC) < 1.0:
                raise RuntimeError("event delay too short: node 0 still within 1 K of T_C")
            continue
        break

    traj = Trajectory(net=net, segments=segments, events=events, switches=switches, stats=stats, tol=tol,
                      t_start=t_start, t_end=float(segments[-1].tau1 * TIME_UNIT),
                      wall_s=time.perf_counter() - t_wall, scale=scale)
    return traj


# --------------------------------------------------------------------------------------------
# Run checks  [S6 §5.3; M §6]
# --------------------------------------------------------------------------------------------
def run_checks(traj: Trajectory) -> dict:
    """KCL residual, transport-fit domain (|v| <= 1.5 V, 275 <= T <= 2000 K [S6 §5.3]) and the
    probe gate min T >= T_amb - 1e-6 K [M §6], over accepted and event states."""
    net, p, n = traj.net, traj.net.p, traj.net.n
    _, x = traj.accepted()
    ev = [e[1] for name in traj.events for node in traj.events[name] for e in node]
    if ev:
        x = np.concatenate([x, np.array(ev).T], axis=1)
    V, T = x[:n], x[n:]
    v = nb.electrode_split(V, T, p)[0]
    g_ = nb.G(T, p)
    I = nb.device_current(V, T, p)
    kcl = float(np.max(np.abs(I - g_ * (V - p.Re * I))))
    out = {
        "kcl_residual_max_A": kcl, "kcl_pass_lt_1e-12_A": kcl < 1e-12,
        "max_abs_core_v_V": float(np.max(np.abs(v))), "min_T_K": float(np.min(T)), "max_T_K": float(np.max(T)),
        "max_V_V": float(np.max(V)), "min_V_V": float(np.min(V)),
    }
    out["domain_respected_S6_5_3"] = bool(out["max_abs_core_v_V"] <= 1.5 and out["min_T_K"] >= 275.0 and out["max_T_K"] <= 2000.0)
    out["probe_gate_min_T_ge_Tamb_minus_1e-6"] = bool(out["min_T_K"] >= p.Tamb - 1e-6)
    return out


# --------------------------------------------------------------------------------------------
# Quadrature along a trajectory
# --------------------------------------------------------------------------------------------
def quad_along(traj: Trajectory, integrand: Callable, t_a: float, t_b: float, extra_points=(),
               epsrel: float = 1e-12) -> np.ndarray:
    """Integral over [t_a, t_b] (s) of integrand(x_SI, metallic) -> vector, along the dense output.
    scipy.integrate.quad_vec with breakpoints at every accepted step, segment boundary and the
    supplied extra points (T_C crossings)."""
    pts = np.union1d(traj.step_times_between(t_a, t_b), np.asarray(list(extra_points), dtype=float))
    pts = pts[(pts > t_a) & (pts < t_b)]
    # integrate in tau to keep the variable O(1)
    def f(tau):
        t_s = tau * TIME_UNIT
        k = traj._seg_index(t_s)
        seg = traj.segments[k]
        return np.atleast_1d(integrand(seg.sol(tau) * traj.scale, seg.metallic))
    val, err = quad_vec(f, t_a / TIME_UNIT, t_b / TIME_UNIT, points=list(pts / TIME_UNIT), epsabs=0.0,
                        epsrel=epsrel, norm="max", limit=max(10000, 4 * len(pts) + 100))
    return np.asarray(val) * TIME_UNIT


def balance_identities_cell(traj: Trajectory, t_a: float, t_b: float) -> dict:
    """Balance identities over one period [S6 §3.8] for the single cell:
    electrical  int Vin*(Vin - V)/R_L = int (Vin - V)^2/R_L + int I^2*R_e + int I*v,
    thermal     int I*v = int (T - T_amb)/R_th(T)."""
    net, p = traj.net, traj.net.p
    cell, form = net.cell, net.form

    def integrand(x, met):
        V, T = x[0], x[1]
        v, I = nb.electrode_split(V, T, p)
        return np.array([cell.Vin * (cell.Vin - V) / cell.RL, (cell.Vin - V) ** 2 / cell.RL, I * I * p.Re, I * v,
                         (T - p.Tamb) / float(nb.Rth(T, form, p, met[0]))])

    tc = np.r_[traj.event_times("ETup"), traj.event_times("ETdown")]
    E = quad_along(traj, integrand, t_a, t_b, extra_points=tc)
    src, rl, re_, core, cool = (float(e) for e in E)
    return {
        "E_source_J": src, "E_RL_J": rl, "E_Re_J": re_, "E_core_J": core, "E_cooling_J": cool,
        "electrical_rel_residual": abs(src - (rl + re_ + core)) / abs(src),
        "thermal_rel_residual": abs(core - cool) / abs(core),
    }


# --------------------------------------------------------------------------------------------
# Cycle statistics (single cell)  [S6 §5.6, E6.06]
# --------------------------------------------------------------------------------------------
def _extremes_in(traj: Trajectory, t_a: float, t_b: float, node: int = 0) -> dict:
    """V and T extremes of node over [t_a, t_b] from the extremum events, the window end states
    included."""
    n = traj.net.n
    xa, xb = traj.x(t_a), traj.x(t_b)
    def pick(name, idx, fn):
        vals = [e[1][idx] for e in traj.events[name][node] if t_a <= e[0] <= t_b]
        vals += [xa[idx], xb[idx]]
        return float(fn(vals))
    return {"V_max_V": pick("Vmax", node, max), "V_min_V": pick("Vmin", node, min),
            "T_max_K": pick("Tmax", n + node, max), "T_min_K": pick("Tmin", n + node, min)}


def cycle_stats(traj: Trajectory, node: int = 0, n_window: int = 20) -> dict:
    """Periods from E_T (T_C upward crossings) [S6 §5.6]; window W = last 20 cycles in the second
    half of the run; last complete cycle (t_a, t_b); extremes per half of W (C3) and over the last
    cycle; V* = midpoint of min/max V over the last 10 cycles."""
    t_up = traj.event_times("ETup", node)
    t_half = traj.t_start + 0.5 * (traj.t_end - traj.t_start)
    out = {"n_ET_up": int(len(t_up)), "t_half_s": t_half}
    if len(t_up) < 3:
        out["oscillating"] = False
        return out
    periods = np.diff(t_up)
    starts = t_up[:-1]
    second = starts >= t_half
    out["n_cycles_second_half"] = int(np.sum(second))
    out["oscillating"] = True
    if np.sum(second) < 2:
        out["window_ok"] = False
        return out
    k_last = len(periods)
    k0 = max(k_last - n_window, int(np.argmax(second)))
    Wp = periods[k0:k_last]
    out["window_ok"] = bool(len(Wp) == n_window and starts[k0] >= t_half)
    out["window_n_cycles"] = int(len(Wp))
    out["window_t_s"] = [float(starts[k0]), float(t_up[k_last])]
    out["period_mean_s"] = float(np.mean(Wp))
    out["period_last_s"] = float(periods[-1])
    out["period_rel_spread"] = float((np.max(Wp) - np.min(Wp)) / np.mean(Wp))
    out["periods_in_horizon"] = float((traj.t_end - traj.t_start) / np.mean(Wp))
    t_a, t_b = float(t_up[-2]), float(t_up[-1])
    out["last_cycle_t_s"] = [t_a, t_b]
    out["last_cycle"] = _extremes_in(traj, t_a, t_b, node)
    h = len(Wp) // 2
    e1 = _extremes_in(traj, float(starts[k0]), float(t_up[k0 + h]), node)
    e2 = _extremes_in(traj, float(t_up[k0 + h]), float(t_up[k_last]), node)
    out["window_half1"], out["window_half2"] = e1, e2
    out["amplitude_rel_change"] = {k: abs(e2[k] - e1[k]) / abs(e1[k]) for k in e1}
    k10 = max(k_last - 10, 0)
    e10 = _extremes_in(traj, float(t_up[k10]), float(t_up[k_last]), node)
    out["V_star_V"] = 0.5 * (e10["V_max_V"] + e10["V_min_V"])
    out["section_state"] = traj.x(t_b).tolist()
    return out


# --------------------------------------------------------------------------------------------
# Floquet multipliers of a single-cell cycle  [S6 §3.7, E6.06 C5]
# --------------------------------------------------------------------------------------------
def monodromy_cell(net: nb.Network, x_sec, tol: Tolerances = LADDER_TIGHT, delay_s: float = 5e-9) -> dict:
    """Variational equations with saltation along one period from a section state x_sec on
    T = T_C (upward crossing) [S6 §3.7; E6.06 integrator note].

    Augmented state z = [y (2), Phi (2x2 row-major)] in scaled coordinates, dPhi/dtau = J*Phi.
    Form A: start on the metallic branch; at each switch Phi <- S*Phi with
    S = diag(1, f+_T/f-_T) (only the T-row of the field jumps); the period ends at the next
    upward switch, after its saltation.  Grazing crossings (|f-_T| < 1e-6*jump) are logged and
    excluded from the product.  Forms B, C: no saltation; T_C events are enabled after
    ``delay_s`` (the start lies on T = T_C).
    Also returns the planar closed form mu2 = exp(int tr J dt)*prod(f+/f-) (Liouville) with the
    trace integrated by adaptive quadrature along the same dense output (breakpoints at steps
    and T_C crossings)."""
    if net.n != 1:
        raise ValueError("monodromy_cell is for the single cell")
    p, form = net.p, net.form
    scale = np.array([1.0, T_SCALE])
    D, Dinv = np.diag(scale), np.diag(1.0 / scale)
    atol = np.r_[tol.atol_V, tol.atol_T / T_SCALE, np.full(4, 1e-12)]
    z = np.r_[np.asarray(x_sec, float) / scale, np.eye(2).ravel()]
    metallic = (True,) if form == "A" else (None,)
    tau = 0.0
    segs, salt, switch_log = [], [], []
    jump = nb.formA_jump(p)
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "n_steps": 0}
    t_wall = time.perf_counter()
    delay_tau = delay_s / TIME_UNIT
    while True:
        m = metallic

        def faug(tt, zz, m=m):
            yy = zz[:2]
            F = TIME_UNIT * net.rhs(yy * scale, m) / scale
            J = TIME_UNIT * Dinv @ net.jac(yy * scale, m) @ D
            return np.r_[F, (J @ zz[2:].reshape(2, 2)).ravel()]

        def jaug(tt, zz, m=m):
            J = TIME_UNIT * Dinv @ net.jac(zz[:2] * scale, m) @ D
            A = np.zeros((6, 6))
            A[:2, :2] = J
            A[2:, 2:] = np.kron(J, np.eye(2))
            return A

        if form == "A":
            ev = _event(lambda tt, zz: zz[1] * T_SCALE - p.TC, True, -1.0 if m[0] else 1.0)
            t_stop = 50.0  # tau units (5 us) upper bound for one period
        elif tau < delay_tau:
            ev, t_stop = None, delay_tau
        else:
            ev, t_stop = _event(lambda tt, zz: zz[1] * T_SCALE - p.TC, True, 1.0), 50.0
        res = solve_ivp(faug, (tau, t_stop), z, method="Radau", jac=jaug, rtol=tol.rtol, atol=atol,
                        max_step=tol.max_step_s / TIME_UNIT, events=[ev] if ev else None, dense_output=True)
        if res.status == -1:
            raise RuntimeError(res.message)
        for k in ("nfev", "njev", "nlu"):
            stats[k] += int(getattr(res, k))
        stats["n_steps"] += len(res.t) - 1
        segs.append(Segment(_StateSol(res.sol, 2), tau, float(res.t[-1]), m, res.t.copy(), res.y[:2].copy()))
        tau, z = float(res.t[-1]), res.y[:, -1].copy()
        if ev is None:
            if abs(z[1] * T_SCALE - p.TC) < 1.0:
                raise RuntimeError("delay too short")
            continue
        if res.status != 1:
            raise RuntimeError("no section return within 5 us")
        x_ev = z[:2] * scale
        if form == "A":
            f_minus = net.node_dTdt(x_ev, 0, m[0])
            f_plus = net.node_dTdt(x_ev, 0, not m[0])
            grazing = abs(f_minus) < GRAZING_FRACTION * jump
            ratio = f_plus / f_minus
            switch_log.append({"t_s": tau * TIME_UNIT, "direction": -1 if m[0] else 1, "f_minus": f_minus,
                               "f_plus": f_plus, "ratio": ratio, "grazing": bool(grazing)})
            Phi = z[2:].reshape(2, 2)
            if not grazing:
                S = np.eye(2)
                S[1, 1] = ratio      # scale-invariant (diagonal saltation)
                Phi = S @ Phi
                salt.append(ratio)
            z[2:] = Phi.ravel()
            metallic = (not m[0],)
            if not m[0]:          # this was the upward switch: period complete
                break
            continue
        break   # Forms B, C: upward crossing reached
    period = tau * TIME_UNIT
    M = z[2:].reshape(2, 2)
    eig = np.linalg.eigvals(M)
    k1 = int(np.argmin(np.abs(eig - 1.0)))
    mu1, mu2 = eig[k1], eig[1 - k1]

    traj = Trajectory(net=net, segments=segs, events={"ETup": [[]], "ETdown": [[]]}, switches=[], stats=stats,
                      tol=tol, t_start=0.0, t_end=period, wall_s=0.0, scale=scale)
    breaks = [s["t_s"] for s in switch_log]
    if form != "A":
        # T_C crossings inside the period (the downward one) as breakpoints for the band spike
        tc_down = _crossings(traj, lambda x: x[1] - p.TC, 0.0, period, direction=-1)
        breaks += tc_down
    trJ = quad_along(traj, lambda x, met: np.array([np.trace(net.jac(x, met))]), 0.0, period, extra_points=breaks)
    int_trJ = float(trJ[0])
    prod = float(np.prod(salt)) if salt else 1.0
    mu2_closed = math.exp(int_trJ) * prod
    return {
        "method": "variational equations with saltation (Radau, augmented 6-state system)" if form == "A"
                  else "variational equations (Radau, augmented 6-state system)",
        "tolerances": tol.as_dict(), "period_s": period, "M": M.tolist(),
        "end_state": (z[:2] * scale).tolist(), "start_state": list(map(float, x_sec)),
        "mu1": complex(mu1).real if abs(complex(mu1).imag) == 0 else str(complex(mu1)),
        "mu2_variational": float(np.real(mu2)), "mu2_imag": float(np.imag(mu2)),
        "trivial_multiplier_error": float(abs(mu1 - 1.0)),
        "int_trJ_dt": int_trJ, "saltation_product": prod, "saltation_switches": switch_log,
        "mu2_closed_form": mu2_closed,
        "closed_vs_variational_rel": abs(float(np.real(mu2)) - mu2_closed) / abs(mu2_closed),
        "stats": stats, "wall_s": time.perf_counter() - t_wall,
    }


class _StateSol:
    """Dense output of an augmented run projected onto the first ``k`` (physical) components."""

    def __init__(self, sol, k: int):
        self.sol, self.k = sol, k

    def __call__(self, tau):
        return self.sol(tau)[: self.k]


def _crossings(traj: Trajectory, g: Callable, t_a: float, t_b: float, direction: int = -1,
               margin_s: float = 1e-12) -> list:
    """Roots of g(x(t)) in (t_a + margin, t_b - margin) with the given direction (-1: g goes from
    + to -), located from sign changes between accepted points and refined with brentq on the
    dense output.  Used only to place quadrature breakpoints at T_C crossings."""
    from scipy.optimize import brentq
    t, x = traj.accepted()
    sel = (t >= t_a + margin_s) & (t <= t_b - margin_s)
    t, x = t[sel], x[:, sel]
    vals = np.array([g(x[:, k]) for k in range(x.shape[1])])
    roots = []
    for k in range(len(t) - 1):
        if t[k + 1] <= t[k]:
            continue
        a, b = vals[k], vals[k + 1]
        if (direction < 0 and a > 0 > b) or (direction > 0 and a < 0 < b):
            ga, gb = g(traj.x(t[k])), g(traj.x(t[k + 1]))
            if ga * gb < 0:
                roots.append(brentq(lambda s: g(traj.x(s)), t[k], t[k + 1], xtol=1e-24, rtol=4 * np.finfo(float).eps))
            else:   # endpoint values from adjacent dense outputs disagree in sign: use the accepted bracket mid-point
                roots.append(0.5 * (t[k] + t[k + 1]))
    return roots


def return_map_fd(net: nb.Network, x_sec, h: float = 1e-6, tol: Tolerances = LADDER_TIGHT) -> dict:
    """Finite-difference multiplier on the Poincare section T = T_C (upward) [E6.06]:
    P(V) = V at the next upward crossing from (V, T_C); mu2_FD = (P(V*+h) - P(V*-h))/(2h),
    h = 1e-6 in scaled V (= 1e-6 V)."""
    p = net.p
    vals = {}
    t0 = time.perf_counter()
    for sgn in (+1, -1):
        x0 = np.array([x_sec[0] + sgn * h, p.TC])
        tr = integrate(net, x0, 5e-6, tol, metallic0=(True,) if net.form == "A" else None, extrema=False,
                       stop_after_ETup=1, event_delay_s=5e-9 if net.form != "A" else 0.0)
        xe = tr.event_states("ETup")[-1]
        vals[sgn] = (float(xe[0]), float(tr.event_times("ETup")[-1]))
    mu = (vals[1][0] - vals[-1][0]) / (2 * h)
    return {"h_V": h, "P_plus_V": vals[1][0], "P_minus_V": vals[-1][0], "return_time_plus_s": vals[1][1],
            "return_time_minus_s": vals[-1][1], "mu2_fd": mu, "tolerances": tol.as_dict(), "wall_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------------------------
# Equilibrium tests  [E6.06 'equilibrium', S6 §5.3]
# --------------------------------------------------------------------------------------------
def equilibrium_tests(traj: Trajectory, late_fraction: float = 0.1) -> dict:
    """Final state vs the Newton-refined equilibria of ``nb.cell_equilibria`` (within 1e-8 V and
    1e-5 K, |R(T*)| < 1e-15 W), all Re(lambda) < 0, late-window peak-to-peak < 1e-9 V and < 1e-6 K.
    The late window is the last ``late_fraction`` of the horizon (not fixed by the spec)."""
    net, p = traj.net, traj.net.p
    eqs = nb.cell_equilibria(net.cell, net.form, p)
    xe = traj.x_end
    d = [abs(xe[0] - e["V_V"]) + abs(xe[1] - e["T_K"]) / T_SCALE for e in eqs]
    k = int(np.argmin(d))
    e = eqs[k]
    t, x = traj.accepted()
    t_late = traj.t_end - late_fraction * (traj.t_end - traj.t_start)
    sel = t >= t_late
    p2p_V = float(np.ptp(x[0, sel]))
    p2p_T = float(np.ptp(x[1, sel]))
    dV, dT = float(abs(xe[0] - e["V_V"])), float(abs(xe[1] - e["T_K"]))
    out = {
        "nearest_equilibrium": {"T_K": e["T_K"], "V_V": e["V_V"], "branch": e["branch"], "type": e["type"],
                                "residual_W": e["residual_W"], "eigenvalues_per_s": [complex(v) for v in e["eigenvalues"]],
                                "trace_per_s": e["trace"], "det_per_s2": e["det"]},
        "final_state": {"V_V": float(xe[0]), "T_K": float(xe[1])},
        "abs_dV_V": dV, "abs_dT_K": dT,
        "late_window_s": [t_late, traj.t_end], "late_p2p_V": p2p_V, "late_p2p_T_K": p2p_T,
        "pass_state": bool(dV <= 1e-8 and dT <= 1e-5 and abs(e["residual_W"]) < 1e-15),
        "pass_stable": bool(np.all(np.real(e["eigenvalues"]) < 0)),
        "pass_late_flat": bool(p2p_V < 1e-9 and p2p_T < 1e-6),
    }
    out["eigenvalues_per_s"] = [[float(np.real(v)), float(np.imag(v))] for v in e["eigenvalues"]]
    out["nearest_equilibrium"]["eigenvalues_per_s"] = out["eigenvalues_per_s"]
    out["pass"] = out["pass_state"] and out["pass_stable"] and out["pass_late_flat"]
    return out


# --------------------------------------------------------------------------------------------
# Locking diagnostic LD for the pair  [S6 §5.6]
# --------------------------------------------------------------------------------------------
def _circ_mean(th: np.ndarray) -> float:
    z = np.mean(np.exp(2j * np.pi * th))
    return float((np.angle(z) / (2 * np.pi)) % 1.0)


def circ_dist(a: float, b: float) -> float:
    """d(a, b) = min(|a - b| mod 1, 1 - (|a - b| mod 1))  [S6 §5.6]."""
    r = abs(a - b) % 1.0
    return min(r, 1.0 - r)


def locking_diagnostic(t1: np.ndarray, t2: np.ndarray, t_start: float, t_end: float, n_window: int = 20) -> dict:
    """LD of [S6 §5.6] from node-1 and node-2 event times.

    Discard everything before half the horizon; W = last 20 node-1 cycles with a defined lag,
    theta_k = ((t2_j - t1_k)/(t1_{k+1} - t1_k)) mod 1 with j the first node-2 event strictly after
    t1_k.  Locked iff (L1) max_k d(theta_k, mean) < 1e-4, (L2) |P1/P2 - 1| < 1e-6,
    (L3) relative node-1 period spread (max - min)/mean < 1e-5, (L4) d(mean last 10, mean previous
    10) < 5e-5.  Mode: in_phase if d(mean, 0) < 1e-3, anti_phase if d(mean, 0.5) < 1e-3,
    other_locked otherwise.  P2 is the mean of the node-2 periods that start at the matched
    events t2_j of W."""
    t_half = t_start + 0.5 * (t_end - t_start)
    t1 = np.asarray(t1)
    t2 = np.asarray(t2)
    t1h = t1[t1 >= t_half]
    rows = []
    for k in range(len(t1h) - 1):
        j = int(np.searchsorted(t2, t1h[k], side="right"))
        if j >= len(t2):
            continue
        P = t1h[k + 1] - t1h[k]
        th = ((t2[j] - t1h[k]) / P) % 1.0
        P2 = t2[j + 1] - t2[j] if j + 1 < len(t2) else np.nan
        rows.append((t1h[k], P, th, P2))
    out = {"n_cycles_second_half": len(rows)}
    if len(rows) < n_window:
        out.update({"locked": False, "label": "not_locked", "reason": "fewer than 20 analysable cycles in the second half"})
        return out
    W = rows[-n_window:]
    P1 = np.array([r[1] for r in W])
    th = np.array([r[2] for r in W])
    P2 = np.array([r[3] for r in W])
    P2 = P2[np.isfinite(P2)]
    thm = _circ_mean(th)
    L1 = max(circ_dist(a, thm) for a in th)
    L2 = abs(np.mean(P1) / np.mean(P2) - 1.0)
    L3 = float((np.max(P1) - np.min(P1)) / np.mean(P1))
    L4 = circ_dist(_circ_mean(th[-10:]), _circ_mean(th[:10]))
    locked = bool(L1 < 1e-4 and L2 < 1e-6 and L3 < 1e-5 and L4 < 5e-5)
    if locked:
        if circ_dist(thm, 0.0) < 1e-3:
            mode = "in_phase"
        elif circ_dist(thm, 0.5) < 1e-3:
            mode = "anti_phase"
        else:
            mode = "other_locked"
    else:
        mode = "not_locked"
    out.update({
        "window_t1_s": [float(W[0][0]), float(W[-1][0] + W[-1][1])],
        "theta_k": th.tolist(), "theta_mean_cycles": thm,
        "P1_mean_s": float(np.mean(P1)), "P2_mean_s": float(np.mean(P2)),
        "L1_max_circ_spread": float(L1), "L2_period_ratio_dev": float(L2), "L3_node1_period_rel_spread": L3,
        "L4_drift_cycles": float(L4),
        "L1_pass": bool(L1 < 1e-4), "L2_pass": bool(L2 < 1e-6), "L3_pass": bool(L3 < 1e-5), "L4_pass": bool(L4 < 5e-5),
        "locked": locked, "label": mode,
    })
    return out


def cell_phase_state(traj: Trajectory, phi: float) -> np.ndarray:
    """Isolated-cycle phase state x_cyc(phi) = x(t_a + phi*P0) on the last complete cycle between
    consecutive E_T events t_a < t_b, P0 = t_b - t_a [S6 §5.6]."""
    t_up = traj.event_times("ETup")
    t_a, t_b = t_up[-2], t_up[-1]
    return traj.x(t_a + (phi % 1.0) * (t_b - t_a))
