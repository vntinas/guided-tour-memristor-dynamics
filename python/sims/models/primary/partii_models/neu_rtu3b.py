"""RT-U3b, supplementary reference transient of GATE-NEU (primary Python lineage).

Declaration (frozen before the first run): ``verify/amendments/A02_neu_rtu3b.json`` (amendment A02.2).
Protocol in one line: T1, ``PT(0.8 V, 2 ms, 0.5)``, first 5 pulses (t in [0, 10 ms]) from the declared
charged-gate state IC-U3b ``(F, R, V) = (0.02, 0.2, 0.72 V)``, under N4 (gated) and N6C (ungated),
pre-contact. Under N6C the first downward ``F = 0`` crossing (the ``F = 0`` exit under U) is located and
recorded, and the integration continues through it to 10 ms as a labelled mathematical continuation
(newspec_section07.md 0.3 rule 1: no clipping, no projection, no state modification).

Why a separate driver
---------------------
``neuron.simulate`` registers the F component of EV-DOM (``F >= -1e-12``) as a TERMINAL event, so it
stops a run at the exit. RT-U3b needs that component to be non-terminal. ``neuron.py`` is gate-passed
and is not edited. This module therefore imports the laws, the resistance law, the analytic Jacobian,
``core_eval``, the solver settings and the observer levels from ``neuron`` and re-implements ONLY the
segment loop of ``simulate`` (hard restart at every pulse edge, root-finding callbacks for every event,
retry ladder, R4 audit), with the F audit made non-terminal. The solver-facing arguments are the same
as in ``simulate``, so the step sequence of the two drivers is identical (checked in
``driver_selfcheck`` and in ``tests/test_neu_rtu3b.py``).

Event detection is explicit: every event is a root function handed to ``scipy.integrate.solve_ivp``
and located by its root finder on the dense output, never from samples. Edge times are hard stops.

Event code map (declaration ``events`` list)::

    EV-EDGE                      pulse edge (hard stop + restart), direction 0
    EV-F0-DOWN / EV-F0-UP        root of F, downward / upward (UP counted only after a DOWN)
    EV-X-UP (terminal, voids) / EV-X-DOWN        root of x - 1
    EV-OUT-ENTRY(h=..mV)         upward root of V - V_half from the ARMED state, one observer per h
    EV-OUT-REARM(h=..mV)         downward root of V - (V_half - h)
    EV-BIN-ENTRY / EV-BIN-REARM  upward (armed) / downward root of V - Vth
    EV-DOM-OTHER (terminal)      audit-margin roots of R (>= -1e-12), V (>= -1e-9), V - Vmax (<= 1e-9)
    EV-GUARD (terminal)          root of Rd - R_guard, R_guard = 1 ohm
    diagnostics, not count keys: EV-AUDIT-F (F = -1e-12, non-terminal), EV-PK (dV/dt downward),
    EV-FMIN (dF/dt upward = local minimum of F), EV-GATE (N4 only), *-UP-ROOT-UNARMED

Observers start DISARMED when the initial V is above their re-arm level (``armed0 = V0 < level``);
``neuron.spike_times`` arms at start and is therefore not used.

Units: time s, voltages V, resistances ohm, capacitance F, rates 1/s; F, R, x dimensionless.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from . import neuron as nm

# ---------------------------------------------------------------------------------------------
# 0. Declared constants (cross-checked against A02_neu_rtu3b.json at run time)
# ---------------------------------------------------------------------------------------------

RT_ID = "RT-U3b"
A02_JSON_REL = "verify/amendments/A02_neu_rtu3b.json"
IC_U3B = (0.02, 0.2, 0.72)                 # (F, R, V [V]); declared literal test state IC-U3b
PROFILE = "T1"
PT_ARGS = (0.8, 2e-3, 0.5, 5)              # PT(A [V], T [s], D, N)
T_END = 0.01                               # 5 T
EDGE_TIMES_DECLARED = (0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009)
R_GUARD = 1.0                              # ohm (declaration: roots of Rd - R_guard)
H_VALUES = (0.0, 0.005, 0.02)              # V; observers h = 0, 5, 20 mV
LEVEL_TAG = {'reference': 'ref', 'tol_div10': 'div10', 'lsoda_reference_level': 'lsoda'}
TOL_RERUN = dict(rtol=1e-12, atol=(1e-15, 1e-15, 1e-15))   # declared literally (verify/neu_tolerances.json)
VA1_MAX_X = 0.9
VA2_MIN_ABS_DFDT = 1.0                     # 1/s
VA2_MIN_EDGE_DISTANCE = 50e-6              # s
VA3_MAX_MIN_F = -1e-4
GMINF_BOUND = -1e-12

#: count keys of RT-U3b.event_counts (declaration ``checks``), in a fixed order
def _hl(h: float) -> str:
    return f"{h * 1e3:g}mV"


COUNT_KEYS = (["EV-EDGE", "EV-F0-DOWN", "EV-F0-UP", "EV-X-UP", "EV-X-DOWN"]
              + [f"EV-OUT-ENTRY(h={_hl(h)})" for h in H_VALUES]
              + [f"EV-OUT-REARM(h={_hl(h)})" for h in H_VALUES]
              + ["EV-BIN-ENTRY", "EV-BIN-REARM", "EV-DOM-OTHER", "EV-GUARD"])


def grid_G1() -> np.ndarray:
    """G1: ``t_k = k/25000`` s, k = 0..250 (25 kS/s on [0, 10 ms])."""
    return np.arange(251) / 25000.0


def grid_G2() -> np.ndarray:
    """G2: ``t_j = (1000 + j)/1e6`` s, j = 0..2000 (1 us spacing on [1 ms, 3 ms])."""
    return (1000.0 + np.arange(2001)) / 1.0e6


# ---------------------------------------------------------------------------------------------
# 1. Declaration check
# ---------------------------------------------------------------------------------------------

def load_declaration(root: Path) -> dict:
    return json.loads((Path(root) / A02_JSON_REL).read_text())


def check_declaration(decl: dict, p: nm.NeuronParams, obs: nm.Observers, root: Path) -> dict:
    """Assert that the constants and the imported T1 profile equal the frozen declaration."""
    assert decl["id"] == RT_ID and decl["status"] == "FROZEN_PRE_REGISTRATION"
    prot = decl["protocol"]
    core = prot["profile"]["core"]
    mine = dict(mu_per_V_s=p.mu, alpha=p.alpha, beta_per_s=p.beta, gamma1_per_s=p.gamma1,
                gamma2_per_s=p.gamma2, lambda_=p.lam, Ron_ohm=p.Ron, Roff_ohm=p.Roff, Cg_F=p.Cg,
                Rc_ohm=p.Rc)
    for k, val in core.items():
        key = "lambda_" if k == "lambda" else k
        assert mine[key] == val, (k, mine[key], val)
    ro = prot["profile"]["readout_observers"]
    assert (p.Vth, p.K, p.Rl, p.Vdd) == (ro["Vth_V"], ro["K_A_per_V2"], ro["Rl_ohm"], ro["Vdd_V"])
    assert abs(obs.V_half - ro["V_half_V"]) <= 1e-15, (obs.V_half, ro["V_half_V"])
    inp = prot["input"]
    assert (inp["A_V"], inp["T_s"], inp["D"], inp["N"]) == PT_ARGS and inp["T_hold_s"] == 0.0
    assert tuple(inp["edge_times_s"]) == EDGE_TIMES_DECLARED
    ic = prot["initial_condition"]
    assert (ic["F"], ic["R"], ic["V_V"], ic["t0_s"]) == (IC_U3B[0], IC_U3B[1], IC_U3B[2], 0.0)
    assert prot["horizon"]["t_end_s"] == T_END
    assert prot["grids"]["G1"]["n_points"] == 251 and prot["grids"]["G2"]["n_points"] == 2001
    ints = prot["integrators"]["reference_level"]
    assert "rtol 1e-11" in ints and "atol 1e-14" in ints and "12.5 us" in ints and "1e-9" in ints
    assert nm.REFERENCE.rtol == 1e-11 and tuple(nm.REFERENCE.atol) == (1e-14,) * 3
    assert nm.REFERENCE.max_step == 12.5e-6 and nm.REFERENCE.first_step == 1e-9
    tol = {c["check_id"]: c for c in decl["checks"]}
    for cid in ("RT-U3b.states", "RT-U3b.V", "RT-U3b.event_times", "RT-U3b.F0_exit", "RT-U3b.R_at_exit",
                "RT-U3b.V_at_exit", "RT-U3b.state_exit_plus_1ms", "RT-U3b.V_exit_plus_1ms"):
        assert cid in tol
    return dict(profile=PROFILE, V_half_V=obs.V_half, Vth_V=obs.Vth, h_values_V=list(obs.h_values),
                declaration_sha256=sha256_file(Path(root) / A02_JSON_REL),
                tolerances_copied={c: tol[c].get("abs") for c in tol if "abs" in tol[c]})


def declared_segments(t_end: float = T_END) -> list[tuple[float, float, float, int, str]]:
    """Segments ``(t0, t1, Vin, pulse_index, phase)`` with the DECLARED edge times (0.001 ... 0.009).

    ``nm.Protocol.segments`` produces the same boundaries except that ``4*0.002 + 0.5*0.002`` evaluates
    to 0.009000000000000001 (1.7e-18 s above the declared 0.009). The declared values are used for the
    production runs. The boundaries are asserted equal to ``Protocol.segments`` within 1e-15 s."""
    A, T, D, N = PT_ARGS
    edges = list(EDGE_TIMES_DECLARED)
    bounds = [0.0] + edges + [T_END]
    segs = []
    for i in range(len(bounds) - 1):
        k, ph = divmod(i, 2)
        segs.append((bounds[i], bounds[i + 1], A if ph == 0 else 0.0, k, "on" if ph == 0 else "off"))
    ref = nm.Protocol("PT", *PT_ARGS).segments(t_end)
    assert len(ref) == len(segs) == 10 and all(r[4] != "hold" for r in ref)
    for s, r in zip(segs, ref):
        assert abs(s[0] - r[0]) <= 1e-15 and abs(s[1] - r[1]) <= 1e-15 and s[2] == r[2] and s[3] == r[3]
    return segs


# ---------------------------------------------------------------------------------------------
# 2. Small helpers (JSON, hashes)
# ---------------------------------------------------------------------------------------------

def _jsonable(o):
    """numpy -> python; non-finite floats -> the strings 'nan', 'inf', '-inf'."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(_jsonable(obj), indent=1, allow_nan=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# 3. Event-driven driver (mirror of neuron.simulate with a non-terminal F audit)
# ---------------------------------------------------------------------------------------------

@dataclass
class _Root:
    """One root function: ``g(t, y)``, scipy direction, terminal flag, role of a hit."""

    code: str
    g: Callable
    direction: float
    terminal: bool
    role: str                    # "record" | "void" | "restart"
    meta: dict = field(default_factory=dict)


def _root_table(p: nm.NeuronParams, v: nm.Variant, Vin: float, Vmax: float, obs: nm.Observers,
                fun: Callable) -> list[_Root]:
    """All root functions of one segment (declaration ``events`` list)."""
    m_fr, m_v = nm.AUDIT_FR_MARGIN, nm.AUDIT_V_MARGIN
    X = lambda tt, yy: yy[0] + yy[1] - 1.0
    roots = [
        _Root("EV-X-UP", X, +1.0, True, "void"),
        _Root("EV-X-DOWN", X, -1.0, False, "record"),
        _Root("EV-F0-DOWN", lambda tt, yy: yy[0], -1.0, False, "record"),
        _Root("EV-F0-UP", lambda tt, yy: yy[0], +1.0, False, "record"),
        _Root("EV-AUDIT-F", lambda tt, yy: yy[0] + m_fr, -1.0, False, "record"),        # non-terminal here
        _Root("EV-DOM-OTHER:R", lambda tt, yy: yy[1] + m_fr, -1.0, True, "void", dict(which="R < -1e-12")),
        _Root("EV-DOM-OTHER:V0", lambda tt, yy: yy[2] + m_v, -1.0, True, "void", dict(which="V < -1e-9 V")),
        _Root("EV-DOM-OTHER:VMAX", lambda tt, yy, Vmax=Vmax: Vmax + m_v - yy[2], -1.0, True, "void",
              dict(which="V > Vmax + 1e-9 V", Vmax=Vmax)),
        _Root("EV-GUARD", lambda tt, yy: nm.rd_s4(yy[0] + yy[1], p) - R_GUARD, -1.0, True, "void"),
        _Root("EV-PK", lambda tt, yy: fun(tt, yy)[2], -1.0, False, "record"),
        _Root("EV-FMIN", lambda tt, yy: fun(tt, yy)[0], +1.0, False, "record"),
    ]
    if v.field == "G":
        roots.append(_Root("EV-GATE", lambda tt, yy, Vin=Vin: Vin - yy[2], 0.0, True, "restart"))
    lvl = obs.V_half
    roots.append(_Root("LV:OUT:UP", lambda tt, yy, lvl=lvl: yy[2] - lvl, +1.0, False, "record"))
    for h in obs.h_values:
        roots.append(_Root(f"LV:OUT:DOWN:{_hl(h)}", lambda tt, yy, lvl=lvl - h: yy[2] - lvl, -1.0, False,
                           "record", dict(h=h)))
    roots.append(_Root("LV:BIN:UP", lambda tt, yy, lvl=obs.Vth: yy[2] - lvl, +1.0, False, "record"))
    roots.append(_Root("LV:BIN:DOWN", lambda tt, yy, lvl=obs.Vth: yy[2] - lvl, -1.0, False, "record"))
    return roots


@dataclass
class _Piece:
    """Dense output of one ``solve_ivp`` call on ``[t_a, t_b]`` with the input level it ran under."""

    t_a: float
    t_b: float
    Vin: float
    sol: Callable
    pulse_index: int
    phase: str


def run_case(p: nm.NeuronParams, v: nm.Variant, y0, *, settings: nm.SolverSettings, obs: nm.Observers,
             segments=None, t_end: float = T_END, wall_cap_s: float = 240.0,
             max_restarts: int = 1000) -> dict:
    """Integrate one RT-U3b case with explicit root-finding events; the F audit is non-terminal.

    Returns ``raw`` (all located roots, unclassified), ``edges``, ``pieces`` (dense outputs),
    ``steps`` (accepted steps), ``audit``, ``stats``, ``stop_reason``, ``t_final``, ``y_final``."""
    assert v.resistance == "S4" and v.contact == "stop"
    segments = list(declared_segments(t_end) if segments is None else segments)
    y = np.array(y0, dtype=float)
    t = 0.0
    stats = dict(nfev=0, njev=0, nlu=0, n_solve_calls=0, n_restarts=0, n_retries=0,
                 n_domain_nan_rhs=0, n_accepted_steps=0)
    raw: list[dict] = []
    edges: list[dict] = []
    pieces: list[_Piece] = []
    steps_t, steps_y = [np.array([0.0])], [y.reshape(3, 1).copy()]
    audit = dict(min_F=y[0], min_R=y[1], min_V=y[2], max_x=y[0] + y[1], max_V_minus_Vmax=-math.inf,
                 min_Rd=math.inf, first_violation_F=None, first_violation_terminal=None,
                 n_violations_F=0, n_violations_terminal=0)
    stop_reason = "t_end"
    t_wall0 = time.perf_counter()
    Vmax = 0.0
    done = False

    def finish_point(code, tt, yy, drn, Vin, k_pulse, phase, **extra):
        ce = nm.core_eval(Vin, yy[0], yy[1], yy[2], p, v)
        rec = dict(code=code, t=float(tt), direction=int(drn), F=float(yy[0]), R=float(yy[1]),
                   V=float(yy[2]), x=float(yy[0] + yy[1]), Vin=float(Vin), dFdt=ce["dFdt_per_s"],
                   dRdt=ce["dRdt_per_s"], dVdt=ce["dVdt_V_per_s"], Rd=ce["Rd_ohm"], pulse_index=k_pulse,
                   phase=phase)
        rec.update(extra)
        return rec

    for (ts, te, Vin, k_pulse, phase) in segments:
        if done:
            break
        Vmax = max(Vmax, Vin)
        if ts > 0.0:
            edges.append(finish_point("EV-EDGE", ts, y, 0, Vin, k_pulse, phase))
        t = ts
        shifts: dict[str, tuple[float, float]] = {}
        n_restart_seg = 0

        def fun(tt, yy, Vin=Vin):
            F, R, V = yy
            x = F + R
            Rd, _, _ = nm.resistance(x, p, v)
            if not (Rd > 0.0):
                stats["n_domain_nan_rhs"] += 1
                return np.array([math.nan, math.nan, math.nan])        # forces step rejection (S07 4.6)
            E = nm.field_E(x, V, Vin, p, v.field)
            return np.array([-(p.gamma1 + p.beta) * F + p.mu * E,
                             -p.gamma2 * R + p.beta * F,
                             (Vin - V) / (Rd * p.Cg) - V / (p.Rc * p.Cg)])

        def jac(tt, yy, Vin=Vin):
            return nm.jacobian_full(Vin, yy[0], yy[1], yy[2], p, v)

        while t < te and not done:
            if n_restart_seg > max_restarts:
                stop_reason, done = "restart_limit", True
                break
            if time.perf_counter() - t_wall0 > wall_cap_s:
                stop_reason, done = "budget", True
                break
            roots = _root_table(p, v, Vin, Vmax, obs, fun)
            ev_funcs = []
            for r in roots:
                sh = shifts.get(r.code)
                if sh is None:
                    fn = (lambda tt, yy, g=r.g: g(tt, yy))
                else:                       # restart guard: do not re-detect the root just crossed
                    side, gval = sh
                    fn = (lambda tt, yy, g=r.g, side=side, gval=gval: g(tt, yy) - gval + side * 1e-300)
                fn.direction = r.direction
                fn.terminal = r.terminal
                ev_funcs.append(fn)
            sol = None
            for fac in settings.retry_factors:
                kw = dict(method=settings.method, rtol=settings.rtol, atol=list(settings.atol),
                          max_step=settings.max_step * fac, first_step=min(settings.first_step, te - t),
                          dense_output=True, events=ev_funcs)
                if settings.method in ("Radau", "BDF", "LSODA"):
                    kw["jac"] = jac
                sol = solve_ivp(fun, (t, te), y, **kw)
                stats["n_solve_calls"] += 1
                stats["nfev"] += int(sol.nfev)
                stats["njev"] += int(sol.njev)
                stats["nlu"] += int(sol.nlu)
                if sol.status >= 0:
                    break
                stats["n_retries"] += 1
            if sol.status < 0:
                stop_reason, done = f"solver_failure: {sol.message}", True
                break
            st, sy = sol.t, sol.y
            pieces.append(_Piece(float(st[0]), float(st[-1]), Vin, sol.sol, k_pulse, phase))
            steps_t.append(st[1:])
            steps_y.append(sy[:, 1:])
            stats["n_accepted_steps"] += max(len(st) - 1, 0)
            # ---- R4 audit on accepted steps (S07 R4); the F component is NON-terminal in RT-U3b ----
            for j in range(1, len(st)):
                F_, R_, V_ = sy[:, j]
                Rd_ = nm.resistance(F_ + R_, p, v)[0]
                audit["min_F"] = min(audit["min_F"], F_)
                audit["min_R"] = min(audit["min_R"], R_)
                audit["min_V"] = min(audit["min_V"], V_)
                audit["max_x"] = max(audit["max_x"], F_ + R_)
                audit["max_V_minus_Vmax"] = max(audit["max_V_minus_Vmax"], V_ - Vmax)
                audit["min_Rd"] = min(audit["min_Rd"], Rd_)
                if F_ < -nm.AUDIT_FR_MARGIN:
                    audit["n_violations_F"] += 1
                    if audit["first_violation_F"] is None:
                        audit["first_violation_F"] = dict(t=float(st[j]), F=F_, R=R_, V=V_, Rd=Rd_, Vmax=Vmax,
                                                          terminal=False)
                if (V_ < -nm.AUDIT_V_MARGIN or V_ > Vmax + nm.AUDIT_V_MARGIN or R_ < -nm.AUDIT_FR_MARGIN
                        or not (Rd_ > 0.0)):
                    audit["n_violations_terminal"] += 1
                    if audit["first_violation_terminal"] is None:
                        audit["first_violation_terminal"] = dict(t=float(st[j]), F=F_, R=R_, V=V_, Rd=Rd_,
                                                                 Vmax=Vmax, terminal=True)
            # ---- located events of this call ----------------------------------------------------
            found = []
            for r, tev, yev in zip(roots, sol.t_events, sol.y_events):
                for tt, yy in zip(tev, yev):
                    found.append((float(tt), r, np.array(yy, dtype=float)))
            found.sort(key=lambda a: a[0])
            terminal_hit = None
            for tt, r, yy in found:
                if r.terminal:
                    terminal_hit = (tt, r, yy)
                    break
                drn = r.direction if r.direction != 0.0 else math.copysign(1.0, -fun(tt, yy)[2])
                raw.append(finish_point(r.code, tt, yy, drn, Vin, k_pulse, phase, **r.meta))
            if terminal_hit is None:
                t, y = float(st[-1]), sy[:, -1].copy()
                continue
            tt, r, yy = terminal_hit
            drn = r.direction if r.direction != 0.0 else math.copysign(1.0, -fun(tt, yy)[2])
            n_restart_seg += 1
            stats["n_restarts"] += 1
            t, y = tt, yy.copy()
            raw.append(finish_point(r.code, tt, yy, drn, Vin, k_pulse, phase, **r.meta))
            if r.role == "void":
                stop_reason = f"void:{r.code}"
                done = True
                break
            shifts[r.code] = (drn, r.g(tt, yy))                    # restart on the new side (EV-GATE)
    steps_t_a = np.concatenate(steps_t)
    steps_y_a = np.concatenate(steps_y, axis=1)
    audit["max_V_minus_Vmax"] = float(audit["max_V_minus_Vmax"])
    return dict(raw=raw, edges=edges, pieces=pieces, steps=dict(t=steps_t_a, y=steps_y_a), audit=audit,
                stats=stats, stop_reason=stop_reason, t_final=float(t), y_final=[float(c) for c in y],
                y0=list(map(float, y0)), wall_time_s=time.perf_counter() - t_wall0,
                settings=settings, segments=segments, Vmax=Vmax)


# ---------------------------------------------------------------------------------------------
# 4. Dense-output queries
# ---------------------------------------------------------------------------------------------

def eval_pieces(run: dict, tq, side: str = "left") -> np.ndarray:
    """State ``(3, n)`` at times ``tq`` from the dense output of the run (NaN outside [0, t_final]).

    ``side='left'``: a time equal to a boundary uses the earlier piece, as ``neuron.simulate`` does for
    its grid (the state is continuous, either one-sided value is acceptable). ``side='right'`` uses the
    piece that starts there (right-continuous input level, for derivatives)."""
    tq = np.atleast_1d(np.asarray(tq, dtype=float))
    pcs = run["pieces"]
    out = np.full((3, tq.size), np.nan)
    ta = np.array([q.t_a for q in pcs])
    tb = np.array([q.t_b for q in pcs])
    if side == "left":
        idx = np.searchsorted(tb, tq, side="left")
    else:
        idx = np.searchsorted(ta, tq, side="right") - 1
    ok = (idx >= 0) & (idx < len(pcs))
    for i in np.unique(idx[ok]):
        m = ok & (idx == i) & (tq >= ta[i] - 1e-15) & (tq <= tb[i] + 1e-15)
        if m.any():
            out[:, m] = pcs[i].sol(tq[m])
    return out


def state_with_derivatives(run: dict, p: nm.NeuronParams, v: nm.Variant, tq: float) -> dict | None:
    """Full state and rates at time ``tq`` (right-continuous input level); None if beyond the run."""
    if not (0.0 <= tq <= run["t_final"] + 1e-15):
        return None
    y = eval_pieces(run, [tq], side="right")[:, 0]
    if np.isnan(y).any():
        y = eval_pieces(run, [tq], side="left")[:, 0]
    pcs = run["pieces"]
    i = max(int(np.searchsorted(np.array([q.t_a for q in pcs]), tq, side="right")) - 1, 0)
    Vin = pcs[i].Vin
    ce = nm.core_eval(Vin, y[0], y[1], y[2], p, v)
    return dict(t=float(tq), F=float(y[0]), R=float(y[1]), V=float(y[2]), x=float(y[0] + y[1]), Vin=Vin,
                dFdt=ce["dFdt_per_s"], dRdt=ce["dRdt_per_s"], dVdt=ce["dVdt_V_per_s"], Rd=ce["Rd_ohm"],
                pulse_index=pcs[i].pulse_index, phase=pcs[i].phase)


# ---------------------------------------------------------------------------------------------
# 5. Event classification (observer arming, F0 pairing) and analysis of one run
# ---------------------------------------------------------------------------------------------

def classify_events(raw: list[dict], edges: list[dict], V0: float, obs: nm.Observers) -> list[dict]:
    """Turn located roots into the declared event codes.

    Observer rule (declaration ``observers``): an observer starts armed iff the initial V is below its
    re-arm level; an upward root of V_half (Vth) from the armed state is an ENTRY and disarms it; a
    downward root of the re-arm level is a located EV-*-REARM event and arms it (field ``arms``)."""
    armed_out = {h: V0 < obs.V_half - h for h in obs.h_values}
    armed_bin = V0 < obs.Vth
    n_down = 0
    out = [dict(e, count_key=True) for e in edges]
    for r in sorted(raw, key=lambda a: a["t"]):
        c = r["code"]
        base = {k: r[k] for k in ("t", "F", "R", "V", "x", "Vin", "dFdt", "dRdt", "dVdt", "Rd",
                                  "pulse_index", "phase")}
        if c == "EV-F0-DOWN":
            n_down += 1
            out.append(dict(base, code=c, direction=-1, count_key=True))
        elif c == "EV-F0-UP":
            out.append(dict(base, code=c if n_down > 0 else "EV-F0-UP-UNPAIRED", direction=+1,
                            count_key=n_down > 0))
        elif c in ("EV-X-UP", "EV-X-DOWN", "EV-GUARD"):
            out.append(dict(base, code=c, direction=r["direction"], count_key=True))
        elif c.startswith("EV-DOM-OTHER"):
            out.append(dict(base, code="EV-DOM-OTHER", direction=r["direction"], count_key=True,
                            which=r.get("which")))
        elif c == "LV:OUT:UP":
            any_entry = False
            for h in obs.h_values:
                if armed_out[h]:
                    out.append(dict(base, code=f"EV-OUT-ENTRY(h={_hl(h)})", direction=+1, count_key=True,
                                    level_V=obs.V_half))
                    armed_out[h] = False
                    any_entry = True
            if not any_entry:
                out.append(dict(base, code="EV-OUT-UP-ROOT-UNARMED", direction=+1, count_key=False,
                                level_V=obs.V_half))
        elif c.startswith("LV:OUT:DOWN:"):
            h = r["h"]
            out.append(dict(base, code=f"EV-OUT-REARM(h={_hl(h)})", direction=-1, count_key=True,
                            level_V=obs.V_half - h, arms=not armed_out[h]))
            armed_out[h] = True
        elif c == "LV:BIN:UP":
            if armed_bin:
                out.append(dict(base, code="EV-BIN-ENTRY", direction=+1, count_key=True, level_V=obs.Vth))
                armed_bin = False
            else:
                out.append(dict(base, code="EV-BIN-UP-ROOT-UNARMED", direction=+1, count_key=False,
                                level_V=obs.Vth))
        elif c == "LV:BIN:DOWN":
            out.append(dict(base, code="EV-BIN-REARM", direction=-1, count_key=True, level_V=obs.Vth,
                            arms=not armed_bin))
            armed_bin = True
        else:                                                        # EV-PK, EV-FMIN, EV-AUDIT-F, EV-GATE
            out.append(dict(base, code=c, direction=r["direction"], count_key=False))
    out.sort(key=lambda e: e["t"])
    ordc: dict[tuple, int] = {}
    edge_t = np.array(EDGE_TIMES_DECLARED)
    for e in out:
        key = (e["code"], e["direction"])
        ordc[key] = ordc.get(key, 0) + 1
        e["ordinal"] = ordc[key]
        if e["code"] != "EV-EDGE":
            e["edge_distance_s"] = float(np.min(np.abs(edge_t - e["t"])))
    return out


def analyze_run(run: dict, p: nm.NeuronParams, v: nm.Variant, obs: nm.Observers, G1: np.ndarray,
                G2: np.ndarray) -> dict:
    """Events, counts, grids, first F = 0 exit, exit + 1 ms state, minima and validity assertions."""
    events = classify_events(run["raw"], run["edges"], run["y0"][2], obs)
    counts = {k: 0 for k in COUNT_KEYS}
    extra: dict[str, int] = {}
    for e in events:
        if e["code"] in counts and e["count_key"]:
            counts[e["code"]] += 1
        else:
            extra[e["code"]] = extra.get(e["code"], 0) + 1
    grids = {}
    for name, g in (("G1", G1), ("G2", G2)):
        y = eval_pieces(run, g, side="left")
        grids[name] = dict(t=g, F=y[0], R=y[1], V=y[2])
    downs = [e for e in events if e["code"] == "EV-F0-DOWN"]
    first_exit = downs[0] if downs else None
    s1 = None
    if first_exit is not None:
        s1 = state_with_derivatives(run, p, v, first_exit["t"] + 1e-3)
        if s1 is not None:
            s1["t_exit_s"] = first_exit["t"]
    # minima of F: accepted steps, grids, located EV-FMIN states
    fmin_loc = [e["F"] for e in events if e["code"] == "EV-FMIN"]
    steps = run["steps"]
    minF = dict(over_accepted_steps=float(steps["y"][0].min()),
                over_G1=float(np.nanmin(grids["G1"]["F"])), over_G2=float(np.nanmin(grids["G2"]["F"])),
                over_located_EV_FMIN=float(min(fmin_loc)) if fmin_loc else None)
    cands = [minF["over_accepted_steps"], minF["over_G1"], minF["over_G2"]] + fmin_loc
    minF["best_estimate"] = float(min(cands))
    xs = steps["y"][0] + steps["y"][1]
    gx = max(float(np.nanmax(grids["G1"]["F"] + grids["G1"]["R"])),
             float(np.nanmax(grids["G2"]["F"] + grids["G2"]["R"])))
    derived = dict(max_x_over_accepted_steps=float(xs.max()), max_x_over_grids=gx,
                   max_V=float(steps["y"][2].max()), min_R=float(steps["y"][1].min()),
                   min_V=float(steps["y"][2].min()), min_Rd=run["audit"]["min_Rd"])
    nonedge = [e for e in events if e["code"] != "EV-EDGE" and e["count_key"]]
    margin_us = min((e["edge_distance_s"] for e in nonedge), default=None)
    margin_us = None if margin_us is None else margin_us * 1e6
    # ---- validity assertions VA-1 .. VA-5 -----------------------------------------------------
    is_u = v.field == "U"
    va = {}
    va["VA-1"] = dict(condition="no EV-X and max x <= 0.9 over all accepted steps",
                      n_EV_X=counts["EV-X-UP"] + counts["EV-X-DOWN"], max_x=derived["max_x_over_accepted_steps"],
                      ok=bool(counts["EV-X-UP"] + counts["EV-X-DOWN"] == 0
                              and derived["max_x_over_accepted_steps"] <= VA1_MAX_X))
    if is_u:
        ok2 = bool(first_exit is not None and abs(first_exit["dFdt"]) >= VA2_MIN_ABS_DFDT
                   and first_exit["edge_distance_s"] >= VA2_MIN_EDGE_DISTANCE)
        va["VA-2"] = dict(condition="first EV-F0-DOWN exists, |dF/dt| >= 1/s, >= 50 us from every edge",
                          applicable=True, exists=first_exit is not None,
                          abs_dFdt=None if first_exit is None else abs(first_exit["dFdt"]),
                          edge_distance_us=None if first_exit is None else first_exit["edge_distance_s"] * 1e6,
                          ok=ok2)
        va["VA-3"] = dict(condition="min F <= -1e-4 under N6C", applicable=True,
                          min_F=minF["best_estimate"], ok=bool(minF["best_estimate"] <= VA3_MAX_MIN_F))
    else:
        va["VA-2"] = dict(condition="N6C only", applicable=False, ok=None)
        va["VA-3"] = dict(condition="N6C only", applicable=False, ok=None)
    n_entry = sum(counts[k] for k in COUNT_KEYS if "ENTRY" in k)
    va["VA-4"] = dict(condition="no EV-OUT-ENTRY (any h) and no EV-BIN-ENTRY", n_entries=n_entry,
                      ok=bool(n_entry == 0))
    au = run["audit"]
    va["VA-5"] = dict(condition="no EV-DOM-OTHER, no EV-GUARD; R >= -1e-12, -1e-9 <= V <= 0.8 + 1e-9, Rd > 0",
                      n_EV_DOM_OTHER=counts["EV-DOM-OTHER"], n_EV_GUARD=counts["EV-GUARD"],
                      min_R=au["min_R"], min_V=au["min_V"], max_V_minus_Vmax=au["max_V_minus_Vmax"],
                      min_Rd=au["min_Rd"], n_terminal_audit_violations=au["n_violations_terminal"],
                      ok=bool(counts["EV-DOM-OTHER"] == 0 and counts["EV-GUARD"] == 0
                              and au["n_violations_terminal"] == 0 and au["min_R"] >= -nm.AUDIT_FR_MARGIN
                              and au["min_V"] >= -nm.AUDIT_V_MARGIN and au["max_V_minus_Vmax"] <= nm.AUDIT_V_MARGIN
                              and au["min_Rd"] > 0.0))
    va_ok = all(a["ok"] for a in va.values() if a["ok"] is not None)
    return dict(events=events, counts=counts, counts_extra_diagnostic=extra, grids=grids,
                first_F0_exit=first_exit, state_exit_plus_1ms=s1, min_F=minF, derived=derived,
                min_edge_margin_any_located_nonedge_event_us=margin_us, validity=va,
                validity_all_ok=va_ok, run=run)


def _exit_block(an: dict, case: str) -> dict:
    """``first_F0_exit`` and ``state_exit_plus_1ms`` blocks for the JSON record."""
    fe = an["first_F0_exit"]
    if fe is None:
        stmt = ("NONE: no F = 0 downward root located (null). Expected under N4 (G invariance of F >= 0)."
                if case == "N4" else "NONE: no F = 0 downward root located. EXPECTED an exit under N6C.")
        return dict(first_F0_exit=None, first_F0_exit_statement=stmt, state_exit_plus_1ms=None)
    keep = ("t", "F", "R", "V", "x", "Vin", "dFdt", "dRdt", "dVdt", "Rd", "pulse_index", "phase",
            "edge_distance_s")
    return dict(first_F0_exit={k: fe[k] for k in keep},
                first_F0_exit_statement="EXISTS: first downward root of F located by the solver's root finder; "
                                        "|F| at the located root is reported in first_F0_exit.F",
                state_exit_plus_1ms=an["state_exit_plus_1ms"])


def level_record(an: dict, label: str) -> dict:
    run = an["run"]
    return dict(level=label, solver="scipy.integrate.solve_ivp " + run["settings"].method,
                settings=run["settings"].as_dict(), stop_reason=run["stop_reason"],
                t_final_s=run["t_final"], y_final_FRV=run["y_final"], events=an["events"], counts=an["counts"],
                counts_extra_diagnostic=an["counts_extra_diagnostic"], audit=run["audit"], min_F=an["min_F"],
                derived=an["derived"], validity=an["validity"], validity_all_ok=an["validity_all_ok"],
                min_edge_margin_any_located_nonedge_event_us=an["min_edge_margin_any_located_nonedge_event_us"],
                stats=run["stats"], wall_time_s=run["wall_time_s"])


# ---------------------------------------------------------------------------------------------
# 6. Within-code comparisons (reference vs tol/10, Radau vs LSODA, N4 vs N6C pre-exit identity)
# ---------------------------------------------------------------------------------------------

def _event_map(events: list[dict]) -> dict:
    return {(e["code"], e["direction"], e["ordinal"]): e for e in events if e["code"] != "EV-PK"
            and e["count_key"]}


def compare_levels(a: dict, b: dict, p: nm.NeuronParams, v: nm.Variant) -> dict:
    """Change between two analyses of the same case: every grid state, every event time, t_exit and the
    exit + 1 ms state (report only, no threshold; verify/README open item 7)."""
    out = {"grid_state_change": {}}
    for g in ("G1", "G2"):
        d = {}
        for q in ("F", "R", "V"):
            diff = np.abs(a["grids"][g][q] - b["grids"][g][q])
            k = int(np.nanargmax(diff))
            d[f"max_abs_d{q}"] = float(diff[k])
            d[f"at_t_{q}"] = float(a["grids"][g]["t"][k])
        out["grid_state_change"][g] = d
    ea, eb = _event_map(a["events"]), _event_map(b["events"])
    changes, worst = {}, 0.0
    for key in sorted(set(ea) | set(eb), key=lambda k: (ea.get(k) or eb.get(k))["t"]):
        if key in ea and key in eb:
            dt = abs(ea[key]["t"] - eb[key]["t"])
            changes[f"{key[0]}|dir={key[1]}|n={key[2]}"] = dt
            worst = max(worst, dt)
        else:
            changes[f"{key[0]}|dir={key[1]}|n={key[2]}"] = "present in one level only"
    out["event_time_change_s"] = changes
    out["max_event_time_change_s"] = worst
    out["event_counts_identical"] = bool(a["counts"] == b["counts"])
    fa, fb = a["first_F0_exit"], b["first_F0_exit"]
    out["first_exit_exists_in_both"] = bool(fa is not None and fb is not None)
    if fa is not None and fb is not None:
        out["d_t_exit_s"] = abs(fa["t"] - fb["t"])
        out["d_state_at_exit"] = dict(dR=abs(fa["R"] - fb["R"]), dV=abs(fa["V"] - fb["V"]),
                                      F_at_root_a=fa["F"], F_at_root_b=fb["F"])
        sa, sb = a["state_exit_plus_1ms"], b["state_exit_plus_1ms"]
        if sa is not None and sb is not None:
            out["d_state_exit_plus_1ms_own_t_exit"] = {q: abs(sa[q] - sb[q]) for q in ("F", "R", "V")}
        # same absolute time t_exit(a) + 1 ms evaluated on trajectory b
        sb_same = state_with_derivatives(b["run"], p, v, fa["t"] + 1e-3)
        if sa is not None and sb_same is not None:
            out["d_state_exit_plus_1ms_same_absolute_time"] = {q: abs(sa[q] - sb_same[q]) for q in ("F", "R", "V")}
    out["d_t_final_s"] = abs(a["run"]["t_final"] - b["run"]["t_final"])
    return out


def pre_exit_identity(an_n4: dict, an_n6: dict, t_max: float = 1e-3) -> dict:
    """Within one code: max |N4 - N6C| of (F, R, V) on G1 and G2 for t <= 1 ms (declaration report-only
    check RT-U3b.pre_exit_identity) and on the common accepted steps."""
    out = {}
    for g in ("G1", "G2"):
        t = an_n4["grids"][g]["t"]
        m = t <= t_max + 1e-15
        out[g] = {f"max_abs_d{q}": float(np.max(np.abs(an_n4["grids"][g][q][m] - an_n6["grids"][g][q][m])))
                  for q in ("F", "R", "V")} | dict(n_points=int(m.sum()))
    s4, s6 = an_n4["run"]["steps"], an_n6["run"]["steps"]
    m4, m6 = s4["t"] <= t_max, s6["t"] <= t_max
    same_steps = bool(m4.sum() == m6.sum() and np.array_equal(s4["t"][m4], s6["t"][m6]))
    out["accepted_steps_t_le_1ms"] = dict(identical_step_times=same_steps,
                                          max_abs_dy=float(np.max(np.abs(s4["y"][:, m4] - s6["y"][:, m6])))
                                          if same_steps else None, bit_identical=bool(
                                              same_steps and np.array_equal(s4["y"][:, m4], s6["y"][:, m6])))
    return out


def literal_exclusion_mask(events: list[dict], t: np.ndarray, window: float = 10e-6) -> int:
    """Number of grid points within +-10 us of an own located EV-OUT/EV-BIN/EV-X root (re-arm crossings
    included); informational for the comparator's RT-U3b.states_literal_exclusion diagnostic."""
    codes = ("EV-OUT-REARM", "EV-OUT-ENTRY", "EV-BIN-REARM", "EV-BIN-ENTRY", "EV-X-UP", "EV-X-DOWN")
    ts = [e["t"] for e in events if e["code"].startswith(codes)]
    m = np.zeros(t.size, bool)
    for te in ts:
        m |= np.abs(t - te) <= window
    return int(m.sum())


# ---------------------------------------------------------------------------------------------
# 7. Driver self-check against neuron.simulate (same solver arguments, so same step sequence)
# ---------------------------------------------------------------------------------------------

def driver_selfcheck(p: nm.NeuronParams, obs: nm.Observers) -> dict:
    """N4 (no F exit): the accepted steps of this driver equal those of ``nm.simulate`` bit for bit when
    both use ``Protocol.segments``. N6C: ``simulate`` stops at EV-DOM-F (F = -1e-12) just after its
    non-terminal EV-F0 record, which must coincide with this driver's EV-F0-DOWN."""
    proto = nm.Protocol("PT", *PT_ARGS)
    segs = proto.segments(T_END)
    out = {}
    for vn in ("N4", "N6C"):
        v = nm.variant(vn)
        mine = run_case(p, v, IC_U3B, settings=nm.REFERENCE, obs=obs, segments=segs)
        ref = nm.simulate(p, v, proto, IC_U3B, T_END, observer_jump_events="root_only",  # A07.14: inert
                          settings=nm.REFERENCE, observers=obs, stop_at_contact=True)    # (stops at contact)
        d = dict(simulate_stop_reason=ref["stop_reason"], simulate_t_final=ref["t_final"])
        if vn == "N4":
            sm, sr = mine["steps"], ref["steps"]
            d["steps_identical_t"] = bool(np.array_equal(sm["t"], sr["t"]))
            d["steps_identical_y_bitwise"] = bool(np.array_equal(sm["y"], sr["y"]))
            d["max_abs_dy_steps"] = float(np.max(np.abs(sm["y"] - sr["y"]))) if sm["y"].shape == sr["y"].shape \
                else None
            gt = ref["grid"]["t"]
            ym = eval_pieces(mine, gt, side="left")
            d["max_abs_d_simulate_grid_FRV"] = float(np.nanmax(np.abs(
                ym - np.vstack([ref["grid"]["F"], ref["grid"]["R"], ref["grid"]["V"]]))))
            d["stop_reasons_equal"] = bool(ref["stop_reason"] == mine["stop_reason"] == "t_end")
        else:
            f0 = [e for e in ref["events"] if e["code"] == "EV-F0" and e["direction"] < 0]
            mine_down = [r for r in mine["raw"] if r["code"] == "EV-F0-DOWN"]
            domf = [e for e in ref["events"] if e["code"] == "EV-DOM-F"]
            d["simulate_EV_F0_t"] = f0[0]["t"] if f0 else None
            d["driver_EV_F0_DOWN_t"] = mine_down[0]["t"] if mine_down else None
            d["abs_d_t_exit_s"] = abs(f0[0]["t"] - mine_down[0]["t"]) if f0 and mine_down else None
            d["simulate_EV_DOM_F_t"] = domf[0]["t"] if domf else None
            d["simulate_stop_reason_is_EV_DOM_F"] = bool(ref["stop_reason"].endswith("EV-DOM-F"))
            # identical accepted steps up to (not including) the partial step that simulate truncates
            sm, sr = mine["steps"], ref["steps"]
            n = sr["t"].size - 1
            d["steps_identical_before_simulate_stop"] = bool(
                sm["t"].size > n and np.array_equal(sm["t"][:n], sr["t"][:n])
                and np.array_equal(sm["y"][:, :n], sr["y"][:, :n]))
            d["driver_continues_past_exit_to_t_final_s"] = mine["t_final"]
        out[vn] = d
    return out


# ---------------------------------------------------------------------------------------------
# 8. Output writers and orchestration
# ---------------------------------------------------------------------------------------------

def _write_grid_csv(path: Path, g: dict) -> None:
    lines = ["t_s,F,R,V_V"]
    for t, f, r, v_ in zip(g["t"], g["F"], g["R"], g["V"]):
        lines.append(f"{float(t)!r},{float(f)!r},{float(r)!r},{float(v_)!r}")   # float(): numpy 2 repr is 'np.float64(..)'
    Path(path).write_text("\n".join(lines) + "\n")


def _orientation_comparison(decl: dict, an_n6: dict, an_n4: dict) -> dict:
    """Informational only: my values beside the declaration's rounded orientation numbers. These are
    not acceptance values and nothing was tuned to them."""
    o = decl["orientation_not_evidence"]
    fe = an_n6["first_F0_exit"]
    ups = [e for e in an_n6["events"] if e["code"] == "EV-F0-UP"]
    rows = dict(status="INFORMATIONAL ONLY. Orientation numbers are rounded transcriptions by the declaring "
                       "agent; they are not acceptance values; no tuning toward them.")
    if fe is not None:
        s1 = an_n6["state_exit_plus_1ms"] or {}
        rows["N6C"] = dict(
            exit_ms=dict(mine=fe["t"] * 1e3, orientation=o["N6C"]["first_F0_exit_ms"]),
            dFdt_at_exit=dict(mine=fe["dFdt"], orientation=o["N6C"]["dFdt_at_exit_per_s"]),
            V_at_exit=dict(mine=fe["V"], orientation=o["N6C"]["V_at_exit_V"]),
            R_at_exit=dict(mine=fe["R"], orientation=o["N6C"]["R_at_exit"]),
            min_F=dict(mine=an_n6["min_F"]["best_estimate"], orientation=o["N6C"]["min_F"]),
            re_entry_ms=dict(mine=ups[0]["t"] * 1e3 if ups else None, orientation=o["N6C"]["re_entry_ms"]),
            exit_plus_1ms=dict(mine={k: s1.get(k) for k in ("F", "R", "V", "dFdt", "dVdt")},
                               orientation=o["N6C"]["exit_plus_1ms"]),
            F0_crossings_in_horizon=dict(mine=an_n6["counts"]["EV-F0-DOWN"] + an_n6["counts"]["EV-F0-UP"],
                                         orientation=o["N6C"]["F0_crossings_in_horizon"]),
            max_x=dict(mine=an_n6["derived"]["max_x_over_accepted_steps"], orientation=o["N6C"]["max_x"]),
            exit_to_nearest_edge_us=dict(mine=fe["edge_distance_s"] * 1e6,
                                         orientation=o["margins"]["exit_to_nearest_edge_us"]))
    rows["N4"] = dict(F0_crossings=dict(mine=an_n4["counts"]["EV-F0-DOWN"] + an_n4["counts"]["EV-F0-UP"],
                                        orientation=o["N4"]["F0_crossings"]),
                      min_F=dict(mine=an_n4["min_F"]["best_estimate"], orientation=o["N4"]["min_F"]),
                      max_x=dict(mine=an_n4["derived"]["max_x_over_accepted_steps"], orientation=o["N4"]["max_x"]))
    rearm = {}
    for key, name in (("EV-OUT-REARM(h=0mV)", "V_half"), ("EV-OUT-REARM(h=5mV)", "V_half_minus_5mV"),
                      ("EV-OUT-REARM(h=20mV)", "V_half_minus_20mV"), ("EV-BIN-REARM", "Vth")):
        ev = [e for e in an_n6["events"] if e["code"] == key]
        rearm[name] = dict(mine_ms=ev[0]["t"] * 1e3 if ev else None,
                           orientation_ms=o["both_cases"]["observer_rearm_crossings_ms"][name])
    rows["observer_rearm_crossings_N6C"] = rearm
    return rows


def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    """Run RT-U3b for the primary lineage and write ``rt_u3b.json``, grids, steps and ``metadata.json``."""
    root = Path(root).resolve()
    out = Path(out_dir).resolve()
    assert str(out).startswith(str(root)), "output directory must be inside PartII_sims"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    decl = load_declaration(root)
    p = nm.profile(PROFILE)
    obs = nm.observers_for(p)
    chk = check_declaration(decl, p, obs, root)
    G1, G2 = grid_G1(), grid_G2()
    levels = {
        "reference": nm.REFERENCE,                                       # Radau, 1e-11 / 1e-14
        "tol_div10": nm.SolverSettings(rtol=TOL_RERUN["rtol"], atol=TOL_RERUN["atol"]),
        "lsoda_reference_level": nm.SolverSettings(method="LSODA"),
    }
    # record the declared literal rerun floats and what REFERENCE.scaled(0.1) gives
    scaled = nm.REFERENCE.scaled(0.1)
    rerun_note = dict(declared_literal=dict(rtol=TOL_RERUN["rtol"], atol=list(TOL_RERUN["atol"])),
                      floats_used=dict(rtol=repr(levels["tol_div10"].rtol), atol=[repr(a) for a in levels["tol_div10"].atol]),
                      reference_scaled_0p1_equal_to_literal=bool(scaled.rtol == TOL_RERUN["rtol"]
                                                                  and tuple(scaled.atol) == TOL_RERUN["atol"]),
                      max_step_and_first_step_unchanged=bool(levels["tol_div10"].max_step == nm.REFERENCE.max_step
                                                             and levels["tol_div10"].first_step == nm.REFERENCE.first_step))
    ans: dict[str, dict[str, dict]] = {}
    cases = {}
    for case in ("N4", "N6C"):
        v = nm.variant(case)
        ans[case] = {}
        for lvl, st in levels.items():
            run_ = run_case(p, v, IC_U3B, settings=st, obs=obs)
            ans[case][lvl] = analyze_run(run_, p, v, obs, G1, G2)
    # ---- files ------------------------------------------------------------------------------------
    grid_files = {}
    for case in ans:
        for lvl, an in ans[case].items():
            stem = f"rt_u3b_{case.lower()}_{LEVEL_TAG[lvl]}"
            for g in ("G1", "G2"):
                fn = f"{stem}_{g}.csv"
                _write_grid_csv(out / fn, an["grids"][g])
                grid_files[f"{case}/{lvl}/{g}"] = dict(file=fn, sha256=sha256_file(out / fn),
                                                         n_points=int(an["grids"][g]["t"].size))
        stp = ans[case]["reference"]["run"]["steps"]
        np.savez_compressed(out / f"rt_u3b_{case.lower()}_ref_steps.npz", t=stp["t"], F=stp["y"][0],
                            R=stp["y"][1], V=stp["y"][2])
    # ---- per-case records -------------------------------------------------------------------------
    records = {}
    for case in ans:
        v = nm.variant(case)
        ref, fine, lso = ans[case]["reference"], ans[case]["tol_div10"], ans[case]["lsoda_reference_level"]
        rec = dict(case_id=f"RT-U3b/{case}", variant=case, field_law=v.field, resistance=v.resistance,
                   initial_state_FRV=list(IC_U3B), reference=level_record(ref, "reference"),
                   rerun_tol_div10=level_record(fine, "tol_div10"),
                   lsoda_reference_level_informational=level_record(lso, "lsoda_reference_level"))
        rec.update(_exit_block(ref, case))
        rec["first_F0_exit_tol_div10"] = _exit_block(fine, case)
        rec["first_F0_exit_lsoda_informational"] = _exit_block(lso, case)
        rec["change_tol_div10"] = compare_levels(ref, fine, p, v)
        rec["change_radau_vs_lsoda_informational"] = compare_levels(ref, lso, p, v)
        rec["grid_exclusion_diagnostic"] = dict(
            n_G1_points_within_10us_of_own_EVOUT_BIN_X_roots=literal_exclusion_mask(ref["events"], G1),
            n_G2_points_within_10us_of_own_EVOUT_BIN_X_roots=literal_exclusion_mask(ref["events"], G2),
            note="binding comparison applies NO exclusion; counts here are informational for "
                 "RT-U3b.states_literal_exclusion")
        rec["G_min_F_check"] = dict(
            applies=(case == "N4"), min_F_over_accepted_steps=ref["min_F"]["over_accepted_steps"],
            min_F_over_G1=ref["min_F"]["over_G1"], min_F_over_G2=ref["min_F"]["over_G2"],
            lower_bound=GMINF_BOUND,
            ok=bool(min(ref["min_F"]["over_accepted_steps"], ref["min_F"]["over_G1"],
                        ref["min_F"]["over_G2"]) >= GMINF_BOUND) if case == "N4" else None)
        records[case] = rec
    pre = pre_exit_identity(ans["N4"]["reference"], ans["N6C"]["reference"])
    pre_div10 = pre_exit_identity(ans["N4"]["tol_div10"], ans["N6C"]["tol_div10"])
    selfcheck = driver_selfcheck(p, obs)
    # ---- summary and verdict-relevant flags (no pass/fail on comparator checks: needs the peer) ---
    ex_n6, ex_n4 = records["N6C"]["first_F0_exit"], records["N4"]["first_F0_exit"]
    va_ok_all = all(ans[c][l]["validity_all_ok"] for c in ans for l in ("reference", "tol_div10"))
    summary = dict(
        id=RT_ID, lineage="primary (Python, scipy Radau analytic Jacobian)", date=date,
        N6C_first_F0_exit_exists=ex_n6 is not None, N4_first_F0_exit_exists=ex_n4 is not None,
        N6C_t_exit_s=None if ex_n6 is None else ex_n6["t"],
        N6C_exit_state_RV=None if ex_n6 is None else [ex_n6["R"], ex_n6["V"]],
        N6C_state_exit_plus_1ms=records["N6C"]["state_exit_plus_1ms"],
        counts={c: records[c]["reference"]["counts"] for c in records},
        validity_assertions_all_ok_reference_and_div10=va_ok_all,
        validity={c: {k: v_["ok"] for k, v_ in records[c]["reference"]["validity"].items()} for c in records},
        G_min_F_N4=records["N4"]["G_min_F_check"],
        change_tol_div10={c: dict(
            max_grid_change_G1={q: records[c]["change_tol_div10"]["grid_state_change"]["G1"][f"max_abs_d{q}"] for q in "FRV"},
            max_grid_change_G2={q: records[c]["change_tol_div10"]["grid_state_change"]["G2"][f"max_abs_d{q}"] for q in "FRV"},
            max_event_time_change_s=records[c]["change_tol_div10"]["max_event_time_change_s"],
            d_t_exit_s=records[c]["change_tol_div10"].get("d_t_exit_s"),
            d_state_exit_plus_1ms_own=records[c]["change_tol_div10"].get("d_state_exit_plus_1ms_own_t_exit"),
            counts_identical=records[c]["change_tol_div10"]["event_counts_identical"]) for c in records},
        pre_exit_identity_report_only=pre, driver_selfcheck=selfcheck,
        wall_time_s={c: {l: ans[c][l]["run"]["wall_time_s"] for l in ans[c]} for c in ans})
    result = dict(
        id=RT_ID, title=decl["title"], definition_verbatim=decl["definition_verbatim"],
        declaration=dict(file=A02_JSON_REL, sha256=chk["declaration_sha256"], status=decl["status"],
                         declared_on=decl["declared_on"]),
        lineage="primary (Python)", date=date,
        profile=PROFILE, params=nm.PROFILES[PROFILE].__dict__,
        observers=dict(Vth_V=obs.Vth, V_half_V=obs.V_half, h_values_V=list(obs.h_values),
                       initial_arming="all observers start DISARMED (V0 = 0.72 V above every level)"),
        protocol=dict(input="PT(0.8 V, 2 ms, 0.5, 5)", edge_times_s=list(EDGE_TIMES_DECLARED),
                      segments_used=[list(s) for s in ans["N4"]["reference"]["run"]["segments"]],
                      initial_condition=dict(id="IC-U3b", F=IC_U3B[0], R=IC_U3B[1], V_V=IC_U3B[2]),
                      horizon_s=T_END, continuation_through_F0=(
                          "F component of EV-DOM NON-TERMINAL for RT-U3b (declared). The interval F < 0 is a "
                          "labelled mathematical continuation (class C-DX under N6C); no physical claim may "
                          "rest on it. No clipping, projection or state modification."),
                      event_detection="explicit root-finding callbacks of scipy solve_ivp on the dense output; "
                                      "pulse edges are hard stops with restart (first_step 1e-9 s)",
                      count_keys=COUNT_KEYS,
                      Rd_root_classification="root of Rd - 1 ohm is recorded as EV-GUARD; roots of R, V, V - Vmax "
                                              "(audit margins) as EV-DOM-OTHER (declaration lists them under "
                                              "EV-DOM-OTHER; the count-key list has EV-GUARD separately)"),
        integrators=dict(reference=nm.REFERENCE.as_dict(), tol_div10=levels["tol_div10"].as_dict(),
                         lsoda_informational=levels["lsoda_reference_level"].as_dict(), rerun_floats=rerun_note,
                         IV_S="not applicable (bare S4 cannot run in SPICE), as for RT-U3"),
        grids=dict(G1=dict(definition="t_k = k/25000.0, k = 0..250", n_points=int(G1.size)),
                   G2=dict(definition="t_j = (1000.0 + j)/1.0e6, j = 0..2000", n_points=int(G2.size)),
                   evaluation="own dense output (solve_ivp interpolant); at a grid time equal to an edge the "
                              "earlier piece is used (state continuous)", files=grid_files),
        cases=records,
        pre_exit_identity_report_only=dict(reference_level=pre, tol_div10_level=pre_div10),
        driver_selfcheck_vs_neuron_simulate=selfcheck,
        orientation_comparison_informational=_orientation_comparison(decl, ans["N6C"]["reference"],
                                                                    ans["N4"]["reference"]),
        summary=summary)
    write_json(out / "rt_u3b.json", result)
    write_json(out / "rt_u3b_summary.json", summary)
    wall = time.perf_counter() - t0
    _write_metadata(root, out, date, argv, result, wall)
    return result


def _write_metadata(root: Path, out: Path, date: str, argv: list[str], result: dict, wall: float) -> None:
    import scipy
    here = Path(__file__).resolve().parent
    code_files = [here / "neu_rtu3b.py", here / "neuron.py", here / "__init__.py",
                  here.parent / "tests" / "test_neu_rtu3b.py"]
    doc_files = [root / A02_JSON_REL, root / "verify/amendments/A02_jacobian_reference_and_protocol.md",
                 root / "verify/amendments/A01_arithmetic_and_declarations.md",
                 root / "verify/neu_tolerances.json", root / "verify/neu_tolerances.central.json",
                 root / "specs/inventory.md", root / "specs/decisions.md",
                 root / "specs/model_1m1t1r_neuron.md", root / "reports/gate_neu.md"]
    gate_meta = root / "data/gates/neu/primary/metadata.json"
    gate_hash = None
    if gate_meta.exists():
        gate_hash = json.loads(gate_meta.read_text()).get("code_sha256", {}).get("models/primary/partii_models/neuron.py")
    neuron_hash = sha256_file(here / "neuron.py")
    meta = dict(
        id=RT_ID, gate="GATE-NEU (inventory.md 2.7), amendment A02.2", lineage="primary (Python)", date=date,
        command_line=" ".join(argv), cwd=os.getcwd(),
        reproduce_command=("cd PartII_sims/models/primary && PYTHONDONTWRITEBYTECODE=1 nice -n 10 env "
                           "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 "
                           "python3 -B -m partii_models.neu_rtu3b --date " + date),
        environment=dict(OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                         OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS"),
                         JULIA_NUM_THREADS=os.environ.get("JULIA_NUM_THREADS"),
                         niceness=os.nice(0) if hasattr(os, "nice") else None,
                         load_average_1_5_15=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
                         cpu_count=os.cpu_count(),
                         timing_note="wall times are noisy: the laptop was heavily loaded by other jobs "
                                     "(see load_average); the runs are single-threaded and niced"),
        versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                      platform=platform.platform()),
        code_sha256={str(f.relative_to(root)): sha256_file(f) for f in code_files if f.exists()},
        neuron_py_sha256=neuron_hash, neuron_py_sha256_in_GATE_NEU_metadata=gate_hash,
        neuron_py_unchanged_since_GATE_NEU=bool(gate_hash == neuron_hash),
        neuron_py_used_by="import only (not edited)",
        declaration_sha256=sha256_file(root / A02_JSON_REL),
        input_sha256={str(f.relative_to(root)): sha256_file(f) for f in doc_files if f.exists()},
        wall_time_total_s=wall,
        outputs={f.name: sha256_file(f) for f in sorted(out.iterdir()) if f.is_file() and f.name != "metadata.json"},
        json_note="non-finite floats are written as the strings 'nan', 'inf', '-inf'",
        scope_note="Primary-lineage output only. The primary_vs_independent comparison and the RT-U3b "
                   "verdict belong to the gate judge after the independent lineage has run.")
    write_json(out / "metadata.json", meta)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=root / "data/gates/neu/rtu3b/primary",
                    help="output directory (must be inside PartII_sims)")
    ap.add_argument("--date", default="unknown", help="date string recorded in metadata.json")
    args = ap.parse_args(argv[1:])
    res = run(root, args.out_dir, args.date, argv)
    s = res["summary"]
    print(json.dumps(_jsonable(dict(
        N6C_exit=s["N6C_first_F0_exit_exists"], N4_exit=s["N4_first_F0_exit_exists"], t_exit_s=s["N6C_t_exit_s"],
        validity_all_ok=s["validity_assertions_all_ok_reference_and_div10"], out_dir=str(args.out_dir))), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
