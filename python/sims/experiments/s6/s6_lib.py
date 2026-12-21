"""Shared primary (Python) machinery for the Section 6 wave-1 runs R00-R06.

Cells (newspec_section06.md as amended by A06; model_nbo2.md §5.2-AC):
  * AC (A06.8 §3.1): C dv/dt = (Vin - v)/Rs - G(T) v, Cth dT/dt = G v^2 - (T - Tamb)/Rth_X(T),
    Rs = R_L + R_e.  Implemented by SUBSTITUTION S (A06.8: "the V2 equations with Re -> 0 and
    RL -> Rs"): the gated primary V2 code ``nbo2.Network`` is called with ``Re = 0`` and a Cell
    whose ``RL`` field holds Rs = R_L + 300 Ohm.  R_e = 300 Ohm is therefore inside Rs.
  * F11 (A06.7 §3.0): C dv/dt = I0 - G(T) v (bare core, no R_e at the capacitor node).
  * F11-V1 (A06.7 §3.0): C dV/dt = I0 - G V/(1 + Re G), Cth dT/dt = G V^2/(1 + Re G)^2 - ...
Integration, events, cycle statistics, balance identities (AC) and the gated plain monodromy
are the GATE-NBO2 code ``nbo2_transients`` (unchanged, imported).

Declared before any trajectory run (wave 1, 2026-11-26):
  * mu2, "the primary's variational value" for §8.2a (mu_ref): ln|mu2| from the variational
    equations integrated in continuous-QR (polar) form along one period, with the saltation
    matrix applied at every Form A switch (``monodromy_qr``), at the end of the rtol ladder
    (LADDER_TIGHT: rtol 1e-11).  Reason: planar relaxation cycles of this model can have
    |mu2| far below float64 resolution (the gate_nbo2.py comment quotes ~1e-165 for the V2
    cell at PS-1; that V2 magnitude was in view when this method was chosen), so the plain
    eigenvalue of the 2x2 monodromy matrix returns roundoff there.  The QR form carries
    ln r22 directly and never underflows.  ln|mu2| is the reported quantity; mu2 = exp(ln|mu2|)
    is also printed (it may underflow to 0.0 in float64, flagged).  The gated plain-eigenvalue
    route (``nbo2_transients.monodromy_cell``) and its planar closed form, and the
    finite-difference return map (``return_map_fd``), are reported beside it.  NOTE: with q1
    started on the flow direction, the QR transverse exponent and the Liouville closed form are
    the same integral analytically; their agreement is a numerical-consistency check, not an
    independent method.
  * Horizon rule (E6.06 C1, E6.00): base horizon H0 per driver; if the run oscillates (>= 3
    E_T events), the equilibrium tests fail and H0 < 60 P, the run is repeated with
    H = 62 P rounded up to 0.5 us.  If no label is reached, one rerun at 4 H (E6.06
    'undecided' rule); its cycle tests are the same C1-C6 (C4 at 8 H and at 4 H tight).
  * Exit report (A06.14, DR3): over the whole periods of W for cycle runs, over the whole
    horizon otherwise; crossings of 2000 K and of TC root-refined on the dense output; max|v|
    (core) and max|i| (device current through the core) refined to the stationary point on the
    dense output.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]          # PartII_sims
sys.path.insert(0, str(ROOT / "models" / "primary"))
from partii_models import nbo2 as nb                # noqa: E402
from partii_models import nbo2_transients as tr      # noqa: E402

P64 = nb.DEFAULT
P_AC = replace(P64, Re=0.0)        # substitution S (A06.8): R_e -> 0, R_L -> R_s
RE = 300.0
T_SCALE, TIME_UNIT = tr.T_SCALE, tr.TIME_UNIT
T_FIT_MAX = 2000.0                 # FIT-SAMPLED upper end (A06.14)
V_FIT_MAX = 1.5                    # FIT-SAMPLED v range [0, 1.5] V (A06.14)

PRODUCTION = tr.PRODUCTION                      # rtol 1e-9, atol 1e-10 V / 1e-6 K, max_step 2 ns (§5.2)
LADDER_TIGHT = tr.LADDER_TIGHT                  # rtol 1e-11 (atol / 100)
LADDER_LOOSE = PRODUCTION.divided(0.01)         # rtol 1e-7  (atol * 100), the §5.2 ladder's first rung

PARAM_PROVENANCE = {
    "A": "S-MES Table I", "d": "S-MES Table I", "Ea": "S-MES Table I (unit read as eV, D2)",
    "kB": "S-MES Table I (8.62e-5, unit read as eV/K, D2)", "Cth": "S-MES Table I", "sigma0": "S-MES Table I",
    "TC": "S-MES Table I", "beta": "S-MES Table I (unused)", "Tamb": "S-MES Table I",
    "Rins": "S-MES Table I", "Rmet": "S-MES Table I", "Re": "S-MES Fig. 1 caption p.4979",
    "g": "S-MES text after Eq. (23)", "c": "S-MES text after Eq. (20)", "a0": "S-MES Fig. 3(a) legend",
    "a1": "S-MES Fig. 3(a) legend (unused)", "kB_slope": "S-MES Eq. (11) (Form B slope, K^-1 implied)",
    "w": "legacy Form C width (unused here)",
}


def env_threads_ok() -> dict:
    return {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


CODE_FILES = [
    "experiments/s6/s6_lib.py",
    "models/primary/partii_models/nbo2.py",
    "models/primary/partii_models/nbo2_transients.py",
]


def code_hashes(extra=()) -> dict:
    return {f: sha256_file(ROOT / f) for f in list(CODE_FILES) + list(extra)}


def platform_info() -> dict:
    import mpmath
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "mpmath": mpmath.__version__, "platform": platform.platform(), "machine": platform.machine(),
            "threads_env": env_threads_ok()}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, float):
        if math.isnan(o):
            return "NaN"
        if math.isinf(o):
            return "Infinity" if o > 0 else "-Infinity"
        return o
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    if isinstance(o, np.complexfloating):
        return {"re": float(o.real), "im": float(o.imag)}
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(jsonable(obj), f, indent=1, sort_keys=False)


def write_sha256sums(folder: Path, name: str = "SHA256SUMS") -> None:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != name)
    with open(folder / name, "w") as f:
        for p in files:
            f.write(f"{sha256_file(p)}  {p.relative_to(folder)}\n")


# =============================================================================================
# Cells
# =============================================================================================
def ac_net(Vin: float, form: str, RL: float = 1000.0, C: float = 1e-10) -> nb.Network:
    """AC by substitution S: nbo2.Network(Cell(Vin, RL -> Rs = RL + 300 Ohm, C), Re = 0)."""
    return nb.Network(nb.Cell(Vin=float(Vin), RL=float(RL) + RE, C=float(C)), form, n=1, p=P_AC)


@dataclass(frozen=True)
class F11Cell:
    I0: float = 0.34e-3
    C: float = 1e-10


@dataclass(frozen=True)
class F11Net:
    """F11 (variant='F11', C across the bare core) and F11-V1 (variant='F11-V1', C across M*),
    A06.7 §3.0; state x = [V_node, T] with V_node = v (F11) or V (F11-V1)."""

    variant: str
    form: str
    cell: F11Cell = field(default_factory=F11Cell)
    n: int = 1
    p: nb.NbO2Params = field(default=P64)

    def __post_init__(self):
        if self.variant not in ("F11", "F11-V1"):
            raise ValueError(self.variant)

    @property
    def Re_node(self) -> float:
        return 0.0 if self.variant == "F11" else self.p.Re

    @property
    def pe(self) -> nb.NbO2Params:
        return P_AC if self.variant == "F11" else self.p

    def split(self, V, T):
        """(core voltage v, device current i) at node voltage V."""
        return nb.electrode_split(V, T, self.pe)

    def rhs(self, x, metallic):
        V, T = x[0], x[1]
        i = float(nb.electrode_split(V, T, self.pe)[1])
        dV = (self.cell.I0 - i) / self.cell.C
        dT = float(nb.dTdt_terminal(V, T, self.form, self.pe, metallic[0]))
        return np.array([dV, dT])

    def jac(self, x, metallic):
        V, T = float(x[0]), float(x[1])
        Y, Yp, H, _ = nb._YH(T, self.pe)
        return np.array([
            [-float(Y) / self.cell.C, -float(Yp) * V / self.cell.C],
            [2.0 * float(H) * V / self.p.Cth, float(nb.thermal_dfdT(V, T, self.form, self.pe, metallic[0]))],
        ])

    def node_dTdt(self, x, j, metallic_j):
        return float(nb.dTdt_terminal(x[0], x[1], self.form, self.pe, metallic_j))

    def core_voltage(self, x):
        return nb.electrode_split(x[:1], x[1:], self.pe)[0]


def describe_net(net) -> dict:
    if hasattr(net, "describe"):
        return net.describe()
    if isinstance(net, F11Net):
        return {"cell": net.variant, "form": net.form, "form_alias": nb.FORM_ALIASES[net.form],
                "I0_A": net.cell.I0, "C_F": net.cell.C, "Re_at_capacitor_node_ohm": net.Re_node,
                "equations": "A06.7 §3.0 " + ("C dv/dt = I0 - G v" if net.variant == "F11" else "C dV/dt = I0 - G V/(1+Re G)")}
    return {"cell": "AC", "form": net.form, "form_alias": nb.FORM_ALIASES[net.form], "Vin_V": net.cell.Vin,
            "RL_ohm": net.cell.RL - RE, "Re_ohm": RE, "Rs_ohm": net.cell.RL, "C_F": net.cell.C,
            "implementation": "substitution S (A06.8): nbo2.Network with Re = 0 and Cell.RL = Rs = RL + Re",
            "equations": "A06.8 §3.1 AC: C dv/dt = (Vin - v)/Rs - G v; Cth dT/dt = G v^2 - (T - Tamb)/Rth"}


def core_v_and_i(net, X: np.ndarray):
    """Core voltage and device (core) current along states X (2 x N)."""
    if hasattr(net, "core_v_i"):
        return net.core_v_i(X)
    V, T = X[0], X[1]
    pe = net.pe if isinstance(net, F11Net) else P_AC
    v, i = nb.electrode_split(V, T, pe)
    return np.asarray(v), np.asarray(i)


# =============================================================================================
# Pre-run checks: Jacobian vs central differences; frozen test vectors
# =============================================================================================
def jac_fd_check(net, x, metallic, rel_step: float = 1e-6) -> dict:
    """Analytic J against a central-difference J (step 1e-6 relative per component; E6.03 (c))."""
    x = np.asarray(x, float)
    J = net.jac(x, metallic)
    Jfd = np.zeros_like(J)
    for k in range(2):
        h = rel_step * max(abs(x[k]), 1e-3)
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        Jfd[:, k] = (net.rhs(xp, metallic) - net.rhs(xm, metallic)) / (2 * h)
    rel = np.abs(Jfd - J) / np.maximum(np.abs(J), 1e-300)
    return {"x": x.tolist(), "metallic": metallic, "J": J.tolist(), "J_fd": Jfd.tolist(),
            "max_rel": float(np.max(rel)), "pass_1e-6": bool(np.max(rel) < 1e-6)}


def _tv_rows(groups) -> list:
    import csv
    rows = []
    with open(ROOT / "specs" / "testvec_nbo2.csv") as f:
        for r in csv.DictReader(f):
            if r["group"] in groups:
                rows.append(r)
    return rows


def _tv_pass(x, r) -> tuple:
    val, rt, at = float(r["value"]), float(r["rel_tol"]), float(r["abs_tol"] or 0)
    tol = max(rt * abs(val), at)
    return abs(x - val) <= tol, abs(x - val), tol


def testvec_check_cells() -> dict:
    """F11_rhs, F11V1_rhs (NB294-NB311) and G7AC_cell_rhs rows against the nets used here."""
    out = []
    for r in _tv_rows({"F11_rhs", "F11V1_rhs", "G7AC_cell_rhs"}):
        form = r["rth_form"] or "A"
        Tstr = r["T_K"]
        met = None
        if Tstr.endswith("+"):
            Tstr, met = Tstr[:-1], True
        T = float(Tstr)
        if form == "A" and met is None:
            met = T > P64.TC
        if form != "A":
            met = None
        if r["group"] == "G7AC_cell_rhs":
            net = ac_net(float(r["Vin_V"]), form, RL=float(r["RL_ohm"]), C=float(r["C_F"]))
            x = np.array([float(r["v_core_V"]), T])
        elif r["group"] == "F11_rhs":
            net = F11Net("F11", form)
            x = np.array([float(r["v_core_V"]), T])
        else:
            net = F11Net("F11-V1", form)
            x = np.array([float(r["v_m_V"]), T])
        f = net.rhs(x, (met,))
        q = r["quantity"]
        val = f[0] if q.startswith("dv/dt") or q.startswith("dV/dt") else f[1]
        ok, err, tol = _tv_pass(val, r)
        out.append({"id": r["id"], "group": r["group"], "quantity": q, "form": r["rth_form"], "x": x.tolist(),
                    "value_ref": float(r["value"]), "value": float(val), "abs_err": err, "tol": tol, "pass": bool(ok)})
    return {"rows": out, "n": len(out), "n_pass": sum(o["pass"] for o in out), "all_pass": all(o["pass"] for o in out)}


# =============================================================================================
# Dense-output helpers
# =============================================================================================
def sample_traj(traj: tr.Trajectory, t: np.ndarray) -> np.ndarray:
    """SI states at times t (vectorised per segment)."""
    t = np.asarray(t, float)
    X = np.empty((2 * traj.net.n, len(t)))
    tau = t / TIME_UNIT
    starts = np.array([s.tau0 for s in traj.segments])
    idx = np.clip(np.searchsorted(starts, tau, side="right") - 1, 0, len(traj.segments) - 1)
    for k in np.unique(idx):
        sel = idx == k
        X[:, sel] = traj.segments[k].sol(tau[sel]) * traj.scale[:, None]
    return X


def fine_times(traj: tr.Trajectory, t_a: float, t_b: float, sub: int = 8) -> np.ndarray:
    """Accepted step times in [t_a, t_b] refined by ``sub`` sub-points per step, plus the ends."""
    pts = np.union1d(traj.step_times_between(t_a, t_b), [t_a, t_b])
    if len(pts) < 2:
        return pts
    fr = np.linspace(0.0, 1.0, sub + 1)[:-1]
    tt = (pts[:-1, None] + (pts[1:] - pts[:-1])[:, None] * fr[None, :]).ravel()
    return np.union1d(tt, [t_b])


def _crossings_of(traj, g: Callable, tt: np.ndarray, vals: np.ndarray) -> list:
    """(t, direction) roots of g(x(t)) located from sign changes of vals on tt, brentq refined."""
    out = []
    s = np.sign(vals)
    for k in np.nonzero(s[:-1] * s[1:] < 0)[0]:
        a, b = tt[k], tt[k + 1]
        fa = g(traj.x(a))
        fb = g(traj.x(b))
        if fa * fb < 0:
            r = brentq(lambda u: g(traj.x(u)), a, b, xtol=1e-22, rtol=4 * np.finfo(float).eps, maxiter=200)
        else:
            r = 0.5 * (a + b)
        out.append((float(r), +1 if vals[k + 1] > vals[k] else -1))
    return out


def refined_max(traj, fun_of_X: Callable, tt: np.ndarray, X: np.ndarray, n_cand: int = 3) -> tuple:
    """max over the dense output of fun_of_X(X) (vector of length N), refined around the top
    candidates by bounded scalar maximisation on the dense output."""
    vals = fun_of_X(X)
    order = np.argsort(vals)[::-1]
    best_v, best_t = -np.inf, None
    used = []
    for k in order:
        if len(used) >= n_cand:
            break
        if any(abs(k - u) <= 2 for u in used):
            continue
        used.append(k)
        lo, hi = tt[max(k - 1, 0)], tt[min(k + 1, len(tt) - 1)]
        if hi <= lo:
            cand_v, cand_t = vals[k], tt[k]
        else:
            res = minimize_scalar(lambda u: -float(fun_of_X(traj.x(u)[:, None])[0]), bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-20 + 1e-15 * abs(hi), "maxiter": 200})
            cand_v, cand_t = (-res.fun, res.x) if -res.fun >= vals[k] else (vals[k], tt[k])
        if cand_v > best_v:
            best_v, best_t = float(cand_v), float(cand_t)
    return best_v, best_t


# =============================================================================================
# Exit report  (A06.14, DR3)
# =============================================================================================
def exit_report(traj: tr.Trajectory, period_bounds: Optional[np.ndarray] = None) -> dict:
    """A06.14 exit report.  Cycle runs: ``period_bounds`` = E_T times bounding the whole periods
    of W (21 values for 20 periods).  Otherwise the whole horizon.

    Reported: T_min, T_max; per period the time-weighted fraction with T > 2000 K and with
    T > TC (crossing times root-refined on the dense output; TC crossings of Form A are the
    switch events); the phase interval of each exit (T > 2000 K, v > 1.5 V, v < 0) within the
    period; max|v| (core) and max|i| (device current through the core), refined on the dense
    output.  Also (informational): max|i_source| for the AC, the fraction with |i| > 1 mA and
    with |v_node| > 0.95 V (the quasi-static window 'about 1 mA and 0.95 V')."""
    net, p = traj.net, traj.net.p
    if period_bounds is None:
        t_a, t_b = traj.t_start, traj.t_end
        bounds = np.array([t_a, t_b])
        scope = "whole_horizon"
    else:
        bounds = np.asarray(period_bounds, float)
        t_a, t_b = float(bounds[0]), float(bounds[-1])
        scope = f"whole periods of W ({len(bounds) - 1} periods)"
    tt = fine_times(traj, t_a, t_b, sub=8)
    X = sample_traj(traj, tt)
    V, T = X[0], X[1]
    v, i = core_v_and_i(net, X)
    # --- crossings
    def g_T2000(x):
        return x[1] - T_FIT_MAX

    def g_v15(x):
        return float(core_v_and_i(net, x[:, None])[0][0]) - V_FIT_MAX

    def g_v0(x):
        return float(core_v_and_i(net, x[:, None])[0][0])

    cr = {"T>2000K": _crossings_of(traj, g_T2000, tt, T - T_FIT_MAX),
          "v>1.5V": _crossings_of(traj, g_v15, tt, v - V_FIT_MAX),
          "v<0": [(t, -d) for (t, d) in _crossings_of(traj, g_v0, tt, v)]}
    # TC crossings: Form A from switch events (exact), Forms B/C from the E_T level events
    tc_up = [t for t in traj.event_times("ETup") if t_a <= t <= t_b]
    tc_dn = [t for t in traj.event_times("ETdown") if t_a <= t <= t_b]
    cr["T>TC"] = sorted([(float(t), +1) for t in tc_up] + [(float(t), -1) for t in tc_dn])
    init_above = {"T>2000K": bool(T[0] > T_FIT_MAX), "v>1.5V": bool(v[0] > V_FIT_MAX), "v<0": bool(v[0] < 0),
                  "T>TC": bool(traj.x(t_a + 1e-15)[1] > p.TC) if net.form != "A" else bool(traj.metallic_at(t_a + 1e-15)[0])}

    def intervals(name):
        above = init_above[name]
        start = t_a if above else None
        ivs = []
        for t, d in cr[name]:
            if d > 0 and not above:
                above, start = True, t
            elif d < 0 and above:
                ivs.append((start, t))
                above, start = False, None
        if above:
            ivs.append((start, t_b))
        return ivs

    per_period = []
    summary = {}
    for name in ("T>2000K", "T>TC", "v>1.5V", "v<0"):
        ivs = intervals(name)
        fr, ph = [], []
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            P = b - a
            tot = 0.0
            phk = []
            for (s, e) in ivs:
                s2, e2 = max(s, a), min(e, b)
                if e2 > s2:
                    tot += e2 - s2
                    phk.append([(s2 - a) / P, (e2 - a) / P])
            fr.append(tot / P)
            ph.append(phk)
        summary[name] = {"fraction_per_period": fr, "fraction_mean": float(np.mean(fr)), "fraction_max": float(np.max(fr)),
                         "fraction_min": float(np.min(fr)), "phase_intervals_per_period": ph,
                         "n_intervals_total": int(sum(len(x) for x in ph)),
                         "crossing_times_s": [c[0] for c in cr[name]][:400]}
    # --- maxima
    vmax, t_vmax = refined_max(traj, lambda XX: np.abs(core_v_and_i(net, XX)[0]), tt, X)
    imax, t_imax = refined_max(traj, lambda XX: np.abs(core_v_and_i(net, XX)[1]), tt, X)
    Tmax, t_Tmax = refined_max(traj, lambda XX: XX[1], tt, X)
    Tmin, t_Tmin = refined_max(traj, lambda XX: -XX[1], tt, X)
    out = {"scope": scope, "t_window_s": [t_a, t_b], "n_periods": len(bounds) - 1,
           "T_min_K": -Tmin, "T_max_K": Tmax, "t_T_max_s": t_Tmax,
           "max_abs_v_core_V": vmax, "t_max_abs_v_s": t_vmax, "max_abs_i_A": imax, "t_max_abs_i_s": t_imax,
           "i_definition": "device current through the core, i = G(T) v",
           "exits": summary}
    if not isinstance(net, F11Net) and hasattr(net, "cell"):
        isrc = (net.cell.Vin - V) / net.cell.RL
        out["max_abs_i_source_A_informational"] = float(np.max(np.abs(isrc)))
    # quasi-static window fractions (informational, sampled on the fine grid, time-weighted)
    dt = np.diff(tt)
    mid = 0.5 * (np.abs(i[:-1]) + np.abs(i[1:]))
    out["informational_fraction_abs_i_gt_1mA_sampled"] = float(np.sum(dt[(mid > 1e-3)]) / (t_b - t_a))
    vn = 0.5 * (np.abs(V[:-1]) + np.abs(V[1:]))
    out["informational_fraction_abs_vnode_gt_0.95V_sampled"] = float(np.sum(dt[(vn > 0.95)]) / (t_b - t_a))
    out["fit_sampled_exit_any"] = bool(Tmax > T_FIT_MAX or vmax > V_FIT_MAX or (-Tmin) < 275.0 or summary["v<0"]["n_intervals_total"] > 0)
    return out


# =============================================================================================
# Floquet multiplier: continuous-QR variational equations with saltation (declared mu_ref)
# =============================================================================================
def monodromy_qr(net, x_sec, tol: tr.Tolerances = LADDER_TIGHT, delay_s: float = 5e-9,
                 max_period_s: float = 5e-6) -> dict:
    """Variational equations along one period from a section state x_sec on T = TC (upward
    crossing; Form A starts on the metallic branch), integrated in continuous-QR form in scaled
    coordinates y = (V, T/1000 K), tau = t/1e-7 s:
        Phi = Q(phi) R,  q1 = (cos phi, sin phi), q2 = (-sin phi, cos phi),
        dphi/dtau = q2^T J q1,  d ln r11/dtau = q1^T J q1,  d ln r22/dtau = q2^T J q2,
    with Phi(0) = Q(phi0), phi0 the direction of the flow at x_sec (so R(0) = I).
    Form A: at each switch Phi <- S Phi with S = diag(1, f+_T/f-_T); S Q = Q~ R~ (positive
    diagonal), phi <- angle(Q~), ln r_ii += ln R~_ii.  Grazing (|f-_T| < 1e-6 jump) logged and
    excluded.  Period ends at the next upward switch (Form A, after its saltation) or the next
    upward T = TC crossing after ``delay_s`` (Forms B/C).
    Returns ln|mu2| = ln r22(P) (mu_ref), the closures ln r11(P) (trivial multiplier, should be 0)
    and the flow-direction alignment error, and the planar closed form ln mu2 = int tr J + sum ln(f+/f-)
    by adaptive quadrature along the same dense output."""
    p, form = net.p, net.form
    scale = np.array([1.0, T_SCALE])
    D, Dinv = np.diag(scale), np.diag(1.0 / scale)

    def fs(y, m):
        return TIME_UNIT * net.rhs(y * scale, m) / scale

    def Js(y, m):
        return TIME_UNIT * Dinv @ net.jac(y * scale, m) @ D

    m = (True,) if form == "A" else (None,)
    y0 = np.asarray(x_sec, float) / scale
    f0 = fs(y0, m)
    phi0 = math.atan2(f0[1], f0[0])
    z = np.array([y0[0], y0[1], phi0, 0.0, 0.0])
    atol = np.array([tol.atol_V, tol.atol_T / T_SCALE, 1e-12, 1e-10, 1e-10])

    def faug(tt, zz, m):
        y = zz[:2]
        c, s = math.cos(zz[2]), math.sin(zz[2])
        q1, q2 = np.array([c, s]), np.array([-s, c])
        J = Js(y, m)
        return np.r_[fs(y, m), q2 @ J @ q1, q1 @ J @ q1, q2 @ J @ q2]

    def jaug(tt, zz, m):
        y = zz[:2]
        c, s = math.cos(zz[2]), math.sin(zz[2])
        q1, q2 = np.array([c, s]), np.array([-s, c])
        J = Js(y, m)
        A = np.zeros((5, 5))
        A[:2, :2] = J
        a11, a12, a21, a22 = q1 @ J @ q1, q1 @ J @ q2, q2 @ J @ q1, q2 @ J @ q2
        A[2, 2] = a22 - a11
        A[3, 2] = a21 + a12
        A[4, 2] = -(a12 + a21)
        for k in range(2):
            h = 1e-7 * max(1.0, abs(y[k]))
            e = np.zeros(2)
            e[k] = h
            dJ = (Js(y + e, m) - Js(y - e, m)) / (2 * h)
            A[2, k] = q2 @ dJ @ q1
            A[3, k] = q1 @ dJ @ q1
            A[4, k] = q2 @ dJ @ q2
        return A

    tau = 0.0
    tau_stop = max_period_s / TIME_UNIT
    delay_tau = delay_s / TIME_UNIT
    segs, salt_log = [], []
    jump = nb.formA_jump(p)
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "n_steps": 0}
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    while True:
        mm = m
        if form == "A":
            ev = tr._event(lambda tt, zz: zz[1] * T_SCALE - p.TC, True, -1.0 if mm[0] else 1.0)
            t_end = tau_stop
        elif tau < delay_tau:
            ev, t_end = None, delay_tau
        else:
            ev, t_end = tr._event(lambda tt, zz: zz[1] * T_SCALE - p.TC, True, 1.0), tau_stop
        res = solve_ivp(lambda tt, zz: faug(tt, zz, mm), (tau, t_end), z, method="Radau",
                        jac=lambda tt, zz: jaug(tt, zz, mm), rtol=tol.rtol, atol=atol,
                        max_step=tol.max_step_s / TIME_UNIT, events=[ev] if ev else None, dense_output=True)
        if res.status == -1:
            raise RuntimeError(f"monodromy_qr: solve_ivp failed: {res.message}")
        for k in ("nfev", "njev", "nlu"):
            stats[k] += int(getattr(res, k))
        stats["n_steps"] += len(res.t) - 1
        segs.append(tr.Segment(tr._StateSol(res.sol, 2), tau, float(res.t[-1]), mm, res.t.copy(), res.y[:2].copy()))
        tau, z = float(res.t[-1]), res.y[:, -1].copy()
        if ev is None:
            if abs(z[1] * T_SCALE - p.TC) < 1.0:
                raise RuntimeError("monodromy_qr: delay too short")
            continue
        if res.status != 1:
            raise RuntimeError("monodromy_qr: no section return within max_period_s")
        if form == "A":
            x_ev = z[:2] * scale
            f_minus = net.node_dTdt(x_ev, 0, mm[0])
            f_plus = net.node_dTdt(x_ev, 0, not mm[0])
            grazing = abs(f_minus) < tr.GRAZING_FRACTION * jump
            ratio = f_plus / f_minus
            entry = {"t_s": tau * TIME_UNIT, "direction": -1 if mm[0] else 1, "f_minus": f_minus, "f_plus": f_plus,
                     "ratio": ratio, "grazing": bool(grazing)}
            if not grazing:
                c, s = math.cos(z[2]), math.sin(z[2])
                Q = np.array([[c, -s], [s, c]])
                S = np.diag([1.0, ratio])
                Qn, Rn = np.linalg.qr(S @ Q)
                sg = np.sign(np.diag(Rn))
                Qn, Rn = Qn * sg[None, :], Rn * sg[:, None]
                phin = math.atan2(Qn[1, 0], Qn[0, 0])
                phin = z[2] + ((phin - z[2] + math.pi) % (2 * math.pi) - math.pi)
                entry.update({"R_tilde_diag": [float(Rn[0, 0]), float(Rn[1, 1])], "det_Q_tilde": float(np.linalg.det(Qn))})
                z[2] = phin
                z[3] += math.log(Rn[0, 0])
                z[4] += math.log(Rn[1, 1])
            salt_log.append(entry)
            m = (not mm[0],)
            if not mm[0]:
                break
            continue
        break
    period = tau * TIME_UNIT
    yP = z[:2]
    fP = fs(yP, m)
    phiP_flow = math.atan2(fP[1], fP[0])
    align_err = (z[2] - phiP_flow + math.pi) % (2 * math.pi) - math.pi
    ret_err = (z[2] - phi0 + math.pi) % (2 * math.pi) - math.pi
    traj = tr.Trajectory(net=net, segments=segs, events={"ETup": [[]], "ETdown": [[]]}, switches=[], stats=stats,
                         tol=tol, t_start=0.0, t_end=period, wall_s=0.0, scale=scale)
    breaks = [s["t_s"] for s in salt_log]
    if form != "A":
        breaks += tr._crossings(traj, lambda x: x[1] - p.TC, 0.0, period, direction=-1)
    trJ = tr.quad_along(traj, lambda x, met: np.array([np.trace(net.jac(x, met))]), 0.0, period, extra_points=breaks)
    int_trJ = float(trJ[0])
    ln_salt = float(sum(math.log(e["ratio"]) for e in salt_log if not e["grazing"]))
    ln_mu2_closed = int_trJ + ln_salt
    ln_mu2 = float(z[4])
    return {
        "method": "continuous-QR variational equations" + (" with saltation" if form == "A" else "") +
                  " (Radau, 5-state augmented system, scaled coordinates)",
        "tolerances": tol.as_dict(), "period_s": period, "start_state": list(map(float, x_sec)),
        "end_state": (yP * scale).tolist(),
        "ln_abs_mu2": ln_mu2, "mu2": math.exp(ln_mu2) if ln_mu2 > -745 else 0.0,
        "mu2_underflows_float64": bool(ln_mu2 < -745),
        "ln_r11_closure": float(z[3]), "trivial_multiplier_error": abs(math.expm1(float(z[3]))),
        "flow_alignment_error_rad": float(align_err), "phi_return_error_rad": float(ret_err),
        "int_trJ_dt": int_trJ, "ln_saltation_product": ln_salt, "ln_mu2_closed_form": ln_mu2_closed,
        "abs_ln_diff_qr_vs_closed": abs(ln_mu2 - ln_mu2_closed),
        "saltation_switches": salt_log, "stats": stats,
        "wall_s": time.perf_counter() - t_wall, "cpu_s": time.process_time() - t_cpu,
    }


# =============================================================================================
# Equilibria, equilibrium tests and balance identities per cell
# =============================================================================================
def f11_equilibria(net: F11Net) -> list:
    """Equilibria of F11 / F11-V1: I0^2/G(T) = (T - Tamb)/Rth(T) (core current I0, core v = I0/G);
    node V = I0/G (F11) or I0 (1 + Re G)/G (F11-V1).  Form A per branch."""
    p, I0, form = net.p, net.cell.I0, net.form
    out = []

    def resid(T, met):
        return I0 ** 2 / nb.G(T, p) - (np.asarray(T, float) - p.Tamb) / nb.Rth(T, form, p, met)

    pieces = ((False, p.Tamb, p.TC), (True, p.TC, 2500.0)) if form == "A" else ((None, p.Tamb, 2500.0),)
    for met, lo, hi in pieces:
        grid = np.linspace(lo, hi, 20001) if form == "A" else nb._T_grid(form, p, lo, hi)
        for r in nb._grid_roots(lambda T, met=met: resid(T, met), grid):
            if r <= p.Tamb or (met is True and r <= p.TC) or (met is False and r > p.TC):
                continue
            g_ = float(nb.G(r, p))
            V = I0 / g_ * (1.0 + net.Re_node * g_)
            x = np.array([V, r])
            J = net.jac(x, (met,))
            eig = np.linalg.eigvals(J)
            out.append({"T_K": float(r), "V_V": float(V), "metallic": met, "residual_W": float(resid(r, met)),
                        "J": J, "trace": float(np.trace(J)), "det": float(np.linalg.det(J)), "eigenvalues": eig,
                        "type": nb._classify(eig)})
    return sorted(out, key=lambda e: e["T_K"])


def equilibria_of(net) -> list:
    if hasattr(net, "equilibria"):
        return net.equilibria()
    if isinstance(net, F11Net):
        return f11_equilibria(net)
    return nb.cell_equilibria(net.cell, net.form, net.p)


def equilibrium_tests(traj: tr.Trajectory, late_fraction: float = 0.1) -> dict:
    """E6.06 'equilibrium' tests for any of the three cells (as nbo2_transients.equilibrium_tests,
    with the cell's own equilibrium set): final state within 1e-8 V and 1e-5 K of a
    Newton-refined equilibrium with |R(T*)| < 1e-15 W; all Re(lambda) < 0; late-window
    peak-to-peak < 1e-9 V and < 1e-6 K (late window = last 10 % of the horizon)."""
    net = traj.net
    eqs = equilibria_of(net)
    xe = traj.x_end
    if not eqs:
        return {"pass": False, "reason": "no equilibrium"}
    d = [abs(xe[0] - e["V_V"]) + abs(xe[1] - e["T_K"]) / T_SCALE for e in eqs]
    e = eqs[int(np.argmin(d))]
    t, x = traj.accepted()
    t_late = traj.t_end - late_fraction * (traj.t_end - traj.t_start)
    sel = t >= t_late
    p2p_V, p2p_T = float(np.ptp(x[0, sel])), float(np.ptp(x[1, sel]))
    dV, dT = float(abs(xe[0] - e["V_V"])), float(abs(xe[1] - e["T_K"]))
    out = {"nearest_equilibrium": {"T_K": e["T_K"], "V_V": e["V_V"], "metallic": e.get("metallic"), "type": e["type"],
                                   "residual_W": e["residual_W"], "trace_per_s": e["trace"], "det_per_s2": e["det"],
                                   "eigenvalues_per_s": [[float(np.real(v)), float(np.imag(v))] for v in e["eigenvalues"]]},
           "final_state": {"V_V": float(xe[0]), "T_K": float(xe[1])}, "abs_dV_V": dV, "abs_dT_K": dT,
           "late_window_s": [t_late, traj.t_end], "late_p2p_V": p2p_V, "late_p2p_T_K": p2p_T,
           "pass_state": bool(dV <= 1e-8 and dT <= 1e-5 and abs(e["residual_W"]) < 1e-15),
           "pass_stable": bool(np.all(np.real(e["eigenvalues"]) < 0)),
           "pass_late_flat": bool(p2p_V < 1e-9 and p2p_T < 1e-6)}
    out["pass"] = out["pass_state"] and out["pass_stable"] and out["pass_late_flat"]
    return out


def balance_identities(traj: tr.Trajectory, t_a: float, t_b: float) -> dict:
    """§3.8 balance identities over one period.  AC: the gated nbo2_transients routine under
    substitution S (R_L -> Rs, R_e -> 0: int Vin (Vin - v)/Rs = int (Vin - v)^2/Rs + int G v^2).
    F11 / F11-V1: electrical int I0 V = int i^2 Re_node + int i v; thermal int i v = int (T - Tamb)/Rth."""
    net = traj.net
    if hasattr(net, "balance_identities"):
        return net.balance_identities(traj, t_a, t_b)
    if not isinstance(net, F11Net):
        return tr.balance_identities_cell(traj, t_a, t_b)
    p, form, I0 = net.p, net.form, net.cell.I0

    def integrand(x, met):
        V, T = x[0], x[1]
        v, i = nb.electrode_split(V, T, net.pe)
        return np.array([I0 * V, i * i * net.Re_node, i * v, (T - p.Tamb) / float(nb.Rth(T, form, p, met[0]))])

    tc = np.r_[traj.event_times("ETup"), traj.event_times("ETdown")]
    E = tr.quad_along(traj, integrand, t_a, t_b, extra_points=tc)
    src, re_, core, cool = (float(e) for e in E)
    return {"E_source_J": src, "E_Re_J": re_, "E_core_J": core, "E_cooling_J": cool,
            "electrical_rel_residual": abs(src - (re_ + core)) / abs(src),
            "thermal_rel_residual": abs(core - cool) / abs(core)}


def run_checks(traj: tr.Trajectory) -> dict:
    """§5.3 checks.  KCL residual: the gated routine for the AC (trivially 0 under S, the core
    voltage is the state); for F11-V1 the closed-form split residual; F11 has no split."""
    net = traj.net
    t, x = traj.accepted()
    v, i = core_v_and_i(net, x)
    g_ = nb.G(np.maximum(x[1], 1.0), P64)
    out = {"max_abs_core_v_V_accepted": float(np.max(np.abs(v))), "min_T_K_accepted": float(np.min(x[1])),
           "max_T_K_accepted": float(np.max(x[1])), "min_T_ge_Tamb_minus_1e-6": bool(np.min(x[1]) >= P64.Tamb - 1e-6)}
    if isinstance(net, F11Net) and net.variant == "F11-V1":
        kcl = float(np.max(np.abs(i - g_ * (x[0] - P64.Re * i))))
    else:
        kcl = float(np.max(np.abs(i - g_ * v)))
    out["kcl_residual_max_A"] = kcl
    out["kcl_pass_lt_1e-12_A"] = bool(kcl < 1e-12)
    out["domain_report_only"] = "A06.14: the transport-fit domain is report-only (see exit report)"
    return out


# =============================================================================================
# Regime pipeline (E6.06 labels; used by E6.00 too)
# =============================================================================================
def _round_up(x: float, q: float) -> float:
    return math.ceil(x / q - 1e-12) * q


def traj_summary(traj: tr.Trajectory, cpu_s: Optional[float] = None) -> dict:
    return {"solver": "scipy.integrate.solve_ivp(method='Radau', analytic jac, dense_output)",
            "tolerances": traj.tol.as_dict(), "t_end_s": traj.t_end, "wall_s": traj.wall_s, "cpu_s": cpu_s,
            "stats": traj.stats, "n_switches": len(traj.switches),
            "n_ET_up": len(traj.events["ETup"][0]), "n_ET_down": len(traj.events["ETdown"][0]),
            "final_state": [float(v) for v in traj.x_end], "final_rhs": traj.net.rhs(traj.x_end, traj.metallic_at(traj.t_end - 1e-18)).tolist()}


def integrate_timed(net, x0, t_end, tol=PRODUCTION, **kw):
    c0 = time.process_time()
    R = tr.integrate(net, x0, t_end, tol, **kw)
    return R, time.process_time() - c0


def cycle_tests(net, x0, H: float, R: tr.Trajectory, cs: dict, log=print) -> dict:
    """C1-C6 of E6.06 for one run R of horizon H (C4 adds a 2H run and an rtol 1e-11 run)."""
    tests, extra = {}, {}
    tests["C1"] = {"periods_in_horizon": cs["periods_in_horizon"], "cycles_in_second_half": cs["n_cycles_second_half"],
                   "window_ok": cs["window_ok"],
                   "pass": bool(cs["periods_in_horizon"] >= 60 and cs["n_cycles_second_half"] >= 20 and cs["window_ok"])}
    tests["C2"] = {"period_rel_spread_last20": cs["period_rel_spread"], "pass": bool(cs["period_rel_spread"] < 1e-6)}
    tests["C3"] = {"amplitude_rel_change": cs["amplitude_rel_change"],
                   "pass": bool(max(cs["amplitude_rel_change"].values()) < 1e-6)}
    P = cs["period_mean_s"]
    log(f"    C4: 2H = {2*H:.3e} s and rtol 1e-11")
    R2, c2 = integrate_timed(net, x0, 2 * H, PRODUCTION)
    cs2 = tr.cycle_stats(R2)
    Rt, ct = integrate_timed(net, x0, H, LADDER_TIGHT)
    cst = tr.cycle_stats(Rt)
    extra["R2H"], extra["Rtight"] = R2, Rt
    P2 = cs2.get("period_mean_s", float("nan"))
    Pt = cst.get("period_mean_s", float("nan"))
    tests["C4"] = {"period_2H_s": P2, "rel_change_horizon_doubling": abs(P2 / P - 1),
                   "period_rtol1e-11_s": Pt, "rel_change_rtol_1e-9_to_1e-11": abs(Pt / P - 1),
                   "run_2H": traj_summary(R2, c2), "run_tight": traj_summary(Rt, ct),
                   "cycle_stats_2H": {k: cs2.get(k) for k in ("period_mean_s", "period_rel_spread", "n_ET_up", "window_ok")},
                   "cycle_stats_tight": {k: cst.get(k) for k in ("period_mean_s", "period_rel_spread", "n_ET_up", "window_ok")}}
    tests["C4"]["pass"] = bool(tests["C4"]["rel_change_horizon_doubling"] < 1e-7 and tests["C4"]["rel_change_rtol_1e-9_to_1e-11"] < 1e-6)
    log("    C5: monodromy (QR variational, gated plain, FD)")
    xs = cs["section_state"]
    c0 = time.process_time()
    qr = monodromy_qr(net, xs, LADDER_TIGHT)
    try:
        qr_mid = monodromy_qr(net, xs, PRODUCTION.divided(10.0))
        qr_ladder = {"ln_abs_mu2_rtol1e-10": qr_mid["ln_abs_mu2"], "ln_abs_mu2_rtol1e-11": qr["ln_abs_mu2"],
                     "abs_diff": abs(qr_mid["ln_abs_mu2"] - qr["ln_abs_mu2"]),
                     "ln_mu2_closed_rtol1e-10": qr_mid["ln_mu2_closed_form"]}
    except Exception as ex:   # noqa: BLE001
        qr_ladder = {"error": repr(ex)}
    try:
        gated = tr.monodromy_cell(net, xs, LADDER_TIGHT)
        gated = {k: gated[k] for k in ("mu2_variational", "mu2_imag", "mu1", "trivial_multiplier_error", "int_trJ_dt",
                                        "saltation_product", "mu2_closed_form", "period_s", "M", "wall_s")}
    except Exception as ex:   # noqa: BLE001
        gated = {"error": repr(ex)}
    try:
        fd = tr.return_map_fd(net, xs, 1e-6, LADDER_TIGHT)
    except Exception as ex:   # noqa: BLE001
        fd = {"error": repr(ex)}
    c5cpu = time.process_time() - c0
    ln2 = qr["ln_abs_mu2"]
    tests["C5"] = {
        "mu_ref_declared": "ln|mu2| from monodromy_qr (continuous-QR variational with saltation, rtol 1e-11)",
        "ln_abs_mu2_variational_qr": ln2, "mu2_variational_qr": qr["mu2"], "mu2_underflows_float64": qr["mu2_underflows_float64"],
        "ln_mu2_closed_form": qr["ln_mu2_closed_form"], "abs_ln_diff_qr_vs_closed": qr["abs_ln_diff_qr_vs_closed"],
        "trivial_multiplier_error_qr": qr["trivial_multiplier_error"], "flow_alignment_error_rad": qr["flow_alignment_error_rad"],
        "qr_tolerance_ladder": qr_ladder, "gated_plain_monodromy": gated, "finite_difference": fd,
        "abs_mu2_fd_minus_mu2_ref": (abs(fd["mu2_fd"] - qr["mu2"]) if "mu2_fd" in fd else None),
        "qr_detail": qr, "cpu_s": c5cpu,
        "note": "C5 'agreeing with the planar closed form within 1e-5 relative' is evaluated as |ln mu2_qr - ln mu2_closed| < 1e-5 "
                "(relative 1e-5 on mu2); QR and closed form share one integral analytically (consistency check)."}
    tests["C5"]["pass"] = bool(ln2 < math.log(0.99) and qr["abs_ln_diff_qr_vs_closed"] < 1e-5
                               and qr["trivial_multiplier_error"] < 1e-6 and abs(qr["flow_alignment_error_rad"]) < 1e-6)
    t_a, t_b = cs["last_cycle_t_s"]
    bal = balance_identities(R, t_a, t_b)
    tests["C6"] = {**bal, "pass": bool(bal["electrical_rel_residual"] < 1e-6 and bal["thermal_rel_residual"] < 1e-6)}
    return {"tests": tests, "extra": extra, "all_pass": all(tests[k]["pass"] for k in ("C1", "C2", "C3", "C4", "C5", "C6"))}


def _eq_label(eq: dict, n_et: int, TC: float) -> str:
    T_star = eq["nearest_equilibrium"]["T_K"]
    if n_et >= 2:
        return f"transient_oscillation({n_et})"
    if T_star > TC and n_et >= 1:
        return "latch_hot"
    return f"equilibrium(T*={T_star:.6f} K)"


def regime_pipeline(net, x0, H0: float, log=print) -> dict:
    """E6.06 label of one start (also used by E6.00).  Returns the label, the tests, the horizon
    actually used and the trajectories (popped by the caller before JSON)."""
    p = net.p
    out = {"net": describe_net(net), "x0": list(map(float, x0)), "H0_s": H0, "subruns": []}
    log(f"  base run H0 = {H0:.3e} s")
    R, cpu = integrate_timed(net, x0, H0, PRODUCTION)
    out["subruns"].append({"name": "base_H0", "H_s": H0, **traj_summary(R, cpu)})
    cs = tr.cycle_stats(R)
    eq = equilibrium_tests(R)
    H = H0
    if cs.get("oscillating") and not eq["pass"]:
        t_up = R.event_times("ETup")
        P_est = cs.get("period_mean_s") or float(np.mean(np.diff(t_up)))
        if H0 < 60.0 * P_est:
            H = _round_up(62.0 * P_est, 0.5e-6)
            log(f"  horizon extended to {H:.3e} s (62 P, P = {P_est:.4e} s)")
            R, cpu = integrate_timed(net, x0, H, PRODUCTION)
            out["subruns"].append({"name": "base_62P", "H_s": H, **traj_summary(R, cpu)})
            cs = tr.cycle_stats(R)
            eq = equilibrium_tests(R)
    label, tests, extra = None, {}, {}
    final_R, final_cs, final_H = R, cs, H
    if eq["pass"]:
        label = _eq_label(eq, cs["n_ET_up"], p.TC)
    elif cs.get("oscillating") and "period_mean_s" in cs:
        ct = cycle_tests(net, x0, H, R, cs, log)
        tests, extra = ct["tests"], ct["extra"]
        if ct["all_pass"]:
            label = "cycle"
    out["equilibrium_tests"] = eq
    out["cycle_stats"] = cs
    out["cycle_tests"] = tests
    if label is None:
        log(f"  no label at H = {H:.3e} s: rerun at 4H")
        H4 = 4.0 * H
        R4, cpu4 = integrate_timed(net, x0, H4, PRODUCTION)
        out["subruns"].append({"name": "four_x_horizon", "H_s": H4, **traj_summary(R4, cpu4)})
        cs4, eq4 = tr.cycle_stats(R4), equilibrium_tests(R4)
        out["four_x"] = {"equilibrium_tests": eq4, "cycle_stats": cs4}
        label = "undecided"
        final_R, final_cs, final_H = R4, cs4, H4
        if eq4["pass"]:
            label = _eq_label(eq4, cs4["n_ET_up"], p.TC)
        elif cs4.get("oscillating") and "period_mean_s" in cs4:
            ct4 = cycle_tests(net, x0, H4, R4, cs4, log)
            out["four_x"]["cycle_tests"] = ct4["tests"]
            extra = ct4["extra"]
            tests = ct4["tests"]
            if ct4["all_pass"]:
                label = "cycle"
        if label == "undecided":
            # diagnostics only (no label path): oscillation without T_C crossings
            t, x = R4.accepted()
            sel = t >= R4.t_end - 0.1 * (R4.t_end - R4.t_start)
            vmax_t = [e[0] for e in R4.events["Vmax"][0] if e[0] >= R4.t_end - 0.1 * (R4.t_end - R4.t_start)]
            out["undecided_diagnostics"] = {"late_p2p_V": float(np.ptp(x[0, sel])), "late_p2p_T_K": float(np.ptp(x[1, sel])),
                                            "late_T_max_K": float(np.max(x[1, sel])), "n_Vmax_late": len(vmax_t),
                                            "mean_Vmax_spacing_s": float(np.mean(np.diff(vmax_t))) if len(vmax_t) > 2 else None}
    out["label"] = label
    out["horizon_used_s"] = final_H
    if label == "cycle":
        b = final_R.event_times("ETup")
        k_last = len(b) - 1
        bounds = b[k_last - 20:k_last + 1]
        out["exit_report"] = exit_report(final_R, bounds)
    else:
        out["exit_report"] = exit_report(final_R, None)
    out["run_checks"] = run_checks(final_R)
    out["_final_traj"] = final_R
    out["_extra"] = extra
    out["_final_cs"] = final_cs
    return out


# =============================================================================================
# Saving
# =============================================================================================
def save_traj_npz(path: Path, traj: tr.Trajectory, dt: float = 1e-9, accepted: bool = True,
                  fine_window: Optional[tuple] = None, fine_dt: float = 1e-10) -> None:
    net = traj.net
    t = np.arange(traj.t_start, traj.t_end, dt)
    t = np.union1d(t, [traj.t_end])
    X = sample_traj(traj, t)
    v, i = core_v_and_i(net, X)
    d = {"time_s": t, "states": X, "state_names": np.array(["Vnode_V", "T_K"]), "v_core_V": v, "i_device_A": i}
    if accepted:
        ta, xa = traj.accepted()
        d["accepted_t_s"], d["accepted_states"] = ta, xa
    if fine_window is not None:
        tf = np.arange(fine_window[0], fine_window[1], fine_dt)
        Xf = sample_traj(traj, tf)
        vf, iff = core_v_and_i(net, Xf)
        d.update({"fine_time_s": tf, "fine_states": Xf, "fine_v_core_V": vf, "fine_i_device_A": iff})
    for k in ("ETup", "ETdown", "Vmax", "Vmin", "Tmax", "Tmin"):
        d[f"{k}_s"] = traj.event_times(k)
    sw = np.array([[s["t_s"], s["direction"], s["f_minus_K_per_s"], s["f_plus_K_per_s"]] for s in traj.switches]) if traj.switches else np.zeros((0, 4))
    d["switch_log_t_dir_fminus_fplus"] = sw
    d["final_state"] = traj.x_end
    d["final_rhs"] = net.rhs(traj.x_end, traj.metallic_at(traj.t_end - 1e-18))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def save_events_npz(path: Path, traj: tr.Trajectory) -> None:
    d = {f"{k}_s": traj.event_times(k) for k in ("ETup", "ETdown", "Vmax", "Vmin", "Tmax", "Tmin")}
    d["final_state"] = traj.x_end
    sw = np.array([[s["t_s"], s["direction"]] for s in traj.switches]) if traj.switches else np.zeros((0, 2))
    d["switch_log_t_dir"] = sw
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **d)


def run_safely(fn: Callable, *args, **kw) -> dict:
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        res = fn(*args, **kw)
        res["status"] = res.get("status", "ok")
    except Exception as ex:   # noqa: BLE001
        res = {"status": "exception", "exception": repr(ex), "traceback": traceback.format_exc()}
    res["task_wall_s"] = time.perf_counter() - t0
    res["task_cpu_s"] = time.process_time() - c0
    return res
