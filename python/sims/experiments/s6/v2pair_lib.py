"""Shared PRIMARY (Python) machinery for the wave-2 V2-pair runs R08-V2, R09-V2, R10-V2.

Fallback B is in force (A06.16; readings A06.37).  The Section 6 pair analysis runs on the
"V2 pair": the pre-amendment §3.4 text of newspec_section06.md, kept as "V2 pair" by A06.10:
two identical V2 cells (§3.1-V2: V_in -- R_L -- node V_j -- [C || M*] -- ground, M* = R_e + core),
joined by a pure coupling capacitor C_c between the TERMINAL nodes V1, V2 (where C sits in V2).

    (C + C_c) dV1/dt - C_c dV2/dt = r1,   -C_c dV1/dt + (C + C_c) dV2/dt = r2,
    r_j = (V_in - V_j)/R_L - G(T_j) V_j/(1 + R_e G(T_j)),
    C_th dT_j/dt = G V_j^2/(1 + R_e G)^2 - (T_j - T_amb)/R_th_X(T_j).

These are model_nbo2.md §5.3 verbatim, and the gated GATE-NBO2 primary code ``nbo2.Network``
(n = 2, default parameters, R_e = 300 Ohm) implements exactly them; it is used UNCHANGED.  The
G8 test-vector rows (the V2 pair tie-in, A06.11) are re-checked by ``g8_check`` before any run.
Parameter set PS-1-V2 (A06.5): V_in = 1.2 V, R_L = 1000 Ohm, R_e = 300 Ohm, C = 1e-10 F across M*,
C_c = 1e-11 F (C_c/C = 0.1).  No AC value is used anywhere here.

This module only ADDS code (new file).  nbo2.py, nbo2_transients.py, s6_lib.py and run_pool.py are
not edited and s6_lib is not imported (HomePower import closure: this file + nbo2 + nbo2_transients).

New pieces (declared before any V2-pair trajectory run, 2026-11-28):
  * ``MismatchPair``: the V2 pair with C2 = C (1 + eta) on node 2 (E6.10 persistence), i.e. the
    capacitance matrix [[C + C_c, -C_c], [-C_c, C (1 + eta) + C_c]]; everything else as Network.
  * ``PariharPair``: the V2 pair written in Parihar's topology (§3.6; E6.08 task 1): the device M*
    between V_in and the output node, R_L from the output node to ground, C from the output node to
    (AC) ground, C_c between the output nodes; state (vo1, vo2, T1, T2), device voltage w = V_in - vo.
  * isolated-cycle reference x_cyc(phi) per form (§5.6): isolated V2 cell from (0.9 V, 300 K),
    horizon 10 us (>= 40 periods), production tolerances; last complete cycle between consecutive
    E_T events; V* = midpoint of min/max V over the last 10 cycles (gated ``tr.cycle_stats``).
    Each form uses its own isolated cycle (as the gated RT-B4 Form B supplement did).
  * ``run_pair_LD``: one pair run with the locking diagnostic LD of §5.6 on E_T (primary) and E_V
    (secondary) events.  "If not locked, rerun with 4x horizon": implemented as a continuation of the
    same trajectory from the end state to 4 H (the first H is reused; the solver restarts at H with
    the stored Form A branches); events are concatenated.  Still not locked -> "undecided".
  * per-node exit report (A06.14) over the whole node-1 periods of the LD window W (or the whole
    horizon when no window exists): T_min, T_max, time-weighted fraction of W with T > 2000 K and
    with T > T_C (crossings root-refined on the dense output), the phase intervals of each exit in the
    last full period of W, max |v| (core) and max |i| (device current), refined on the dense output.
  * pair balance identities (§3.8) over the last full node-1 period of W: electrical (summed over
    nodes), thermal (per node) and the coupling term int C_c (V1 - V2)(V1' - V2') dt = 0.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import scipy
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]          # PartII_sims
sys.path.insert(0, str(ROOT / "models" / "primary"))
from partii_models import nbo2 as nb                # noqa: E402
from partii_models import nbo2_transients as tr      # noqa: E402

P = nb.DEFAULT                                       # R_e = 300 Ohm (V2: C across M*)
VIN, RL, C = 1.2, 1000.0, 1e-10                      # PS-1-V2 (A06.5)
CC_RATIO = 0.1
CELL = nb.Cell(Vin=VIN, RL=RL, C=C)
T_SCALE, TIME_UNIT = tr.T_SCALE, tr.TIME_UNIT
T_FIT_MAX = 2000.0
PRODUCTION = tr.PRODUCTION                           # rtol 1e-9, atol 1e-10 V / 1e-6 K, max_step 2 ns
X0_ISO = (0.9, 300.0)                                # §5.6 isolated-cycle start
H_ISO = 10e-6                                        # isolated-run horizon (declared)

CODE_FILES = [
    "experiments/s6/v2pair_lib.py",
    "models/primary/partii_models/nbo2.py",
    "models/primary/partii_models/nbo2_transients.py",
]

PARAM_PROVENANCE = {
    "A": "S-MES Table I", "d": "S-MES Table I", "Ea": "S-MES Table I (unit read as eV, D2)",
    "kB": "S-MES Table I (8.62e-5, unit read as eV/K, D2)", "Cth": "S-MES Table I", "sigma0": "S-MES Table I",
    "TC": "S-MES Table I", "beta": "S-MES Table I (unused)", "Tamb": "S-MES Table I",
    "Rins": "S-MES Table I", "Rmet": "S-MES Table I", "Re": "S-MES Fig. 1 caption p.4979",
    "g": "S-MES text after Eq. (23)", "c": "S-MES text after Eq. (20)", "a0": "S-MES Fig. 3(a) legend",
    "a1": "S-MES Fig. 3(a) legend (unused)", "kB_slope": "S-MES Eq. (11) (Form B slope, K^-1 implied)",
    "w": "legacy Form C width (unused here)",
}


# =============================================================================================
# bookkeeping
# =============================================================================================
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes(extra=()) -> dict:
    return {f: sha256_file(ROOT / f) for f in list(CODE_FILES) + list(extra)}


def combined_hash(hashes: dict) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def platform_info() -> dict:
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "machine": platform.machine(), "host": platform.node(),
            "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                            "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")},
            "homepower_job": os.environ.get("HOMEPOWER_JOB_ID")}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float):
        if math.isnan(o):
            return "NaN"
        if math.isinf(o):
            return "Infinity" if o > 0 else "-Infinity"
        return o
    if isinstance(o, (complex, np.complexfloating)):
        return {"re": float(o.real), "im": float(o.imag)}
    return o


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(jsonable(obj), f, indent=1)
    os.replace(tmp, path)


def write_sha256sums(folder: Path, name: str = "SHA256SUMS") -> None:
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != name and not p.name.endswith(".tmp"))
    with open(folder / name, "w") as f:
        for p in files:
            f.write(f"{sha256_file(p)}  {p.relative_to(folder).as_posix()}\n")


def params_with_provenance() -> dict:
    return {k: {"value": v, "provenance": PARAM_PROVENANCE.get(k, "derived")} for k, v in P.as_dict().items()}


# =============================================================================================
# nets
# =============================================================================================
def pair_net(form: str, ratio: float = CC_RATIO, cell: nb.Cell = CELL) -> nb.Network:
    """V2 pair (gated nbo2.Network, n = 2, R_e = 300 Ohm)."""
    return nb.Network(cell, form, n=2, Cc=ratio * cell.C, p=P)


def iso_net(form: str, cell: nb.Cell = CELL) -> nb.Network:
    return nb.Network(cell, form, n=1, p=P)


@dataclass(frozen=True)
class MismatchPair(nb.Network):
    """V2 pair with C2 = C (1 + eta) on node 2 (E6.10 persistence)."""
    eta: float = 0.0

    @property
    def cap_inverse(self) -> np.ndarray:
        C1, C2, Cc = self.cell.C, self.cell.C * (1.0 + self.eta), self.Cc
        det = (C1 + Cc) * (C2 + Cc) - Cc * Cc
        return np.array([[C2 + Cc, Cc], [Cc, C1 + Cc]]) / det


def _expit(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass(frozen=True)
class FastPair(nb.Network):
    """The V2 pair (and its C2 = C(1 + eta) mismatch) with the SAME equations as the gated
    ``nbo2.Network`` (n = 2) and ``MismatchPair``, evaluated in scalar ``math`` arithmetic instead of
    numpy arrays (speed only: the gated rhs costs ~60 % of a run in numpy call overhead).
    Forms A and B only.  Verified against the gated rhs/jac at random states (``fastpair_check``) and
    against the G8 rows before any run."""
    eta: float = 0.0

    def __post_init__(self):
        if self.form not in ("A", "B") or self.n != 2:
            raise ValueError("FastPair: Forms A/B, n = 2 only")
        p = self.p
        C1, C2, Cc = self.cell.C, self.cell.C * (1.0 + self.eta), self.Cc
        det = (C1 + Cc) * (C2 + Cc) - Cc * Cc
        object.__setattr__(self, "_ci", ((C2 + Cc) / det, Cc / det, Cc / det, (C1 + Cc) / det))
        object.__setattr__(self, "_k", (p.G0, p.gamma, p.Re, p.Tamb, p.Rins, p.Rmet, p.Cth, p.TC, p.kB_slope,
                                        1.0 / self.cell.RL, self.cell.Vin))

    @property
    def cap_inverse(self) -> np.ndarray:
        a, b, c, d = self._ci
        return np.array([[a, b], [c, d]])

    def _node(self, V, T, met):
        G0, gam, Re, Tamb, Rins, Rmet, Cth, TC, kk, gL, Vin = self._k
        g = G0 * math.exp(-gam / T)
        gp = g * gam / (T * T)
        den = 1.0 + Re * g
        Y = g / den
        I = Y * V
        H = g / (den * den)
        if self.form == "A":
            m = (T > TC) if met is None else bool(met)
            R, Rp = (Rmet if m else Rins), 0.0
        else:
            x = kk * (T - TC)
            s = _expit(x)
            R = Rins + (Rmet - Rins) * s
            Rp = kk * (Rmet - Rins) * s * _expit(-x)
        dT = (H * V * V - (T - Tamb) / R) / Cth
        return g, gp, den, Y, I, H, R, Rp, dT

    def rhs(self, x, metallic):
        G0, gam, Re, Tamb, Rins, Rmet, Cth, TC, kk, gL, Vin = self._k
        V1, V2, T1, T2 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        n1 = self._node(V1, T1, metallic[0])
        n2 = self._node(V2, T2, metallic[1])
        r1 = (Vin - V1) * gL - n1[4]
        r2 = (Vin - V2) * gL - n2[4]
        a, b, c, d = self._ci
        return np.array([a * r1 + b * r2, c * r1 + d * r2, n1[8], n2[8]])

    def jac(self, x, metallic):
        G0, gam, Re, Tamb, Rins, Rmet, Cth, TC, kk, gL, Vin = self._k
        a, b, c, d = self._ci
        J = np.zeros((4, 4))
        dr = []
        for j in range(2):
            V, T = float(x[j]), float(x[2 + j])
            g, gp, den, Y, I, H, R, Rp, _ = self._node(V, T, metallic[j])
            Yp = gp / (den * den)
            Hp = gp * (1.0 - Re * g) / (den * den * den)
            dr.append((-(gL + Y), -Yp * V))
            J[2 + j, j] = 2.0 * H * V / Cth
            J[2 + j, 2 + j] = (Hp * V * V - (R - (T - Tamb) * Rp) / (R * R)) / Cth
        (d1V, d1T), (d2V, d2T) = dr
        J[0, 0], J[0, 1], J[0, 2], J[0, 3] = a * d1V, b * d2V, a * d1T, b * d2T
        J[1, 0], J[1, 1], J[1, 2], J[1, 3] = c * d1V, d * d2V, c * d1T, d * d2T
        return J

    def node_dTdt(self, x, j, metallic_j):
        return float(self._node(float(x[j]), float(x[2 + j]), metallic_j)[8])


def fast_pair_net(form: str, ratio: float = CC_RATIO, eta: float = 0.0, cell: nb.Cell = CELL) -> FastPair:
    return FastPair(cell, form, n=2, Cc=ratio * cell.C, p=P, eta=eta)


def fastpair_check(n_states: int = 4000, seed: int = 20261128) -> dict:
    """FastPair rhs/jac against the gated Network (eta = 0) and MismatchPair (eta != 0)."""
    rng = np.random.default_rng(seed)
    worst = {"rhs_rel": 0.0, "jac_rel": 0.0}
    rows = []
    for form in ("A", "B"):
        for ratio in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
            for eta in (0.0, 1e-4, 1e-3, 1e-2):
                fast = fast_pair_net(form, ratio, eta)
                ref = pair_net(form, ratio) if eta == 0.0 else MismatchPair(CELL, form, n=2, Cc=ratio * C, p=P, eta=eta)
                wr, wj = 0.0, 0.0
                for _ in range(n_states // 48):
                    V = rng.uniform(0.0, 1.5, 2)
                    T = np.where(rng.random(2) < 0.2, P.TC + rng.uniform(-3, 3, 2), rng.uniform(300.0, 2000.0, 2))
                    x = np.r_[V, T]
                    met = tuple(bool(t > P.TC) for t in T) if form == "A" else (None, None)
                    f1, f2 = fast.rhs(x, met), ref.rhs(x, met)
                    J1, J2 = fast.jac(x, met), ref.jac(x, met)
                    # scale = size of the terms that are summed in each component (cancellation-aware)
                    v, I = nb.electrode_split(V, T, P)
                    rs = np.abs(VIN - V) / RL + np.abs(I)
                    Ci = np.abs(ref.cap_inverse)
                    sV = Ci @ rs
                    heat = np.abs(nb.G(T, P) * V**2 / (1 + P.Re * nb.G(T, P)) ** 2)
                    cool = np.abs((T - P.Tamb) / nb.Rth(T, form, P, None if form != "A" else None) if form != "A"
                                  else (T - P.Tamb) / np.where(np.array(met), P.Rmet, P.Rins))
                    sT = (heat + cool) / P.Cth
                    sc = np.r_[sV, sT]
                    wr = max(wr, float(np.max(np.abs(f1 - f2) / sc)))
                    rown = np.max(np.abs(J2), axis=1)
                    wj = max(wj, float(np.max(np.abs(J1 - J2) / rown[:, None])))
                    if np.any((J2 == 0) != (J1 == 0)):
                        wj = max(wj, float("inf"))
                rows.append({"form": form, "ratio": ratio, "eta": eta, "rhs_max_rel": wr, "jac_max_rel": wj})
                worst["rhs_rel"] = max(worst["rhs_rel"], wr)
                worst["jac_rel"] = max(worst["jac_rel"], wj)
    return {"rows": rows, "worst": worst, "pass_rel_1e-13": bool(worst["rhs_rel"] < 1e-13 and worst["jac_rel"] < 1e-13)}


@dataclass(frozen=True)
class PariharPair:
    """V2 pair in Parihar's topology (§3.6), state y = [vo1, vo2, T1, T2], w_j = V_in - vo_j:
    (C + C_c) vo1' - C_c vo2' = i(w1, T1) - vo1/R_L,  -C_c vo1' + (C + C_c) vo2' = i(w2, T2) - vo2/R_L,
    C_th T_j' = G w_j^2/(1 + R_e G)^2 - (T_j - T_amb)/R_th(T_j)."""
    cell: nb.Cell
    form: str
    Cc: float
    n: int = 2
    p: nb.NbO2Params = P

    @property
    def cap_inverse(self) -> np.ndarray:
        C, Cc = self.cell.C, self.Cc
        return np.array([[C + Cc, Cc], [Cc, C + Cc]]) / (C * (C + 2.0 * Cc))

    def rhs(self, x, metallic):
        n, p = self.n, self.p
        vo, T = x[:n], x[n:]
        w = self.cell.Vin - vo
        r = nb.device_current(w, T, p) - vo / self.cell.RL
        out = np.empty(2 * n)
        out[:n] = self.cap_inverse @ r
        for j in range(n):
            out[n + j] = nb.dTdt_terminal(w[j], T[j], self.form, p, metallic[j])
        return out

    def jac(self, x, metallic):
        n, p = self.n, self.p
        vo, T = x[:n], x[n:]
        w = self.cell.Vin - vo
        Y, Yp, H, _ = nb._YH(T, p)
        dr = np.zeros((n, 2 * n))
        for j in range(n):
            dr[j, j] = -(Y[j] + 1.0 / self.cell.RL)
            dr[j, n + j] = Yp[j] * w[j]
        J = np.zeros((2 * n, 2 * n))
        J[:n, :] = self.cap_inverse @ dr
        for j in range(n):
            J[n + j, j] = -2.0 * H[j] * w[j] / p.Cth
            J[n + j, n + j] = nb.thermal_dfdT(w[j], T[j], self.form, p, metallic[j])
        return J

    def node_dTdt(self, x, j, metallic_j):
        return float(nb.dTdt_terminal(self.cell.Vin - x[j], x[self.n + j], self.form, self.p, metallic_j))


# =============================================================================================
# test vectors (G8, the V2 pair tie-in)
# =============================================================================================
def g8_check() -> dict:
    import csv
    rows = []
    with open(ROOT / "specs" / "testvec_nbo2.csv") as f:
        for r in csv.DictReader(f):
            if r["group"] == "G8_pair_rhs":
                rows.append(r)
    out = []
    for r in rows:
        form = r["rth_form"] or "A"
        cell = nb.Cell(Vin=float(r["Vin_V"]), RL=float(r["RL_ohm"]), C=float(r["C_F"]))
        net = nb.Network(cell, form, n=2, Cc=float(r["Cc_F"]), p=P)
        x = np.array([float(r["V1_V"]), float(r["V2_V"]), float(r["T1_K"]), float(r["T2_K"])])
        met = tuple(bool(t > P.TC) for t in x[2:]) if form == "A" else (None, None)
        f = net.rhs(x, met)
        q = r["quantity"]
        idx = {"dV1/dt": 0, "dV2/dt": 1, "dT1/dt": 2, "dT2/dt": 3}[q]
        val, rt, at = float(r["value"]), float(r["rel_tol"]), float(r["abs_tol"] or 0)
        tol = max(rt * abs(val), at)
        out.append({"id": r["id"], "quantity": q, "form": r["rth_form"], "value_ref": val, "value": float(f[idx]),
                    "abs_err": abs(float(f[idx]) - val), "tol": tol, "pass": bool(abs(float(f[idx]) - val) <= tol)})
    return {"rows": out, "n": len(out), "n_pass": sum(o["pass"] for o in out), "all_pass": all(o["pass"] for o in out)}


# =============================================================================================
# isolated-cycle reference (§5.6)
# =============================================================================================
def isolated_reference(form: str, cell: nb.Cell = CELL) -> dict:
    t0 = time.perf_counter()
    R = tr.integrate(iso_net(form, cell), np.array(X0_ISO), H_ISO, PRODUCTION)
    cs = tr.cycle_stats(R)
    if cs.get("periods_in_horizon", 0) < 40:
        raise RuntimeError("isolated run has fewer than 40 periods")
    t_a, t_b = cs["last_cycle_t_s"]
    return {"traj": R, "form": form, "t_a_s": t_a, "t_b_s": t_b, "P0_s": t_b - t_a, "V_star_V": cs["V_star_V"],
            "periods_in_horizon": cs["periods_in_horizon"], "period_rel_spread_W": cs["period_rel_spread"],
            "period_mean_W_s": cs["period_mean_s"], "stats": R.stats, "wall_s": time.perf_counter() - t0,
            "tolerances": PRODUCTION.as_dict(), "x0": X0_ISO, "horizon_s": H_ISO}


def x_cyc(ref: dict, phi: float) -> np.ndarray:
    R = ref["traj"]
    return R.x(ref["t_a_s"] + (phi % 1.0) * ref["P0_s"])


def pair_start(ref: dict, phi1: float, dphi: float, dV2: float = 0.0) -> np.ndarray:
    x1 = x_cyc(ref, phi1)
    x2 = x_cyc(ref, phi1 + dphi)
    return np.array([x1[0], x2[0] + dV2, x1[1], x2[1]])


# =============================================================================================
# dense-output sampling
# =============================================================================================
def sample_traj(traj: tr.Trajectory, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, float)
    X = np.empty((2 * traj.net.n, len(t)))
    tau = t / TIME_UNIT
    starts = np.array([s.tau0 for s in traj.segments])
    idx = np.clip(np.searchsorted(starts, tau, side="right") - 1, 0, len(traj.segments) - 1)
    for k in np.unique(idx):
        sel = idx == k
        X[:, sel] = traj.segments[k].sol(tau[sel]) * traj.scale[:, None]
    return X


def fine_times(traj: tr.Trajectory, t_a: float, t_b: float, sub: int = 4) -> np.ndarray:
    pts = np.union1d(traj.step_times_between(t_a, t_b), [t_a, t_b])
    fr = np.linspace(0.0, 1.0, sub + 1)[:-1]
    tt = (pts[:-1, None] + (pts[1:] - pts[:-1])[:, None] * fr[None, :]).ravel()
    return np.union1d(tt, [t_b])


def _refine_cross(traj, idx, level, ta, tb):
    g = lambda s: traj.x(s)[idx] - level      # noqa: E731
    ga, gb = g(ta), g(tb)
    if ga == 0.0:
        return ta
    if gb == 0.0:
        return tb
    if ga * gb < 0:
        return brentq(g, ta, tb, xtol=1e-22, rtol=4 * np.finfo(float).eps)
    return 0.5 * (ta + tb)


def _time_above(traj, tt, vals, idx, level, t_a, t_b) -> tuple:
    """Time-weighted measure of {x_idx > level} on [t_a, t_b] with root-refined crossings, and the
    list of (enter, leave) intervals."""
    above = vals > level
    iv = []
    start = t_a if above[0] else None
    for k in range(len(tt) - 1):
        if above[k] != above[k + 1]:
            tc = _refine_cross(traj, idx, level, tt[k], tt[k + 1])
            if above[k + 1]:
                start = tc
            else:
                iv.append((start, tc))
                start = None
    if start is not None:
        iv.append((start, t_b))
    return sum(b - a for a, b in iv), iv


def _refined_max(traj, fun, tt, vals, n_cand=3):
    order = np.argsort(vals)[::-1][:n_cand]
    best_t, best = float(tt[order[0]]), float(vals[order[0]])
    for k in order:
        lo, hi = tt[max(k - 1, 0)], tt[min(k + 1, len(tt) - 1)]
        if hi <= lo:
            continue
        r = minimize_scalar(lambda s: -fun(traj.x(s)), bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-15})
        if -r.fun > best:
            best, best_t = float(-r.fun), float(r.x)
    return best, best_t


def exit_report_pair(traj: tr.Trajectory, t_a: float, t_b: float, period_bounds: Optional[np.ndarray] = None) -> dict:
    """A06.14 exit report per node over [t_a, t_b] (whole node-1 periods of W)."""
    net, p, n = traj.net, traj.net.p, traj.net.n
    tt = fine_times(traj, t_a, t_b, sub=4)
    X = sample_traj(traj, tt)
    span = t_b - t_a
    out = {"window_s": [t_a, t_b], "nodes": []}
    for j in range(n):
        V, T = X[j], X[n + j]
        v, i = nb.electrode_split(V, T, p)
        a2000, iv2000 = _time_above(traj, tt, T, n + j, T_FIT_MAX, t_a, t_b)
        aTC, _ = _time_above(traj, tt, T, n + j, p.TC, t_a, t_b)
        Tmax, tTmax = _refined_max(traj, lambda x: x[n + j], tt, T)
        Tmin, _ = _refined_max(traj, lambda x: -x[n + j], tt, -T)
        vmax, _ = _refined_max(traj, lambda x: abs(float(nb.electrode_split(x[j], x[n + j], p)[0])), tt, np.abs(v))
        imax, _ = _refined_max(traj, lambda x: abs(float(nb.electrode_split(x[j], x[n + j], p)[1])), tt, np.abs(i))
        node = {"node": j + 1, "T_min_K": -Tmin, "T_max_K": Tmax, "frac_T_gt_2000K": a2000 / span,
                "frac_T_gt_TC": aTC / span, "max_abs_v_core_V": vmax, "max_abs_i_A": imax,
                "n_exit_intervals_2000K": len(iv2000)}
        if period_bounds is not None and len(period_bounds) >= 2:
            pa, pb = float(period_bounds[-2]), float(period_bounds[-1])
            node["last_period_exit_phase_intervals_2000K"] = [
                [(max(a, pa) - pa) / (pb - pa), (min(b, pb) - pa) / (pb - pa)] for a, b in iv2000 if b > pa and a < pb]
        out["nodes"].append(node)
    return out


# =============================================================================================
# balance identities (§3.8, pair)
# =============================================================================================
def balance_pair(traj: tr.Trajectory, t_a: float, t_b: float) -> dict:
    net, p = traj.net, traj.net.p
    cell, form, Cc = net.cell, net.form, net.Cc

    def integrand(x, met):
        V, T = x[:2], x[2:]
        v, I = nb.electrode_split(V, T, p)
        f = net.rhs(x, met)
        cool = [(T[j] - p.Tamb) / float(nb.Rth(T[j], form, p, met[j])) for j in range(2)]
        return np.array([np.sum(cell.Vin * (cell.Vin - V) / cell.RL), np.sum((cell.Vin - V) ** 2 / cell.RL),
                         np.sum(I * I * p.Re), I[0] * v[0], I[1] * v[1], cool[0], cool[1],
                         Cc * (V[0] - V[1]) * (f[0] - f[1]), Cc * abs(V[0] - V[1]) * abs(f[0] - f[1])])

    tc = [e[0] for nm in ("ETup", "ETdown") for node in traj.events[nm] for e in node if t_a < e[0] < t_b]
    E = tr.quad_along(traj, integrand, t_a, t_b, extra_points=tc)
    src, rl, re_, c1, c2, k1, k2, cc, cc_abs = (float(e) for e in E)
    return {"window_s": [t_a, t_b], "E_source_J": src, "E_RL_J": rl, "E_Re_J": re_, "E_core_J": [c1, c2],
            "E_cooling_J": [k1, k2], "electrical_rel_residual": abs(src - (rl + re_ + c1 + c2)) / abs(src),
            "thermal_rel_residual": [abs(c1 - k1) / abs(c1), abs(c2 - k2) / abs(c2)],
            "coupling_term_J": cc, "coupling_term_rel_to_abs_integral": (abs(cc) / cc_abs) if cc_abs > 0 else 0.0,
            "pass_rel_1e-6": bool(abs(src - (rl + re_ + c1 + c2)) / abs(src) < 1e-6 and abs(c1 - k1) / abs(c1) < 1e-6
                                  and abs(c2 - k2) / abs(c2) < 1e-6)}


# =============================================================================================
# one pair run with the locking diagnostic (§5.6)
# =============================================================================================
def _concat_events(e1: dict, e2: dict) -> dict:
    return {k: [e1[k][j] + e2[k][j] for j in range(len(e1[k]))] for k in e1}


class _JoinedTraj:
    """Minimal union of two consecutive trajectories (continuation) for event lookup and sampling."""

    def __init__(self, A: tr.Trajectory, B: tr.Trajectory):
        self.net, self.scale = A.net, A.scale
        self.segments = A.segments + B.segments
        self.events = _concat_events(A.events, B.events)
        self.switches = A.switches + B.switches
        self.t_start, self.t_end = A.t_start, B.t_end
        self.stats = {k: A.stats[k] + B.stats[k] for k in A.stats}
        self.wall_s = A.wall_s + B.wall_s
        self.tol = A.tol
        self._starts = np.array([s.tau0 for s in self.segments])

    _seg_index = tr.Trajectory._seg_index
    x = tr.Trajectory.x
    metallic_at = tr.Trajectory.metallic_at
    accepted = tr.Trajectory.accepted
    event_times = tr.Trajectory.event_times
    step_times_between = tr.Trajectory.step_times_between

    @property
    def x_end(self):
        return self.segments[-1].y_acc[:, -1] * self.scale


def _ld_both(traj, t_start, t_end):
    ldT = tr.locking_diagnostic(traj.event_times("ETup", 0), traj.event_times("ETup", 1), t_start, t_end)
    ldV = tr.locking_diagnostic(traj.event_times("EVup", 0), traj.event_times("EVup", 1), t_start, t_end)
    return ldT, ldV


def _strip_ld(ld: dict) -> dict:
    return {k: v for k, v in ld.items()}


def run_pair_LD(net, x0: np.ndarray, P0: float, V_star: float, horizon_periods: float = 200.0,
                tol: tr.Tolerances = PRODUCTION, extend: bool = True, want_traj: bool = False,
                balance: bool = True, exit_rep: bool = True) -> dict:
    """Pair run from x0 over horizon_periods * P0 with LD on E_T (primary) and E_V (secondary).
    Not locked -> continuation to 4 x horizon; still not locked -> 'undecided'."""
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    p = net.p
    x0 = np.asarray(x0, float)
    near_TC = [float(abs(x0[2 + j] - p.TC)) for j in range(2)]
    H = horizon_periods * P0
    R = tr.integrate(net, x0, H, tol, V_star=V_star, extrema=False)
    ldT, ldV = _ld_both(R, R.t_start, R.t_end)
    attempts = [{"horizon_periods": horizon_periods, "t_end_s": R.t_end, "LD_ET_locked": ldT["locked"],
                 "LD_ET_label": ldT["label"], "stats": dict(R.stats), "wall_s": R.wall_s}]
    traj = R
    extended = False
    if extend and not ldT["locked"]:
        extended = True
        met_end = R.segments[-1].metallic
        R2 = tr.integrate(net, R.x_end, 4 * H, tol, t_start=R.t_end,
                          metallic0=met_end if net.form == "A" else None, V_star=V_star, extrema=False)
        traj = _JoinedTraj(R, R2)
        ldT, ldV = _ld_both(traj, traj.t_start, traj.t_end)
        attempts.append({"horizon_periods": 4 * horizon_periods, "t_end_s": traj.t_end, "LD_ET_locked": ldT["locked"],
                         "LD_ET_label": ldT["label"], "stats": dict(R2.stats), "wall_s": R2.wall_s,
                         "continuation_from_s": R.t_end})
    label_T = ldT["label"] if ldT["locked"] else "undecided"
    label_V = ldV["label"] if ldV["locked"] else "undecided"
    out = {"x0": x0.tolist(), "x0_abs_T_minus_TC_K": near_TC, "x0_T_ge_0p5K_from_TC": bool(min(near_TC) >= 0.5),
           "P0_s": P0, "V_star_V": V_star, "horizon_periods": horizon_periods, "extended_4x": extended,
           "attempts": attempts, "tolerances": tol.as_dict(),
           "label": label_T, "label_EV": label_V,
           "theta_mean_ET": ldT.get("theta_mean_cycles"), "theta_mean_EV": ldV.get("theta_mean_cycles"),
           "LD_ET": _strip_ld(ldT), "LD_EV": _strip_ld(ldV),
           "n_switches": len(traj.switches), "n_grazing": int(sum(s["grazing"] for s in traj.switches)),
           "n_ET_up": [len(traj.events["ETup"][0]), len(traj.events["ETup"][1])],
           "final_state": traj.x_end.tolist(), "t_end_s": traj.t_end,
           "stats": dict(traj.stats)}
    if ldT.get("theta_mean_cycles") is not None and ldV.get("theta_mean_cycles") is not None:
        out["ET_vs_EV_theta_circ_dist"] = tr.circ_dist(ldT["theta_mean_cycles"], ldV["theta_mean_cycles"])
    try:
        out["checks"] = tr.run_checks(traj)
    except Exception as ex:   # noqa: BLE001
        out["checks"] = {"error": repr(ex)}
    t1 = traj.event_times("ETup", 0)
    if "window_t1_s" in ldT:
        wa, wb = ldT["window_t1_s"]
        pb = t1[(t1 >= wa - 1e-15) & (t1 <= wb + 1e-15)]
    else:
        wa, wb, pb = traj.t_start, traj.t_end, None
    if exit_rep:
        try:
            out["exit_report"] = exit_report_pair(traj, wa, wb, pb)
            out["exit_report"]["over"] = "whole node-1 periods of W" if pb is not None else "whole horizon (no LD window)"
        except Exception as ex:   # noqa: BLE001
            out["exit_report"] = {"error": repr(ex)}
    if balance and ldT["locked"] and len(t1) >= 2:
        try:
            out["balance_last_period"] = balance_pair(traj, float(t1[-2]), float(t1[-1]))
        except Exception as ex:   # noqa: BLE001
            out["balance_last_period"] = {"error": repr(ex)}
    out["events"] = {"ETup": [traj.event_times("ETup", j).tolist() for j in range(2)],
                     "EVup": [traj.event_times("EVup", j).tolist() for j in range(2)]}
    out["wall_s"] = time.perf_counter() - t_wall
    out["cpu_s"] = time.process_time() - t_cpu
    if want_traj:
        out["_traj"] = traj
    return out


def safe(fn, *a, **k) -> dict:
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        res = fn(*a, **k)
        res.setdefault("status", "ok")
    except Exception as ex:   # noqa: BLE001
        res = {"status": "exception", "exception": repr(ex), "traceback": traceback.format_exc()}
    res["task_wall_s"] = time.perf_counter() - t0
    res["task_cpu_s"] = time.process_time() - c0
    return res
