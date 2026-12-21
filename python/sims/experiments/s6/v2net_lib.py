"""PRIMARY (Python) machinery for R11-V2 = E6.11 on the V2 NETWORK (fallback B in force).

Fallback B (A06.16; readings A06.37 (b)): E6.11 runs on V2's counterpart parameter set PS-G-V2 =
PS-G with C across M* (V_in = 1.2 V, R_L = 1000 Ohm, R_e = 300 Ohm, C = 1e-10 F across M*,
C_c = 1e-11 F per edge, C_c/C = 0.1), with the network equations of the pre-amendment §3.5 text of
newspec_section06.md (the V2 text; the A06.11 dated note is the AC reading and is not used here):

    C_mat dV/dt = r,   C_mat = diag(C + Cl_i) + C_c Lap,   r_i = (V_in - V_i)/R_L - I(V_i, T_i),
    I(V, T) = G(T) V/(1 + R_e G(T)),   v = V/(1 + R_e G(T))            (§3.1-V2 electrode algebra)
    C_th dT_i/dt = I_i v_i - (T_i - T_amb)/R_th_X(T_i)                   (core-only Joule heat)

V_i are the TERMINAL node voltages (C and C_c sit at the terminal node of M*, as in the V2 pair).
Loading rules: GL-0 (primary) Cl_i = C_c (d_max - d_i) (= 0 for the regular graphs K2, K3, C4);
GL-P (sensitivity, not run here) Cl_i = C_c (n - d_i).  For K2 under GL-0 this is exactly the V2
pair of v2pair_lib / nbo2.Network(n = 2).

This module only ADDS code (new file).  nbo2.py, nbo2_transients.py, v2pair_lib.py, s6_lib.py and
run_pool.py are not edited.  Import closure: this file + v2pair_lib + nbo2 + nbo2_transients.

Classes
  * ``GraphNet``: reference implementation of the V2 §3.5 text for any Laplacian and loading
    (Forms A, B, C), dV/dt by ``numpy.linalg.solve(C_mat, r)``; the Jacobian is the gated
    ``nbo2.Network.jac`` formula with the general inverse capacitance matrix.
  * ``FastNet``: the same equations in scalar ``math`` arithmetic (Forms A, B) used for the time
    integration (speed only).  Checked against ``GraphNet`` (rhs and jac at random states,
    near-T_C states included), against a central finite-difference Jacobian, and directly against
    the K3 GL-0 rows of specs/testvec_s06_network_V2.csv.

Decoders (declared before any R11-V2 trajectory run, 2026-11-28), applied by the runner's
``summarize`` step to the stored event times:
  * psi_i = circular mean lag of node i relative to node 1 over W (LD of §5.6 for each pair (1, i),
    E_T events; psi_1 = 0).  "LD-locked" = every pair (1, i) LD-locked (§5.6, 4x rule included).
  * D1 (Parihar order decoder, spec E6.11): nodes sorted by psi mod 1 (ties by node index); gaps
    between circularly consecutive sorted nodes (the wrap gap is psi_first + 1 - psi_last); the
    circle is cut at the LARGEST gap (ties: the first such gap in sorted order), the scan starts
    with the node after the cut; greedy blocks (append the next node if it has no edge to any node
    of the current block, else open a new block); after the scan the last and the first block are
    merged if there are >= 2 blocks and no edge joins them.  k_D1 = number of blocks.
  * D2 (phase classes): single-linkage clustering on the circle, two nodes linked iff their
    circular distance is <= delta_cl = 0.05 cycles; valid iff no edge lies inside a class;
    k_D2 = number of classes.  Cluster diameter = max circular distance inside a class.
  * K3 label pattern (tolerance 1e-3 cycles, the §5.6 LD mode tolerance):
      full_sync              all three pairs within 1e-3 cycles;
      two_in_phase_plus_one  exactly one pair within 1e-3 cycles;
      splay_1/3-2/3          {psi_2, psi_3} within 1e-3 of {1/3, 2/3} (either assignment);
      other                  locked, none of the above;
      undecided              not LD-locked after the 4x horizon (counted separately, §5.6).
  * Settling time (Parihar p.9): lags theta_k of every node relative to node 1 for every node-1
    cycle k of the whole run (same lag rule as §5.6), psi on sliding windows of 5 consecutive
    node-1 cycles, k_D1 per window; the settling window is the first window after which k_D1 stays
    equal to its final value; reported as the end time of that window (and its start time).
  * Success fraction s/N with the Wilson 95 % interval (z = 1.959963984540054).
"""
from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

import v2pair_lib as L

nb, tr = L.nb, L.tr
P = L.P
VIN, RL, C = L.VIN, L.RL, L.C            # PS-G-V2 cell (= PS-1-V2 cell)
CC_RATIO = 0.1                           # C_c/C per edge (PS-G-V2)
CELL = L.CELL
DELTA_CL = 0.05
PATTERN_TOL = 1e-3
WILSON_Z = 1.959963984540054

CODE_FILES = ["experiments/s6/v2net_lib.py"] + list(L.CODE_FILES)

LAP = {
    "K2": ((1, -1), (-1, 1)),
    "K3": ((2, -1, -1), (-1, 2, -1), (-1, -1, 2)),
    "C4": ((2, -1, 0, -1), (-1, 2, -1, 0), (0, -1, 2, -1), (-1, 0, -1, 2)),
}
CHI = {"K2": 2, "K3": 3, "C4": 2}


def loading(graph: str, rule: str, Cc: float) -> tuple:
    lap = np.array(LAP[graph], float)
    n = lap.shape[0]
    d = np.diag(lap)
    if rule == "GL-0":
        cl = Cc * (d.max() - d)
    elif rule == "GL-P":
        cl = Cc * (n - d)
    else:
        raise ValueError(rule)
    return tuple(float(c) for c in cl)


def adjacency(graph: str) -> np.ndarray:
    lap = np.array(LAP[graph], float)
    A = -lap.copy()
    np.fill_diagonal(A, 0.0)
    return (A > 0).astype(int)


def cap_matrix(graph: str, Cl: tuple, Cc: float, C_cell: float = C) -> np.ndarray:
    lap = np.array(LAP[graph], float)
    return np.diag(C_cell + np.array(Cl)) + Cc * lap


# =============================================================================================
# reference network (§3.5 V2 text, literal)
# =============================================================================================
@dataclass(frozen=True)
class GraphNet(nb.Network):
    """V2 network: any graph of LAP, any loading; Forms A, B, C.  State x = [V_1..V_n, T_1..T_n]."""
    graph: str = "K3"
    Cl: tuple = ()

    def __post_init__(self):
        nb._check_form(self.form)
        if self.n != len(LAP[self.graph]) or len(self.Cl) != self.n:
            raise ValueError("GraphNet: n, graph and Cl disagree")

    @property
    def cap_matrix(self) -> np.ndarray:
        return cap_matrix(self.graph, self.Cl, self.Cc, self.cell.C)

    @property
    def cap_inverse(self) -> np.ndarray:
        return np.linalg.inv(self.cap_matrix)

    def r_vec(self, x) -> np.ndarray:
        n = self.n
        V, T = np.asarray(x[:n], float), np.asarray(x[n:], float)
        return (self.cell.Vin - V) / self.cell.RL - nb.device_current(V, T, self.p)

    def rhs(self, x, metallic):
        n, p = self.n, self.p
        x = np.asarray(x, float)
        out = np.empty(2 * n)
        out[:n] = np.linalg.solve(self.cap_matrix, self.r_vec(x))
        for j in range(n):
            out[n + j] = float(nb.dTdt_terminal(x[j], x[n + j], self.form, p, metallic[j]))
        return out
    # jac: inherited nbo2.Network.jac (cap_inverse @ dr/dx, thermal rows), with the general inverse.


def graph_net(graph: str, form: str, rule: str = "GL-0", ratio: float = CC_RATIO, cell: nb.Cell = CELL,
              Cc: Optional[float] = None) -> GraphNet:
    Cc = ratio * cell.C if Cc is None else Cc
    return GraphNet(cell, form, n=len(LAP[graph]), Cc=Cc, p=P, graph=graph, Cl=loading(graph, rule, Cc))


# =============================================================================================
# fast scalar network (integration)
# =============================================================================================
@dataclass(frozen=True)
class FastNet(nb.Network):
    """Same equations as GraphNet, scalar arithmetic, Forms A and B."""
    graph: str = "K3"
    Cl: tuple = ()

    def __post_init__(self):
        if self.form not in ("A", "B"):
            raise ValueError("FastNet: Forms A/B only")
        if self.n != len(LAP[self.graph]) or len(self.Cl) != self.n:
            raise ValueError("FastNet: n, graph and Cl disagree")
        Ci = np.linalg.inv(cap_matrix(self.graph, self.Cl, self.Cc, self.cell.C))
        object.__setattr__(self, "_ci", tuple(tuple(float(v) for v in row) for row in Ci))
        p = self.p
        object.__setattr__(self, "_k", (p.G0, p.gamma, p.Re, p.Tamb, p.Rins, p.Rmet, p.Cth, p.TC, p.kB_slope,
                                        1.0 / self.cell.RL, self.cell.Vin))

    @property
    def cap_inverse(self) -> np.ndarray:
        return np.array(self._ci)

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
            xx = kk * (T - TC)
            s = L._expit(xx)
            R = Rins + (Rmet - Rins) * s
            Rp = kk * (Rmet - Rins) * s * L._expit(-xx)
        dT = (H * V * V - (T - Tamb) / R) / Cth
        return g, gp, den, Y, I, H, R, Rp, dT

    def rhs(self, x, metallic):
        G0, gam, Re, Tamb, Rins, Rmet, Cth, TC, kk, gL, Vin = self._k
        n = self.n
        r = [0.0] * n
        dT = [0.0] * n
        for j in range(n):
            V, T = float(x[j]), float(x[n + j])
            nd = self._node(V, T, metallic[j])
            r[j] = (Vin - V) * gL - nd[4]
            dT[j] = nd[8]
        ci = self._ci
        out = np.empty(2 * n)
        for i in range(n):
            row = ci[i]
            s = 0.0
            for j in range(n):
                s += row[j] * r[j]
            out[i] = s
            out[n + i] = dT[i]
        return out

    def jac(self, x, metallic):
        G0, gam, Re, Tamb, Rins, Rmet, Cth, TC, kk, gL, Vin = self._k
        n = self.n
        J = np.zeros((2 * n, 2 * n))
        dV, dTT = [0.0] * n, [0.0] * n
        for j in range(n):
            V, T = float(x[j]), float(x[n + j])
            g, gp, den, Y, I, H, R, Rp, _ = self._node(V, T, metallic[j])
            Yp = gp / (den * den)
            Hp = gp * (1.0 - Re * g) / (den * den * den)
            dV[j] = -(gL + Y)
            dTT[j] = -Yp * V
            J[n + j, j] = 2.0 * H * V / Cth
            J[n + j, n + j] = (Hp * V * V - (R - (T - Tamb) * Rp) / (R * R)) / Cth
        ci = self._ci
        for i in range(n):
            row = ci[i]
            for j in range(n):
                J[i, j] = row[j] * dV[j]
                J[i, n + j] = row[j] * dTT[j]
        return J

    def node_dTdt(self, x, j, metallic_j):
        return float(self._node(float(x[j]), float(x[self.n + j]), metallic_j)[8])


def fast_net(graph: str, form: str, rule: str = "GL-0", ratio: float = CC_RATIO, cell: nb.Cell = CELL) -> FastNet:
    Cc = ratio * cell.C
    return FastNet(cell, form, n=len(LAP[graph]), Cc=Cc, p=P, graph=graph, Cl=loading(graph, rule, Cc))


# =============================================================================================
# pre-run checks: network vectors (specs/testvec_s06_network_V2.csv), FastNet vs GraphNet
# =============================================================================================
TESTVEC = L.ROOT / "specs" / "testvec_s06_network_V2.csv"
_QIDX = {f"dV{i}/dt": i - 1 for i in range(1, 5)}
_QIDX.update({f"dT{i}/dt": None for i in range(1, 5)})


def _row_state(r, n):
    V = [float(r[f"V{i}_V"]) for i in range(1, n + 1)]
    T = [float(r[f"T{i}_K"]) for i in range(1, n + 1)]
    return np.array(V + T)


def _row_net(r, form, cls="ref"):
    graph, rule = r["graph"], r["loading_rule"]
    Cc = float(r["Cc_F"])
    cell = nb.Cell(Vin=float(r["Vin_V"]) if r["Vin_V"] else VIN, RL=float(r["RL_ohm"]) if r["RL_ohm"] else RL,
                   C=float(r["C_F"]))
    Cl = loading(graph, rule, Cc)
    n = len(LAP[graph])
    if cls == "ref":
        return GraphNet(cell, form, n=n, Cc=Cc, p=P, graph=graph, Cl=Cl)
    return FastNet(cell, form, n=n, Cc=Cc, p=P, graph=graph, Cl=Cl)


def network_vector_check() -> dict:
    """Every row of specs/testvec_s06_network_V2.csv by its own rel_tol/abs_tol (tol = max(rel*|v|, abs));
    dV/dT rows also by FastNet where its form is A or B."""
    rows = list(csv.DictReader(open(TESTVEC)))
    out = []
    for r in rows:
        q = r["quantity"]
        graph, rule = r["graph"], r["loading_rule"]
        n = len(LAP[graph])
        Cc = float(r["Cc_F"])
        Cl = loading(graph, rule, Cc)
        val = float(r["value"])
        rt = float(r["rel_tol"] or 0.0)
        at = float(r["abs_tol"] or 0.0)
        tol = max(rt * abs(val), at)
        rec = {"id": r["id"], "group": r["group"], "quantity": q, "form": r["rth_form"], "value_ref": val, "tol": tol}
        cl_csv = float(r["Cl_F"]) if r["Cl_F"] else None
        rec["Cl_matches_rule"] = bool(cl_csv is None or all(abs(c - cl_csv) <= 1e-30 for c in Cl))
        got, got_fast = None, None
        if q.startswith("dV") or q.startswith("dT"):
            x = _row_state(r, n)
            forms = [r["rth_form"]] if r["rth_form"] else ["A", "B", "C"]
            node = int(q[2]) - 1
            idx = node if q.startswith("dV") else n + node
            vals, fvals = [], []
            for form in forms:
                met = tuple(bool(t > P.TC) for t in x[n:]) if form == "A" else (None,) * n
                vals.append(float(_row_net(r, form).rhs(x, met)[idx]))
                if form in ("A", "B"):
                    fvals.append(float(_row_net(r, form, "fast").rhs(x, met)[idx]))
            got = vals
            got_fast = fvals
        elif q == "sum_i r_i":
            x = _row_state(r, n)
            got = [float(np.sum(_row_net(r, "B").r_vec(x)))]
        elif q == "sum_i (C+Cl_i)*dV_i/dt":
            x = _row_state(r, n)
            net = _row_net(r, "B")
            f = net.rhs(x, (None,) * n)
            got = [float(np.sum((float(r["C_F"]) + np.array(Cl)) * f[:n]))]
        elif q.startswith("identity relative residual"):
            x = _row_state(r, n)
            net = _row_net(r, "B")
            f = net.rhs(x, (None,) * n)
            sr = float(np.sum(net.r_vec(x)))
            got = [abs(float(np.sum((float(r["C_F"]) + np.array(Cl)) * f[:n])) - sr) / abs(sr)]
        elif q.startswith("eig_"):
            k = int(q[4]) - 1
            M = cap_matrix(graph, Cl, Cc, float(r["C_F"]))
            got = [float(np.linalg.eigvalsh(M)[k])]
            rec["C_mat_SPD"] = bool(np.all(np.linalg.eigvalsh(M) > 0))
        elif q.startswith("max_ij"):
            M = cap_matrix(graph, Cl, Cc, float(r["C_F"]))
            got = [float(np.max(np.abs(M - M.T)))]
        else:
            raise ValueError(f"unknown quantity {q!r}")
        rec["value"] = got
        rec["abs_err"] = max(abs(g - val) for g in got)
        rec["pass"] = bool(rec["abs_err"] <= tol and rec["Cl_matches_rule"])
        if got_fast:
            rec["value_fast"] = got_fast
            rec["abs_err_fast"] = max(abs(g - val) for g in got_fast)
            rec["pass_fast"] = bool(rec["abs_err_fast"] <= tol)
        out.append(rec)
    k3 = [o for o in out if o["group"] == "NV_K3_GL0"]
    fast_rows = [o for o in out if "pass_fast" in o]
    return {"csv": str(TESTVEC.relative_to(L.ROOT)), "csv_sha256": L.sha256_file(TESTVEC), "rows": out,
            "n": len(out), "n_pass": sum(o["pass"] for o in out), "all_pass": all(o["pass"] for o in out),
            "K3_GL0_n": len(k3), "K3_GL0_all_pass": all(o["pass"] for o in k3),
            "fast_n": len(fast_rows), "fast_all_pass": all(o["pass_fast"] for o in fast_rows)}


def fastnet_check(n_states: int = 600, seed: int = 20261128) -> dict:
    """FastNet rhs/jac against GraphNet (K3 GL-0, Forms A/B) at random states (20 % within 3 K of T_C),
    scaled by the size of the summed terms; and FastNet jac against a central FD of FastNet rhs."""
    rng = np.random.default_rng(seed)
    res = {}
    for form in ("A", "B"):
        fast, ref = fast_net("K3", form), graph_net("K3", form)
        Ci = np.abs(ref.cap_inverse)
        wr = wj = wfd = 0.0
        for _ in range(n_states):
            V = rng.uniform(0.0, 1.5, 3)
            T = np.where(rng.random(3) < 0.2, P.TC + rng.uniform(-3, 3, 3), rng.uniform(300.0, 2000.0, 3))
            x = np.r_[V, T]
            met = tuple(bool(t > P.TC) for t in T) if form == "A" else (None,) * 3
            f1, f2 = fast.rhs(x, met), ref.rhs(x, met)
            J1, J2 = fast.jac(x, met), ref.jac(x, met)
            v, I = nb.electrode_split(V, T, P)
            sV = Ci @ (np.abs(VIN - V) / RL + np.abs(I))
            heat = np.abs(nb.G(T, P) * V**2 / (1 + P.Re * nb.G(T, P)) ** 2)
            Rth = np.array([float(nb.Rth(T[j], form, P, met[j])) for j in range(3)])
            sT = (heat + np.abs(T - P.Tamb) / Rth) / P.Cth
            sc = np.r_[sV, sT]
            wr = max(wr, float(np.max(np.abs(f1 - f2) / sc)))
            rown = np.max(np.abs(J2), axis=1)
            wj = max(wj, float(np.max(np.abs(J1 - J2) / rown[:, None])))
            if np.all(np.abs(T - P.TC) > 1.0):
                Jfd = np.zeros((6, 6))
                for k in range(6):
                    h = 1e-7 * max(1.0, abs(x[k]))
                    xp, xm = x.copy(), x.copy()
                    xp[k] += h
                    xm[k] -= h
                    Jfd[:, k] = (fast.rhs(xp, met) - fast.rhs(xm, met)) / (2 * h)
                wfd = max(wfd, float(np.max(np.abs(J1 - Jfd) / rown[:, None])))
        res[form] = {"rhs_max_rel": wr, "jac_max_rel_vs_ref": wj, "jac_max_rel_vs_central_FD": wfd}
    worst_rhs = max(r["rhs_max_rel"] for r in res.values())
    worst_jac = max(r["jac_max_rel_vs_ref"] for r in res.values())
    worst_fd = max(r["jac_max_rel_vs_central_FD"] for r in res.values())
    return {"forms": res, "worst_rhs_rel": worst_rhs, "worst_jac_rel": worst_jac, "worst_fd_rel": worst_fd,
            "pass": bool(worst_rhs < 1e-13 and worst_jac < 1e-13 and worst_fd < 1e-5)}


def k2_equals_pair_check(n_states: int = 300, seed: int = 20261129) -> dict:
    """K2 GL-0 GraphNet against the gated V2 pair nbo2.Network(n = 2) (Forms A, B, C)."""
    rng = np.random.default_rng(seed)
    w = 0.0
    for form in ("A", "B", "C"):
        g, p2 = graph_net("K2", form), L.pair_net(form)
        for _ in range(n_states):
            x = np.r_[rng.uniform(0, 1.5, 2), rng.uniform(300, 2000, 2)]
            met = tuple(bool(t > P.TC) for t in x[2:]) if form == "A" else (None, None)
            a, b = g.rhs(x, met), p2.rhs(x, met)
            w = max(w, float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))))
    return {"max_rel": w, "pass": bool(w < 1e-12)}


# =============================================================================================
# one network run with LD for every pair (1, i)
# =============================================================================================
def ld_all(traj, t_start, t_end, ev="ETup"):
    n = traj.net.n
    t1 = traj.event_times(ev, 0)
    return [tr.locking_diagnostic(t1, traj.event_times(ev, i), t_start, t_end) for i in range(1, n)]


def _ld_brief(lds):
    return {"locked_all": bool(all(d["locked"] for d in lds)),
            "psi": [0.0] + [d.get("theta_mean_cycles") for d in lds],
            "pair_labels": [d["label"] for d in lds]}


def balance_net(traj, t_a: float, t_b: float) -> dict:
    """§3.8 over [t_a, t_b] (one node-1 period): electrical summed over nodes, thermal per node, and
    the stored capacitive energy change 0.5 V^T C_mat V |_a^b (zero for an exact period)."""
    net, p = traj.net, traj.net.p
    n, cell, form = net.n, net.cell, net.form

    def integrand(x, met):
        V, T = x[:n], x[n:]
        v, I = nb.electrode_split(V, T, p)
        cool = [(T[j] - p.Tamb) / float(nb.Rth(T[j], form, p, met[j])) for j in range(n)]
        return np.r_[np.sum(cell.Vin * (cell.Vin - V) / cell.RL), np.sum((cell.Vin - V) ** 2 / cell.RL),
                     np.sum(I * I * p.Re), I * v, cool]

    tc = [e[0] for nm in ("ETup", "ETdown") for node in traj.events[nm] for e in node if t_a < e[0] < t_b]
    E = tr.quad_along(traj, integrand, t_a, t_b, extra_points=tc)
    src, rl, re_ = float(E[0]), float(E[1]), float(E[2])
    core = [float(e) for e in E[3:3 + n]]
    cool = [float(e) for e in E[3 + n:3 + 2 * n]]
    M = cap_matrix(net.graph, net.Cl, net.Cc, cell.C)
    Va, Vb = traj.x(t_a)[:n], traj.x(t_b)[:n]
    dW = 0.5 * float(Vb @ M @ Vb - Va @ M @ Va)
    el = abs(src - (rl + re_ + sum(core) + dW)) / abs(src)
    el0 = abs(src - (rl + re_ + sum(core))) / abs(src)
    th = [abs(c - k) / abs(c) for c, k in zip(core, cool)]
    return {"window_s": [t_a, t_b], "E_source_J": src, "E_RL_J": rl, "E_Re_J": re_, "E_core_J": core,
            "E_cooling_J": cool, "stored_cap_energy_change_J": dW,
            "electrical_rel_residual": el0, "electrical_rel_residual_with_dW": el,
            "thermal_rel_residual": th,
            "pass_rel_1e-6": bool(el0 < 1e-6 and all(t < 1e-6 for t in th))}


def traces(traj, t_a: float, t_b: float, n_pts: int = 2000) -> dict:
    t = np.linspace(t_a, t_b, n_pts)
    return {"time_s": t, "states": L.sample_traj(traj, t)}


def run_net_LD(net, x0, P0: float, V_star: float, horizon_periods: float = 300.0,
               tol: tr.Tolerances = L.PRODUCTION, extend: bool = True) -> dict:
    """Network run from x0 over horizon_periods * P0 with LD of every pair (1, i) on E_T (label) and
    E_V (secondary record).  Not LD-locked (any pair) -> continuation to 4 x horizon (§5.6, as in
    v2pair_lib.run_pair_LD); still not locked -> 'undecided'."""
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    p, n = net.p, net.n
    x0 = np.asarray(x0, float)
    H = horizon_periods * P0
    R = tr.integrate(net, x0, H, tol, V_star=V_star, extrema=False)
    ldT = ld_all(R, R.t_start, R.t_end)
    ldV = ld_all(R, R.t_start, R.t_end, "EVup")
    attempts = [{"horizon_periods": horizon_periods, "t_end_s": R.t_end, **_ld_brief(ldT),
                 "LD_ET": ldT, "stats": dict(R.stats), "wall_s": R.wall_s}]
    traj = R
    extended = False
    if extend and not all(d["locked"] for d in ldT):
        extended = True
        R2 = tr.integrate(net, R.x_end, 4 * H, tol, t_start=R.t_end,
                          metallic0=R.segments[-1].metallic if net.form == "A" else None,
                          V_star=V_star, extrema=False)
        traj = L._JoinedTraj(R, R2)
        ldT = ld_all(traj, traj.t_start, traj.t_end)
        ldV = ld_all(traj, traj.t_start, traj.t_end, "EVup")
        attempts.append({"horizon_periods": 4 * horizon_periods, "t_end_s": traj.t_end, **_ld_brief(ldT),
                         "LD_ET": ldT, "stats": dict(R2.stats), "wall_s": R2.wall_s, "continuation_from_s": R.t_end})
    br = _ld_brief(ldT)
    brV = _ld_brief(ldV)
    out = {"x0": x0.tolist(), "x0_min_abs_T_minus_TC_K": float(np.min(np.abs(x0[n:] - p.TC))),
           "P0_s": P0, "V_star_V": V_star, "horizon_periods": horizon_periods, "extended_4x": extended,
           "label_horizon_periods": 4 * horizon_periods if extended else horizon_periods,
           "attempts": attempts, "tolerances": tol.as_dict(),
           "LD_locked_all": br["locked_all"], "label": "locked" if br["locked_all"] else "undecided",
           "psi_ET": br["psi"], "pair_labels_ET": br["pair_labels"],
           "LD_locked_all_EV": brV["locked_all"], "psi_EV": brV["psi"],
           "LD_ET": ldT, "LD_EV": ldV,
           "n_switches": len(traj.switches), "n_grazing": int(sum(s["grazing"] for s in traj.switches)),
           "n_ET_up": [len(traj.events["ETup"][j]) for j in range(n)],
           "final_state": traj.x_end.tolist(), "t_end_s": traj.t_end, "stats": dict(traj.stats)}
    try:
        out["checks"] = tr.run_checks(traj)
    except Exception as ex:   # noqa: BLE001
        out["checks"] = {"error": repr(ex)}
    t1 = traj.event_times("ETup", 0)
    w0 = ldT[0]
    if "window_t1_s" in w0:
        wa, wb = w0["window_t1_s"]
        pb = t1[(t1 >= wa - 1e-15) & (t1 <= wb + 1e-15)]
    else:
        wa, wb, pb = traj.t_start, traj.t_end, None
    try:
        out["exit_report"] = L.exit_report_pair(traj, wa, wb, pb)
        out["exit_report"]["over"] = "whole node-1 periods of W" if pb is not None else "whole horizon (no LD window)"
    except Exception as ex:   # noqa: BLE001
        out["exit_report"] = {"error": repr(ex)}
    if br["locked_all"] and len(t1) >= 2:
        try:
            out["balance_last_period"] = balance_net(traj, float(t1[-2]), float(t1[-1]))
        except Exception as ex:   # noqa: BLE001
            out["balance_last_period"] = {"error": repr(ex)}
    out["events"] = {"ETup": [traj.event_times("ETup", j).tolist() for j in range(n)],
                     "ETdown": [traj.event_times("ETdown", j).tolist() for j in range(n)],
                     "EVup": [traj.event_times("EVup", j).tolist() for j in range(n)]}
    tr_a = float(t1[-6]) if len(t1) >= 6 else traj.t_start
    tr_b = float(t1[-1]) if len(t1) >= 6 else traj.t_end
    out["_traces"] = traces(traj, tr_a, tr_b)
    out["wall_s"] = time.perf_counter() - t_wall
    out["cpu_s"] = time.process_time() - t_cpu
    return out


# =============================================================================================
# decoders (declared above; applied in summarize)
# =============================================================================================
def circ_dist(a, b):
    return tr.circ_dist(a, b)


def decode_D1(psi, A) -> dict:
    n = len(psi)
    ph = [float(v) % 1.0 for v in psi]
    order = sorted(range(n), key=lambda i: (ph[i], i))
    s = [ph[i] for i in order]
    gaps = [s[k + 1] - s[k] for k in range(n - 1)] + [s[0] + 1.0 - s[-1]]
    kcut = int(np.argmax(gaps))        # first largest gap; the cut lies after sorted position kcut
    seq = order[kcut + 1:] + order[:kcut + 1]
    blocks = [[seq[0]]]
    for v in seq[1:]:
        if any(A[v][u] for u in blocks[-1]):
            blocks.append([v])
        else:
            blocks[-1].append(v)
    merged = False
    if len(blocks) >= 2 and not any(A[u][v] for u in blocks[-1] for v in blocks[0]):
        blocks[0] = blocks[-1] + blocks[0]
        blocks.pop()
        merged = True
    return {"order_after_cut": seq, "gaps": gaps, "cut_after_sorted_pos": kcut, "blocks": blocks,
            "merged_last_first": merged, "k_D1": len(blocks),
            "blocks_independent": all(not any(A[u][v] for u in b for v in b if u != v) for b in blocks)}


def decode_D2(psi, A, delta: float = DELTA_CL) -> dict:
    n = len(psi)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if circ_dist(psi[i], psi[j]) <= delta:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    classes = sorted(sorted(g) for g in groups.values())
    valid = not any(A[u][v] for c in classes for u in c for v in c if u < v)
    diam = [max([circ_dist(psi[u], psi[v]) for u in c for v in c if u < v] or [0.0]) for c in classes]
    return {"classes": classes, "k_D2": len(classes), "valid": bool(valid), "cluster_diameter_cycles": diam,
            "max_cluster_diameter_cycles": max(diam)}


def pattern_K3(psi, locked: bool, tol: float = PATTERN_TOL) -> str:
    if not locked:
        return "undecided"
    pairs = [(0, 1), (0, 2), (1, 2)]
    inph = [circ_dist(psi[a], psi[b]) < tol for a, b in pairs]
    if all(inph):
        return "full_sync"
    if sum(inph) == 1:
        return "two_in_phase_plus_one"
    a, b = psi[1], psi[2]
    if (circ_dist(a, 1 / 3) < tol and circ_dist(b, 2 / 3) < tol) or (circ_dist(a, 2 / 3) < tol and circ_dist(b, 1 / 3) < tol):
        return "splay_1/3-2/3"
    return "other"


def lags_all_cycles(t_up: list) -> tuple:
    """theta_k of every node i >= 2 relative to node 1 for every node-1 cycle k (§5.6 lag rule)."""
    t1 = np.asarray(t_up[0])
    th = np.full((len(t_up), max(len(t1) - 1, 0)), np.nan)
    th[0, :] = 0.0
    for i in range(1, len(t_up)):
        ti = np.asarray(t_up[i])
        for k in range(len(t1) - 1):
            j = int(np.searchsorted(ti, t1[k], side="right"))
            if j < len(ti):
                th[i, k] = ((ti[j] - t1[k]) / (t1[k + 1] - t1[k])) % 1.0
    return t1, th


def settling_time(t_up: list, A, n_win: int = 5) -> dict:
    t1, th = lags_all_cycles(t_up)
    K = th.shape[1]
    vals, cls = [], []
    for m in range(0, K - n_win + 1):
        blk = th[:, m:m + n_win]
        if np.any(~np.isfinite(blk)):
            vals.append(None)
            cls.append(None)
            continue
        psi = [0.0] + [tr._circ_mean(blk[i]) for i in range(1, th.shape[0])]
        vals.append(decode_D1(psi, A)["k_D1"])
        d2 = decode_D2(psi, A)
        cls.append((tuple(tuple(c) for c in d2["classes"]), d2["valid"]))
    if not vals or vals[-1] is None:
        return {"defined": False, "n_windows": len(vals)}

    def last_run(seq):
        final = seq[-1]
        m = len(seq) - 1
        while m - 1 >= 0 and seq[m - 1] == final:
            m -= 1
        return final, m
    final, m_star = last_run(vals)
    out = {"defined": True, "n_windows": len(vals), "k_D1_final": final, "first_window_of_final_run": m_star,
           "settling_time_window_start_s": float(t1[m_star]), "settling_time_s": float(t1[m_star + n_win]),
           "k_D1_sequence_changes": int(sum(1 for a, b in zip(vals[:-1], vals[1:]) if a != b))}
    # labelled extra diagnostic (not in the spec): the same rule applied to the D2 class partition and
    # validity, because for the complete graph K3 k_D1 = 3 for any three phases.
    fc, mc = last_run(cls)
    out["extra_D2_partition_settling"] = {"final_classes": [list(c) for c in fc[0]], "final_valid": fc[1],
                                          "first_window_of_final_run": mc,
                                          "settling_time_s": float(t1[mc + n_win])}
    return out


def wilson(s: int, n: int, z: float = WILSON_Z) -> dict:
    if n == 0:
        return {"s": s, "n": n}
    ph = s / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return {"s": s, "n": n, "fraction": ph, "wilson95": [c - h, c + h], "z": z}


def decoder_selftest() -> dict:
    """Synthetic psi cases for D1/D2/pattern (ties, wrap merge, sync, 2+1, splay)."""
    A3 = adjacency("K3")
    A4 = adjacency("C4")
    cases = []

    def add(name, cond):
        cases.append({"case": name, "pass": bool(cond)})
    add("K3 splay -> k_D1 3, D2 valid k 3, splay",
        decode_D1([0, 1 / 3, 2 / 3], A3)["k_D1"] == 3 and decode_D2([0, 1 / 3, 2 / 3], A3)["k_D2"] == 3
        and decode_D2([0, 1 / 3, 2 / 3], A3)["valid"] and pattern_K3([0, 1 / 3, 2 / 3], True) == "splay_1/3-2/3")
    add("K3 reverse splay", pattern_K3([0, 2 / 3, 1 / 3], True) == "splay_1/3-2/3"
        and decode_D1([0, 2 / 3, 1 / 3], A3)["k_D1"] == 3)
    add("K3 full sync -> D2 one class invalid, D1 3 blocks", decode_D2([0, 0, 0], A3)["k_D2"] == 1
        and not decode_D2([0, 0, 0], A3)["valid"] and decode_D1([0, 0, 0], A3)["k_D1"] == 3
        and pattern_K3([0, 0, 0], True) == "full_sync")
    add("K3 2+1 -> D2 invalid", not decode_D2([0, 0, 0.5], A3)["valid"]
        and pattern_K3([0, 0, 0.5], True) == "two_in_phase_plus_one" and pattern_K3([0, 0.5, 0.0004], True) == "two_in_phase_plus_one")
    add("K3 undecided", pattern_K3([0, 1 / 3, 2 / 3], False) == "undecided")
    add("K3 other", pattern_K3([0, 0.3, 0.6], True) == "other")
    add("D2 wrap linkage", decode_D2([0.0, 0.98, 0.5], A3)["classes"] == [[0, 1], [2]])
    add("C4 alternating {1,3}{2,4} -> k_D1 2 (wrap merge), D2 valid k 2",
        decode_D1([0, 0.5, 0.0, 0.5], A4)["k_D1"] == 2 and decode_D2([0, 0.5, 0.0, 0.5], A4)["k_D2"] == 2
        and decode_D2([0, 0.5, 0.0, 0.5], A4)["valid"])
    d = decode_D1([0.0, 0.1, 0.5, 0.6], A4)   # sorted 1,2,3,4; largest gap wrap (0.4) or 0.1->0.5 (0.4): first = pos 1
    add("D1 gap tie -> first largest gap", d["cut_after_sorted_pos"] == 1)
    add("Wilson 32/64", abs(wilson(32, 64)["wilson95"][0] - 0.3813) < 1e-3)
    return {"cases": cases, "all_pass": all(c["pass"] for c in cases)}
