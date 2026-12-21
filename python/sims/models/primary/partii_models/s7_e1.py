"""S7-E1 (primary): DC equilibria, stability, folds, Hopf points and continuation versus Vin.

Governing texts (this module reads nothing else):

* S07 = specs/newspec_section07.md, S7-E1 (amended copy l.694-734; pre-note l.653-693), 4.5, 4.8,
  4.9 and Appendix A.1, A.2, A.3, A.5.
* M-NEU = specs/model_1m1t1r_neuron.md 3.1 (deterministic core N4), 4.1 (profiles T1, T7).
* A07 = verify/amendments/A07_section7_rulings.md A07.1.3 (N4-K4 hold, ``H``) and A07.9 (S7-E1
  sliding-equilibrium branch on ``x = 1``); A07_runlist.md S7-E1 row; A07.19.8 (600 s cap).

Declared method (the "scalar method" of S07 A.5 and A07.9).

1. Every DC equilibrium has ``R = beta F/gamma2``, so ``F = ff x`` with ``ff = gamma2/(gamma2+beta)``
   and ``V = Vin Rc/(Rc + Rd(x))``. For ``x < 1`` and ``Vin > 0`` the gate is open (``V < Vin``)
   and the A.5 condition ``(gamma1+beta) F (alpha + |1-x|) = mu (Vin - V)`` is **linear in Vin**,
   because ``Vin - V = Vin Rd/(Rc + Rd)``. The branch is therefore the graph

       Vin = h(s) = (gamma1+beta) ff (1-s) (alpha + s) (Rc + Rd(s)) / (mu Rd(s)),   s = 1 - x in [0, 1],

   evaluated in ``s`` so that ON equilibria with ``1 - x ~ 1e-5..1e-3`` keep full relative precision.
2. Critical points of ``h`` (folds, ``h'(s) = 0``) are bracketed by sign changes of the analytic
   log-derivative ``q = d ln h/ds`` on a fine ``s`` grid (linear plus geometric toward ``s = 0``)
   and polished with ``brentq``. Between consecutive critical points ``h`` is strictly monotone, so
   each monotone piece holds exactly one root for every Vin inside its ``h`` range: the root count
   per grid point is exact, not a sampling result.
3. Jacobian eigenvalues come from the analytic piecewise Jacobian of ``neuron.jacobian_full``.
   Hopf points are zeros of the Routh-Hurwitz test function ``psi = a1 a2 - a3`` of the 3x3
   characteristic polynomial ``l^3 + a1 l^2 + a2 l + a3`` with ``a2 > 0`` (``a2 < 0``: neutral
   saddle, recorded, not a Hopf point), located with ``brentq`` in ``s`` along the exact branch.
4. Continuation (the S07 "Full" item): pseudo-arclength continuation of the **full** three-state
   equilibrium equations ``f(F, R, V; Vin) = 0`` (unknowns ``F, R, V, Vin``), tangent predictor,
   Newton corrector on the bordered system, adaptive step. Folds are detected by a sign change of
   ``det J`` and Hopf points by a sign change of ``psi``; both are localized on the arc by
   ``brentq`` in the arclength with a Newton-corrected point at every trial. The continuation is an
   independent check of 1-3 (different equations, different localization).
5. First Lyapunov coefficient at each Hopf point: Kuznetsov's formula (Elements of Applied
   Bifurcation Theory, 3rd ed., Eq. 3.20) with analytic second and third derivatives of the vector
   field; normalisation ``<q, q> = 1``, ``<p, q> = 1`` in the coordinates ``(F, R, V[V])``. Only the
   sign is coordinate invariant.
6. N4-K4 sliding branch (A07.9): ``R = R_h = beta/(beta+gamma2)``, ``F = 1 - R_h``,
   ``V = V_h = Vin Rc/(Rc + Ron)``, existing where ``H > 0`` (A07.1.3). ``H`` is linear in Vin on the
   branch, so the existence range is ``Vin > Vin_K4 = alpha d_h (Rc + Ron)/(mu Ron)``; the scalar
   root of ``H`` is also located with ``brentq``. Inside hold the eigenvalues are
   ``-(beta+gamma2)`` and ``-1/tau_h`` (A07.9), and the third (``x``) direction is collapsed.

Equilibria with ``x < 1`` do not depend on the contact law (S07 S7-E1), so the free branch is
evaluated with the N4 free-mode laws (G field, printed S4), which are also the N4-K4 and N4-JMP laws
below contact. No law is clipped or smoothed.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from . import neuron as nm

#: brentq settings: the smallest relative tolerance scipy accepts, and an absolute tolerance far
#: below every ``s`` of interest (``s`` of ON equilibria is >= 1e-6 in the scanned range).
RTOL = 4.0 * np.finfo(float).eps
XTOL_S = 1e-300

#: S07 S7-E1 pilot grid: 0 to 1.2 V in steps of 0.01 V; acceptance grid for Hopf bracketing 0.001 V.
PILOT_STEP_V = 0.01
BRACKET_STEP_V = 0.001
VIN_MAX = 1.2
#: S07 S7-E1 "Full": localization of folds and Hopf points to 1e-7 V (this code reaches ~1e-12 V).
LOCALIZATION_V = 1e-7

#: Fine s grid used only to bracket the critical points of h and the zeros of psi.
S_GRID_LINEAR = 20001
S_GRID_GEOM = 8001
S_GRID_GEOM_MIN = 1e-12

#: A07.19.8: 600 s per tolerance level for every S7-E run (E1 has one level per case).
WALL_CAP_S = 600.0

FREE_VARIANT = "N4-K4"      # free mode = N4 (G, S4) below contact; only x < 1 is evaluated


class BudgetExceeded(RuntimeError):
    """The A07.19.8 per-case wall cap was reached (S07 4.7 C-U 'budget')."""


@dataclass
class Deadline:
    cap_s: float = WALL_CAP_S
    t0: float = field(default_factory=time.perf_counter)

    def check(self, where: str) -> None:
        if time.perf_counter() - self.t0 > self.cap_s:
            raise BudgetExceeded(f"A07.19.8 wall cap {self.cap_s} s reached in {where}")

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


# ---------------------------------------------------------------------------------------------
# Cases (S07 S7-E1 "Profiles: T1, T7, and their beta = 0 ablations")
# ---------------------------------------------------------------------------------------------

CASES = ("T1", "T7", "T1-beta0", "T7-beta0")


def case_params(case: str) -> nm.NeuronParams:
    """Core parameters of an S7-E1 case. T1 uses the A07.5 Section 7 profile (core identical to
    M-NEU T1); T7 is the M-NEU T7 core (the readout does not matter in S7-E1). ``-beta0`` sets
    ``beta = 0`` (S07 S7-E1: "beta = 0 removes the residue"), all else unchanged."""
    base, _, abl = case.partition("-")
    p = nm.profile_s7(base) if base == "T1" else nm.profile(base)
    if abl == "beta0":
        p = nm.profile_s7(base, beta=0.0) if base == "T1" else nm.profile(base, beta=0.0)
    elif abl:
        raise ValueError(case)
    return p


# ---------------------------------------------------------------------------------------------
# Scalar branch h(s) (S07 A.5)
# ---------------------------------------------------------------------------------------------


def ff(p: nm.NeuronParams) -> float:
    """``F/x`` on every DC equilibrium: ``gamma2/(gamma2 + beta)`` (S07 A.5: R = beta F/gamma2)."""
    return p.gamma2 / (p.gamma2 + p.beta)


def rd_s(s, p: nm.NeuronParams):
    """Printed S4 at ``x = 1 - s`` [ohm] (vectorized; equals ``neuron.rd_s4(1 - s)``)."""
    return p.Ron * (1.0 - s) + p.Roff * np.expm1(np.asarray(s, dtype=float) / p.lam) / math.expm1(1.0 / p.lam)


def drd_ds(s, p: nm.NeuronParams):
    """``dRd/ds = -dRd/dx`` [ohm]."""
    return -p.Ron + p.Roff * np.exp(np.asarray(s, dtype=float) / p.lam) / (p.lam * math.expm1(1.0 / p.lam))


def h_of_s(s, p: nm.NeuronParams):
    """Vin on the equilibrium branch at ``s = 1 - x`` (S07 A.5 solved for Vin; x < 1, gate open)."""
    s = np.asarray(s, dtype=float)
    rd = rd_s(s, p)
    return (p.gamma1 + p.beta) * ff(p) * (1.0 - s) * (p.alpha + s) * (p.Rc + rd) / (p.mu * rd)


def dlnh_ds(s, p: nm.NeuronParams):
    """``d ln h/ds = -1/(1-s) + 1/(alpha+s) - Rd' Rc/(Rd (Rc + Rd))``; zero exactly at folds.
    At ``s = 1`` (x = 0) h vanishes linearly; the value is -inf there and is not used."""
    s = np.asarray(s, dtype=float)
    rd = rd_s(s, p)
    with np.errstate(divide="ignore"):
        return -1.0 / (1.0 - s) + 1.0 / (p.alpha + s) - drd_ds(s, p) * p.Rc / (rd * (p.Rc + rd))


def state_at_s(s: float, p: nm.NeuronParams) -> tuple[float, float, float, float, float]:
    """``(Vin, F, R, V, Rd)`` of the equilibrium at ``s`` on the branch."""
    vin = float(h_of_s(s, p))
    x = 1.0 - s
    F = ff(p) * x
    R = x - F
    rd = float(rd_s(s, p))
    V = vin * p.Rc / (p.Rc + rd)
    return vin, F, R, V, rd


def s_grid() -> np.ndarray:
    lin = np.linspace(0.0, 1.0, S_GRID_LINEAR)
    geo = np.geomspace(S_GRID_GEOM_MIN, 1.0, S_GRID_GEOM)
    return np.unique(np.concatenate([lin, geo]))


def critical_points(p: nm.NeuronParams, grid: np.ndarray | None = None) -> list[float]:
    """Interior critical points ``s_c`` of h on (0, 1) (folds of the branch), ascending in s."""
    g = s_grid() if grid is None else grid
    g = g[g < 1.0]                      # q -> -inf at s = 1 (x = 0); not a critical point
    q = dlnh_ds(g, p)
    out = []
    for a, b, qa, qb in zip(g[:-1], g[1:], q[:-1], q[1:]):
        if qa == 0.0:
            out.append(float(a))
        elif qa * qb < 0.0:
            out.append(float(brentq(lambda s: float(dlnh_ds(s, p)), a, b, xtol=XTOL_S, rtol=RTOL)))
    return sorted(set(out))


def monotone_pieces(p: nm.NeuronParams, crit: list[float] | None = None) -> list[dict]:
    """Monotone pieces of the branch, ordered by ascending x (piece 0 starts at x = 0).

    Each piece: ``s_lo < s_hi`` (s range), ``x_range``, ``h_lo = h(s_lo)``, ``h_hi = h(s_hi)``.
    The names ``low``, ``middle``, ``ON`` are attached when there are three pieces (S07 C.1 usage).
    """
    crit = critical_points(p) if crit is None else crit
    edges = sorted({0.0, 1.0, *crit}, reverse=True)       # descending s = ascending x
    pieces = []
    for k, (s_hi, s_lo) in enumerate(zip(edges[:-1], edges[1:])):
        pieces.append(dict(index=k, s_lo=s_lo, s_hi=s_hi, x_range=(1.0 - s_hi, 1.0 - s_lo),
                           h_lo=float(h_of_s(s_lo, p)), h_hi=float(h_of_s(s_hi, p))))
    names = {3: ("low", "middle", "ON"), 1: ("unique",)}.get(len(pieces))
    for piece in pieces:
        piece["name"] = names[piece["index"]] if names else f"piece{piece['index']}"
    return pieces


def roots_at(vin: float, p: nm.NeuronParams, pieces: list[dict]) -> list[dict]:
    """All free-branch equilibria (x < 1) at ``vin`` (one per monotone piece whose range holds it).

    ``vin = 0`` gives the single equilibrium ``(0, 0, 0)``, which lies on the gate surface
    ``Vin = V`` (EV-GATE); see :func:`eigen_record`. A root exactly at ``s = 0`` (x = 1) is not a
    free-branch equilibrium (it is the end point, ``h(0) = Vin_K4``) and is excluded.
    """
    if vin == 0.0:
        return [dict(piece=0, s=1.0)]
    out = []
    for pc in pieces:
        lo, hi = sorted((pc["h_lo"], pc["h_hi"]))
        if not (lo < vin < hi):
            continue
        s = brentq(lambda s: float(h_of_s(s, p)) - vin, pc["s_lo"], pc["s_hi"], xtol=XTOL_S, rtol=RTOL)
        if s > 0.0:
            out.append(dict(piece=pc["index"], s=float(s)))
    return out


# ---------------------------------------------------------------------------------------------
# Jacobian, eigenvalues, stability, test functions
# ---------------------------------------------------------------------------------------------


def jacobian(vin: float, F: float, R: float, V: float, p: nm.NeuronParams) -> np.ndarray:
    """Analytic Jacobian of S07 A.1 (free mode, G field, printed S4) at a state with x < 1."""
    return nm.jacobian_full(vin, F, R, V, p, nm.variant(FREE_VARIANT))


def charpoly(J: np.ndarray) -> tuple[float, float, float]:
    """``(a1, a2, a3)`` of ``det(l I - J) = l^3 + a1 l^2 + a2 l + a3``."""
    a1 = -float(np.trace(J))
    a2 = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0] + J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]
               + J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
    a3 = -float(np.linalg.det(J))
    return a1, a2, a3


def psi_hopf(J: np.ndarray) -> float:
    """Routh-Hurwitz Hopf test function ``a1 a2 - a3`` (zero with a2 > 0 <=> eigenvalues +-i sqrt(a2))."""
    a1, a2, a3 = charpoly(J)
    return a1 * a2 - a3


def sorted_eigs(J: np.ndarray) -> np.ndarray:
    """Eigenvalues in the declared output order: descending real part, then descending imaginary part."""
    ev = np.linalg.eigvals(J)
    return np.array(sorted(ev, key=lambda z: (-z.real, -z.imag)))


def classify(ev: np.ndarray) -> dict:
    """Stability from the eigenvalues (strict signs; hyperbolicity is reported via max Re)."""
    re = ev.real
    n_unst = int(np.sum(re > 0.0))
    has_c = bool(np.any(np.abs(ev.imag) > 0.0))
    if n_unst == 0:
        kind = "stable focus" if has_c else "stable node"
    elif has_c:
        cre = re[np.abs(ev.imag) > 0.0]
        kind = "unstable focus" if np.all(cre > 0.0) else "saddle-focus"
    else:
        kind = "unstable node" if n_unst == len(ev) else "saddle"
    return dict(stable=n_unst == 0 and bool(np.all(re < 0.0)), n_unstable=n_unst, complex_pair=has_c,
                kind=kind, max_re=float(re.max()))


def eigen_record(vin: float, F: float, R: float, V: float, p: nm.NeuronParams) -> dict:
    """Eigenvalues and stability at an equilibrium. At ``Vin = V`` (only ``Vin = 0``: the state
    ``(0, 0, 0)`` on the EV-GATE surface) both one-sided Jacobians are evaluated; the record holds
    the closed-gate piece and flags whether the open piece has the same spectrum."""
    J = jacobian(vin, F, R, V, p)
    rec = dict(eigenvalues=sorted_eigs(J), psi=psi_hopf(J), det=float(np.linalg.det(J)),
               a=charpoly(J), on_gate_surface=not (vin > V))
    if rec["on_gate_surface"]:
        x = F + R
        D = p.alpha + abs(1.0 - x)
        Jo = J.copy()                    # open-gate piece: add the field partials at Vin = V
        Jo[0, 2] += -p.mu / D
        ev_o = sorted_eigs(Jo)
        rec["open_piece_eigenvalues"] = ev_o
        rec["open_piece_same_spectrum"] = bool(np.allclose(ev_o, rec["eigenvalues"], rtol=1e-14, atol=0.0))
    rec.update(classify(rec["eigenvalues"]))
    return rec


def equilibrium_row(vin: float, s: float, piece: int, p: nm.NeuronParams) -> dict:
    """Full record of one equilibrium (S07 S7-E1 outputs: x, F, R, V, Rd, eigenvalues)."""
    if vin == 0.0:
        F = R = V = 0.0
        x, rd = 0.0, nm.rd_s4(0.0, p)
    else:
        vin_s, F, R, V, rd = state_at_s(s, p)
        x = 1.0 - s
    rec = eigen_record(vin, F, R, V, p)
    return dict(Vin=vin, piece=piece, x=x, one_minus_x=s, F=F, R=R, V=V, Rd=rd, **rec)


# ---------------------------------------------------------------------------------------------
# Pilot scan, 0.001 V grid, folds, Hopf points
# ---------------------------------------------------------------------------------------------


def vin_grid(step: float, vmax: float = VIN_MAX) -> np.ndarray:
    n = int(round(vmax / step))
    return np.round(np.arange(n + 1) * step, 12)


def scan(p: nm.NeuronParams, vins, pieces: list[dict], deadline: Deadline | None = None) -> list[dict]:
    """Every equilibrium at every Vin of the grid (exact root count per point, see module doc)."""
    rows = []
    for vin in vins:
        if deadline is not None:
            deadline.check("scan")
        for r in roots_at(float(vin), p, pieces):
            rows.append(equilibrium_row(float(vin), r["s"], r["piece"], p))
    return rows


def folds(p: nm.NeuronParams, pieces: list[dict]) -> list[dict]:
    """Fold (saddle-node) points: the interior critical points of h (A.5 scalar method)."""
    out = []
    for pc in pieces[1:]:
        s = pc["s_hi"]                   # shared edge with the previous piece
        vin, F, R, V, rd = state_at_s(s, p)
        rec = eigen_record(vin, F, R, V, p)
        out.append(dict(type="fold", Vin=vin, s=s, x=1.0 - s, F=F, R=R, V=V, Rd=rd,
                        between_pieces=(pc["index"] - 1, pc["index"]), eigenvalues=rec["eigenvalues"],
                        det=rec["det"], dlnh_ds=float(dlnh_ds(s, p)), in_scan_range=bool(vin <= VIN_MAX)))
    return out


def _psi_s(s: float, p: nm.NeuronParams) -> float:
    vin, F, R, V, _ = state_at_s(s, p)
    return psi_hopf(jacobian(vin, F, R, V, p))


def charpoly_along_s(s, p: nm.NeuronParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ``(a1, a2, a3)`` along the branch at the nodes ``s`` (the same analytic Jacobian
    entries as ``neuron.jacobian_full`` on the open-gate, ``x < 1`` piece). Used to bracket the
    zeros of psi; every zero is then polished with the scalar :func:`_psi_s`."""
    s = np.asarray(s, dtype=float)
    vin = h_of_s(s, p)
    rd = rd_s(s, p)
    u = vin * rd / (p.Rc + rd)                       # Vin - V
    D = p.alpha + s
    j00 = -(p.gamma1 + p.beta) + p.mu * u / D ** 2
    j01 = p.mu * u / D ** 2
    j02 = -p.mu / D
    j10, j11 = p.beta, -p.gamma2
    j2x = -u * (-drd_ds(s, p)) / (rd ** 2 * p.Cg)   # dVdot/dF = dVdot/dR
    j22 = -1.0 / (rd * p.Cg) - 1.0 / (p.Rc * p.Cg)
    a1 = -(j00 + j11 + j22)
    a2 = (j00 * j11 - j01 * j10) + (j00 * j22 - j02 * j2x) + (j11 * j22)
    det = j00 * (j11 * j22) - j01 * (j10 * j22) + j02 * (j10 * j2x - j11 * j2x)
    return a1, a2, -det


def hopf_points(p: nm.NeuronParams, pieces: list[dict], grid: np.ndarray | None = None) -> list[dict]:
    """Zeros of psi along every monotone piece (brentq in s). ``a2 > 0``: Hopf point; ``a2 < 0``:
    neutral saddle (recorded under ``type``)."""
    g = s_grid() if grid is None else grid
    out = []
    for pc in pieces:
        nodes = g[(g > pc["s_lo"]) & (g < pc["s_hi"])]
        nodes = np.concatenate([[pc["s_lo"]], nodes, [pc["s_hi"]]])
        nodes = nodes[(nodes > 0.0) & (nodes < 1.0)]
        a1, a2, a3 = charpoly_along_s(nodes, p)
        vals = a1 * a2 - a3
        for a, b, fa, fb in zip(nodes[:-1], nodes[1:], vals[:-1], vals[1:]):
            if fa * fb < 0.0:
                s = brentq(lambda s: _psi_s(s, p), a, b, xtol=XTOL_S, rtol=RTOL)
                vin, F, R, V, rd = state_at_s(s, p)
                J = jacobian(vin, F, R, V, p)
                a1, a2, a3 = charpoly(J)
                ev = sorted_eigs(J)
                rec = dict(Vin=vin, s=float(s), x=1.0 - s, F=F, R=R, V=V, Rd=rd, piece=pc["index"],
                           piece_name=pc["name"], eigenvalues=ev, a=(a1, a2, a3),
                           # the branch is searched up to h(0) = Vin_K4; the scan and the
                           # continuation stop at VIN_MAX, so points above it are report-only
                           in_scan_range=bool(vin <= VIN_MAX))
                if a2 > 0.0:
                    rec["type"] = "hopf"
                    rec["omega"] = math.sqrt(a2)
                    # psi decreasing in Vin <=> the pair crosses from Re > 0 to Re < 0 with Vin
                    rec.update(first_lyapunov(vin, F, R, V, p))
                    rec["pair_re_by_eig"] = float(max(z.real for z in ev if abs(z.imag) > 0.0))
                    other = [z.real for z in ev if not abs(z.imag) > 0.0]
                    rec["other_eig_re"] = other
                    # a Hopf point changes the stability of the equilibrium only if every other
                    # eigenvalue has Re < 0; otherwise it is a Hopf point of a saddle-type equilibrium
                    rec["changes_stability"] = bool(all(r < 0.0 for r in other))
                else:
                    rec["type"] = "neutral_saddle"
                out.append(rec)
    out.sort(key=lambda r: r["Vin"])
    return out


def hopf_bracketing(p: nm.NeuronParams, pieces: list[dict], hopfs: list[dict],
                    step: float = BRACKET_STEP_V) -> list[dict]:
    """S07 S7-E1 acceptance: every Hopf point is bracketed by a sign change of max Re(eigenvalue)
    on the 0.001 V grid (equilibrium followed on its monotone piece)."""
    out = []
    for hp in hopfs:
        if hp["type"] != "hopf" or not hp.get("in_scan_range", hp["Vin"] <= VIN_MAX):
            continue                     # a Hopf point above the scanned range has no grid to bracket it
        g_lo = math.floor(hp["Vin"] / step) * step
        g_hi = g_lo + step
        vals = {}
        for g in (round(g_lo, 12), round(g_hi, 12)):
            r = [q for q in roots_at(g, p, pieces) if q["piece"] == hp["piece"]]
            vals[g] = equilibrium_row(g, r[0]["s"], hp["piece"], p)["max_re"] if r else None
        a, b = vals[round(g_lo, 12)], vals[round(g_hi, 12)]
        why = None
        if a is None or b is None:
            why = "the equilibrium's branch piece does not exist at one of the two grid points"
        elif not a * b < 0.0:
            why = "max Re has the same sign at both grid points"
        out.append(dict(Vin_H=hp["Vin"], piece=hp["piece"], changes_stability=hp.get("changes_stability"),
                        grid_lo=round(g_lo, 12), grid_hi=round(g_hi, 12), max_re_lo=a, max_re_hi=b,
                        bracketed=(a is not None and b is not None and a * b < 0.0), reason_not_bracketed=why))
    return out


def maxre_sign_changes(rows: list[dict]) -> list[dict]:
    """Sign changes of max Re along each piece on a grid scan (a cross-check of the Hopf list)."""
    by_piece: dict[int, list[dict]] = {}
    for r in rows:
        if r["Vin"] > 0.0:
            by_piece.setdefault(r["piece"], []).append(r)
    out = []
    for k, rs in by_piece.items():
        rs.sort(key=lambda r: r["Vin"])
        for a, b in zip(rs[:-1], rs[1:]):
            if a["max_re"] * b["max_re"] < 0.0:
                out.append(dict(piece=k, Vin_lo=a["Vin"], Vin_hi=b["Vin"], max_re_lo=a["max_re"],
                                max_re_hi=b["max_re"], n_unstable_lo=a["n_unstable"],
                                n_unstable_hi=b["n_unstable"]))
    return out


# ---------------------------------------------------------------------------------------------
# First Lyapunov coefficient (Kuznetsov Eq. 3.20) with analytic multilinear forms
# ---------------------------------------------------------------------------------------------


def _rd_derivs_x(x: float, p: nm.NeuronParams) -> tuple[float, float, float, float]:
    """``Rd, Rd', Rd'', Rd'''`` in x for printed S4."""
    e = p.Roff * math.exp((1.0 - x) / p.lam) / math.expm1(1.0 / p.lam)
    rd = nm.rd_s4(x, p)
    return rd, p.Ron - e / p.lam, e / p.lam ** 2, -e / p.lam ** 3


def multilinear_forms(vin: float, F: float, R: float, V: float, p: nm.NeuronParams):
    """``B(a, b)`` and ``C(a, b, c)`` (second and third derivatives, complex-multilinear) of the
    free vector field at a state with ``x < 1`` and ``Vin > V``. With ``u = Vin - V`` and
    ``D = alpha + 1 - x``: ``f1 = -(g1+b) F + mu u/D``, ``f2`` linear, ``f3 = u/(Rd Cg) - V/(Rc Cg)``."""
    x = F + R
    u = vin - V
    D = p.alpha + 1.0 - x
    rd, r1, r2, r3 = _rd_derivs_x(x, p)
    G1 = -r1 / rd ** 2
    G2 = 2.0 * r1 ** 2 / rd ** 3 - r2 / rd ** 2
    G3 = -6.0 * r1 ** 3 / rd ** 4 + 6.0 * r1 * r2 / rd ** 3 - r3 / rd ** 2
    # phi(x, u) = u/D:  phi_xx = 2u/D^3, phi_xu = 1/D^2, phi_xxx = 6u/D^4, phi_xxu = 2/D^3
    phi = dict(xx=2.0 * u / D ** 3, xu=1.0 / D ** 2, xxx=6.0 * u / D ** 4, xxu=2.0 / D ** 3)
    # g(x, u) = u G(x):  g_xx = u G'', g_xu = G', g_xxx = u G''', g_xxu = G''
    gg = dict(xx=u * G2, xu=G1, xxx=u * G3, xxu=G2)

    def dx(a):
        return a[0] + a[1]

    def du(a):
        return -a[2]

    def B2(k, a, b):
        return k["xx"] * dx(a) * dx(b) + k["xu"] * (dx(a) * du(b) + du(a) * dx(b))

    def C3(k, a, b, c):
        return k["xxx"] * dx(a) * dx(b) * dx(c) + k["xxu"] * (dx(a) * dx(b) * du(c) + dx(a) * du(b) * dx(c)
                                                              + du(a) * dx(b) * dx(c))

    def B(a, b):
        return np.array([p.mu * B2(phi, a, b), 0.0 * dx(a), B2(gg, a, b) / p.Cg])

    def C(a, b, c):
        return np.array([p.mu * C3(phi, a, b, c), 0.0 * dx(a), C3(gg, a, b, c) / p.Cg])

    return B, C


def lyapunov_l1(A: np.ndarray, B, C) -> dict:
    """Kuznetsov Eq. 3.20: ``l1 = Re[<p,C(q,q,qb)> - 2<p,B(q,A^-1 B(q,qb))> + <p,B(qb,(2iw-A)^-1 B(q,q))>]/(2w)``
    with ``A q = i w q``, ``A^T p = -i w p``, ``<q,q> = 1``, ``<p,q> = 1``, ``<a,b> = conj(a).b``."""
    ev, vecs = np.linalg.eig(A)
    k = int(np.argmax(ev.imag))
    w = float(ev[k].imag)
    q = vecs[:, k] / np.linalg.norm(vecs[:, k])
    evT, vecsT = np.linalg.eig(A.T)
    kT = int(np.argmin(np.abs(evT - (-1j * w))))
    pv = vecsT[:, kT]
    pv = pv / np.conj(np.vdot(pv, q))                # now vdot(pv, q) = 1
    qb = np.conj(q)
    I = np.eye(A.shape[0])
    t1 = np.vdot(pv, C(q, q, qb))
    t2 = np.vdot(pv, B(q, np.linalg.solve(A, B(q, qb))))
    t3 = np.vdot(pv, B(qb, np.linalg.solve(2j * w * I - A, B(q, q))))
    l1 = float(np.real(t1 - 2.0 * t2 + t3) / (2.0 * w))
    return dict(l1=l1, omega_eig=w, re_at_point=float(ev[k].real),
                pq_check=complex(np.vdot(pv, q)), q=q, p=pv)


def first_lyapunov(vin: float, F: float, R: float, V: float, p: nm.NeuronParams) -> dict:
    A = jacobian(vin, F, R, V, p)
    B, C = multilinear_forms(vin, F, R, V, p)
    r = lyapunov_l1(A, B, C)
    return dict(l1=r["l1"], omega_eig=r["omega_eig"],
                criticality="subcritical" if r["l1"] > 0.0 else ("supercritical" if r["l1"] < 0.0 else "degenerate"),
                l1_normalisation="<q,q> = 1, <p,q> = 1 in coordinates (F, R, V[V])")


# ---------------------------------------------------------------------------------------------
# Pseudo-arclength continuation of the full equilibrium equations (S07 S7-E1 "Full")
# ---------------------------------------------------------------------------------------------


def _f(z: np.ndarray, p: nm.NeuronParams) -> np.ndarray:
    F, R, V, vin = z
    dF, dR, dV, _ = nm.mode_rhs(vin, F, R, V, p, nm.variant(FREE_VARIANT), nm.MODE_FREE)
    return np.array([dF, dR, dV])


def _fz(z: np.ndarray, p: nm.NeuronParams) -> np.ndarray:
    """3x4 Jacobian ``[df/d(F, R, V) | df/dVin]`` (gate open, x < 1)."""
    F, R, V, vin = z
    J = jacobian(vin, F, R, V, p)
    x = F + R
    rd = nm.rd_s4(x, p)
    fv = np.array([p.mu / (p.alpha + abs(1.0 - x)), 0.0, 1.0 / (rd * p.Cg)])
    return np.column_stack([J, fv])


def _tangent(z: np.ndarray, p: nm.NeuronParams, t_prev: np.ndarray | None) -> np.ndarray:
    M = _fz(z, p)
    _, _, vt = np.linalg.svd(M)
    t = vt[-1]
    t = t / np.linalg.norm(t)
    if t_prev is None:
        return t if t[3] > 0 else -t
    return t if float(t @ t_prev) > 0 else -t


def _in_domain(z: np.ndarray, p: nm.NeuronParams) -> bool:
    F, R, V, vin = z
    x = F + R
    return bool(np.all(np.isfinite(z)) and 0.0 < x < 1.0 and vin > 0.0 and vin > V and nm.rd_s4(x, p) > 0.0)


def _correct(z_pred: np.ndarray, z_prev: np.ndarray, t_prev: np.ndarray, ds: float, p: nm.NeuronParams,
             max_iter: int = 12, tol: float = 1e-14) -> tuple[np.ndarray | None, int]:
    """Newton on ``[f(z); t_prev . (z - z_prev) - ds] = 0``. Converged when the Newton step is below
    ``tol`` in the max norm of (F, R, V/Vin-scale, Vin)."""
    z = z_pred.copy()
    for it in range(1, max_iter + 1):
        if not _in_domain(z, p):
            return None, it
        r = np.concatenate([_f(z, p), [float(t_prev @ (z - z_prev)) - ds]])
        M = np.vstack([_fz(z, p), t_prev])
        try:
            dz = np.linalg.solve(M, -r)
        except np.linalg.LinAlgError:
            return None, it
        z = z + dz
        if np.max(np.abs(dz)) <= tol * max(1.0, np.max(np.abs(z))):
            return (z if _in_domain(z, p) else None), it
    return None, max_iter


def _point_record(z: np.ndarray, p: nm.NeuronParams) -> dict:
    F, R, V, vin = z
    J = jacobian(vin, F, R, V, p)
    ev = sorted_eigs(J)
    c = classify(ev)
    x = F + R
    return dict(F=float(F), R=float(R), V=float(V), Vin=float(vin), x=float(x), one_minus_x=float(1.0 - x),
                Rd=float(nm.rd_s4(x, p)), eigenvalues=ev, psi=psi_hopf(J), det=float(np.linalg.det(J)),
                a2=charpoly(J)[1], **c)


def _localize_on_arc(z0, t0, ds_full, p, test) -> tuple[np.ndarray, float]:
    """brentq in the arclength sigma in (0, ds_full] on ``test(z(sigma))`` with Newton-corrected z."""
    def g(sig):
        zc, _ = _correct(z0 + sig * t0, z0, t0, sig, p)
        if zc is None:
            raise RuntimeError("corrector failed during localization")
        return test(zc)

    sig = brentq(g, 0.0, ds_full, xtol=1e-16, rtol=RTOL)
    zc, _ = _correct(z0 + sig * t0, z0, t0, sig, p)
    return zc, sig


def continuation(p: nm.NeuronParams, *, vin_start: float = 1e-3, vin_end: float = VIN_MAX,
                 ds0: float = 1e-3, ds_min: float = 1e-10, ds_max: float = 5e-3, dvin_max: float = 5e-3,
                 dx_rel_max: float = 0.25, dx_abs_max: float = 1e-3, max_steps: int = 200000, deadline: Deadline | None = None,
                 start_piece: int | None = None, vin_floor: float | None = None) -> dict:
    """Pseudo-arclength continuation from the low equilibrium at ``vin_start`` to ``vin_end``.

    Step control: the step grows by 1.5 after <= 3 Newton iterations and halves after a failed
    corrector, a domain exit, or a step that changes Vin by more than ``dvin_max``, x by more than
    ``dx_abs_max``, or ``1 - x`` (below 1e-2) by more than ``dx_rel_max`` of itself (this keeps the
    predictor off the kink at x = 1).
    Returns the branch points and the folds and Hopf points located on the arc. The full run starts
    on the unique low equilibrium at ``vin_start`` and ends at ``vin_end``. ``start_piece`` (start on
    that monotone piece) and ``vin_floor`` (also stop when Vin falls below it) exist for short test arcs.
    """
    pieces = monotone_pieces(p)
    r0 = roots_at(vin_start, p, pieces)
    if start_piece is not None:
        r0 = [r for r in r0 if r["piece"] == start_piece]
    if len(r0) != 1:
        raise ValueError("vin_start must have a unique equilibrium (or name its piece)")
    _, F0, R0, V0, _ = state_at_s(r0[0]["s"], p)
    z = np.array([F0, R0, V0, vin_start])
    t = _tangent(z, p, None)
    ds = ds0
    pts = [_point_record(z, p)]
    events = []
    n_rej = 0
    steps = 0
    while steps < max_steps:
        if deadline is not None:
            deadline.check("continuation")
        steps += 1
        zp = z + ds * t
        zc, nit = _correct(zp, z, t, ds, p)
        ok = zc is not None
        if ok:
            s_old, s_new = 1.0 - (z[0] + z[1]), 1.0 - (zc[0] + zc[1])
            if abs(zc[3] - z[3]) > dvin_max or abs(s_new - s_old) > dx_abs_max or (
                    min(s_old, s_new) < 1e-2 and abs(s_new - s_old) > dx_rel_max * min(s_old, s_new)):
                ok = False
        if not ok:
            n_rej += 1
            ds *= 0.5
            if ds < ds_min:
                raise RuntimeError(f"continuation step underflow at Vin = {z[3]!r}")
            continue
        rec = _point_record(zc, p)
        prev = pts[-1]
        tc = _tangent(zc, p, t)
        if prev["det"] * rec["det"] < 0.0:
            zf, _ = _localize_on_arc(z, t, ds, p, lambda w: float(np.linalg.det(jacobian(w[3], w[0], w[1], w[2], p))))
            fr = _point_record(zf, p)
            events.append(dict(type="fold", **{k: fr[k] for k in ("Vin", "x", "one_minus_x", "F", "R", "V", "Rd")},
                               eigenvalues=fr["eigenvalues"], tangent_vin_sign_change=bool(t[3] * tc[3] < 0.0)))
        if prev["psi"] * rec["psi"] < 0.0:
            zh, _ = _localize_on_arc(z, t, ds, p, lambda w: psi_hopf(jacobian(w[3], w[0], w[1], w[2], p)))
            hr = _point_record(zh, p)
            events.append(dict(type="hopf" if hr["a2"] > 0.0 else "neutral_saddle",
                               **{k: hr[k] for k in ("Vin", "x", "one_minus_x", "F", "R", "V", "Rd")},
                               eigenvalues=hr["eigenvalues"]))
        if vin_floor is not None and zc[3] < vin_floor:
            pts.append(rec)
            break
        if zc[3] >= vin_end:
            # final point exactly at vin_end on the current piece (natural parameter, Newton solve);
            # if that fails, the accepted point (Vin just above vin_end) is kept and flagged
            zl = _natural_correct(zc, vin_end, p)
            if zl is not None:
                pts.append(_point_record(zl, p))
            else:
                rec["end_correction_failed"] = True
                pts.append(rec)
            break
        pts.append(rec)
        z, t = zc, tc
        ds = min(ds * 1.5, ds_max) if nit <= 3 else (ds * 0.7 if nit > 6 else ds)
    return dict(points=pts, special=events, n_steps=steps, n_rejected=n_rej, vin_start=vin_start,
                vin_end=vin_end)


def _natural_correct(z: np.ndarray, vin: float, p: nm.NeuronParams, tol: float = 1e-14) -> np.ndarray | None:
    """Newton at fixed Vin from the accepted point z; the step test is relative to the state, as in
    :func:`_correct`."""
    y = z[:3].copy()
    for _ in range(20):
        zz = np.concatenate([y, [vin]])
        if not _in_domain(zz, p):
            return None
        try:
            dy = np.linalg.solve(jacobian(vin, *y, p), -_f(zz, p))
        except np.linalg.LinAlgError:
            return None
        y = y + dy
        if np.max(np.abs(dy)) <= tol * max(1.0, np.max(np.abs(y))):
            zz = np.concatenate([y, [vin]])
            return zz if _in_domain(zz, p) else None
    return None


def counts_from_branch(points: list[dict], vins) -> list[int | None]:
    """Number of crossings of each grid Vin by the continued branch (a count per grid point).
    ``None`` for grid points below the continuation start (Vin = 0, whose equilibrium (0, 0, 0) lies
    on the gate surface and is counted by the scalar method only)."""
    v = np.array([q["Vin"] for q in points])
    out = []
    for g in vins:
        if g < v[0]:
            out.append(None)
            continue
        d = v - g
        n = int(np.sum(d[:-1] * d[1:] < 0.0)) + int(np.sum(d == 0.0))
        out.append(n)
    return out


def branch_scalar_residual(points: list[dict], p: nm.NeuronParams) -> dict:
    """``max |h(1 - x) - Vin|`` and ``max |V - Vin Rc/(Rc + Rd)|`` over the continued points."""
    rv, rV = 0.0, 0.0
    for q in points:
        s = q["one_minus_x"]
        rv = max(rv, abs(float(h_of_s(s, p)) - q["Vin"]))
        rV = max(rV, abs(q["V"] - q["Vin"] * p.Rc / (p.Rc + float(rd_s(s, p)))))
    return dict(max_abs_Vin_residual_V=rv, max_abs_V_residual_V=rV)


# ---------------------------------------------------------------------------------------------
# N4-K4 sliding equilibria on x = 1 (A07.9)
# ---------------------------------------------------------------------------------------------


def sliding_state(vin: float, p: nm.NeuronParams) -> dict:
    """The A07.9 candidate ``(F, R, V) = (1 - R_h, R_h, V_h)`` with ``H`` (A07.1.3) and hold eigenvalues."""
    R_h = p.beta / (p.beta + p.gamma2)
    F_h = 1.0 - R_h
    V_h = vin * p.Rc / (p.Rc + p.Ron)
    H = nm.contact_H(F_h, R_h, V_h, vin, p, "G")
    dF, dR, dV = nm.hold_rhs(vin, F_h, R_h, V_h, p)
    inv_tau_h = (1.0 / p.Ron + 1.0 / p.Rc) / p.Cg
    return dict(Vin=vin, F=F_h, R=R_h, V=V_h, x=F_h + R_h, H=H, exists=bool(H > 0.0),
                hold_rhs=(dF, dR, dV), eig_hold=(-(p.beta + p.gamma2), -inv_tau_h))


def sliding_threshold(p: nm.NeuronParams, vin_hi: float = 1e3) -> dict:
    """Vin range of the sliding branch: closed form ``alpha d_h (Rc + Ron)/(mu Ron)`` and the scalar
    root of ``H`` on the branch (brentq), plus the end of the free ON branch ``h(s = 0)``."""
    R_h = p.beta / (p.beta + p.gamma2)
    d_h = p.gamma1 * (1.0 - R_h) + p.gamma2 * R_h
    closed = p.alpha * d_h * (p.Rc + p.Ron) / (p.mu * p.Ron)
    root = brentq(lambda v: sliding_state(v, p)["H"], 1e-12, vin_hi, xtol=1e-15, rtol=RTOL)
    return dict(Vin_K4_closed_form=closed, Vin_K4_brentq=float(root), d_h=d_h, R_h=R_h,
                free_branch_end_h0=float(h_of_s(0.0, p)),
                range="Vin > Vin_K4 (H > 0); no sliding equilibrium for Vin <= Vin_K4")


# ---------------------------------------------------------------------------------------------
# Printed S4 continued into 1 <= x < x* (law-dependent; reported, not part of the free branch)
# ---------------------------------------------------------------------------------------------


def h_above_one(p: nm.NeuronParams, n: int = 4001) -> dict:
    """Under bare S4 the A.5 condition for ``1 <= x < x*`` reads
    ``Vin = (gamma1+beta) ff x (alpha + x - 1) (Rc + Rd)/(mu Rd)`` (``|1 - x| = x - 1``). Returns its
    minimum on a geometric grid in ``x* - x``: if it exceeds the scanned range, no S4 equilibrium
    with ``x >= 1`` exists there. N4-K4 and N4-JMP have no free state with ``x > 1`` at all."""
    xs = nm.x_star(p)
    sstar = np.geomspace(1e-16, xs - 1.0, n)
    x = xs - sstar
    rd = np.array([nm.rd_s4(float(v), p) for v in x])
    ok = rd > 0.0
    vin = (p.gamma1 + p.beta) * ff(p) * x[ok] * (p.alpha + x[ok] - 1.0) * (p.Rc + rd[ok]) / (p.mu * rd[ok])
    k = int(np.argmin(vin))
    return dict(x_star=xs, min_Vin=float(vin[k]), x_at_min=float(x[ok][k]), n_nodes=int(ok.sum()))
