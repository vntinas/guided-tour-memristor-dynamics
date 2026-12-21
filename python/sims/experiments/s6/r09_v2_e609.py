#!/usr/bin/env python3
"""R09-V2 = E6.09 on the V2 PAIR under fallback B (A06.16, A06.37 (b)).  PRIMARY lineage (Python).

newspec_section06.md E6.09 (with A06.20/A06.21 notes, §8.2a ln test) on PS-1-V2 (C_c between the
terminal nodes).  Forms A (saltation) and B (smooth).

Declared before any R09-V2 run (2026-11-28, written while R08-V2 task 4/5 ran; the orbit list is the
rule below, applied to the R08-V2 labels):
  * Orbits: every mode that R08-V2 LD-locks: anti-phase at C_c/C = 0.1 (tasks 4/5) and at 0.5
    (task 4), and in-phase at 0.1 (the task-2 run on the invariant set, LD label in_phase).  A mode
    that R08-V2 locks only at another ratio is not added.  Forms A and B for each.
  * Seeds: in-phase: the symmetric state (x_cyc(0.2), x_cyc(0.2)) advanced to node 1's next upward
    T_C crossing; anti-phase: the final state of the R08-V2 run T4_r<ratio>_Phi0.45_H300 (Form A;
    T5_B_Phi0.45_H300 for Form B at 0.1, and the Form A state for Form B at 0.5), advanced to node 1's
    next upward T_C crossing.
  * Method 1, shooting: Newton on the section T1 = T_C upward, unknowns y = (V1, V2, T2/1000 K),
    P(y) = state at node 1's next upward T_C crossing; Jacobian of P by central differences
    (h = 1e-7 scaled); integration at SHOOT tolerances (rtol 1e-12, atol 1e-13 V / 1e-9 K, max_step
    1 ns).  Converged when max(|P(y) - y|, |Newton step|) < 1e-12 scaled; at most 15 iterations;
    otherwise the achieved residual is reported (not converged).
  * Reference point: x0' = the orbit state at the time in (0, P) that maximises min_j |T_j - T_C|
    (grid of 4000 points), so no node is near a switching surface at the start/end of the
    fixed-time maps.
  * Method 2, variational monodromy M (4x4, scaled coordinates (V/1 V, T/1000 K)): augmented
    Radau integration of [x, Phi] over one period P from x0' at LADDER_TIGHT (rtol 1e-11), saltation
    S = diag(.., f+_Tj/f-_Tj, ..) at every switch of either node (Form A; simultaneous switches both
    applied; grazing |f-| < 1e-6 jump logged and excluded).
      - mu_ref (§8.2a "the primary's variational value"): the QR-ITERATED VARIATIONAL SWEEP: the same
        variational integration with re-orthonormalisation (QR) every 0.25 ns and at every switch,
        Q0 = [f(x0')/|f|, completion]; sweep repeated with Q0 <- Q_end until the off-diagonal block
        W21 of W = Q0^T Q_end is < 1e-10 (at least 2 sweeps, at most 8).  Multipliers from the last
        sweep: eig(W11 R11) (trivial mu1 and the dominant nontrivial) and the trailing pair from
        W22 * prod(R_k[2:,2:]) carried with a log scale (larger by eig, smaller = det/larger, det in
        log form).  Reason: |mu| of the thermal directions is far below float64 resolution of a plain
        4x4 eigenvalue problem (cf. the single cell, s6_lib docstring).  ln|mu| is the reported
        quantity.  The plain eig(M) is reported beside it.
  * Method 3, FD monodromy: fixed-time flow map from x0' over P, central differences with h = 1e-6
    and 1e-7 (scaled), Richardson M_R = (100 M(1e-7) - M(1e-6))/99, SHOOT tolerances.
  * Method 4 (in-phase): reduced transverse 2x2 monodromy along the isolated C-orbit (the in-phase
    node orbit from the same x0') with J11, J12 scaled by C/(C + 2 C_c) and node-wise saltation;
    dominant eigenvalue by eig, the other by ln|det| = int tr J_red dt + sum ln(f+/f-) (quadrature
    along the dense output) minus ln|dominant|.  Compared with the full sweep multipliers other than
    the sigma-block one (the sigma block = isolated cell: mu1 and the isolated mu2 by the planar
    closed form).  Tolerance 1e-6 (absolute on mu and on ln|mu|).
  * Method 5 (anti-phase): half-period map G = R Phi(x0' -> P/2) with the exchange R (V1<->V2,
    T1<->T2); QR-iterated sweep of G (Q0 <- R Q_end); mu = nu^2.  Also the closure |R x(P/2) - x0'|.
  * Method 6: dominant transverse multiplier vs F'(Phi*) of the R08-V2 task-3 fit (ratio 0.1, E_T
    lag) and vs the per-cycle log-slope contraction of |theta_k - Phi*| (all E_T lags of the
    R08-V2 LD-locked runs of that mode, first 20 consecutive cycles after cycle 3 with
    1e-11 <= |theta_k - Phi*| <= 1e-3; least-squares slope of ln|.| vs k).  Acceptance 0.02 abs.
  * ln test within the primary (§8.2a, Form A vs Form B, E6.09 eps = 1e-2): nontrivial multipliers
    sorted by |mu| descending, rank by rank; any zero/non-finite/missing value fails.
Run:  python3 experiments/s6/r09_v2_e609.py
Output: data/s6/R09_V2/primary/
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2pair_lib as L   # noqa: E402

tr, nb = L.tr, L.nb
SCRIPT = "experiments/s6/r09_v2_e609.py"
OUT = L.ROOT / "data" / "s6" / "R09_V2" / "primary"
R08 = L.ROOT / "data" / "s6" / "R08_V2" / "primary"
SHOOT = tr.Tolerances(rtol=1e-12, atol_V=1e-13, atol_T=1e-9, max_step_s=1e-9)
VAR = tr.LADDER_TIGHT
QR_DT = 0.25e-9
SC = np.array([1.0, 1.0, tr.T_SCALE, tr.T_SCALE])
TU = tr.TIME_UNIT
EXCH = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], float)


# =============================================================================================
# branches and section map
# =============================================================================================
def branches(net, x, up_node0=False):
    if net.form != "A":
        return (None, None)
    p = net.p
    out = []
    for j in range(2):
        T = x[2 + j]
        if j == 0 and up_node0:
            out.append(True)
        elif abs(T - p.TC) < tr.BRANCH_TOL_K:
            out.append(bool(net.node_dTdt(x, j, False) > 0))
        else:
            out.append(bool(T > p.TC))
    return tuple(out)


def section_map(net, y, P_guess, tol=SHOOT):
    p = net.p
    x0 = np.array([y[0], y[1], p.TC, y[2] * tr.T_SCALE])
    met = branches(net, x0, up_node0=True)
    R = tr.integrate(net, x0, 3.0 * P_guess, tol, metallic0=met if net.form == "A" else None, extrema=False,
                     stop_after_ETup=1, event_delay_s=5e-9 if net.form != "A" else 0.0)
    te = R.event_times("ETup", 0)
    if len(te) == 0:
        raise RuntimeError("no section return")
    xe = R.event_states("ETup", 0)[-1]
    return np.array([xe[0], xe[1], xe[3] / tr.T_SCALE]), float(te[-1]), R


def shoot(net, y0, P_guess, h=1e-7, maxit=15):
    y = np.array(y0, float)
    hist = []
    t0 = time.perf_counter()
    nfev = 0
    conv = False
    for it in range(maxit):
        Py, Pt, R = section_map(net, y, P_guess)
        nfev += R.stats["nfev"]
        res = Py - y
        DP = np.zeros((3, 3))
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            a, _, Ra = section_map(net, y + e, P_guess)
            b, _, Rb = section_map(net, y - e, P_guess)
            nfev += Ra.stats["nfev"] + Rb.stats["nfev"]
            DP[:, k] = (a - b) / (2 * h)
        step = np.linalg.solve(DP - np.eye(3), -res)
        hist.append({"it": it, "residual_inf": float(np.max(np.abs(res))), "step_inf": float(np.max(np.abs(step))),
                     "period_s": Pt, "DP_eigs": [complex(v) for v in np.linalg.eigvals(DP)]})
        if max(np.max(np.abs(res)), np.max(np.abs(step))) < 1e-12:
            conv = True
            break
        y = y + step
        P_guess = Pt
    Py, Pt, R = section_map(net, y, P_guess)
    hist.append({"final_residual_inf": float(np.max(np.abs(Py - y))), "period_s": Pt})
    return {"y": y.tolist(), "period_s": Pt, "converged_1e-12": conv, "final_residual_inf": float(np.max(np.abs(Py - y))),
            "history": hist, "wall_s": time.perf_counter() - t0, "nfev_total": nfev, "x_sec": [y[0], y[1], net.p.TC, y[2] * tr.T_SCALE]}


# =============================================================================================
# variational integration (plain, or QR-iterated) with saltation
# =============================================================================================
def var_integrate(net, x0, met0, t_total, Q0, tol=VAR, qr_dt=None, gather_trace=False):
    """Integrate [y, Phi] (scaled) from x0 over t_total; Phi(0) = Q0.  Saltation at every Form A switch.
    qr_dt: re-orthonormalise every qr_dt seconds and at switches; returns logdiag, leading-block
    product L2, normalised trailing product N2 with log scale, ln|det trailing|."""
    p, form = net.p, net.form
    D, Dinv = np.diag(SC), np.diag(1.0 / SC)
    y = np.asarray(x0, float) / SC
    Phi = np.array(Q0, float)
    met = tuple(met0)
    tau, tau_end = 0.0, t_total / TU
    jump = nb.formA_jump(p)
    stats = {"nfev": 0, "njev": 0, "nlu": 0, "n_steps": 0, "n_segments": 0}
    logdiag = np.zeros(4)
    L2 = np.eye(2)
    N2 = np.eye(2)
    lnN2 = 0.0
    lndet_tr = 0.0
    sw_log = []
    trace_t, trace_x = [], []
    atol = np.r_[tol.atol_V, tol.atol_V, tol.atol_T / tr.T_SCALE, tol.atol_T / tr.T_SCALE, np.full(16, 1e-13)]

    def qr_accum(Phi):
        nonlocal L2, N2, lnN2, lndet_tr
        Qn, Rn = np.linalg.qr(Phi)
        sg = np.sign(np.diag(Rn))
        sg[sg == 0] = 1.0
        Qn, Rn = Qn * sg[None, :], Rn * sg[:, None]
        logdiag[:] += np.log(np.abs(np.diag(Rn)))
        L2 = Rn[:2, :2] @ L2
        N2 = Rn[2:, 2:] @ N2
        s = np.max(np.abs(N2))
        N2 = N2 / s
        lnN2 += math.log(s)
        lndet_tr += math.log(abs(Rn[2, 2])) + math.log(abs(Rn[3, 3]))
        return Qn

    while tau < tau_end - 1e-15:
        m = met

        def faug(tt, zz, m=m):
            yy = zz[:4]
            F = TU * net.rhs(yy * SC, m) / SC
            J = TU * Dinv @ net.jac(yy * SC, m) @ D
            return np.r_[F, (J @ zz[4:].reshape(4, 4)).ravel()]

        def jaug(tt, zz, m=m):
            J = TU * Dinv @ net.jac(zz[:4] * SC, m) @ D
            A = np.zeros((20, 20))
            A[:4, :4] = J
            A[4:, 4:] = np.kron(J, np.eye(4))
            return A

        evs = []
        if form == "A":
            for j in range(2):
                evs.append(tr._event(lambda tt, zz, j=j: zz[2 + j] * tr.T_SCALE - p.TC, True, -1.0 if m[j] else 1.0))
        seg_end = tau_end if qr_dt is None else min(tau_end, tau + qr_dt / TU)
        z = np.r_[y, Phi.ravel()]
        res = solve_ivp(faug, (tau, seg_end), z, method="Radau", jac=jaug, rtol=tol.rtol, atol=atol,
                        max_step=tol.max_step_s / TU, events=evs or None, dense_output=gather_trace)
        if res.status == -1:
            raise RuntimeError(f"var_integrate: {res.message}")
        for k in ("nfev", "njev", "nlu"):
            stats[k] += int(getattr(res, k))
        stats["n_steps"] += len(res.t) - 1
        stats["n_segments"] += 1
        if gather_trace:
            trace_t.append(res.t.copy())
            trace_x.append(res.y[:4].copy())
        tau = float(res.t[-1])
        z = res.y[:, -1].copy()
        y, Phi = z[:4], z[4:].reshape(4, 4)
        if qr_dt is not None:
            Phi = qr_accum(Phi)
        if form == "A" and res.status == 1:
            x_ev = y * SC
            fired = [j for j in range(2) if res.t_events[j].size and abs(res.t_events[j][-1] - tau) <= tr.SAME_TIME_TAU]
            flips = set(fired)
            for j in range(2):
                if j not in flips and abs(x_ev[2 + j] - p.TC) < tr.BRANCH_TOL_K:
                    s = net.node_dTdt(x_ev, j, m[j])
                    if (not m[j] and s > 0) or (m[j] and s < 0):
                        flips.add(j)
            if not flips:
                raise RuntimeError("terminal event without a switch")
            S = np.eye(4)
            new = list(m)
            for j in sorted(flips):
                fm = net.node_dTdt(x_ev, j, m[j])
                fp = net.node_dTdt(x_ev, j, not m[j])
                graz = abs(fm) < tr.GRAZING_FRACTION * jump
                sw_log.append({"t_s": tau * TU, "node": j + 1, "direction": -1 if m[j] else 1, "f_minus": fm, "f_plus": fp,
                               "ratio": fp / fm, "grazing": bool(graz)})
                if not graz:
                    S[2 + j, 2 + j] = fp / fm
                new[j] = not m[j]
            met = tuple(new)
            Phi = S @ Phi
            if qr_dt is not None:
                Phi = qr_accum(Phi)
    out = {"x_end": (y * SC).tolist(), "met_end": met, "Phi": Phi, "stats": stats, "switches": sw_log,
           "logdiag": logdiag.tolist(), "L2": L2, "N2": N2, "lnN2": lnN2, "lndet_trailing": lndet_tr}
    if gather_trace:
        out["trace_t"] = np.concatenate(trace_t) * TU
        out["trace_x"] = np.concatenate(trace_x, axis=1) * SC[:, None]
    return out


def initial_Q(net, x0, met):
    f = net.rhs(x0, met) / SC
    A = np.c_[f / np.linalg.norm(f), np.eye(4)]
    Q, _ = np.linalg.qr(A[:, :4])
    if Q[:, 0] @ f < 0:
        Q[:, 0] *= -1
    return Q


def spectrum_from_sweep(Q0, sw):
    Qe = sw["Phi"]
    W = Q0.T @ Qe
    W21 = float(np.max(np.abs(W[2:, :2])))
    A11 = W[:2, :2] @ sw["L2"]
    lead = np.linalg.eigvals(A11)
    A22n = W[2:, 2:] @ sw["N2"]
    ev2 = np.linalg.eigvals(A22n)
    lndetW22 = math.log(abs(np.linalg.det(W[2:, 2:])))
    lndet22 = lndetW22 + sw["lndet_trailing"]
    kbig = int(np.argmax(np.abs(ev2)))
    big = ev2[kbig]
    ln_big = math.log(abs(big)) + sw["lnN2"]
    complex_pair = abs(np.imag(ev2[0])) > 0
    if complex_pair:
        ln_small = 0.5 * lndet22
        ln_big = 0.5 * lndet22
    else:
        ln_small = lndet22 - ln_big
    sign_det = np.sign(np.linalg.det(W[2:, 2:]))
    k1 = int(np.argmin(np.abs(lead - 1.0)))
    mu1, mus = lead[k1], lead[1 - k1]
    small_sign = float(np.sign(np.real(big)) * sign_det) if not complex_pair else None
    return {"W21_max": W21, "mu1": complex(mu1), "trivial_error": float(abs(mu1 - 1.0)),
            "nontrivial": [
                {"rank": 1, "mu_re": float(np.real(mus)), "mu_im": float(np.imag(mus)), "ln_abs_mu": math.log(abs(mus))},
                {"rank": 2, "ln_abs_mu": ln_big, "sign": float(np.sign(np.real(big))) if not complex_pair else None,
                 "complex_pair": bool(complex_pair)},
                {"rank": 3, "ln_abs_mu": ln_small, "sign": small_sign, "complex_pair": bool(complex_pair)}],
            "lndet_trailing_pair": lndet22, "logdiag_R": sw["logdiag"]}


def qr_iterated(net, x0, met0, T, map_post=None, min_sweeps=3, max_sweeps=8):
    """map_post: optional orthogonal matrix applied after the sweep (half-period map with exchange)."""
    Q0 = initial_Q(net, x0, met0)
    sweeps = []
    spec = None
    for k in range(max_sweeps):
        sw = var_integrate(net, x0, met0, T, Q0, qr_dt=QR_DT)
        if map_post is not None:
            Qp = map_post @ sw["Phi"]
            sw = dict(sw)
            sw["Phi"] = Qp
        spec = spectrum_from_sweep(Q0, sw)
        sweeps.append({"sweep": k + 1, "W21_max": spec["W21_max"], "ln_abs": [n["ln_abs_mu"] for n in spec["nontrivial"]],
                       "trivial_error": spec["trivial_error"], "stats": sw["stats"], "n_switches": len(sw["switches"]),
                       "x_end": sw["x_end"]})
        dln = (max(abs(a - b) for a, b in zip(sweeps[-1]["ln_abs"], sweeps[-2]["ln_abs"])) if len(sweeps) >= 2 else float("inf"))
        sweeps[-1]["max_abs_dln_vs_previous"] = dln
        if k + 1 >= min_sweeps and spec["W21_max"] < 1e-10 and dln < 1e-6:
            break
        Q0 = sw["Phi"]
    spec["sweeps"] = sweeps
    spec["converged_W21_lt_1e-10"] = bool(spec["W21_max"] < 1e-10)
    spec["converged_dln_lt_1e-6"] = bool(sweeps[-1].get("max_abs_dln_vs_previous", float("inf")) < 1e-6)
    spec["switches_last_sweep"] = sw["switches"]
    return spec


def plain_monodromy(net, x0, met0, T):
    sw = var_integrate(net, x0, met0, T, np.eye(4))
    M = sw["Phi"]
    ev = np.linalg.eigvals(M)
    return {"M": M.tolist(), "eigs": [complex(v) for v in ev], "stats": sw["stats"], "x_end": sw["x_end"],
            "switches": sw["switches"]}


def fd_monodromy(net, x0, met0, T):
    out = {}
    Ms = {}
    for h in (1e-6, 1e-7):
        M = np.zeros((4, 4))
        for k in range(4):
            cols = []
            for sgn in (1, -1):
                xp = np.array(x0, float)
                xp[k] += sgn * h * SC[k]
                R = tr.integrate(net, xp, T, SHOOT, metallic0=met0 if net.form == "A" else None, extrema=False)
                cols.append(R.x_end / SC)
            M[:, k] = (cols[0] - cols[1]) / (2 * h)
        Ms[h] = M
    MR = (100.0 * Ms[1e-7] - Ms[1e-6]) / 99.0
    for name, M in (("h1e-6", Ms[1e-6]), ("h1e-7", Ms[1e-7]), ("richardson", MR)):
        ev = np.linalg.eigvals(M)
        out[name] = {"M": M.tolist(), "eigs": [complex(v) for v in ev]}
    return out


def reduced_transverse(net, x0, T):
    """In-phase method 4: 2x2 variational along the node-1 orbit with J11, J12 scaled by C/(C+2Cc)."""
    p = net.p
    cell = net.cell
    iso = nb.Network(cell, net.form, n=1, p=p)
    fac = cell.C / (cell.C + 2.0 * net.Cc)
    D2, Dinv2 = np.diag([1.0, tr.T_SCALE]), np.diag([1.0, 1.0 / tr.T_SCALE])
    xs = np.array([x0[0], x0[2]])
    met = (bool(xs[1] > p.TC),) if net.form == "A" else (None,)
    y = xs / np.array([1.0, tr.T_SCALE])
    Phi = np.eye(2)
    tau, tau_end = 0.0, T / TU
    jump = nb.formA_jump(p)
    lnsalt = 0.0
    trJ_int = 0.0
    sw = []
    atol = np.r_[VAR.atol_V, VAR.atol_T / tr.T_SCALE, np.full(4, 1e-13), 1e-14]

    def Jred(yy, m):
        J = iso.jac(yy * np.array([1.0, tr.T_SCALE]), m)
        J = J.copy()
        J[0, :] *= fac
        return TU * Dinv2 @ J @ D2

    while tau < tau_end - 1e-15:
        m = met

        def f(tt, zz, m=m):
            yy = zz[:2]
            F = TU * iso.rhs(yy * np.array([1.0, tr.T_SCALE]), m) / np.array([1.0, tr.T_SCALE])
            J = Jred(yy, m)
            return np.r_[F, (J @ zz[2:6].reshape(2, 2)).ravel(), np.trace(J)]

        def jf(tt, zz, m=m):
            J = Jred(zz[:2], m)
            Jf = TU * Dinv2 @ iso.jac(zz[:2] * np.array([1.0, tr.T_SCALE]), m) @ D2
            A = np.zeros((7, 7))
            A[:2, :2] = Jf
            A[2:6, 2:6] = np.kron(J, np.eye(2))
            return A

        evs = [tr._event(lambda tt, zz: zz[1] * tr.T_SCALE - p.TC, True, -1.0 if m[0] else 1.0)] if net.form == "A" else None
        res = solve_ivp(f, (tau, tau_end), np.r_[y, Phi.ravel(), trJ_int], method="Radau", jac=jf, rtol=VAR.rtol,
                        atol=atol, max_step=VAR.max_step_s / TU, events=evs)
        if res.status == -1:
            raise RuntimeError(res.message)
        tau = float(res.t[-1])
        z = res.y[:, -1]
        y, Phi, trJ_int = z[:2], z[2:6].reshape(2, 2), float(z[6])
        if net.form == "A" and res.status == 1:
            x_ev = y * np.array([1.0, tr.T_SCALE])
            fm = float(nb.dTdt_terminal(x_ev[0], x_ev[1], "A", p, m[0]))
            fp = float(nb.dTdt_terminal(x_ev[0], x_ev[1], "A", p, not m[0]))
            graz = abs(fm) < tr.GRAZING_FRACTION * jump
            sw.append({"t_s": tau * TU, "ratio": fp / fm, "grazing": bool(graz)})
            if not graz:
                S = np.diag([1.0, fp / fm])
                Phi = S @ Phi
                lnsalt += math.log(abs(fp / fm))
            met = (not m[0],)
    ev = np.linalg.eigvals(Phi)
    k = int(np.argmax(np.abs(ev)))
    big = ev[k]
    lndet = trJ_int + lnsalt
    ln_small = lndet - math.log(abs(big))
    return {"M_red": Phi.tolist(), "eigs_plain": [complex(v) for v in ev], "dominant": complex(big),
            "ln_abs_dominant": math.log(abs(big)), "ln_abs_det_liouville": lndet, "ln_abs_det_plain": math.log(abs(np.linalg.det(Phi))),
            "ln_abs_small": ln_small, "n_switches": len(sw), "x_end": (y * np.array([1.0, tr.T_SCALE])).tolist()}


# =============================================================================================
# helpers: reference point, return-map relation
# =============================================================================================
def reference_point(net, x_sec, T):
    met = branches(net, np.array(x_sec), up_node0=True)
    R = tr.integrate(net, np.array(x_sec), T, SHOOT, metallic0=met if net.form == "A" else None, extrema=False,
                     event_delay_s=5e-9 if net.form != "A" else 0.0)
    tt = np.linspace(0.02 * T, 0.98 * T, 4000)
    X = L.sample_traj(R, tt)
    dmin = np.min(np.abs(X[2:] - net.p.TC), axis=0)
    k = int(np.argmax(dmin))
    x0 = R.x(tt[k])
    met0 = branches(net, x0)
    return x0, met0, float(tt[k]), float(dmin[k]), R


def lag_contraction(mode_phi, files):
    rows = []
    for fpath in files:
        d = json.load(open(fpath))
        if d.get("label") is None or d.get("status") != "ok":
            continue
        if d.get("label") not in ("in_phase", "anti_phase"):
            continue
        if L.tr.circ_dist(d.get("theta_mean_ET", 0.0), mode_phi) > 1e-3:
            continue
        t1, t2 = np.array(d["events"]["ETup"][0]), np.array(d["events"]["ETup"][1])
        th = []
        for k in range(len(t1) - 1):
            j = int(np.searchsorted(t2, t1[k], side="right"))
            if j >= len(t2):
                break
            th.append(((t2[j] - t1[k]) / (t1[k + 1] - t1[k])) % 1.0)
        dev = np.array([((a - mode_phi + 0.5) % 1.0) - 0.5 for a in th])
        ad = np.abs(dev)
        sel = None
        for k0 in range(3, len(ad) - 20):
            w = ad[k0:k0 + 20]
            if np.all((w >= 1e-11) & (w <= 1e-3)):
                sel = k0
                break
        if sel is None:
            rows.append({"file": fpath.name, "fit": None})
            continue
        kk = np.arange(sel, sel + 20)
        sl, ic = np.polyfit(kk, np.log(ad[sel:sel + 20]), 1)
        sign_alt = float(np.mean(np.sign(dev[sel + 1:sel + 20]) * np.sign(dev[sel:sel + 19])))
        rows.append({"file": fpath.name, "k0": int(sel), "log_slope": float(sl), "factor_abs": float(math.exp(sl)),
                     "mean_sign_product_successive": sign_alt})
    return rows


# =============================================================================================
# one orbit
# =============================================================================================
def seed_state(mode, ratio, form):
    if mode == "in_phase":
        ref = L.isolated_reference(form)
        x1 = L.x_cyc(ref, 0.2)
        return np.array([x1[0], x1[0], x1[1], x1[1]]), ref["P0_s"]
    name = f"T4_r{ratio:.2f}_Phi0.45_H300" if (form == "A" or ratio != 0.1) else "T5_B_Phi0.45_H300"
    grp = "t4" if name.startswith("T4") else "t5"
    d = json.load(open(R08 / "runs" / grp / f"{name}.json"))
    if d["label"] != "anti_phase":
        raise RuntimeError(f"seed run {name} is not LD-locked anti-phase")
    return np.array(d["final_state"]), d["LD_ET"]["P1_mean_s"]


def orbit_task(args):
    mode, ratio, form, ch = args
    oid = f"R09_{mode}_r{ratio:.2f}_{form}"
    t0, c0 = time.perf_counter(), time.process_time()
    out = {"id": oid, "mode": mode, "ratio": ratio, "form": form, "code_sha256_combined": ch, "platform": L.platform_info(),
           "tolerances": {"shoot": SHOOT.as_dict(), "variational": VAR.as_dict(), "qr_dt_s": QR_DT}}
    try:
        net = L.fast_pair_net(form, ratio)
        xs, Pg = seed_state(mode, ratio, form)
        # advance the seed to node 1's next upward crossing
        met = branches(net, xs)
        R = tr.integrate(net, xs, 3 * Pg, SHOOT, metallic0=met if form == "A" else None, extrema=False, stop_after_ETup=1)
        xe = R.event_states("ETup", 0)[-1]
        y0 = np.array([xe[0], xe[1], xe[3] / tr.T_SCALE])
        if mode == "in_phase":
            y0 = np.array([xe[0], xe[0], net.p.TC / tr.T_SCALE])
        sh = shoot(net, y0, Pg)
        out["shooting"] = sh
        T = sh["period_s"]
        x0, met0, tref, dmin, Rorb = reference_point(net, sh["x_sec"], T)
        out["reference_point"] = {"x0": x0.tolist(), "branches": met0, "t_after_section_s": tref, "min_abs_T_minus_TC_K": dmin}
        out["orbit_checks"] = tr.run_checks(Rorb)
        pm = plain_monodromy(net, x0, met0, T)
        out["plain"] = pm
        out["closure_inf_scaled"] = float(np.max(np.abs(np.array(pm["x_end"]) / SC - x0 / SC)))
        out["qr"] = qr_iterated(net, x0, met0, T)
        out["fd"] = fd_monodromy(net, x0, met0, T)
        if mode == "in_phase":
            out["reduced_transverse"] = reduced_transverse(net, x0, T)
            # isolated (sigma-block) mu2 by the planar route
            iso = L.iso_net(form)
            xi = np.array([x0[0], x0[2]])
            out["sigma_block_closed_form_ln_mu2"] = _planar_ln_mu2(iso, xi, T)
        else:
            Th = 0.5 * T
            Rh = tr.integrate(net, x0, Th, SHOOT, metallic0=met0 if form == "A" else None, extrema=False)
            out["half_period_closure_inf_scaled"] = float(np.max(np.abs(EXCH @ (Rh.x_end / SC) - x0 / SC)))
            out["half_period_qr"] = qr_iterated(net, x0, met0, Th, map_post=EXCH)
        out["status"] = "ok"
    except Exception as ex:   # noqa: BLE001
        import traceback
        out["status"] = "exception"
        out["exception"] = repr(ex)
        out["traceback"] = traceback.format_exc()
    out["task_wall_s"] = time.perf_counter() - t0
    out["task_cpu_s"] = time.process_time() - c0
    L.write_json(OUT / "orbits" / f"{oid}.json", out)
    return {"id": oid, "status": out["status"], "wall_s": round(out["task_wall_s"], 1)}


def _planar_ln_mu2(iso, xi, T):
    """ln|mu2| of the single cell along its orbit from xi over T: int tr J + sum ln(f+/f-)."""
    p = iso.p
    met = (bool(xi[1] > p.TC),) if iso.form == "A" else (None,)
    R = tr.integrate(iso, xi, T, SHOOT, metallic0=met if iso.form == "A" else None, extrema=False)
    breaks = [s["t_s"] for s in R.switches]
    if iso.form != "A":
        breaks += tr._crossings(R, lambda x: x[1] - p.TC, 0.0, T, direction=-1)
        breaks += tr._crossings(R, lambda x: x[1] - p.TC, 0.0, T, direction=1)
    trJ = float(tr.quad_along(R, lambda x, m: np.array([np.trace(iso.jac(x, m))]), 0.0, T, extra_points=breaks)[0])
    lns = float(sum(math.log(abs(s["f_plus_K_per_s"] / s["f_minus_K_per_s"])) for s in R.switches if not s["grazing"]))
    return {"int_trJ": trJ, "ln_saltation": lns, "ln_abs_mu2": trJ + lns, "closure_inf": float(np.max(np.abs((R.x_end - xi) / np.array([1, 1000]))))}


def orbit_list():
    """Rule declared in the docstring, applied to the R08-V2 labels."""
    orbits = [("in_phase", 0.1)]
    for ratio in (0.1, 0.5):
        labs = []
        for p in sorted((R08 / "runs" / "t4").glob(f"T4_r{ratio:.2f}_*_H300.json")):
            labs.append(json.load(open(p)).get("label"))
        if "anti_phase" in labs:
            orbits.append(("anti_phase", ratio))
        if "in_phase" in labs and ratio != 0.1:
            orbits.append(("in_phase", ratio))
    return orbits


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = L.code_hashes([SCRIPT])
    ch = L.combined_hash(hashes)
    orbits = orbit_list()
    tasks = [(m, r, f, ch) for (m, r) in orbits for f in ("A", "B")]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        tasks = [t for t in tasks if f"{t[0]}_r{t[1]:.2f}_{t[2]}" in only.split(",")]
    workers = int(os.environ.get("PARTII_WORKERS", "4"))
    print(f"R09-V2: {len(tasks)} orbits {[(t[0], t[1], t[2]) for t in tasks]}, {workers} workers", flush=True)
    t0 = time.perf_counter()
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(orbit_task, tasks):
            print(f"{time.strftime('%H:%M:%S')} {r}", flush=True)
    L.write_json(OUT / "pool" / f"pool_{time.strftime('%Y%m%d-%H%M%S')}.json",
                 {"script": SCRIPT, "code_sha256": hashes, "code_sha256_combined": ch, "orbits": orbits,
                  "n_tasks": len(tasks), "workers": workers, "wall_s": time.perf_counter() - t0, "platform": L.platform_info()})


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "summarize"):
    main()


# =============================================================================================
# summary and acceptance (run after the orbits): python3 r09_v2_e609.py summarize
# =============================================================================================
def _mu_from(n):
    if "mu_re" in n:
        return complex(n["mu_re"], n.get("mu_im", 0.0))
    if n.get("complex_pair"):
        return None
    return (n.get("sign") or 1.0) * math.exp(n["ln_abs_mu"]) if n["ln_abs_mu"] > -745 else 0.0


def _c(z):
    return complex(z["re"], z["im"]) if isinstance(z, dict) else complex(z)


def summarize():
    rows = {}
    for p in sorted((OUT / "orbits").glob("*.json")):
        d = json.load(open(p))
        rows[d["id"]] = d
    fit = json.load(open(R08 / "task3_return_map.json")) if (R08 / "task3_return_map.json").exists() else None
    summ = {"orbits": {}, "ln_test_A_vs_B": {}, "notes": []}
    for oid, d in rows.items():
        if d.get("status") != "ok":
            summ["orbits"][oid] = {"status": d.get("status"), "exception": d.get("exception")}
            continue
        q = d["qr"]
        nontriv = q["nontrivial"]
        ln_var = [n["ln_abs_mu"] for n in nontriv]
        mu_var = [_mu_from(n) for n in nontriv]
        fdR = [_c(z) for z in d["fd"]["richardson"]["eigs"]]
        k1 = int(np.argmin([abs(z - 1) for z in fdR]))
        fd_triv = fdR[k1]
        fd_nt = sorted([z for i, z in enumerate(fdR) if i != k1], key=lambda z: -abs(z))
        var_vs_fd = [abs((mu_var[i] if mu_var[i] is not None else 0.0) - fd_nt[i]) for i in range(3)]
        plain = [_c(z) for z in d["plain"]["eigs"]]
        kp = int(np.argmin([abs(z - 1) for z in plain]))
        plain_nt = sorted([z for i, z in enumerate(plain) if i != kp], key=lambda z: -abs(z))
        o = {"mode": d["mode"], "ratio": d["ratio"], "form": d["form"], "period_s": d["shooting"]["period_s"],
             "shooting_converged_1e-12": d["shooting"]["converged_1e-12"], "shooting_final_residual": d["shooting"]["final_residual_inf"],
             "shooting_iterations": len(d["shooting"]["history"]) - 1, "closure_inf_scaled": d["closure_inf_scaled"],
             "qr_sweeps": len(q["sweeps"]), "qr_W21": q["W21_max"], "qr_converged": bool(q["converged_W21_lt_1e-10"] and q.get("converged_dln_lt_1e-6", False)),
             "trivial_error_var_qr": q["trivial_error"], "trivial_error_plain": float(abs(plain[kp] - 1)),
             "trivial_error_fd": float(abs(fd_triv - 1)),
             "nontrivial_ln_abs_mu_var": ln_var, "nontrivial_mu_var": [None if m is None else complex(m) for m in mu_var],
             "nontrivial_plain_eig": plain_nt, "nontrivial_fd_richardson": fd_nt, "abs_var_minus_fd": var_vs_fd,
             "max_nontrivial_abs_mu": float(max(abs(m) if m is not None else math.exp(l) for m, l in zip(mu_var, ln_var))),
             "n_switches_per_period": len(q["switches_last_sweep"]),
             "grazing": int(sum(s["grazing"] for s in q["switches_last_sweep"])),
             "orbit_checks": d.get("orbit_checks"), "task_wall_s": d["task_wall_s"], "task_cpu_s": d["task_cpu_s"]}
        o["acc_trivial_var_lt_1e-6"] = bool(o["trivial_error_var_qr"] < 1e-6)
        o["acc_trivial_fd_lt_1e-3"] = bool(o["trivial_error_fd"] < 1e-3)
        o["acc_var_vs_fd_abs_1e-4"] = bool(max(var_vs_fd) < 1e-4)
        o["stable_max_nontrivial_le_0.99"] = bool(o["max_nontrivial_abs_mu"] <= 0.99)
        if d["mode"] == "in_phase":
            rt = d["reduced_transverse"]
            sig = d["sigma_block_closed_form_ln_mu2"]["ln_abs_mu2"]
            # identify the sigma-block multiplier among the full ranks by ln closeness
            ks = int(np.argmin([abs(l - sig) for l in ln_var]))
            trans = [i for i in range(3) if i != ks]
            red_dom = _c(rt["dominant"])
            red = [(red_dom, rt["ln_abs_dominant"]), (None, rt["ln_abs_small"])]
            cmp_ = []
            for (zr, lr), i in zip(red, trans):
                full_mu = mu_var[i]
                cmp_.append({"full_rank": i + 1, "ln_full": ln_var[i], "ln_reduced": lr, "abs_dln": abs(ln_var[i] - lr),
                             "abs_dmu": (abs(full_mu - zr) if (zr is not None and full_mu is not None) else None)})
            o["method4_reduced_transverse"] = {"sigma_block_ln_mu2_closed_form": sig, "sigma_matched_full_rank": ks + 1,
                                               "abs_dln_sigma": abs(ln_var[ks] - sig), "pairs": cmp_,
                                               "pass_1e-6": bool(all((c["abs_dmu"] is None or c["abs_dmu"] < 1e-6) and c["abs_dln"] < 1e-6 for c in cmp_)),
                                               "dominant_transverse_mu": complex(red_dom)}
            o["dominant_transverse_mu"] = complex(red_dom)
        else:
            h = d["half_period_qr"]
            lnh = [2 * n["ln_abs_mu"] for n in h["nontrivial"]]
            nu1 = _mu_from(h["nontrivial"][0])
            o["method5_half_period"] = {"closure_R_x_half_minus_x0": d["half_period_closure_inf_scaled"], "nu_dominant": complex(nu1),
                                        "nu_dominant_squared": complex(nu1) ** 2, "ln_from_half_x2": lnh,
                                        "abs_dln": [abs(a - b) for a, b in zip(lnh, ln_var)],
                                        "abs_dmu_dominant": abs(complex(nu1) ** 2 - mu_var[0]),
                                        "pass_1e-6": bool(max(abs(a - b) for a, b in zip(lnh, ln_var)) < 1e-6 and abs(complex(nu1) ** 2 - mu_var[0]) < 1e-6),
                                        "trivial_error_half": h["trivial_error"]}
            o["dominant_transverse_mu"] = mu_var[0]
        # method 6
        phi_star = 0.0 if d["mode"] == "in_phase" else 0.5
        m6 = {"phi_star": phi_star}
        if fit is not None and abs(d["ratio"] - 0.1) < 1e-12 and d["form"] == "A":
            fps = fit["ET"]["fixed_points"]
            near = [f for f in fps if L.tr.circ_dist(f["Phi"], phi_star) < 0.05]
            if near:
                f0 = min(near, key=lambda f: L.tr.circ_dist(f["Phi"], phi_star))
                m6["return_map_fixed_point"] = f0
                m6["abs_Fprime_minus_mu"] = abs(f0["F_slope"] - complex(o["dominant_transverse_mu"]).real)
                m6["pass_Fprime_0.02"] = bool(m6["abs_Fprime_minus_mu"] < 0.02)
            else:
                m6["return_map_fixed_point"] = None
        grp, pat = ("t5", "T5_B_Phi*_H300.json") if (d["form"] == "B" and abs(d["ratio"] - 0.1) < 1e-12) else ("t4", f"T4_r{d['ratio']:.2f}_*_H300.json")
        if d["form"] == "A" or grp == "t5":
            files = sorted((R08 / "runs" / grp).glob(pat))
            lc = lag_contraction(phi_star, files)
            fits = [r for r in lc if r.get("fit", 1) is not None and "factor_abs" in r]
            m6["lag_contraction_runs"] = lc
            if fits:
                fac = float(np.median([r["factor_abs"] for r in fits]))
                m6["lag_contraction_factor_median"] = fac
                m6["abs_factor_minus_abs_mu"] = abs(fac - abs(complex(o["dominant_transverse_mu"])))
                m6["pass_logslope_0.02"] = bool(m6["abs_factor_minus_abs_mu"] < 0.02)
            else:
                m6["lag_contraction_factor_median"] = None
                m6["note"] = "no LD-locked R08-V2 run of this mode with a usable 20-cycle asymptotic window"
        o["method6_return_map_relation"] = m6
        summ["orbits"][oid] = o
    # ln test A vs B (E6.09 eps 1e-2)
    for mode, ratio in {(o["mode"], o["ratio"]) for o in summ["orbits"].values() if "mode" in o}:
        a = summ["orbits"].get(f"R09_{mode}_r{ratio:.2f}_A")
        b = summ["orbits"].get(f"R09_{mode}_r{ratio:.2f}_B")
        key = f"{mode}_r{ratio:.2f}"
        if not a or not b or "nontrivial_ln_abs_mu_var" not in a or "nontrivial_ln_abs_mu_var" not in b:
            summ["ln_test_A_vs_B"][key] = {"pass": False, "reason": "a member is missing (uncomparable case fails, §8.2a)"}
            continue
        la, lb = a["nontrivial_ln_abs_mu_var"], b["nontrivial_ln_abs_mu_var"]
        ok_vals = all(math.isfinite(x) for x in la + lb) and len(la) == len(lb)
        diffs = [abs(x - y) for x, y in zip(la, lb)]
        summ["ln_test_A_vs_B"][key] = {"ln_A": la, "ln_B": lb, "abs_diff": diffs, "eps": 1e-2,
                                       "pass": bool(ok_vals and max(diffs) <= 1e-2),
                                       "same_stability_conclusion": bool(a["stable_max_nontrivial_le_0.99"] == b["stable_max_nontrivial_le_0.99"]),
                                       "multipliers_within_0.01_abs": bool(abs(complex(a["dominant_transverse_mu"]) - complex(b["dominant_transverse_mu"])) < 0.01)}
    L.write_json(OUT / "R09_V2_summary.json", summ)
    return summ


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "summarize":
    s_ = summarize()
    for k, o in s_["orbits"].items():
        print(k, {kk: o.get(kk) for kk in ("period_s", "nontrivial_ln_abs_mu_var", "stable_max_nontrivial_le_0.99",
                                            "acc_trivial_var_lt_1e-6", "acc_trivial_fd_lt_1e-3", "acc_var_vs_fd_abs_1e-4")})
    print(json.dumps(s_["ln_test_A_vs_B"], indent=1, default=str))
