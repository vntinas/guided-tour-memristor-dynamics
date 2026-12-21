"""CRS node solve of unit s4crs (IM-STATIC: safeguarded Newton with the analytic dI/dv, NOT Brent/TOMS748).

Circuit (EQ-CRS-1/2): source ``U`` on OE_A, OE_B grounded, AEs joined at the floating node ``w``:
``v_A = U - w``, ``v_B = -w`` and ``g(w) = I(U - w, x_A) + I(-w, x_B) = 0`` on the physical bracket
``[min(0, U), max(0, U)]``; ``g'(w) = -I_v(U - w, x_A) - I_v(-w, x_B) < 0`` (EQ-CRS-5).

Residual: the gate-passed conduction law ``jart.current`` (expm1 form, A01.1), evaluated exactly as the gate-passed
``partii_models.circuits.node_residual`` does (one concatenated call, ``i_m = -I_J``); a unit test checks the two are
bit-identical.  This module adds the solver only:

1. bracket sign test ``g(lo) >= 0 >= g(hi)`` (existence; failure raises :class:`NodeError`);
2. Newton iteration from the state-determined regula-falsi point of the bracket, with the analytic ``g'``
   (:func:`devlaw.native_dIdV`), safeguarded by the shrinking sign bracket (bisection when the Newton point leaves the
   bracket or fails to halve |g|);
3. collapse to a pair of ADJACENT float64 voltages with a sign change of ``g`` (doubling ulp walk from the Newton
   iterate, then bisection on the float64 lattice) and return the endpoint with the smaller ``|g|``.

Step 3 makes ``w`` a deterministic function of the state inside the float64 determinacy band of ``g`` (which keeps the
right-hand side of the ODE reproducible for finite-difference Jacobians and event location).  The acceptance test of
R1_node, ``|g| <= 1e-15 A``, is recorded per solve (``ok_g``) and enforced by :func:`solve` (``NodeError``).

Everything is vectorised over states; a scalar call is a length-1 array call (same arithmetic).
"""
from __future__ import annotations

import math

import mpmath as mp
import numpy as np

from .common import jart, gate_circuits, USE_EXPM1, ARITH
from . import devlaw

G_ACCEPT_A = 1e-15
MAX_NEWTON = 200


class NodeError(RuntimeError):
    pass


def _currents_native(V, N):
    return np.asarray(jart.current(V, N, use_expm1=USE_EXPM1), dtype=float)


def residual(U: float, NA, NB, w):
    """``g(w)`` [A] for arrays ``NA, NB`` (state concentrations) and ``w`` of equal length (vectorised over states).

    Arithmetic identical to ``partii_models.circuits.node_residual`` for the CRS network: native voltages
    ``w - U`` (A) and ``w`` (B), ``I = -jart.current(.)``, ``g = I_A + I_B`` (``w/R_L`` with ``R_L = inf`` is 0).
    """
    w = np.asarray(w, dtype=float)
    n = w.size
    Vn = np.concatenate([w - U, w - 0.0])
    Nn = np.concatenate([NA, NB])
    I = -_currents_native(Vn, Nn)
    return (I[:n] + I[n:]) - w / math.inf


def residual_and_slope(U: float, NA, NB, w):
    w = np.asarray(w, dtype=float)
    n = w.size
    Vn = np.concatenate([w - U, w - 0.0])
    Nn = np.concatenate([NA, NB])
    I = -_currents_native(Vn, Nn)
    dIJ = devlaw.native_dIdV(Vn, Nn)
    g = (I[:n] + I[n:]) - w / math.inf
    dg = -(dIJ[:n] + dIJ[n:])
    return g, dg


def solve_arrays(U: float, xA, xB, *, return_info: bool = False):
    """Vectorised safeguarded-Newton node solve.  Returns ``w`` (and an info dict) for state arrays ``xA, xB``."""
    xA = np.atleast_1d(np.asarray(xA, dtype=float))
    xB = np.atleast_1d(np.asarray(xB, dtype=float))
    xA, xB = np.broadcast_arrays(xA, xB)
    xA = np.ascontiguousarray(xA).reshape(-1)
    xB = np.ascontiguousarray(xB).reshape(-1)
    n = xA.size
    NA = np.asarray(jart.N_of_x(xA), dtype=float).reshape(-1)
    NB = np.asarray(jart.N_of_x(xB), dtype=float).reshape(-1)
    U = float(U)
    lo, hi = min(0.0, U), max(0.0, U)
    nfev = 0
    if lo == hi:                                                   # U = 0: w = 0 exactly (EQ-CRS-7)
        g0 = residual(U, NA, NB, np.zeros(n))
        if np.any(g0 != 0.0):
            raise NodeError("U = 0 but g(0) != 0")
        w = np.zeros(n)
        info = dict(g=g0, n_newton=np.zeros(n, int), n_walk=np.zeros(n, int), nfev=1, bracket_ok=np.ones(n, bool),
                    g_lo=g0, g_hi=g0)
        return (w, info) if return_info else w
    a = np.full(n, lo)
    b = np.full(n, hi)
    ga = residual(U, NA, NB, a)
    gb = residual(U, NA, NB, b)
    nfev += 2
    bracket_ok = (ga >= 0.0) & (gb <= 0.0)
    if not np.all(bracket_ok):
        k = int(np.nonzero(~bracket_ok)[0][0])
        raise NodeError(f"bracket sign test failed at U={U}, x=({xA[k]},{xB[k]}): g(lo)={ga[k]}, g(hi)={gb[k]}")
    g_lo, g_hi = ga.copy(), gb.copy()
    w = np.empty(n)
    done = np.zeros(n, bool)
    # exact zeros at the bracket ends
    z = ga == 0.0
    w[z] = lo
    done |= z
    z = (gb == 0.0) & ~done
    w[z] = hi
    done |= z
    # state-determined regula-falsi start
    act = ~done
    w[act] = a[act] + ga[act] * (b[act] - a[act]) / (ga[act] - gb[act])
    w[act] = np.clip(w[act], np.nextafter(lo, hi), np.nextafter(hi, lo))
    g_prev = np.where(act, np.maximum(ga, -gb), 0.0)
    n_newton = np.zeros(n, int)
    gw_final = np.zeros(n)
    for _ in range(MAX_NEWTON):
        act = ~done
        if not act.any():
            break
        idx = np.nonzero(act)[0]
        gw, dgw = residual_and_slope(U, NA[idx], NB[idx], w[idx])
        nfev += 1
        n_newton[idx] += 1
        wi = w[idx]
        ai, bi = a[idx], b[idx]
        zero = gw == 0.0
        ai = np.where(gw > 0.0, wi, ai)
        bi = np.where(gw < 0.0, wi, bi)
        with np.errstate(divide="ignore", invalid="ignore"):
            wn = wi - gw / dgw
        inside = (wn > ai) & (wn < bi) & (dgw < 0.0)
        nstep = np.abs(wn - wi)
        tiny = np.spacing(np.maximum(np.abs(wi), np.abs(wn)))
        # converged: exact zero, Newton step of a few ulps, collapsed bracket, or the float64 noise floor of g reached
        # (|g| no longer decreasing while the Newton correction is below 1e-12 V; the ulp walk below finishes the job)
        floor = (dgw < 0.0) & (np.abs(gw) >= g_prev[idx]) & (nstep <= 1e-12)
        conv = (zero | ((dgw < 0.0) & (nstep <= 4.0 * tiny)) | floor
                | ((bi - ai) <= 2.0 * np.spacing(np.maximum(np.abs(ai), np.abs(bi)))))
        wn = np.where(inside, wn, 0.5 * (ai + bi))                        # safeguard: bisection of the sign bracket
        a[idx], b[idx] = ai, bi
        g_prev[idx] = np.abs(gw)
        gw_final[idx] = gw
        # converged entries keep the evaluated iterate wi; others move to wn
        w[idx] = np.where(conv, wi, wn)
        done[idx] = conv
    if not np.all(done):
        raise NodeError(f"Newton did not converge in {MAX_NEWTON} iterations for {int(np.sum(~done))} states")
    # ---- collapse to adjacent doubles with a sign change (vectorised walk + lattice bisection) ----
    gw = residual(U, NA, NB, w)
    nfev += 1
    wa, gwa = w.copy(), gw.copy()                 # point a: sign of gw
    wb, gwb = w.copy(), gw.copy()
    up = gw > 0.0                                 # root lies above w
    need = gw != 0.0
    step = np.where(w != 0.0, np.spacing(np.abs(w)), np.spacing(0.0))
    n_walk = np.zeros(n, int)
    walking = need.copy()
    for _ in range(2100):
        if not walking.any():
            break
        idx = np.nonzero(walking)[0]
        trial = np.where(up[idx], np.minimum(wa[idx] + step[idx], hi), np.maximum(wa[idx] - step[idx], lo))
        gt = residual(U, NA[idx], NB[idx], trial)
        nfev += 1
        n_walk[idx] += 1
        flipped = (gt == 0.0) | ((gt < 0.0) == up[idx])
        # flipped: bracket [wa, trial]
        wb[idx] = np.where(flipped, trial, wb[idx])
        gwb[idx] = np.where(flipped, gt, gwb[idx])
        wa[idx] = np.where(flipped, wa[idx], trial)
        gwa[idx] = np.where(flipped, gwa[idx], gt)
        step[idx] = np.where(flipped, step[idx], 2.0 * step[idx])
        walking[idx] = ~flipped
    if walking.any():
        raise NodeError("ulp walk did not find a sign change")
    # lattice bisection between wa (sign of original g) and wb (other sign or exact zero)
    bis = need & (gwb != 0.0)
    for _ in range(2100):
        if not bis.any():
            break
        idx = np.nonzero(bis)[0]
        m = 0.5 * (wa[idx] + wb[idx])
        adj = (m == wa[idx]) | (m == wb[idx])
        sub = idx[~adj]
        bis[idx[adj]] = False
        if sub.size == 0:
            continue
        msub = 0.5 * (wa[sub] + wb[sub])
        gm = residual(U, NA[sub], NB[sub], msub)
        nfev += 1
        n_walk[sub] += 1
        zero = gm == 0.0
        same = (gm > 0.0) == (gwa[sub] > 0.0)
        wa[sub] = np.where(same & ~zero, msub, wa[sub])
        gwa[sub] = np.where(same & ~zero, gm, gwa[sub])
        wb[sub] = np.where(~same | zero, msub, wb[sub])
        gwb[sub] = np.where(~same | zero, gm, gwb[sub])
        bis[sub[zero]] = False
    pick_b = np.abs(gwb) < np.abs(gwa)
    w_out = np.where(need, np.where(pick_b, wb, wa), w)
    g_out = np.where(need, np.where(pick_b, gwb, gwa), gw)
    if return_info:
        info = dict(g=g_out, n_newton=n_newton, n_walk=n_walk, nfev=nfev, bracket_ok=bracket_ok, g_lo=g_lo, g_hi=g_hi)
        return w_out, info
    return w_out


def solve(U: float, xA, xB, *, enforce: bool = True):
    """Node voltage(s) with the R1_node acceptance test ``|g| <= 1e-15 A`` (raises :class:`NodeError` if
    ``enforce``).  Returns ``(w, g)`` arrays (or floats for scalar input)."""
    scalar = np.ndim(xA) == 0 and np.ndim(xB) == 0
    w, info = solve_arrays(U, xA, xB, return_info=True)
    g = info["g"]
    if enforce and np.any(np.abs(g) > G_ACCEPT_A):
        k = int(np.argmax(np.abs(g)))
        raise NodeError(f"|g| = {abs(g[k])} > {G_ACCEPT_A} A at U={U}")
    if scalar:
        return float(w[0]), float(g[0])
    return w, g


def bisection_reference(U: float, xA: float, xB: float, n_steps: int = 200) -> float:
    """Plain bisection with ``n_steps`` halvings on the physical bracket (S4-M01 reference)."""
    NA = np.atleast_1d(jart.N_of_x(float(xA)))
    NB = np.atleast_1d(jart.N_of_x(float(xB)))
    lo, hi = min(0.0, U), max(0.0, U)
    if lo == hi:
        return 0.0
    a, b = lo, hi
    for _ in range(n_steps):
        m = 0.5 * (a + b)
        if m == a or m == b:
            break
        gm = float(residual(U, NA, NB, np.array([m]))[0])
        if gm == 0.0:
            return m
        if gm > 0.0:
            a = m
        else:
            b = m
    ga = float(residual(U, NA, NB, np.array([a]))[0])
    gb = float(residual(U, NA, NB, np.array([b]))[0])
    return a if abs(ga) <= abs(gb) else b


def sign_changes(U: float, xA: float, xB: float, n_points: int = 2001) -> int:
    """Number of sign changes of ``g`` on ``n_points`` equally spaced voltages of the bracket (S4-A02 scan)."""
    lo, hi = min(0.0, U), max(0.0, U)
    if lo == hi:
        return 0
    wgrid = np.linspace(lo, hi, n_points)
    NA = np.full(n_points, float(jart.N_of_x(float(xA))))
    NB = np.full(n_points, float(jart.N_of_x(float(xB))))
    g = residual(U, NA, NB, wgrid)
    s = np.sign(g)
    s = s[s != 0]
    return int(np.count_nonzero(s[1:] != s[:-1]))


def sign_changes_many(U: float, xA, xB, n_points: int = 2001, chunk: int = 64) -> np.ndarray:
    """Vectorised :func:`sign_changes` for many states (rows), chunked to bound memory."""
    xA = np.asarray(xA, dtype=float).reshape(-1)
    xB = np.asarray(xB, dtype=float).reshape(-1)
    lo, hi = min(0.0, U), max(0.0, U)
    out = np.zeros(xA.size, int)
    if lo == hi:
        return out
    wgrid = np.linspace(lo, hi, n_points)
    for s0 in range(0, xA.size, chunk):
        sl = slice(s0, min(s0 + chunk, xA.size))
        m = xA[sl].size
        NA = np.repeat(np.asarray(jart.N_of_x(xA[sl]), dtype=float), n_points)
        NB = np.repeat(np.asarray(jart.N_of_x(xB[sl]), dtype=float), n_points)
        W = np.tile(wgrid, m)
        g = residual(U, NA, NB, W).reshape(m, n_points)
        s = np.sign(g)
        for r in range(m):
            sr = s[r][s[r] != 0]
            out[s0 + r] = int(np.count_nonzero(sr[1:] != sr[:-1]))
    return out


# ---------------------------------------------------------------------------------------------
# Extended-precision route (A01.2): Ridders on the gate-passed 50-digit residual
# ---------------------------------------------------------------------------------------------
def solve_mp(U: float, xA: float, xB: float, tol_digits: int = 40):
    """50-digit node root by mpmath's Ridders method on the gate-passed ``circuits.node_residual_mp`` (CRS network,
    float64 ``N(x)`` as exact inputs).  Returns an ``mpf``."""
    if mp.mp.dps < 40:
        raise RuntimeError("mpmath precision below 40 digits (A01.2)")
    net = gate_circuits.crs(U)
    lo, hi = net.bracket
    if lo == hi:
        return mp.mpf(0)
    f = lambda w: gate_circuits.node_residual_mp(net, (float(xA), float(xB)), w)  # noqa: E731
    return mp.findroot(f, (mp.mpf(lo), mp.mpf(hi)), solver="ridder", tol=mp.mpf(10) ** (-2 * tol_digits),
                       maxsteps=400)


def electrical_mp(U: float, xA: float, xB: float) -> dict:
    """50-digit node, voltages, currents and rates (gate-passed ``port_current_mp`` / ``port_rate_mp``)."""
    w = solve_mp(U, xA, xB)
    vA = mp.mpf(U) - w
    vB = -w
    NA = float(jart.N_of_x(float(xA)))
    NB = float(jart.N_of_x(float(xB)))
    IA = gate_circuits.port_current_mp(vA, NA)
    IB = gate_circuits.port_current_mp(vB, NB)
    fA = gate_circuits.port_rate_mp(vA, float(xA), arith=ARITH)
    fB = gate_circuits.port_rate_mp(vB, float(xB), arith=ARITH)
    return dict(w=w, vA=vA, vB=vB, IA=IA, IB=IB, fA=fA, fB=fB)
