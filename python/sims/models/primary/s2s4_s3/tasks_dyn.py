"""Trajectory tasks of unit s3 (S3-R-MAP grids and misc, S3-R-CTRL traces, S3-R-EXPO, S3-R-VALID).

Every task is resumable: work is split into items (one state, one anchor, one cycle, one voltage), each saved to
``checkpoints/<task>.partial.json`` as soon as it is done; a command stops itself after ``S3_BUDGET_S`` seconds
(``common.Partial`` -> exit code 3) and the same command resumes.  Registered in ``common.TASKS``.
"""
from __future__ import annotations

import json
import math
import time

import mpmath as mp
import numpy as np
from scipy.optimize import ridder

from . import controllers, core, flows, validity
from .common import (ANCHORS, ARR, CASES, CK, CLOCK_X, EXPO_U, GRID151, PRINCIPAL, RADAU_MAP_IDX, TAU_W, TRACES,
                     Partial, exists, load, load_partial, mon_dict, over_budget, run_items, save, save_partial, task,
                     x_band)
from partii_models import jart


# ---------------------------------------------------------------------------------------------
# S3-R-MAP: 151-state grid
# ---------------------------------------------------------------------------------------------
def _map_state(i: int) -> dict:
    x0 = float(GRID151[i])
    mon = flows.Monitor()
    t0 = time.perf_counter()
    r = flows.integrate_segment(core.U_WRITE, 0.6, x0, TAU_W, integ="DOP853", mon=mon)
    t1 = time.perf_counter()
    e = flows.endpoint_tof(core.U_WRITE, 0.6, x0, TAU_W)
    t2 = time.perf_counter()
    phi_v, eta, nfev_v = flows.integrate_variational(core.U_WRITE, 0.6, x0, TAU_W, integ="DOP853")
    t3 = time.perf_counter()
    g_x = float(core.g(core.U_WRITE, 0.6, x0)[0])
    g_phi = float(core.g(core.U_WRITE, 0.6, r.x_end)[0])
    g_phi_gl = float(core.g(core.U_WRITE, 0.6, e["x_end"])[0])
    return dict(i=i, x0=x0, phi_dop=r.x_end, z_dop=r.z_end, nfev_dop=r.nfev, wall_dop=t1 - t0,
                phi_gl=e["x_end"], gl_panels=e["panels_fixed"], tof_check_rel=e["tof_check_rel_err"], wall_gl=t2 - t1,
                phi_var=phi_v, eta=eta, nfev_var=nfev_v, wall_var=t3 - t2, g_x=g_x, g_phi=g_phi, ratio=g_phi / g_x,
                ratio_gl=g_phi_gl / g_x, mon=mon_dict(mon))


@task
def t_map_dop(args):
    st = run_items("map_dop", ((f"{i:03d}", (lambda i=i: _map_state(i))) for i in range(151)))
    save("map_dop", dict(rows=[st[f"{i:03d}"] for i in range(151)]))


def _radau_state(x0: float) -> dict:
    mon = flows.Monitor()
    r = flows.integrate_segment(core.U_WRITE, 0.6, x0, TAU_W, integ="Radau", mon=mon)
    return dict(x0=x0, phi_radau=r.x_end, z_radau=r.z_end, nfev=r.nfev, nsteps=r.nsteps, wall=r.wall_s,
                mon=mon_dict(mon))


@task
def t_map_radau(args):
    order = sorted(RADAU_MAP_IDX, key=lambda i: (i % 2, i))          # spread the first items over the grid
    st = run_items("map_radau", ((f"{i:03d}", (lambda i=i: dict(i=i, **_radau_state(float(GRID151[i]))))) for i in order))
    save("map_radau", dict(rows=[st[f"{i:03d}"] for i in RADAU_MAP_IDX], indices=RADAU_MAP_IDX))


@task
def t_map_var_radau(args):
    def one(x0):
        phi, eta, nfev = flows.integrate_variational(core.U_WRITE, 0.6, x0, TAU_W, integ="Radau")
        return dict(x0=x0, phi=phi, eta=eta, nfev=nfev)
    st = run_items("map_var_radau", ((f"{x0}", (lambda x0=x0: one(x0))) for x0 in ANCHORS))
    save("map_var_radau", dict(rows=[st[f"{x0}"] for x0 in ANCHORS]))


def _vm_range_family(U, Vg, x_starts, x_ends):
    """v_m range over the state interval covered by a family of paths x_start -> x_end (v_m depends on x only)."""
    lo = float(min(np.min(x_starts), np.min(x_ends)))
    hi = float(max(np.max(x_starts), np.max(x_ends)))
    op = core.solve_kcl(U, Vg, np.linspace(lo, hi, 1201))
    return float(op.vm.min()), float(op.vm.max())


def _F_ratio(x, integ="DOP853", opts=None):
    ph = flows.flow_map(core.U_WRITE, 0.6, x, TAU_W, integ=integ, opts=opts)
    return float(core.g(core.U_WRITE, 0.6, ph)[0] / core.g(core.U_WRITE, 0.6, x)[0]) - 1.0


def _F_ratio_gl(x):
    ph = flows.endpoint_tof(core.U_WRITE, 0.6, x, TAU_W)["x_end"]
    return float(core.g(core.U_WRITE, 0.6, ph)[0] / core.g(core.U_WRITE, 0.6, x)[0]) - 1.0


def _p_s3_001():
    mon = flows.Monitor()
    r = flows.integrate_segment(core.U_WRITE, 0.6, 0.2, TAU_W, integ="DOP853", mon=mon)
    e = flows.endpoint_tof(core.U_WRITE, 0.6, 0.2, TAU_W)
    xf = 0.5 * (r.x_end + e["x_end"])
    tof13, P13, _ = flows.gl_adaptive(core.U_WRITE, 0.6, 0.2, xf, rel=1e-13)
    tof_dop, _, _ = flows.gl_adaptive(core.U_WRITE, 0.6, 0.2, r.x_end, rel=1e-13)
    return dict(phi_dop=r.x_end, phi_gl=e["x_end"], phi_mean=xf, dop_minus_gl=r.x_end - e["x_end"], tof_at_mean_s=tof13,
                tof_rel_dev=tof13 / TAU_W - 1, tof_at_dop_rel_dev=tof_dop / TAU_W - 1, gl_panels=P13, mon=mon_dict(mon))


def _p_s3_002_ode():
    monc = flows.Monitor()
    sol = flows.integrate_to_level(core.U_WRITE, 0.6, 0.2, 0.38, integ="DOP853", mon=monc, t_max=1.0)
    t_ode = flows.arrival_times_from_dense(sol, 0.2, CLOCK_X)
    return dict(t_ode=t_ode, t_event_038_s=float(sol.t_events[0][0]), ode_nfev=int(sol.nfev),
                ode_steps=int(sol.t.size - 1), mon=mon_dict(monc))


def _p_s3_002_gl(k0: int, rel: float):
    return dict(t=[flows.gl_adaptive(core.U_WRITE, 0.6, 0.2, float(xk), rel=rel)[0] for xk in CLOCK_X[k0:k0 + 35]])


CLOCK_CHUNKS = list(range(0, 140, 35))


def _p_s3_004_root():
    a, b = 0.08, 0.3
    Fa, Fb = _F_ratio(a), _F_ratio(b)
    widened = False
    if not (Fa * Fb < 0):
        a, b = 0.06, 0.5
        Fa, Fb = _F_ratio(a), _F_ratio(b)
        widened = True
    nf = [0]

    def Fc(x):
        nf[0] += 1
        return _F_ratio(x)
    x_c = float(ridder(Fc, a, b, xtol=1e-14, rtol=flows.RIDDERS_RTOL, maxiter=100))
    return dict(bracket=[a, b], F_at_bracket=[Fa, Fb], bracket_widened=widened, x_c=x_c, ridders_nfev=nf[0],
                F_at_x_c=_F_ratio(x_c))


def _p_s3_004_gl():
    a, b = 0.08, 0.3
    if not (_F_ratio_gl(a) * _F_ratio_gl(b) < 0):
        a, b = 0.06, 0.5
    x_c_gl = float(ridder(_F_ratio_gl, a, b, xtol=1e-14, rtol=flows.RIDDERS_RTOL, maxiter=100))
    xs201 = np.linspace(0.06, 0.5, 201)
    s201 = np.array([_F_ratio_gl(float(x)) for x in xs201])
    np.savez(ARR / "unit_sensitivity_scan201.npz", x=xs201, Phi_prime_minus_1_gl=s201)
    return dict(x_c_gl_route=x_c_gl, sign_scan_n=201,
                sign_changes=int(np.sum(np.sign(s201[:-1]) * np.sign(s201[1:]) < 0)),
                sign_scan_min_abs=float(np.min(np.abs(s201))), sign_first=float(np.sign(s201[0])),
                sign_last=float(np.sign(s201[-1])))


def _p_s3_005(st):
    x_c = st["s3_004_root"]["x_c"]
    xs_d = load("map_static")["s3_003"]["x_star_gprime_root"]
    phi_xc = flows.flow_map(core.U_WRITE, 0.6, x_c, TAU_W, integ="DOP853")
    phi_xc_gl = flows.endpoint_tof(core.U_WRITE, 0.6, x_c, TAU_W)["x_end"]
    xx = np.linspace(x_c, xs_d, 201)
    gg, _ = core.g(core.U_WRITE, 0.6, xx)
    gxc, gpxc, _ = core.g_and_gprime(core.U_WRITE, 0.6, x_c)
    pm = 0.5 * (phi_xc + phi_xc_gl)
    return dict(x_c=x_c, x_star=xs_d, Phi_x_c=pm, Phi_x_c_dop=phi_xc, Phi_x_c_gl=phi_xc_gl,
                margin_xstar_minus_xc=xs_d - x_c, margin_Phixc_minus_xstar=pm - xs_d,
                g_increasing_on_xc_xstar=bool(np.all(np.diff(gg) > 0)), min_g_step=float(np.min(np.diff(gg))),
                ratio_minus_1=float(core.g(core.U_WRITE, 0.6, phi_xc)[0] / gxc) - 1.0, xc_ne_xstar=bool(x_c != xs_d),
                slope_only_prediction=1.0 + TAU_W * float(gpxc), gprime_x_c=float(gpxc), g_x_c=float(gxc))


def _p_s3_007_anchor(x0):
    phi, eta, _ = flows.integrate_variational(core.U_WRITE, 0.6, x0, TAU_W, integ="DOP853")
    ratio = float(core.g(core.U_WRITE, 0.6, phi)[0] / core.g(core.U_WRITE, 0.6, x0)[0])
    hs = 1e-5
    P = {}
    for k in (1, 2, 4):
        for s in (-1, 1):
            xx0 = x0 + s * k * hs
            rr = flows.integrate_segment(core.U_WRITE, 0.6, xx0, TAU_W, integ="DOP853", atol=flows.TINY_ATOL)
            P[(k, s)] = (xx0, rr.z_end)
    D = {k: ((P[(k, 1)][0] - P[(k, -1)][0]) + (P[(k, 1)][1] - P[(k, -1)][1])) / (2 * k * hs) for k in (1, 2, 4)}
    R1h = (4 * D[1] - D[2]) / 3
    R1_2h = (4 * D[2] - D[4]) / 3
    R2 = (16 * R1h - R1_2h) / 15
    return dict(x=x0, eta=eta, ratio=ratio, fd_central_h=D[1], fd_richardson=R2, rel_eta_vs_ratio=abs(eta / ratio - 1),
                rel_fd_vs_eta=abs(R2 / eta - 1), rel_fd_vs_ratio=abs(R2 / ratio - 1))


def _p_s3_008():
    g0, gp0, _ = core.g_and_gprime(core.U_WRITE, 0.6, 0.2)
    rem = []
    for tau in (5e-7, 5e-8, 5e-9, 5e-10):
        R1, R2, nfev = flows.integrate_remainders(core.U_WRITE, 0.6, 0.2, tau, float(g0), float(gp0), integ="DOP853")
        rem.append(dict(tau=tau, R1=R1, R2=R2, nfev=nfev))
    lt = np.log10([r["tau"] for r in rem[1:]])
    s1 = float(np.polyfit(lt, np.log10([abs(r["R1"]) for r in rem[1:]]), 1)[0])
    s2 = float(np.polyfit(lt, np.log10([abs(r["R2"]) for r in rem[1:]]), 1)[0])
    return dict(x0=0.2, g0=float(g0), gprime0=float(gp0), rows=rem, slope_R1_3smallest=s1, slope_R2_3smallest=s2,
                leading_R1_pred=[0.5 * r["tau"] ** 2 * float(g0) * float(gp0) for r in rem])


X1001 = np.linspace(0.06, 0.5, 1001)


S3_010_CHUNKS = list(range(0, 1001, 20))


def _p_s3_010_chunk(k):
    return dict(phi=[flows.endpoint_tof(core.U_WRITE, 0.6, float(x), TAU_W)["x_end"] for x in X1001[k:k + 20]])


def _p_s3_011(x0):
    x = x0
    for k in range(5):
        x = flows.integrate_segment(core.U_WRITE, 0.6, x, TAU_W, integ="DOP853").x_end
        if k < 4:
            x = flows.integrate_segment(0.0, 0.6, x, 1e-6, integ="DOP853").x_end
    one = flows.integrate_segment(core.U_WRITE, 0.6, x0, 5 * TAU_W, integ="DOP853").x_end
    gl1 = flows.endpoint_tof(core.U_WRITE, 0.6, x0, 5 * TAU_W)["x_end"]
    return dict(x0=x0, five_dop=x, one_dop=one, one_gl=gl1, five_minus_one=x - one, one_dop_minus_gl=one - gl1)


def _p_s3_013():
    p1 = flows.integrate_segment(0.7, 0.6, 0.2, 5e-6, integ="DOP853").x_end
    p1g = flows.endpoint_tof(0.7, 0.6, 0.2, 5e-6)["x_end"]
    p2 = flows.integrate_segment(0.35, 0.6, 0.2, 10e-6, integ="DOP853").x_end
    p2g = flows.endpoint_tof(0.35, 0.6, 0.2, 10e-6)["x_end"]
    try:
        p3 = flows.integrate_segment(1.4, 0.6, 0.2, 2.5e-6, integ="DOP853").x_end
        p3g = flows.endpoint_tof(1.4, 0.6, 0.2, 2.5e-6)["x_end"]
        opt = dict(phi_1p4V_2p5us_dop=p3, phi_1p4V_2p5us_gl=p3g)
    except Exception as exc:  # noqa: BLE001
        opt = dict(optional_1p4V_failed=repr(exc))
    return dict(phi_07V_5us_dop=p1, phi_07V_5us_gl=p1g, phi_035V_10us_dop=p2, phi_035V_10us_gl=p2g,
                phi_07=0.5 * (p1 + p1g), phi_035=0.5 * (p2 + p2g), difference=0.5 * (p1 + p1g) - 0.5 * (p2 + p2g),
                route_spread=[p1 - p1g, p2 - p2g], **opt)


def _p_s3_014():
    mon14 = flows.Monitor()
    r14 = flows.integrate_segment(-0.7, 0.6, 0.5, TAU_W, integ="DOP853", mon=mon14, atol=flows.TINY_ATOL)
    e14 = flows.endpoint_tof(-0.7, 0.6, 0.5, TAU_W)
    tof_signed, _, _ = flows.gl_adaptive(-0.7, 0.6, 0.5, r14.x_end, rel=1e-12)
    return dict(U=-0.7, Vg=0.6, x0=0.5, z_dop=r14.z_end, phi_dop=r14.x_end, phi_gl=e14["x_end"],
                z_gl=e14["x_end"] - 0.5, decreases=bool(r14.z_end < 0), g_x0=float(core.g(-0.7, 0.6, 0.5)[0]),
                signed_tof_s=tof_signed, signed_tof_rel_dev=tof_signed / TAU_W - 1, mon=mon_dict(mon14))


def _p_validity(st):
    xf = st["s3_001"]["phi_mean"]
    phi1001 = np.concatenate([st[f"s3_010c20_{k:04d}"]["phi"] for k in S3_010_CHUNKS])
    vd = []
    paths = {"S3-001 write 0.2 -> Phi(0.2)": (0.7, 0.6, 0.2, xf),
             "S3-002 clock path 0.2 -> 0.38": (0.7, 0.6, 0.2, 0.38),
             "S3-013 0.35 V 10 us": (0.35, 0.6, 0.2, st["s3_013"]["phi_035"]),
             "S3-014 RESET -0.7 V": (-0.7, 0.6, st["s3_014"]["phi_dop"], 0.5)}
    if "phi_1p4V_2p5us_dop" in st["s3_013"]:
        paths["S3-013 optional 1.4 V 2.5 us"] = (1.4, 0.6, 0.2, st["s3_013"]["phi_1p4V_2p5us_dop"])
    for nm, (U, Vg, xa, xb) in paths.items():
        bf = validity.band_fraction_along_write(U, Vg, xa, xb, n_scan=401)
        vd.append(validity.run_entry(nm, "trajectory", bf["vm_min_V"], bf["vm_max_V"], T_max=bf["T_max_K"],
                                     gamma_abs_max=bf["gamma_abs_max"], fraction_set=bf["fraction_dx_in_set_band"]))
    lo, hi = _vm_range_family(0.7, 0.6, X1001, phi1001)
    vd.append(validity.run_entry("S3-010 GL map on 1001 states (paths x0 -> Phi(x0))", "trajectory family", lo, hi))
    vd.append(validity.run_entry("S3-004 GL sign scan 201 states and Ridders x_c (inside the same family)",
                                 "trajectory family", lo, hi))
    vd.append(validity.run_entry("S3-011 semigroup paths (0.1, 0.2, 0.3 -> 25 us)", "trajectory family",
                                 *_vm_range_family(0.7, 0.6, [0.1], [st["s3_011_0.3"]["one_dop"]])))
    return dict(entries=vd)


@task
def t_map_misc(args):
    items = [("s3_001", _p_s3_001), ("s3_002_ode", _p_s3_002_ode)]
    items += [(f"s3_002_gl12_{k:03d}", (lambda k=k: _p_s3_002_gl(k, 1e-12))) for k in CLOCK_CHUNKS]
    items += [(f"s3_002_gl13_{k:03d}", (lambda k=k: _p_s3_002_gl(k, 1e-13))) for k in CLOCK_CHUNKS]
    items += [("s3_004_root", _p_s3_004_root), ("s3_004_gl", _p_s3_004_gl)]
    st = run_items("map_misc", items)
    items2 = [("s3_005", lambda: _p_s3_005(st))]
    items2 += [(f"s3_007_{x0}", (lambda x0=x0: _p_s3_007_anchor(x0))) for x0 in ANCHORS]
    items2 += [("s3_008", _p_s3_008)]
    items2 += [(f"s3_010c20_{k:04d}", (lambda k=k: _p_s3_010_chunk(k))) for k in S3_010_CHUNKS]
    items2 += [(f"s3_011_{x0}", (lambda x0=x0: _p_s3_011(x0))) for x0 in (0.1, 0.2, 0.3)]
    items2 += [("s3_013", _p_s3_013), ("s3_014", _p_s3_014)]
    st = run_items("map_misc", items2)
    st = run_items("map_misc", [("validity", lambda: _p_validity(st))])
    # final assembly
    t_ode = np.array(st["s3_002_ode"]["t_ode"])
    t_gl = np.concatenate([st[f"s3_002_gl12_{k:03d}"]["t"] for k in CLOCK_CHUNKS])
    t_gl13 = np.concatenate([st[f"s3_002_gl13_{k:03d}"]["t"] for k in CLOCK_CHUNKS])
    clock_mean = 0.5 * (t_ode + t_gl)
    xf = st["s3_001"]["phi_mean"]
    lt = np.interp(xf, CLOCK_X, np.log(clock_mean))
    np.savez(ARR / "clock.npz", clock_x=CLOCK_X, clock_t_mean_s=clock_mean, clock_t_dop853_s=t_ode, clock_t_gl_s=t_gl,
             clock_t_gl13_s=t_gl13)
    phi1001 = np.concatenate([st[f"s3_010c20_{k:04d}"]["phi"] for k in S3_010_CHUNKS])
    np.savez(ARR / "map_1001_gl.npz", x=X1001, phi=phi1001)
    dphi = np.diff(phi1001)
    rel = np.abs(t_ode - t_gl) / np.maximum(t_gl, 1e-11)
    out = dict(
        s3_001=st["s3_001"],
        s3_002=dict(n=140, x_first=float(CLOCK_X[0]), x_last=float(CLOCK_X[-1]), t_first_s=float(clock_mean[0]),
                    t_last_s=float(clock_mean[-1]), max_rel_ode_vs_gl=float(rel.max()),
                    max_rel_gl_vs_gl13=float(np.max(np.abs(t_gl / t_gl13 - 1))),
                    t_event_038_s=st["s3_002_ode"]["t_event_038_s"], ode_nfev=st["s3_002_ode"]["ode_nfev"],
                    ode_steps=st["s3_002_ode"]["ode_steps"], loglinear_interp_t_at_xf_s=float(np.exp(lt)),
                    loglinear_interp_rel_dev=float(np.exp(lt)) / TAU_W - 1,
                    exact_tof_at_xf_rel_dev=st["s3_001"]["tof_rel_dev"], mon=st["s3_002_ode"]["mon"]),
        s3_004=dict(st["s3_004_root"], **st["s3_004_gl"],
                    x_c_dop_minus_gl=st["s3_004_root"]["x_c"] - st["s3_004_gl"]["x_c_gl_route"]),
        s3_005=st["s3_005"], s3_007_anchors=[st[f"s3_007_{x0}"] for x0 in ANCHORS], s3_008=st["s3_008"],
        s3_010=dict(n=1001, route="GL time of flight", min_neighbour_step=float(dphi.min()),
                    strictly_increasing=bool(np.all(dphi > 0)), min_increment=float(np.min(phi1001 - X1001))),
        s3_011=[st[f"s3_011_{x0}"] for x0 in (0.1, 0.2, 0.3)], s3_013=st["s3_013"], s3_014=st["s3_014"],
        validity=st["validity"]["entries"], item_walls={k: v.get("item_wall_s") for k, v in st.items()})
    save("map_misc", out)
    print(json.dumps({k: out[k] for k in ("s3_001", "s3_004", "s3_010")}, indent=1, default=str)[:3000])


@task
def t_map_tol10(args):
    """tol/10 reruns of the map: DOP853 (rtol 1e-14 -> 2.22e-14 by scipy, atol 1e-16) at the anchors and every 10th
    grid state, GL at 1e-13 on all 151 states, and x_c with the tol/10 DOP853 flow."""
    xs = sorted(set([float(GRID151[i]) for i in range(0, 151, 10)] + ANCHORS + [0.2]))

    def one(x0):
        r = flows.integrate_segment(core.U_WRITE, 0.6, x0, TAU_W, integ="DOP853", opts=flows.DOP853_TOL10)
        r0 = flows.integrate_segment(core.U_WRITE, 0.6, x0, TAU_W, integ="DOP853")
        return dict(x0=x0, phi_tol10=r.x_end, phi=r0.x_end, diff=r.x_end - r0.x_end, nfev=r.nfev)

    def gl13(k):
        return dict(phi_gl13=[flows.endpoint_tof(core.U_WRITE, 0.6, float(x), TAU_W, rel=1e-13)["x_end"]
                              for x in GRID151[k:k + 17]])
    ch = list(range(0, 151, 17))

    def xc():
        return dict(x_c_tol10=float(ridder(lambda x: _F_ratio(x, opts=flows.DOP853_TOL10), 0.08, 0.3, xtol=1e-14,
                                           rtol=flows.RIDDERS_RTOL, maxiter=100)))
    items = [(f"dop_{x0:.6f}", (lambda x0=x0: one(x0))) for x0 in xs]
    items += [(f"gl13c17_{k:03d}", (lambda k=k: gl13(k))) for k in ch] + [("x_c", xc)]
    st = run_items("map_tol10", items)
    dop = [st[f"dop_{x0:.6f}"] for x0 in xs]
    out = dict(dop_tol10=dop, gl13=np.concatenate([st[f"gl13c17_{k:03d}"]["phi_gl13"] for k in ch]).tolist(),
               x_c_tol10=st["x_c"]["x_c_tol10"], max_abs_dop_tol10_diff=max(abs(r["diff"]) for r in dop))
    save("map_tol10", out)
    print(out["max_abs_dop_tol10_diff"], out["x_c_tol10"])


@task
def t_misc_radau(args):
    def s3_001():
        mon = flows.Monitor()
        r = flows.integrate_segment(core.U_WRITE, 0.6, 0.2, TAU_W, integ="Radau", mon=mon)
        return dict(phi_radau=r.x_end, nfev=r.nfev, wall=r.wall_s, mon=mon_dict(mon))

    def clock():
        mon = flows.Monitor()
        # stop slightly beyond the last level (0.38) so that every level lies strictly inside the Radau interpolant
        sol = flows.integrate_to_level(core.U_WRITE, 0.6, 0.2, 0.381, integ="Radau", mon=mon, t_max=1.0)
        t_r = flows.arrival_times_from_dense(sol, 0.2, CLOCK_X)
        np.savez(ARR / "clock_radau.npz", clock_x=CLOCK_X, clock_t_radau_s=t_r)
        return dict(nfev=int(sol.nfev), t_event=float(sol.t_events[0][0]), mon=mon_dict(mon))

    def semi_seg(x0, k):
        return None

    def s3_011(x0):
        x = x0
        for k in range(5):
            x = flows.integrate_segment(core.U_WRITE, 0.6, x, TAU_W, integ="Radau").x_end
            if k < 4:
                x = flows.integrate_segment(0.0, 0.6, x, 1e-6, integ="Radau").x_end
        return dict(x0=x0, five_radau=x)

    def s3_011_one(x0):
        return dict(x0=x0, one_radau=flows.integrate_segment(core.U_WRITE, 0.6, x0, 5 * TAU_W, integ="Radau").x_end)

    def s3_013_014():
        p1 = flows.integrate_segment(0.35, 0.6, 0.2, 10e-6, integ="Radau").x_end
        r14 = flows.integrate_segment(-0.7, 0.6, 0.5, TAU_W, integ="Radau", atol=flows.TINY_ATOL)
        return dict(phi_035V_10us_radau=p1, s3_014_z_radau=r14.z_end, s3_014_phi_radau=r14.x_end)
    items = [("s3_001", s3_001), ("s3_013_014", s3_013_014), ("clock", clock)]
    for x0 in (0.1, 0.2, 0.3):
        items += [(f"s3_011_five_{x0}", (lambda x0=x0: s3_011(x0))), (f"s3_011_one_{x0}", (lambda x0=x0: s3_011_one(x0)))]
    st = run_items("misc_radau", items)
    for x0 in (0.1, 0.2, 0.3):
        st[f"s3_011_{x0}"] = dict(x0=x0, five_radau=st[f"s3_011_five_{x0}"]["five_radau"],
                                  one_radau=st[f"s3_011_one_{x0}"]["one_radau"],
                                  five_minus_one=st[f"s3_011_five_{x0}"]["five_radau"] - st[f"s3_011_one_{x0}"]["one_radau"])
    save("misc_radau", st)


# ---------------------------------------------------------------------------------------------
# S3-R-CTRL: deterministic traces, cases as prefixes
# ---------------------------------------------------------------------------------------------
def _trace_name(sched, x0, tag):
    return f"trace_{sched}_{x0:.2f}_{tag}"


def _trace_target(sched, x0, I_star, n_id, n_st):
    """Number of cycles a trace needs, decided from its own records: returns a predicate done(records)."""
    if x0 == 0.10 and sched in ("identical", "stepped"):
        return lambda recs: len(recs) >= 80
    if sched == "identical":
        return lambda recs: len(recs) >= n_id
    lo2, hi2 = 0.98 * I_star, 1.02 * I_star
    lo1, hi1 = 0.99 * I_star, 1.01 * I_star

    def decided(recs, lo, hi):
        return any((lo <= r["y"] <= hi) or (r["y"] > hi) for r in recs)
    if sched == "stepped":
        return lambda recs: len(recs) >= 80 or (len(recs) >= n_st and decided(recs, lo2, hi2) and decided(recs, lo1, hi1))
    return lambda recs: len(recs) >= 80 or decided(recs, lo2, hi2)        # coarse


def run_trace(sched: str, x0: float, *, integ: str = "DOP853", opts: dict | None = None, tag: str | None = None,
              route: str = "ode", n_max: int | None = None) -> dict:
    """Resumable deterministic trace (one record per cycle, checkpoint after every cycle)."""
    tag = tag or integ
    name = _trace_name(sched, x0, tag)
    if exists(name):
        return load(name)
    I_star, *_ = x_band()
    if x0 == 0.10 and sched in ("identical", "stepped"):
        n_id = n_st = 80
    else:
        n_id = load(_trace_name("identical", 0.10, tag if tag in ("DOP853", "GL") else "DOP853"))["argmin_n"] \
            if sched == "identical" else None
        n_st = load(_trace_name("stepped", 0.10, tag if tag in ("DOP853", "GL") else "DOP853"))["argmin_n"] \
            if sched == "stepped" else None
    done = _trace_target(sched, x0, I_star, n_id, n_st)
    if n_max is not None:                                   # cross-check replay of a prefix only (Radau subset)
        done = (lambda recs, n_max=n_max: len(recs) >= n_max)
    st = load_partial(name)
    recs = st.get("records", [])
    mons = st.get("mons", [])
    sched_fn = controllers.SCHEDULES[sched]
    m = dict(write=flows.Monitor(), read=flows.Monitor(), hold=flows.Monitor())
    x = recs[-1]["x_end"] if recs else x0
    t0 = time.perf_counter()
    while not done(recs):
        if over_budget():
            mons.append({k: mon_dict(v) for k, v in m.items()})
            save_partial(name, dict(records=recs, mons=mons))
            raise Partial(f"{name}: {len(recs)} cycles")
        n = len(recs) + 1
        tc = time.perf_counter()
        rec = controllers.cycle(x, sched_fn(n), integ=integ, opts=opts, mons=m, route=route)
        rec["n"] = n
        rec["cycle_wall_s"] = time.perf_counter() - tc
        recs.append(rec)
        x = rec["x_end"]
        if n % 5 == 0:
            save_partial(name, dict(records=recs, mons=mons + [{k: mon_dict(v) for k, v in m.items()}]))
        print(f"  {name} n={n} y={rec['y']:.10e} {rec['cycle_wall_s']:.1f} s", flush=True)
    mons.append({k: mon_dict(v) for k, v in m.items()})
    out = dict(schedule=sched, x0=x0, integ=integ, tag=tag, route=route, records=recs, mons=mons,
               n_cycles=len(recs), wall_s_last_command=time.perf_counter() - t0)
    if x0 == 0.10 and sched in ("identical", "stepped") and n_max is None:
        err = np.array([abs(r["y"] - I_star) for r in recs])
        order = np.argsort(err)
        out.update(argmin_n=int(order[0] + 1), runner_up_over_best=float(err[order[1]] / err[order[0]]),
                   three_smallest=[dict(n=int(k + 1), abs_err_A=float(err[k]), y_A=recs[k]["y"]) for k in order[:3]])
    save(name, out)
    return out


@task
def t_traces(args):
    """``traces <tag> [sched:x0,...]``: tag DOP853 | DOP853_tol10 | Radau | GL."""
    tag = args[0]
    sel = args[1].split(",") if len(args) > 1 else [f"{s}:{x:.2f}" for s, x in TRACES]
    integ, opts, route = {"DOP853": ("DOP853", None, "ode"), "DOP853_tol10": ("DOP853", flows.DOP853_TOL10, "ode"),
                          "Radau": ("Radau", None, "ode"), "GL": ("DOP853", None, "gl")}[tag]
    for s in sel:
        parts = s.split(":")
        n_max = int(parts[2]) if len(parts) > 2 else None
        run_trace(parts[0], float(parts[1]), integ=integ, opts=opts, tag=tag, route=route, n_max=n_max)


def derive_cases(tag: str) -> dict:
    """Every controller case as a prefix of its trace (controllers.apply_rule)."""
    I_star, *_ = x_band()
    cal_id = load(_trace_name("identical", 0.10, tag))
    cal_st = load(_trace_name("stepped", 0.10, tag))
    # fixed counts are frozen from the PRIMARY (DOP853) calibration for every tag: the cross-check tags replay the same
    # protocol; their own argmin is reported as a self-check only
    calD_id = load(_trace_name("identical", 0.10, "DOP853"))
    calD_st = load(_trace_name("stepped", 0.10, "DOP853"))
    n_id, n_st = calD_id["argmin_n"], calD_st["argmin_n"]
    out = {}
    for c, (rule, sched, x0, eps) in CASES.items():
        tr = load(_trace_name(sched, x0, tag))
        n_fixed = (n_id if sched == "identical" else n_st) if rule == "fixed" else None
        res = controllers.apply_rule(tr["records"], rule, I_star, eps=eps, n_fixed=n_fixed)
        if res is None:
            raise RuntimeError(f"trace {sched} {x0} too short for case {c}")
        res.update(case=c, schedule=sched, n_fixed_used=n_fixed, tag=tag, mons=tr["mons"])
        out[c] = res
    out["_calibration"] = dict(identical=dict(argmin_n=n_id, argmin_own=cal_id["argmin_n"],
                                              three_smallest=cal_id["three_smallest"],
                                              runner_up_over_best=cal_id["runner_up_over_best"]),
                               stepped=dict(argmin_n=n_st, argmin_own=cal_st["argmin_n"],
                                            three_smallest=cal_st["three_smallest"],
                                            runner_up_over_best=cal_st["runner_up_over_best"]))
    return out


@task
def t_ctrl_gl_separate(args):
    """Every case run separately with controllers.run on the GL route (independent check of the prefix logic)."""
    I_star, *_ = x_band()
    cal = derive_cases("GL")["_calibration"]
    n_id, n_st = cal["identical"]["argmin_n"], cal["stepped"]["argmin_n"]

    def one(c):
        rule, sched, x0, eps = CASES[c]
        n_fixed = (n_id if sched == "identical" else n_st) if rule == "fixed" else None
        res = controllers.run(rule, x0, I_star, eps=eps, n_fixed=n_fixed, schedule=sched, route="gl")
        return dict(n_writes=res["n_writes"], status=res["status"], y_final_A=res["y_final_A"],
                    ys=[r["y"] for r in res["records"]], x_n=[r["x_n"] for r in res["records"]])
    st = run_items("ctrl_gl_separate", ((c, (lambda c=c: one(c))) for c in CASES))
    save("ctrl_gl_separate", st)


@task
def t_ctrl_noread(args):
    """S3-050 optional sensitivity: fixed-count rules with the read segments omitted (GL route, and DOP853 id_0.10)."""
    I_star, *_ = x_band()
    cal = derive_cases("GL")["_calibration"]
    n_id, n_st = cal["identical"]["argmin_n"], cal["stepped"]["argmin_n"]
    calD = derive_cases("DOP853")["_calibration"]

    def one(c, route, with_read):
        rule, sched, x0, eps = CASES[c]
        nn = calD if route == "ode" else cal
        n_fixed = nn["identical"]["argmin_n"] if sched == "identical" else nn["stepped"]["argmin_n"]
        res = controllers.run("fixed", x0, I_star, n_fixed=n_fixed, schedule=sched, route=route, with_read=with_read)
        return dict(x_final=res["records"][-1]["x_n"], n_writes=res["n_writes"], status=res["status"],
                    y_final_A=res["y_final_A"])
    items = []
    for c in [k for k in CASES if CASES[k][0] == "fixed"]:
        items += [(f"{c}_gl_read", (lambda c=c: one(c, "gl", True))), (f"{c}_gl_noread", (lambda c=c: one(c, "gl", False)))]
    items += [("id_0.10_ode_noread", lambda: one("id_0.10", "ode", False))]
    st = run_items("ctrl_noread", items)
    save("ctrl_noread", st)


# ---------------------------------------------------------------------------------------------
# S3-R-EXPO
# ---------------------------------------------------------------------------------------------
def floor_count(t_b: float, tau_d: str = "1e-6") -> int:
    with mp.workdps(60):
        return int(mp.floor(mp.mpf(t_b) / mp.mpf(tau_d))) + 1


def _expo_one(U, x_s, x_b):
    mon = flows.Monitor()
    tb_dop, th_d, g0, nf_d = flows.integrate_scaled_clock_to_level(U, 0.6, x_s, x_b, integ="DOP853", mon=mon)
    tb_rad, th_r, _, nf_r = flows.integrate_scaled_clock_to_level(U, 0.6, x_s, x_b, integ="Radau")
    tb_dop13, *_ = flows.integrate_scaled_clock_to_level(U, 0.6, x_s, x_b, integ="DOP853", rtol=1e-13, atol=1e-15)
    tb_gl, P, err = flows.gl_adaptive(U, 0.6, x_s, x_b)
    tb_gl13, P13, _ = flows.gl_adaptive(U, 0.6, x_s, x_b, rel=1e-13)
    tb = 0.5 * (tb_dop + tb_gl)
    gg, _ = core.g(U, 0.6, np.linspace(x_s, x_b, 401))
    bf = validity.band_fraction_along_write(U, 0.6, x_s, x_b, n_scan=401)
    return dict(U_d=U, x_s=x_s, x_b=x_b, t_b_s=tb, t_b_dop853_s=tb_dop, t_b_radau_s=tb_rad, t_b_gl_s=tb_gl,
                t_b_dop853_rtol1e13_s=tb_dop13, t_b_gl_1e13_s=tb_gl13, gl_panels=P, gl_doubling_diff_s=err,
                rel_dop_vs_gl=tb_dop / tb_gl - 1, rel_radau_vs_gl=tb_rad / tb_gl - 1, rel_dop_vs_radau=tb_dop / tb_rad - 1,
                g_start=g0, g_variation=float(gg.max() / gg.min() - 1), N_out=floor_count(tb),
                N_out_dop853=floor_count(tb_dop), N_out_gl=floor_count(tb_gl), N_out_radau=floor_count(tb_rad),
                t_b_over_tau_d=tb / 1e-6, nfev_dop=nf_d, nfev_radau=nf_r, mon=mon_dict(mon), validity=bf)


@task
def t_expo(args):
    I_star, lower, upper, x_lo, x_hi = x_band()
    st = run_items("expo", ((f"{U:.2f}", (lambda U=U: _expo_one(U, core.X_TARGET, x_hi))) for U in EXPO_U))
    rows = [st[f"{U:.2f}"] for U in EXPO_U]
    ratios = [dict(midpoint_V=round(0.5 * (EXPO_U[k] + EXPO_U[k + 1]), 3), ratio=rows[k]["t_b_s"] / rows[k + 1]["t_b_s"],
                   ratio_dop=rows[k]["t_b_dop853_s"] / rows[k + 1]["t_b_dop853_s"],
                   ratio_gl=rows[k]["t_b_gl_s"] / rows[k + 1]["t_b_gl_s"]) for k in range(6)]
    vd = [validity.run_entry(f"exposure U_d={r['U_d']} V, x 0.35 -> x_b", "exposure", r["validity"]["vm_min_V"],
                             r["validity"]["vm_max_V"], T_max=r["validity"]["T_max_K"],
                             gamma_abs_max=r["validity"]["gamma_abs_max"],
                             fraction_set=r["validity"]["fraction_dx_in_set_band"]) for r in rows]
    save("expo", dict(rows=rows, ratios=ratios, x_b=x_hi, upper_A=upper, I_star_A=I_star,
                      max_rel_two_route=max(abs(r["rel_dop_vs_gl"]) for r in rows),
                      max_rel_radau_vs_gl=max(abs(r["rel_radau_vs_gl"]) for r in rows), validity=vd))


@task
def t_expo_trains(args):
    I_star, lower, upper, x_lo, x_hi = x_band()
    ex = load("expo")
    out = {}
    for (U, tau_d, gap) in [(0.4, 10e-3, 1e-3), (0.35, 0.1, 1e-3)]:
        name = f"expo_train_U{U}"
        if exists(name):
            out[f"U{U}"] = load(name)
            continue
        st = load_partial(name)
        xs = st.get("xs", [core.X_TARGET])
        ys = st.get("ys", [])
        mons = st.get("mons", [])
        mon = flows.Monitor()
        N = next((k + 1 for k, y in enumerate(ys) if y > upper), None)
        while N is None or len(ys) < N + 2:
            if over_budget():
                save_partial(name, dict(xs=xs, ys=ys, mons=mons + [mon_dict(mon)]))
                raise Partial(name)
            x = flows.integrate_segment(U, 0.6, xs[-1], tau_d, integ="DOP853", mon=mon).x_end
            x = flows.integrate_segment(0.0, 0.6, x, gap, integ="DOP853").x_end        # explicit zero-input gap solve
            y = float(core.h(x)[0])
            xs.append(x)
            ys.append(y)
            if N is None and y > upper:
                N = len(ys)
            if len(ys) > 5000:
                raise RuntimeError("pulse train did not leave the band")
            if len(ys) % 5 == 0:
                save_partial(name, dict(xs=xs, ys=ys, mons=mons + [mon_dict(mon)]))
        mons.append(mon_dict(mon))
        tb = [r for r in ex["rows"] if abs(r["U_d"] - U) < 1e-12][0]["t_b_s"]
        res = dict(U_d=U, tau_d=tau_d, gap_hold_s=gap, n_pulses=len(ys), n_gap_solves=len(ys), first_strictly_outside=N,
                   y_N_minus_1=ys[N - 2] if N >= 2 else None, y_N=ys[N - 1], upper_A=upper,
                   y_Nm1_le_upper=bool(N < 2 or ys[N - 2] <= upper), upper_lt_y_N=bool(upper < ys[N - 1]),
                   margin_below_A=(upper - ys[N - 2]) if N >= 2 else None, margin_above_A=ys[N - 1] - upper,
                   floor_plus_1_from_t_b=floor_count(tb, repr(tau_d)), t_b_s=tb, ys=ys, xs=xs, mons=mons)
        save(name, res)
        out[f"U{U}"] = res
    save("expo_trains", out)


# ---------------------------------------------------------------------------------------------
# S3-R-VALID
# ---------------------------------------------------------------------------------------------
@task
def t_valid(args):
    cs = derive_cases("DOP853")
    segs = []
    seen = set()
    for c in CASES:
        for r in cs[c]["records"]:
            key = (CASES[c][1], CASES[c][2], r["n"])            # (schedule, x0, n): shared traces counted once
            if key in seen:
                continue
            seen.add(key)
            segs.append((c, r["n"], r["vg_write"], r["x_before"], r["x_after_write"], r["x_before_read"], r["x_n"]))

    def one(k):
        c, n, vg, xa, xb, xra, xrb = segs[k]
        bf = validity.band_fraction_along_write(core.U_WRITE, vg, xa, xb, n_scan=201)
        br = validity.band_fraction_along_write(core.U_READ, core.VG_READ, xra, xrb, n_scan=3)
        return dict(case=c, n=n, vg=vg, L=abs(xb - xa), Lr=abs(xrb - xra), w={kk: bf[kk] for kk in (
            "vm_min_V", "vm_max_V", "fraction_dx_in_set_band", "T_max_K", "gamma_abs_max")},
            r={kk: br[kk] for kk in ("vm_min_V", "vm_max_V", "fraction_dx_in_set_band", "T_max_K", "gamma_abs_max")})
    items = [(f"seg_{k:04d}", (lambda k=k: one(k))) for k in range(len(segs))]
    mp_ = load("map_dop")["rows"]

    def map_chunk(k0):
        res = []
        for r in mp_[k0:k0 + 51]:
            bf = validity.band_fraction_along_write(core.U_WRITE, 0.6, r["x0"], r["phi_dop"], n_scan=201)
            res.append(dict(L=r["phi_dop"] - r["x0"], f=bf["fraction_dx_in_set_band"], vmin=bf["vm_min_V"],
                            vmax=bf["vm_max_V"], T=bf["T_max_K"], gm=bf["gamma_abs_max"]))
        return dict(rows=res)
    items += [(f"map_{k0:03d}", (lambda k0=k0: map_chunk(k0))) for k0 in (0, 51, 102)]
    st = run_items("valid", items)
    by_vg = {}
    rd = dict(vm_min=math.inf, vm_max=-math.inf, T_max=-math.inf, gamma_max=0.0, dx=0.0, dx_in=0.0, n_segments=0)
    for k in range(len(segs)):
        s = st[f"seg_{k:04d}"]
        d = by_vg.setdefault(f"{s['vg']:.2f}", dict(vm_min=math.inf, vm_max=-math.inf, T_max=-math.inf, gamma_max=0.0,
                                                   dx=0.0, dx_in=0.0, n_segments=0))
        w = s["w"]
        d["vm_min"] = min(d["vm_min"], w["vm_min_V"])
        d["vm_max"] = max(d["vm_max"], w["vm_max_V"])
        d["T_max"] = max(d["T_max"], w["T_max_K"])
        d["gamma_max"] = max(d["gamma_max"], w["gamma_abs_max"])
        d["dx"] += s["L"]
        d["dx_in"] += s["L"] * w["fraction_dx_in_set_band"]
        d["n_segments"] += 1
        r = s["r"]
        rd["vm_min"] = min(rd["vm_min"], r["vm_min_V"])
        rd["vm_max"] = max(rd["vm_max"], r["vm_max_V"])
        rd["T_max"] = max(rd["T_max"], r["T_max_K"])
        rd["gamma_max"] = max(rd["gamma_max"], r["gamma_abs_max"])
        rd["dx"] += s["Lr"]
        rd["dx_in"] += s["Lr"] * r["fraction_dx_in_set_band"]
        rd["n_segments"] += 1
    for d in by_vg.values():
        d["fraction_dx_in_set_band"] = d["dx_in"] / d["dx"] if d["dx"] > 0 else None
    rd["fraction_dx_in_set_band"] = rd["dx_in"] / rd["dx"] if rd["dx"] > 0 else None
    tot = sum(d["dx"] for d in by_vg.values())
    tin = sum(d["dx_in"] for d in by_vg.values())
    mrows = sum((st[f"map_{k0:03d}"]["rows"] for k0 in (0, 51, 102)), [])
    mL = sum(r["L"] for r in mrows)
    map151 = dict(n=len(mrows), fraction_dx_in_set_band=sum(r["L"] * r["f"] for r in mrows) / mL,
                  vm_min=min(r["vmin"] for r in mrows), vm_max=max(r["vmax"] for r in mrows),
                  T_max=max(r["T"] for r in mrows), gamma_max=max(r["gm"] for r in mrows))
    out = dict(writes=by_vg, writes_all=dict(dx=tot, dx_in=tin, fraction_dx_in_set_band=tin / tot,
                                             vm_min=min(d["vm_min"] for d in by_vg.values()),
                                             vm_max=max(d["vm_max"] for d in by_vg.values()),
                                             T_max=max(d["T_max"] for d in by_vg.values()),
                                             gamma_max=max(d["gamma_max"] for d in by_vg.values()),
                                             n_unique_segments=len(segs)),
               reads=rd, map151=map151, entries=[])
    out["entries"].append(validity.run_entry("151-state write map (U 0.7 V, Vg 0.6 V, 5 us)", "trajectory family",
                                             map151["vm_min"], map151["vm_max"], T_max=map151["T_max"],
                                             gamma_abs_max=map151["gamma_max"],
                                             fraction_set=map151["fraction_dx_in_set_band"]))
    for k, d in sorted(by_vg.items()):
        out["entries"].append(validity.run_entry(f"5-us writes at Vg={k} V (all replayed cycles)", "write segments",
                                                 d["vm_min"], d["vm_max"], T_max=d["T_max"], gamma_abs_max=d["gamma_max"],
                                                 fraction_set=d["fraction_dx_in_set_band"]))
    out["entries"].append(validity.run_entry("1-us reads (all replayed cycles)", "read segments", rd["vm_min"],
                                             rd["vm_max"], T_max=rd["T_max"], gamma_abs_max=rd["gamma_max"],
                                             fraction_set=rd["fraction_dx_in_set_band"]))
    out["entries"].append(validity.run_entry("zero-input holds (all replayed cycles)", "hold segments", 0.0, 0.0))
    save("valid", out)
    print(json.dumps({k: out[k] for k in ("writes_all", "reads", "map151")}, indent=1, default=str))
