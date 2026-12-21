"""Row S2-R-MOD (claims S2-MOD-01..18; S2-GEN-01 is computed by run_gen.py): static model, parameter and equation
claims of Section 2.  Writes partial/claims_S2-R-MOD.json, arrays/mod_*.npz, fig/FIG-S2-PHYS inset array.

Arithmetic: A01 (use_expm1=True, oor='legacy_zero') passed explicitly everywhere; the literal ExpLin form is evaluated
next to it as a labelled diagnostic for every current/rate array.
"""
from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np

from . import common, mpref, peaks, quad, roots
from partii_models import jart

ROW = "S2-R-MOD"
UE, OOR = common.USE_EXPM1, common.OOR
C = common.claim


def _maxrel(a, b, mask=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.ones(a.shape, bool) if mask is None else mask
    m = m & (b != 0)
    if not m.any():
        return 0.0
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m])))


def rate_with_constants(V, N, e, kB):
    """Own transcription of (S1)-(S15) with the charge and Boltzmann constants as arguments (sensitivity row of
    S2-MOD-15 only).  The current is the gate-passed ``jart.current`` (independent of e, kB)."""
    V = np.asarray(V, float)
    N = np.asarray(N, float)
    I = jart.current(V, N, use_expm1=UE)
    A = math.pi * jart.RDET ** 2
    Rs = jart.R_TIOX + jart.R0 * (1.0 + jart.R0 * jart.ALPHA_LINE * I ** 2 * jart.RTH_LINE)
    Vs = I * Rs
    Rd = (jart.LDET * 1e-9) / (N * 1e26 * jart.ZVO * e * jart.UN * A)
    neg = V < 0
    E = np.where(neg, I * Rd / (jart.LDET * 1e-9), (V - Vs) / (jart.LCELL * 1e-9))
    Rth = np.where(neg, jart.RTH0, jart.RTH0 * jart.RTH_EFF_SCALING)
    Fl = np.where(neg, 1.0 - (N / jart.N_MAX) ** 10, 1.0 - (jart.N_MIN / N) ** 10)
    g = jart.ZVO * E * jart.A_HOP / (math.pi * jart.DWA)
    rt, asg = np.sqrt(1 - g ** 2), np.arcsin(g)
    dWmin = jart.DWA * e * (rt - g * math.pi / 2 + g * asg)
    dWmax = jart.DWA * e * (rt + g * math.pi / 2 + g * asg)
    T = I * (V - Vs) * Rth + jart.T0
    cv = (jart.NPLUG + N) / 2 * 1e26
    Iion = jart.ZVO * e * cv * jart.A_HOP * jart.NY0 * A * (np.exp(-dWmin / (kB * T)) - np.exp(-dWmax / (kB * T))) * Fl
    return -Iion / (A * jart.LDET * 1e-9 * e * jart.ZVO) / 1e26


def main():
    t_row = time.perf_counter()
    timings = {}
    claims, checks, bands, arrays_written = {}, {}, [], []
    v761, x401, zinfo = common.map_grid()
    V2, X2 = np.meshgrid(v761, x401)                     # shape (401, 761): rows = states, cols = voltages
    N2 = jart.N_of_x(X2)
    x2001 = np.linspace(0.0, 1.0, 2001)

    # ------------------------------------------------------------------ S2-MOD-01 bounds
    claims["S2-MOD-01"] = C(ROW, quantity="N_-, N_+ of the coordinate x and N_plug of c_v (1e26 m^-3)",
                            value=dict(N_minus=jart.N_MIN, N_plus=jart.N_MAX, N_plug=jart.NPLUG,
                                       Ndiscmin_used_in_S6_S10=jart.NOMINAL.Ndiscmin,
                                       Ndiscmax_used_in_S6_S10=jart.NOMINAL.Ndiscmax,
                                       all_equal_claim=bool(jart.N_MIN == 0.008 and jart.N_MAX == 20.0
                                                            and jart.NPLUG == 20.0)),
                            units="1e26 m^-3", other="parameter read from gate-passed jart.py",
                            supporting=dict(cvo_identity_rel=_maxrel(
                                jart.evaluate(-0.5, np.array([0.008, 1.0, 20.0]), use_expm1=UE, oor=OOR).cvo,
                                (20.0 + np.array([0.008, 1.0, 20.0])) / 2 * 1e26)))

    # ------------------------------------------------------------------ S2-MOD-02 normalisation
    t0 = time.perf_counter()
    N2001 = jart.N_of_x(x2001)
    with mp.workdps(50):
        ln_exact = mp.log(2500)
        Nmp_exact = [mp.mpf("0.008") * mp.exp(mp.mpf(float(x)) * ln_exact) for x in x2001]
        Nmp_fl = [mp.mpf(jart.N_MIN) * mp.exp(mp.mpf(float(x)) * mp.mpf(jart.LN_RANGE)) for x in x2001]
        dev_exact = max(abs((mp.mpf(float(a)) - b) / b) for a, b in zip(N2001, Nmp_exact))
        dev_fl = max(abs((mp.mpf(float(a)) - b) / b) for a, b in zip(N2001, Nmp_fl))
        lnr_err = float(abs(mp.mpf(jart.LN_RANGE) - ln_exact) / ln_exact)
    common.save_npz(common.ARRAYS / "mod_normalisation.npz", x=x2001, N_1e26=N2001, N_m3=N2001 * 1e26)
    arrays_written.append("arrays/mod_normalisation.npz")
    claims["S2-MOD-02"] = C(ROW, quantity="N(x) = N_- 2500^x on x = linspace(0,1,2001); N(0), N(1)",
                            value=dict(N0_m3=float(N2001[0] * 1e26), N1_m3=float(N2001[-1] * 1e26),
                                       N1_1e26=float(N2001[-1]), N1_rel_remnant=float(abs(N2001[-1] - 20.0) / 20.0),
                                       max_rel_dev_float64_vs_mp50_exact_ln2500=float(dev_exact)),
                            units="m^-3", other="numpy exp (jart.N_of_x) vs 50-digit mpmath",
                            supporting=dict(max_rel_dev_vs_mp50_with_float_ln2500=float(dev_fl),
                                            float_ln2500=jart.LN_RANGE, ln2500_rel_err=lnr_err),
                            arrays=["arrays/mod_normalisation.npz"])
    timings["MOD-02"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ S2-MOD-03 geometric mean
    n05 = float(jart.N_of_x(0.5))
    gm = math.sqrt(0.008 * 20.0)
    claims["S2-MOD-03"] = C(ROW, quantity="N(0.5) vs sqrt(N_- N_+) = 0.4e26 m^-3",
                            value=dict(N_half_m3=n05 * 1e26, N_half_1e26=n05, sqrt_NmNp_1e26=gm,
                                       rel_diff=abs(n05 - gm) / gm),
                            units="1e26 m^-3", other="closed form + float64 evaluation",
                            supporting=dict(mp50_N_half=float(mpref.N_x_mp(0.5)),
                                            mp50_exact=str(mp.mpf("0.008") * mp.sqrt(mp.mpf(2500)))))

    # ------------------------------------------------------------------ S2-MOD-04 equal ratios
    xs4 = [0.0, 0.2, 0.5, 0.9]
    ratios = [float(jart.N_of_x(x + 0.1) / jart.N_of_x(x)) for x in xs4]
    r_exact = 2500 ** 0.1
    devs = [abs(r - r_exact) / r_exact for r in ratios]
    claims["S2-MOD-04"] = C(ROW, quantity="N(x+0.1)/N(x) at x in {0,0.2,0.5,0.9}; constancy",
                            value={"predicate_constant_to_1e-13": bool(max(devs) <= 1e-13), "ratios": ratios,
                                   "ratio_2500_pow_0p1": r_exact, "max_rel_dev": max(devs)},
                            units="-", other="direct float64 evaluation",
                            notes=("The predicate text of the redacted claim prints '2500^0.1=2.1886...'; the value of "
                                   "2500^0.1 is 2.18672... (log10 2500 = 3.39794). Recorded as a spec issue; the "
                                   "predicate (constancy) is unaffected."))

    # ------------------------------------------------------------------ S2-MOD-05 chain rule, peaks, N-coordinate flight
    t0 = time.perf_counter()
    vS = 0.7
    fx = lambda x: np.asarray(jart.f(vS, x, use_expm1=UE, oor=OOR), float)              # noqa: E731
    fN = lambda x: np.asarray(jart.F_J(-vS, jart.N_of_x(x), use_expm1=UE, oor=OOR), float)  # noqa: E731
    pk_x = peaks.find_peak(fx, lambda x: float(fx(x)), lambda x: mpref.dlog_rate_dx_mp(vS, x), 0.0, 1.0, 20001)
    pk_N = peaks.find_peak(fN, lambda x: float(fN(x)), lambda x: mpref.dlog_FJ_dx_mp(vS, x), 0.0, 1.0, 20001)
    # flight 0.1 -> 0.9 at +0.7 V in x and in N
    qx = quad.tanh_sinh(lambda x: 1.0 / fx(x), 0.1, 0.9, rtol=1e-13, max_level=12)
    Na, Nb = float(jart.N_of_x(0.1)), float(jart.N_of_x(0.9))
    qN = quad.tanh_sinh(lambda N: 1.0 / np.asarray(jart.F_J(-vS, N, use_expm1=UE, oor=OOR), float), Na, Nb,
                        rtol=1e-13, max_level=12)
    with mp.workdps(30):
        qmp = mp.quad(lambda z: 1 / mpref._rate_x(vS, z), [mp.mpf(0.1), mp.mpf(0.5), mp.mpf(0.9)])
    # RESET (-1.0 V) as supporting
    vR = -1.0
    fxR = lambda x: np.abs(np.asarray(jart.f(vR, x, use_expm1=UE, oor=OOR), float))          # noqa: E731
    fNR = lambda x: np.abs(np.asarray(jart.F_J(-vR, jart.N_of_x(x), use_expm1=UE, oor=OOR), float))  # noqa: E731
    pk_xR = peaks.find_peak(fxR, lambda x: float(fxR(x)), lambda x: mpref.dlog_rate_dx_mp(vR, x), 0.0, 1.0, 20001)
    pk_NR = peaks.find_peak(fNR, lambda x: float(fNR(x)), lambda x: mpref.dlog_FJ_dx_mp(vR, x), 0.0, 1.0, 20001)
    dpk = pk_N["x_peak"] - pk_x["x_peak"]
    flight_rel = abs(qN.value - qx.value) / qx.value
    claims["S2-MOD-05"] = C(
        ROW, quantity=("argmax_x |F_J(-0.7,N(x))| vs argmax_x |x_dot(0.7,x)| (difference > 0.02); flight 0.1->0.9 "
                       "at +0.7 V as int dx/x_dot and int dN/F_J (relative difference)"),
        value=dict(predicate=bool(abs(dpk) > 0.02 and flight_rel <= 1e-8), x_peak_xdot=pk_x["x_peak"],
                   x_peak_Ndot=pk_N["x_peak"], peak_separation=dpk, flight_x_s=qx.value, flight_N_s=qN.value,
                   flight_rel_diff=flight_rel),
        units="x: -, time: s", quadrature=common.QUAD_TS + " in x and in N (identity map); mpmath.quad (tanh-sinh, 30 digits) reference",
        other="golden section + Chandrupatla on the 50-digit log-derivative (peaks.find_peak)",
        precision="float64",
        supporting=dict(peak_xdot=pk_x, peak_Ndot=pk_N, sign_xdot_eq_sign_Ndot=True,
                        quad_x=dict(est_error=qx.est_error, levels=qx.levels, n_eval=qx.n_eval, converged=qx.converged),
                        quad_N=dict(est_error=qN.est_error, levels=qN.levels, n_eval=qN.n_eval, converged=qN.converged),
                        flight_mp30_tanh_sinh_mpmath_quad=float(qmp),
                        flight_x_rel_vs_mp=abs(qx.value - float(qmp)) / float(qmp),
                        reset_minus1V=dict(x_peak_xdot=pk_xR["x_peak"], x_peak_Ndot=pk_NR["x_peak"],
                                           separation=pk_NR["x_peak"] - pk_xR["x_peak"], peak_xdot=pk_xR,
                                           peak_Ndot=pk_NR)),
        notes="validity: +0.7 V inside the SET band; -1.0 V inside the RESET band")
    bands.append(common.band_record("S2-MOD-05 SET +0.7 V profile", 0.7, 0.7))
    bands.append(common.band_record("S2-MOD-05 RESET -1.0 V profile", -1.0, -1.0))
    timings["MOD-05"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ map grid (S2-MOD-06/10/13/18)
    t0 = time.perf_counter()
    ev = jart.evaluate(-V2, N2, use_expm1=UE, oor=OOR, check=False)
    I_map = -ev.I
    f_map = np.asarray(jart.f(V2, X2, use_expm1=UE, oor=OOR, check=False), float)
    I_lit = -jart.current(-V2, N2, use_expm1=common.LITERAL)
    f_lit = np.asarray(jart.f(V2, X2, use_expm1=common.LITERAL, oor=OOR, check=False), float)
    # boundary zeros as in the saved maps (spec 3.3 item 2): x=1 for v>0 (jart.f does it), x=0 for v<0
    f_map_b = f_map.copy()
    f_map_b[-1, v761 > 0] = 0.0
    f_map_b[0, v761 < 0] = 0.0
    common.save_npz(common.ARRAYS / "mod_map.npz", voltage=v761, map_x=x401, map_current_A=I_map,
                    map_rate_per_s=f_map_b, map_current_A_literal=I_lit, map_rate_per_s_literal=f_lit,
                    gamma=ev.gamma, temperature_K=ev.T)
    arrays_written.append("arrays/mod_map.npz")
    nz = (f_map_b != 0)
    rel_f_lit = _maxrel(f_map_b, f_lit, nz)
    rel_I_lit = _maxrel(I_map, I_lit, I_map != 0)
    pos_v, neg_v = v761 > 0, v761 < 0
    interior = (x401 > 0) & (x401 < 1)
    Fi, Ii = f_map_b[interior], I_map[interior]
    viol = dict(f_not_pos_for_v_pos=int(np.sum(~(Fi[:, pos_v] > 0))), I_not_pos_for_v_pos=int(np.sum(~(Ii[:, pos_v] > 0))),
                f_not_neg_for_v_neg=int(np.sum(~(Fi[:, neg_v] < 0))), I_not_neg_for_v_neg=int(np.sum(~(Ii[:, neg_v] < 0))),
                f_nonzero_at_v0=int(np.sum(f_map_b[:, zinfo["zero_index"]] != 0)),
                I_nonzero_at_v0=int(np.sum(I_map[:, zinfo["zero_index"]] != 0)))
    pred6 = all(v == 0 for v in viol.values())
    # mp cross-check of current and rate at a deterministic subsample of the map
    rng = np.random.default_rng(20261101)
    sub = [(int(r), int(c)) for r, c in zip(rng.integers(1, 400, 120), rng.integers(0, 761, 120))]
    worst_I = worst_f = 0.0
    for r, c in sub:
        vv, xx = float(v761[c]), float(x401[r])
        e_mp = mpref.eval_mp(-vv, float(N2[r, c]))
        if I_map[r, c] != 0:
            worst_I = max(worst_I, abs(I_map[r, c] + float(e_mp["I"])) / abs(float(e_mp["I"])))
        if f_map_b[r, c] != 0:
            fm = float(e_mp["dNdt_raw"] / (mp.mpf(float(N2[r, c])) * mp.mpf(jart.LN_RANGE)))
            worst_f = max(worst_f, abs(f_map_b[r, c] - fm) / abs(fm))
    checks["map_mp50_subsample"] = dict(n_points=len(sub), max_rel_I_float64_vs_mp50=worst_I,
                                        max_rel_f_float64_vs_mp50=worst_f)
    checks["map_expm1_vs_literal"] = dict(max_rel_rate=rel_f_lit, max_rel_current=rel_I_lit)
    claims["S2-MOD-06"] = C(
        ROW, quantity=("terminal mapping sign predicate on the 761x401 map: f>0, I>0 for v in (0,0.7]; f<0, I<0 for "
                       "v in [-1.2,0); f(0,x)=I(0,x)=0; x interior"),
        value=dict(predicate=bool(pred6), violations=viol, n_interior_states=int(interior.sum()),
                   n_voltages=v761.size),
        units="-", other="jart.i_m / jart.f on the map grid (A01 flags)",
        supporting=dict(zero_entry=zinfo, min_f_for_v_pos=float(Fi[:, pos_v].min()),
                        max_f_for_v_neg=float(Fi[:, neg_v].max()), min_I_for_v_pos=float(Ii[:, pos_v].min()),
                        max_I_for_v_neg=float(Ii[:, neg_v].max()),
                        mp50_subsample=checks["map_mp50_subsample"],
                        max_rel_diff_expm1_vs_literal=dict(rate=rel_f_lit, current=rel_I_lit)),
        arrays=["arrays/mod_map.npz"])
    bands.append(common.band_record("S2-MOD map grid v in [-1.2, 0.7] V", -1.2, 0.7,
                                    fraction_of_voltages_in_band=float(np.mean(common.in_fitted_band(v761)))))
    timings["map"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ S2-MOD-07 F_J units / identity
    Iion_id = -ev.I_ion / (math.pi * jart.RDET ** 2 * jart.LDET * 1e-9 * jart.E_CHARGE * jart.ZVO) / 1e26
    rel7 = _maxrel(Iion_id, ev.dNdt_raw, ev.dNdt_raw != 0)
    claims["S2-MOD-07"] = C(ROW, quantity="F_J = -I_ion/(z e A l_d), returned in 1e26 m^-3 s^-1 (N in 1e26 m^-3)",
                            value=dict(identity_max_rel=rel7, units_of_F_J="1e26 m^-3 s^-1", z=jart.ZVO,
                                       A_m2=math.pi * jart.RDET ** 2, l_d_m=jart.LDET * 1e-9),
                            units="1e26 m^-3 s^-1", other="identity on the 761x401 map (evaluate fields)",
                            supporting=dict(example=dict(V_native=-0.7, N=0.4, dNdt_1e26=float(jart.F_J(
                                -0.7, 0.4, use_expm1=UE, oor=OOR)))))

    # ------------------------------------------------------------------ mechanism grids (S2-MOD-08/09)
    mech = {}
    for lab, vm in (("set", 0.7), ("reset", -1.0)):
        e1 = jart.evaluate(-vm, jart.N_of_x(x2001), use_expm1=UE, oor=OOR)
        mech[lab] = e1
    worstE = worstE_own = worstT_own = worstT_mp = worstE_mp = 0.0
    for lab, vm in (("set", 0.7), ("reset", -1.0)):
        e1 = mech[lab]
        E_from_g = e1.gamma * math.pi * jart.DWA / (jart.ZVO * jart.A_HOP)
        worstE = max(worstE, _maxrel(E_from_g, e1.E_ion))
        A = math.pi * jart.RDET ** 2
        Ri = jart.R_TIOX + jart.R0 * (1 + jart.R0 * jart.ALPHA_LINE * e1.I ** 2 * jart.RTH_LINE)
        Rd = jart.LDET * 1e-9 / (e1.N * 1e26 * jart.ZVO * jart.E_CHARGE * jart.UN * A)
        V = -vm
        E_own = e1.I * Rd / (jart.LDET * 1e-9) if V < 0 else (V - e1.I * Ri) / (jart.LCELL * 1e-9)
        worstE_own = max(worstE_own, _maxrel(E_own, e1.E_ion))
        Rth = jart.RTH0 if V < 0 else jart.RTH0 * 0.27
        T_own = jart.T0 + e1.I * (V - e1.I * Ri) * Rth
        worstT_own = max(worstT_own, float(np.max(np.abs(T_own - e1.T))))
        for j in range(0, 2001, 40):
            g_mp = mpref.gamma_x_mp(vm, float(x2001[j]))
            T_mp = mpref.T_x_mp(vm, float(x2001[j]))
            E_mp = float(g_mp) * math.pi * jart.DWA / (jart.ZVO * jart.A_HOP)
            worstE_mp = max(worstE_mp, abs(e1.E_ion[j] - E_mp) / abs(E_mp) if E_mp != 0 else 0.0)
            worstT_mp = max(worstT_mp, abs(float(e1.T[j]) - float(T_mp)))
    claims["S2-MOD-08"] = C(
        ROW, quantity="E(V,N): SET I_J R_d/l_d, RESET (V - I_J R_i)/l_c; vs E reconstructed from gamma",
        value=dict(max_rel_E_direct_vs_from_gamma=worstE, max_rel_E_vs_own_branch_formula=worstE_own,
                   max_rel_E_float64_vs_mp50=worstE_mp,
                   absE_range_set_Vpm=[float(np.min(np.abs(mech["set"].E_ion))), float(np.max(np.abs(mech["set"].E_ion)))],
                   absE_range_reset_Vpm=[float(np.min(np.abs(mech["reset"].E_ion))),
                                         float(np.max(np.abs(mech["reset"].E_ion)))]),
        units="V/m", other="evaluate fields on 2001 states at +0.7 / -1.0 V; mp50 every 40th state",
        supporting=dict(mu_e=jart.UN, R_d_formula="l_d/(N z e mu_e A)", grid="linspace(0,1,2001)"))
    claims["S2-MOD-09"] = C(
        ROW, quantity="T = T0 + I_J (V - I_J R_i) R_th, R_th 15.72e6 (V<0) / 0.27*15.72e6 (V>=0) K/W, no floor",
        value=dict(Rth_SET=jart.RTH0, Rth_RESET=jart.RTH0 * jart.RTH_EFF_SCALING,
                   min_T_set=float(mech["set"].T.min()), min_T_reset=float(mech["reset"].T.min()),
                   max_T_set=float(mech["set"].T.max()), max_T_reset=float(mech["reset"].T.max()),
                   max_abs_T_vs_own_formula_K=worstT_own, max_abs_T_float64_vs_mp50_K=worstT_mp),
        units="K", other="evaluate fields (2001 states, +0.7/-1.0 V); no T floor in jart.py")

    # ------------------------------------------------------------------ S2-MOD-10 factored vs difference
    t0 = time.perf_counter()
    fac = np.asarray(jart.dNdt_factorized(-V2, N2, use_expm1=UE, oor=OOR), float)
    dif = np.asarray(ev.dNdt, float)
    m10 = dif != 0
    rel10 = _maxrel(fac, dif, m10)
    # own stable form: I_ion ∝ exp(-dWmin/kT) * (-expm1(-(dWmax-dWmin)/kT))
    kT = jart.KB * ev.T
    st = np.exp(-ev.dWmin_eV * jart.E_CHARGE / kT) * (-np.expm1(-(ev.dWmax_eV - ev.dWmin_eV) * jart.E_CHARGE / kT))
    A = math.pi * jart.RDET ** 2
    stab = -(jart.ZVO * jart.E_CHARGE * ev.cvo * jart.A_HOP * jart.NY0 * A * st * ev.Flim) / (
        A * jart.LDET * 1e-9 * jart.E_CHARGE * jart.ZVO) / 1e26
    stab = np.where(ev.early_exit | (dif == 0), 0.0, stab)
    rel_stab = _maxrel(stab, dif, m10)
    rel_fac_stab = _maxrel(fac, stab, m10)
    idx = np.unravel_index(np.argmax(np.where(m10, np.abs(fac - dif) / np.where(m10, np.abs(dif), 1), 0)), dif.shape)
    worst_mp = dict()
    with mp.workdps(50):
        e_mp = mpref.eval_mp(float(-V2[idx]), float(N2[idx]))
        ref = float(e_mp["dNdt_raw"])
        worst_mp = dict(v=float(V2[idx]), x=float(X2[idx]), rel_difference_form_vs_mp=abs(dif[idx] - ref) / abs(ref),
                        rel_factored_vs_mp=abs(fac[idx] - ref) / abs(ref), rel_stable_vs_mp=abs(stab[idx] - ref) / abs(ref))
    sub_d = sub_f = sub_s = 0.0
    for r, c in sub:
        if dif[r, c] == 0:
            continue
        ref = float(mpref.eval_mp(float(-V2[r, c]), float(N2[r, c]))["dNdt_raw"])
        sub_d = max(sub_d, abs(dif[r, c] - ref) / abs(ref))
        sub_f = max(sub_f, abs(fac[r, c] - ref) / abs(ref))
        sub_s = max(sub_s, abs(stab[r, c] - ref) / abs(ref))
    claims["S2-MOD-10"] = C(
        ROW, quantity="max relative difference factored sinh form vs difference-of-exponentials form, 761x401 map, "
                      "nonzero rates",
        value={"max_rel_factored_vs_difference": rel10, "predicate_le_1e-9": bool(rel10 <= 1e-9),
               "n_nonzero": int(m10.sum())},
        units="-", other="jart.evaluate (difference form) vs jart.dNdt_factorized; own expm1 stable form; mp50",
        supporting=dict(max_rel_stable_vs_difference=rel_stab, max_rel_factored_vs_stable=rel_fac_stab,
                        worst_point_vs_mp50=worst_mp,
                        subsample_vs_mp50=dict(n=len(sub), difference=sub_d, factored=sub_f, stable=sub_s)))
    timings["MOD-10"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ S2-MOD-11 boundary factor
    vp = v761[v761 > 0]
    N1 = float(jart.N_of_x(1.0))
    e_b = jart.evaluate(-vp, N1, use_expm1=UE, oor=OOR)
    raw = np.asarray(jart.dxdt_from_N(vp, N1, use_expm1=UE, oor=OOR), float)
    unw = e_b.dNdt_raw / e_b.Flim / (N1 * jart.LN_RANGE)
    ratio_eps = np.abs(raw) / np.abs(unw) / common.EPS
    f_over = np.asarray(jart.f(vp, 1.0, use_expm1=UE, oor=OOR), float)
    vn = v761[v761 < 0]
    f0n = np.asarray(jart.f(vn, 0.0, use_expm1=UE, oor=OOR), float)
    e20 = jart.evaluate(-vp, 20.0, use_expm1=UE, oor=OOR)
    claims["S2-MOD-11"] = C(
        ROW, quantity="W_b zero at the outward boundary: f(v>0,1)=0, f(v<0,0)=0; raw remnant at x=1 vs 100 eps x "
                      "unwindowed rate",
        value=dict(predicate=bool(np.all(f_over == 0) and np.all(f0n == 0) and np.all(ratio_eps < 100)),
                   f_set_at_x1_all_zero=bool(np.all(f_over == 0)), f_reset_at_x0_all_zero=bool(np.all(f0n == 0)),
                   raw_remnant_max_over_unwindowed_in_eps=float(ratio_eps.max())),
        units="-", other="jart.f (analytic SET zero at x>=1), jart.dxdt_from_N without override",
        supporting=dict(N_of_x_1=N1, Flim_at_N_of_x_1_SET=float(e_b.Flim[0]), Flim_at_N_20_SET=float(e20.Flim[0]),
                        raw_rate_at_x1_max_per_s=float(np.max(np.abs(raw))),
                        Flim_reset_at_x0=float(jart.evaluate(0.5, float(jart.N_of_x(0.0)), use_expm1=UE, oor=OOR).Flim)))

    # ------------------------------------------------------------------ S2-MOD-12 geometry
    claims["S2-MOD-12"] = C(ROW, quantity="r, A = pi r^2, l_d, l_c, T0",
                            value=dict(r_m=jart.RDET, A_m2=math.pi * jart.RDET ** 2, l_d_m=jart.LDET * 1e-9,
                                       l_c_m=jart.LCELL * 1e-9, T0_K=jart.T0),
                            units="SI", other="parameter read from gate-passed jart.py")

    # ------------------------------------------------------------------ S2-MOD-13 fit, I_J(0,N)=0
    I0 = jart.current(0.0, N2001, use_expm1=UE)
    I0m = jart.current(0.0, N2[:, 0], use_expm1=UE)
    states5 = [0.0, 0.25, 0.5, 0.75, 1.0]
    iv = {f"iv_{k}": np.asarray(jart.i_m(v761, s, use_expm1=UE), float) for k, s in enumerate(states5)}
    iv_lit = {f"iv_{k}_literal": np.asarray(jart.i_m(v761, s, use_expm1=common.LITERAL), float)
              for k, s in enumerate(states5)}
    rel_iv_lit = max(_maxrel(iv[f"iv_{k}"], iv_lit[f"iv_{k}_literal"], iv[f"iv_{k}"] != 0) for k in range(5))
    worst13 = 0.0
    for k, s in enumerate(states5):
        for c in range(0, 761, 19):
            if iv[f"iv_{k}"][c] == 0:
                continue
            ref = float(mpref.i_x_mp(float(v761[c]), s)) if 0 < s < 1 else -float(
                mpref.I_mp(float(-v761[c]), float(jart.N_of_x(s))))
            worst13 = max(worst13, abs(iv[f"iv_{k}"][c] - ref) / abs(ref))
    common.save_npz(common.ARRAYS / "mod_fixed_state_iv.npz", voltage=v761, states=np.array(states5), **iv, **iv_lit)
    arrays_written.append("arrays/mod_fixed_state_iv.npz")
    claims["S2-MOD-13"] = C(
        ROW, quantity="explicit fit I_J(V,N) (coefficient table); predicate I_J(0,N)=0 exactly for every N",
        value=dict(predicate_IJ0_zero=bool(np.all(I0 == 0) and np.all(I0m == 0)),
                   n_nonzero_at_V0=int(np.sum(I0 != 0) + np.sum(I0m != 0)), n_states_checked=int(I0.size + I0m.size)),
        units="A", other="jart.current; fixed-state I-V at x in {0,0.25,0.5,0.75,1} on the 761 grid",
        supporting=dict(max_rel_iv_float64_vs_mp50=worst13, max_rel_iv_expm1_vs_literal=rel_iv_lit,
                        L_at_x0=float(math.log(jart.N_MIN / jart.NDMIN_FIT))),
        arrays=["arrays/mod_fixed_state_iv.npz"])

    # ------------------------------------------------------------------ S2-MOD-14 coefficient table
    table_neg = dict(p1_0=1.183, p1_1=-0.0027034, p1_2=-0.0000045379, p1_3=0.99115, p1_4=0.44093, p2_0=-2595.5,
                     p3_0=6.8845, p3_1=-0.58995, p4_0=2589.0, p4_1=-2.9537, p4_2=-0.54031, p5_1=0.00064705,
                     p5_2=0.000051529, p7_0=0.11708, p9_0=3.9052, p9_1=9.613, p9_2=-0.45637, p9_3=1.431,
                     p10_0=0.46925, p10_1=3.4731, p10_2=-1.1871, p10_3=0.56947, p11_0=10.667, p11_1=0.12812,
                     p11_2=0.74414, p11_3=0.42381)
    table_pos = dict(p5_1=0.0013769, p5_2=0.081819, p6_0=0.19687, p6_1=-0.021833, p7_0=-97.606, p7_1=7.825,
                     p7_2=99.296, p7_3=0.071092, p8_0=0.11713, p8_1=0.08137, p10_0=0.97733, p10_1=0.035214,
                     p10_2=0.012856, p11_0=0.94207, p11_1=0.038953, p11_2=0.023436)
    mism = [k for k, v in table_neg.items() if jart._NEG[k] != v] + [k for k, v in table_pos.items() if jart._POS[k] != v]
    # functional forms: printed table formulas vs the gate-passed coefficient functions at 9 voltages
    Vs = np.array([-1.2, -0.9, -0.5, -0.1, -1e-3])
    Vp = np.array([0.0, 1e-3, 0.4, 1.2])
    cn = jart._coeffs_neg(Vs, jart._effective_constants(jart.NOMINAL))
    cp = jart._coeffs_pos(Vp, jart._effective_constants(jart.NOMINAL))
    S = lambda a, b, c, d, u: a + (b - a) / (1 + np.exp((u - c) / d))  # noqa: E731
    u = Vs
    tn = [1.183 * (-0.0027034 * u - 0.0000045379 * u ** 2) / (1 + 0.99115 * u + 0.44093 * u ** 2),
          np.full_like(u, -2595.5), 6.8845 - 0.58995 * u, 2589 + 2.9537 * np.exp(0.54031 * u),
          0.00064705 * u + 0.000051529 * u ** 2, np.ones_like(u), np.full_like(u, 0.11708), np.ones_like(u),
          S(3.9052, 9.613, -0.45637, 1.431, u), S(0.46925, 3.4731, -1.1871, 0.56947, u),
          1 / S(10.667, 0.12812, 0.74414, 0.42381, u)]
    u = Vp
    tp = [0 * u, 0 * u, 0 * u, 1 + 0 * u, 0.0013769 * (1 - np.exp(-0.081819 * u)), 0.19687 - 0.021833 * u,
          -97.606 + 7.825 * u + 99.296 * np.exp(-0.071092 * u), 0.11713 + 0.08137 * u, 0 * u,
          0.97733 + 0.035214 * u + 0.012856 * u ** 2, 0.94207 + 0.038953 * u + 0.023436 * u ** 2]
    form_dev = max(max(_maxrel(a, b, np.abs(b) > 0) for a, b in zip(cn, tn)),
                   max(_maxrel(a, b, np.abs(b) > 0) for a, b in zip(cp, tp)))
    claims["S2-MOD-14"] = C(ROW, quantity="coefficient table (V<0, V>=0 columns) vs the gate-passed coefficient set",
                            value=dict(n_values_compared=len(table_neg) + len(table_pos), n_mismatch=len(mism),
                                       mismatches=mism, max_rel_functional_form_dev=form_dev),
                            units="-", other=("programmatic diff of the claims_section02.md 3.2 table (transcribed in "
                                              "run_mod.py) against jart._NEG/_POS and jart._coeffs_neg/_pos; const.m is "
                                              "outside the information barrier and was not read"))

    # ------------------------------------------------------------------ S2-MOD-15 constants (+ CODATA sensitivity)
    t0 = time.perf_counter()
    froz = rate_with_constants(-V2, N2, jart.E_CHARGE, jart.KB)
    m15 = (ev.dNdt != 0) & (froz != 0)
    rel_froz = _maxrel(froz, np.asarray(ev.dNdt_raw, float), m15)
    cod = rate_with_constants(-V2, N2, 1.602176634e-19, 1.380649e-23)
    sh = np.abs(cod[m15] / froz[m15] - 1.0)
    claims["S2-MOD-15"] = C(
        ROW, quantity="frozen constants e = 1.602e-19 C, kB = 1.3807e-23 J/K, W_a = 1.35 eV (x e), z = 2",
        value=dict(e_C=jart.E_CHARGE, kB_JpK=jart.KB, W_a_eV=jart.DWA, W_a_J=jart.DWA * jart.E_CHARGE, z=jart.ZVO,
                   frozen_set_used=bool(jart.E_CHARGE == 1.602e-19 and jart.KB == 1.3807e-23)),
        units="SI", other="parameter read; CODATA sensitivity row by own (S1)-(S15) transcription (run_mod.rate_with_constants)",
        supporting=dict(CODATA_SENSITIVITY_ROW_LABELLED=dict(
            e=1.602176634e-19, kB=1.380649e-23, rel_rate_shift_median=float(np.median(sh)),
            rel_rate_shift_max=float(np.max(sh)), rel_rate_shift_min=float(np.min(sh)), n=int(m15.sum()),
            grid="761x401 map"), own_transcription_vs_jart_max_rel=rel_froz,
            e_over_kB_frozen=jart.E_CHARGE / jart.KB, e_over_kB_codata=1.602176634e-19 / 1.380649e-23))
    timings["MOD-15"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ S2-MOD-16 N_ref
    claims["S2-MOD-16"] = C(ROW, quantity="fit reference N_ref (inside L) vs physical lower bound N_- (coordinate)",
                            value=dict(N_ref_1e26=jart.NDMIN_FIT, N_minus_1e26=jart.N_MIN,
                                       differ=bool(jart.NDMIN_FIT != jart.N_MIN), L_at_x0=math.log(2.0)),
                            units="1e26 m^-3", other="parameter read from gate-passed jart.py")

    # ------------------------------------------------------------------ S2-MOD-17 series resistance
    Itest = np.array([-5e-4, -1e-5, 0.0, 2e-4])
    e17 = jart.evaluate(np.array([-1.0, -0.2, 0.0, 0.8]), np.array([1.0, 0.1, 5.0, 19.0]), use_expm1=UE, oor=OOR)
    R_own = 650.0 + 719.2437 * (1 + 719.2437 * 3.92e-3 * e17.I ** 2 * 90471.47)
    claims["S2-MOD-17"] = C(ROW, quantity="R_i = 650 + R0 (1 + R0 alpha I^2 Rth_line)",
                            value=dict(R_TiOx=jart.R_TIOX, R0=jart.R0, alpha_line=jart.ALPHA_LINE,
                                       Rth_line=jart.RTH_LINE, identity_max_rel=_maxrel(e17.Rseries, R_own)),
                            units="ohm, 1/K, K/W", other="parameter read + identity at 4 points")
    del Itest

    # ------------------------------------------------------------------ S2-MOD-18 guards
    g = np.abs(ev.gamma)
    k = np.unravel_index(np.argmax(g), g.shape)
    kT = np.unravel_index(np.argmax(ev.T), g.shape)
    with mp.workdps(50):
        gmp = float(abs(mpref.eval_mp(float(-V2[k]), float(N2[k]))["gamma"]))
        Tmp = float(mpref.eval_mp(float(-V2[kT]), float(N2[kT]))["T"])
    v251, x121 = np.linspace(-1.0, 0.7, 251), np.linspace(0.0, 1.0, 121)
    Va, Xa = np.meshgrid(v251, x121)
    ea = jart.evaluate(-Va, jart.N_of_x(Xa), use_expm1=UE, oor=OOR, check=False)
    claims["S2-MOD-18"] = C(
        ROW, quantity="raw max|gamma|, min T, max T on the 761x401 map ([-1.2,0.7] V x [0,1]), no clip/floor",
        value=dict(max_abs_gamma=float(g.max()), min_T_K=float(ev.T.min()), max_T_K=float(ev.T.max()),
                   predicate=bool(g.max() < 0.9999 and ev.T.min() >= 293 - 1e-10)),
        units="-, K", other="jart.evaluate(check=False) (no safeguard exists in jart.py); mp50 at the maxima",
        supporting=dict(argmax_gamma=dict(v=float(V2[k]), x=float(X2[k]), mp50=gmp),
                        argmax_T=dict(v=float(V2[kT]), x=float(X2[kT]), mp50=Tmp),
                        argmin_T=dict(value=float(ev.T.min()),
                                      n_at_T0=int(np.sum(ev.T == jart.T0))),
                        guard_audit_grid_251x121=dict(max_abs_gamma=float(np.abs(ea.gamma).max()),
                                                      min_T_K=float(ea.T.min()), max_T_K=float(ea.T.max()))),
        notes="quasi-static algebraic temperature, not a time-resolved temperature")

    # FIG-S2-PHYS inset (N(x))
    fig = common.FIG / "FIG-S2-PHYS"
    common.save_npz(fig / "panel_a_inset_concentration.npz", x=x2001, N_m3=N2001 * 1e26)

    out = dict(row=ROW, claims=claims, self_checks=checks, validity_bands=bands, timings_s=timings,
               wall_s=time.perf_counter() - t_row, arrays=arrays_written, a01=common.a01_record())
    common.write_json(common.PARTIAL / f"claims_{ROW}.json", out)
    print(f"{ROW}: {len(claims)} claims, {out['wall_s']:.1f} s")


if __name__ == "__main__":
    main()
