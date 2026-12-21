"""Row S2-R-JPHYS (claims S2-J-01..12): read resistance, fixed-state conduction, field, heating and rate profiles of
the isolated device; arrays of FIG-S2-PHYS.  Writes partial/claims_S2-R-JPHYS.json, arrays/jphys_*.npz,
fig/FIG-S2-PHYS/panel_*.npz.  A01 flags explicit; literal-form twins saved for every current/rate array.
"""
from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np

from . import common, deriv, mpref, peaks, roots
from partii_models import jart

ROW = "S2-R-JPHYS"
UE, OOR, LIT = common.USE_EXPM1, common.OOR, common.LITERAL
C = common.claim
PEAK_GRID = 20001          # own bracketing grid for the peak searches (the original probe size is withheld)


def i_m(v, x, lit=False):
    return np.asarray(jart.i_m(v, x, use_expm1=(LIT if lit else UE)), float)


def rate(v, x, lit=False):
    return np.asarray(jart.f(v, x, use_expm1=(LIT if lit else UE), oor=OOR), float)


def _maxrel(a, b, mask=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = (b != 0) if mask is None else (mask & (b != 0))
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m]))) if m.any() else 0.0


def main():
    t_row = time.perf_counter()
    claims, checks, bands, arrays_written = {}, {}, [], []
    fig = common.FIG / "FIG-S2-PHYS"
    x2001 = np.linspace(0.0, 1.0, 2001)
    x601 = np.linspace(0.0, 1.0, 601)
    v761, _, zinfo = common.map_grid()

    # ------------------------------------------------------------------ read resistance (S2-J-01/02/03/11)
    Ip, In = i_m(0.1, x2001), i_m(-0.1, x2001)
    Ip_l, In_l = i_m(0.1, x2001, True), i_m(-0.1, x2001, True)
    Rp, Rn = 0.1 / Ip, -0.1 / In
    ratio = Rp / Rn
    Rp_l, Rn_l = 0.1 / Ip_l, -0.1 / In_l
    with mp.workdps(50):
        Rp0_mp = float(mp.mpf("0.1") / (-mpref.I_mp(-0.1, float(jart.N_of_x(0.0)))))
        Rn0_mp = float(mp.mpf("0.1") / (mpref.I_mp(0.1, float(jart.N_of_x(0.0)))))
        Rp1_mp = float(mp.mpf("0.1") / (-mpref.I_mp(-0.1, float(jart.N_of_x(1.0)))))
        Rn1_mp = float(mp.mpf("0.1") / (mpref.I_mp(0.1, float(jart.N_of_x(1.0)))))
    common.save_npz(common.ARRAYS / "jphys_read.npz", read_x=x2001, read_resistance_positive_ohm=Rp,
                    read_resistance_negative_ohm=Rn, read_polarity_ratio=ratio,
                    read_resistance_positive_ohm_literal=Rp_l, read_resistance_negative_ohm_literal=Rn_l)
    arrays_written.append("arrays/jphys_read.npz")
    common.save_npz(fig / "panel_a_read_resistance.npz", x=x2001, R_read_plus_0p1V_ohm=Rp, R_read_minus_0p1V_ohm=Rn,
                    polarity_ratio=ratio)
    lit_read = max(_maxrel(Rp, Rp_l), _maxrel(Rn, Rn_l))
    claims["S2-J-01"] = C(ROW, quantity="R_r(x=0; +0.1 V) = 0.1/I(0.1,0) and R_r(x=0; -0.1 V) = -0.1/I(-0.1,0)",
                          value=dict(R_plus_x0_ohm=float(Rp[0]), R_minus_x0_ohm=float(Rn[0])), units="ohm",
                          other="jart.i_m at the read voltages (+0.1 V: native V<0 column; -0.1 V: V>=0 column)",
                          supporting=dict(mp50=dict(R_plus_x0_ohm=Rp0_mp, R_minus_x0_ohm=Rn0_mp),
                                          rel_float64_vs_mp50=[abs(Rp[0] - Rp0_mp) / Rp0_mp, abs(Rn[0] - Rn0_mp) / Rn0_mp],
                                          literal_form=dict(R_plus_x0_ohm=float(Rp_l[0]), R_minus_x0_ohm=float(Rn_l[0]))),
                          arrays=["arrays/jphys_read.npz"])
    # crossover of R_plus - R_minus
    dR = Rp - Rn
    sc = np.flatnonzero(np.sign(dR[:-1]) != np.sign(dR[1:]))
    cross = None
    if sc.size >= 1:
        j = int(sc[0])
        h = lambda x: float(0.1 / i_m(0.1, x) - (-0.1) / i_m(-0.1, x))  # noqa: E731
        rr = roots.chandrupatla(h, float(x2001[j]), float(x2001[j + 1]), rtol=2 * roots.EPS)
        cross = dict(x=float(rr.x), residual_ohm=float(rr.fx), grid_bracket=[float(x2001[j]), float(x2001[j + 1])])
    claims["S2-J-02"] = C(
        ROW, quantity="polarity ratio R(+0.1)/R(-0.1) at x=0 and x=1; callouts (kOhm); single sign change of R_+ - R_-",
        value=dict(predicate=bool(1.80 <= ratio[0] <= 1.82 and ratio[-1] < 1 and sc.size == 1),
                   ratio_x0=float(ratio[0]), ratio_x1=float(ratio[-1]),
                   callout_HRS_kohm=[float(Rp[0] / 1e3), float(Rn[0] / 1e3)],
                   callout_LRS_kohm=[float(Rp[-1] / 1e3), float(Rn[-1] / 1e3)],
                   n_sign_changes_on_2001=int(sc.size), crossover=cross),
        units="-, kOhm", root=common.ROOT_CHANDRUPATLA + " (crossover in x)",
        supporting=dict(mp50=dict(ratio_x0=Rp0_mp / Rn0_mp, ratio_x1=Rp1_mp / Rn1_mp),
                        literal_form=dict(ratio_x0=float(Rp_l[0] / Rn_l[0]), ratio_x1=float(Rp_l[-1] / Rn_l[-1])),
                        max_rel_read_resistance_expm1_vs_literal=lit_read),
        arrays=["arrays/jphys_read.npz"])
    claims["S2-J-03"] = C(ROW, quantity="I(+0.1,x)>0 and I(-0.1,x)<0 on the 2001 states (R_r>0 both polarities)",
                          value=dict(predicate=bool(np.all(Ip > 0) and np.all(In < 0)), min_I_plus_A=float(Ip.min()),
                                     max_I_minus_A=float(In.max()), min_R_plus_ohm=float(Rp.min()),
                                     min_R_minus_ohm=float(Rn.min()), max_R_plus_ohm=float(Rp.max()),
                                     max_R_minus_ohm=float(Rn.max())), units="A, ohm")
    xs11 = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    r11 = [float((0.1 / i_m(0.1, x)) / (-0.1 / i_m(-0.1, x))) for x in xs11]
    dr = np.diff(ratio)
    # interior extrema of the ratio rho(x) = -i(-0.1,x)/i(0.1,x): zeros of the analytic d rho/dx (deriv.port_slopes)
    def drho(x):
        x = np.asarray(x, float)
        ip, im_ = i_m(0.1, x), i_m(-0.1, x)
        _, ipx = deriv.port_slopes(np.full_like(x, 0.1), x)
        _, imx = deriv.port_slopes(np.full_like(x, -0.1), x)
        return -(imx * ip - im_ * ipx) / ip ** 2
    dg = drho(x2001)
    sc_d = np.flatnonzero(np.sign(dg[:-1]) != np.sign(dg[1:]))
    extrema = []
    for j in sc_d:
        rr = roots.chandrupatla(lambda x: float(drho(np.array([x]))[0]), float(x2001[j]), float(x2001[j + 1]),
                                rtol=2 * roots.EPS)
        xe = float(rr.x)
        with mp.workdps(50):
            dmp = float(mp.diff(lambda z: mpref._ev_x(-0.1, z)["I"] / (-mpref._ev_x(0.1, z)["I"]), mp.mpf(xe)))
        extrema.append(dict(x=xe, kind="min" if dg[j] < 0 else "max", ratio=float(-i_m(-0.1, xe) / i_m(0.1, xe)),
                            drho_dx_float64_at_root=float(rr.fx), drho_dx_mp50_at_root=dmp))
    claims["S2-J-11"] = C(
        ROW, quantity="R(+0.1)/R(-0.1) at x in {0,0.1,0.25,0.5,0.75,0.9,1}; strictly decreasing on 2001; crossing 1",
        value=dict(predicate=bool(np.all(dr < 0) and ratio[0] > 1.8 and ratio[-1] < 1),
                   ratios=dict(zip([str(x) for x in xs11], r11)), crossing_x=None if cross is None else cross["x"]),
        units="-", root=common.ROOT_CHANDRUPATLA,
        supporting=dict(max_diff_on_2001=float(dr.max()), n_nonnegative_diffs=int(np.sum(dr >= 0)),
                        x_of_nonnegative_diffs_range=([float(x2001[np.flatnonzero(dr >= 0)[0]]),
                                                       float(x2001[np.flatnonzero(dr >= 0)[-1] + 1])]
                                                      if np.any(dr >= 0) else None),
                        interior_extrema_of_ratio=extrema,
                        extrema_method="zeros of the analytic d rho/dx (deriv.port_slopes) by Chandrupatla; "
                                       "50-digit mp.diff of rho at each root",
                        sub_predicates=dict(strictly_decreasing_on_2001=bool(np.all(dr < 0)),
                                            ratio0_gt_1p8=bool(ratio[0] > 1.8), ratio1_lt_1=bool(ratio[-1] < 1))),
        notes=("Predicate evaluated as written (strictly decreasing on the 2001 grid AND ratio(0)>1.8 AND ratio(1)<1). "
               "The monotonicity part fails: the ratio has an interior local minimum and maximum (see "
               "supporting.interior_extrema_of_ratio); the end-value parts hold."),
        arrays=["arrays/jphys_read.npz"])
    bands.append(common.band_record("S2-J read at +-0.1 V", -0.1, 0.1))

    # ------------------------------------------------------------------ mechanism profiles (S2-J-04..08, 10)
    mech = {}
    for lab, vm in (("set", 0.7), ("reset", -1.0)):
        ev = jart.evaluate(-vm, jart.N_of_x(x2001), use_expm1=UE, oor=OOR)
        E = np.abs(ev.gamma * math.pi * jart.DWA / (jart.ZVO * jart.A_HOP))        # E from the raw gamma
        r_ = rate(vm, x2001)
        r_l = rate(vm, x2001, True)
        mech[lab] = dict(v=vm, ev=ev, E=E, T=np.asarray(ev.T, float), rate=r_, rate_lit=r_l)
    common.save_npz(common.ARRAYS / "jphys_mechanism.npz", x=x2001,
                    mechanism_0_field_Vm=mech["set"]["E"], mechanism_1_field_Vm=mech["reset"]["E"],
                    mechanism_0_temperature_K=mech["set"]["T"], mechanism_1_temperature_K=mech["reset"]["T"],
                    mechanism_0_rate=mech["set"]["rate"], mechanism_1_rate=mech["reset"]["rate"],
                    mechanism_0_rate_literal=mech["set"]["rate_lit"], mechanism_1_rate_literal=mech["reset"]["rate_lit"])
    arrays_written.append("arrays/jphys_mechanism.npz")

    # J-04: field and temperature at +0.7 V
    E, T = mech["set"]["E"], mech["set"]["T"]
    kE = int(np.argmax(E))
    dE_after = np.diff(E[kE:])
    dT = np.diff(T)
    sgn = np.sign(dT)
    nz = sgn[sgn != 0]
    n_sc_T = int(np.sum(nz[:-1] != nz[1:]))
    pkT = peaks.find_peak(lambda x: np.asarray(jart.evaluate(-0.7, jart.N_of_x(x), use_expm1=UE, oor=OOR).T),
                          lambda x: float(jart.evaluate(-0.7, float(jart.N_of_x(x)), use_expm1=UE, oor=OOR).T),
                          lambda x: mpref.dT_dx_mp(0.7, x), 0.0, 1.0, PEAK_GRID)
    with mp.workdps(50):
        Tpk_mp = float(mpref.T_x_mp(0.7, pkT["x_peak"]))
    claims["S2-J-04"] = C(
        ROW, quantity="+0.7 V: (i) |E| max at x_E <= 0.11, strictly decreasing for x > x_E; (ii) dT/dx one sign "
                      "change + to -, T_max in [1680,1695] K at x in [0.54,0.56]; (iii) T(0) > 293 K",
        value=dict(predicate=bool(x2001[kE] <= 0.11 and np.all(dE_after < 0) and n_sc_T == 1 and nz[0] > 0
                                  and 1680 <= pkT["value_peak"] <= 1695 and 0.54 <= pkT["x_peak"] <= 0.56
                                  and T[0] > 293),
                   x_E=float(x2001[kE]), E_max_Vpm=float(E[kE]), fraction_after_x_E=float(1 - x2001[kE]),
                   E_strictly_decreasing_after_x_E=bool(np.all(dE_after < 0)),
                   n_sign_changes_dTdx_on_2001=n_sc_T, first_sign_dTdx=int(nz[0]),
                   T_max_K=pkT["value_peak"], x_T_max=pkT["x_peak"], T_at_x0_K=float(T[0])),
        units="V/m, K", other="evaluate on 2001 states; T peak by golden section + Chandrupatla on 50-digit dT/dx",
        supporting=dict(T_peak=pkT, T_max_mp50_at_x_peak=Tpk_mp, grid_T_max_K=float(T.max()),
                        grid_x_T_max=float(x2001[int(np.argmax(T))]),
                        n_nondecreasing_E_steps_after_x_E=int(np.sum(dE_after >= 0))),
        arrays=["arrays/jphys_mechanism.npz"], notes="quasi-static algebraic temperature")
    bands.append(common.band_record("S2-J mechanism SET +0.7 V", 0.7, 0.7))
    bands.append(common.band_record("S2-J mechanism RESET -1.0 V", -1.0, -1.0))

    # J-05 / J-06: rate peaks
    pk = {}
    for lab, vm in (("set", 0.7), ("reset", -1.0)):
        fv = lambda x, vm=vm: np.abs(rate(vm, x))  # noqa: E731
        pk[lab] = peaks.find_peak(fv, lambda x, fv=fv: float(fv(x)), lambda x, vm=vm: mpref.dlog_rate_dx_mp(vm, x),
                                  0.0, 1.0, PEAK_GRID)
        with mp.workdps(50):
            pk[lab]["value_peak_mp50"] = float(abs(mpref.rate_x_mp(vm, pk[lab]["x_peak"])))
        pk[lab]["value_peak_literal"] = float(abs(rate(vm, pk[lab]["x_peak"], True)))
        r2001 = np.abs(mech[lab]["rate"])
        kk = int(np.argmax(r2001[1:-1])) + 1
        pk[lab]["n_local_max_2001_interior"] = int(peaks.local_maxima(r2001[1:-1]).size + 0)
        tail = np.diff(r2001[kk:])
        pk[lab]["n_nondecreasing_steps_after_peak_2001"] = int(np.sum(tail >= 0))
        pk[lab]["grid2001_peak_x"] = float(x2001[kk])
    lmS = pk["set"]["grid"]["n_local_maxima"]
    claims["S2-J-05"] = C(
        ROW, quantity="SET +0.7 V: interior maximum of x_dot: location and value; single local max; decreasing after",
        value=dict(x_peak=pk["set"]["x_peak"], rate_peak_per_s=pk["set"]["value_peak"],
                   predicate_single_local_max_and_decreasing=bool(
                       lmS == 1 and pk["set"]["n_local_max_2001_interior"] == 1
                       and pk["set"]["n_nondecreasing_steps_after_peak_2001"] == 0)),
        units="-, 1/s", root="Chandrupatla on the 50-digit d ln f/dx (bracket from a 20001-point grid)",
        other="golden section (xtol 1e-12) as the float64 search; peaks.find_peak",
        supporting=pk["set"], arrays=["arrays/jphys_mechanism.npz"], notes="validity: +0.7 V in the SET band")
    lmR = pk["reset"]["grid"]["n_local_maxima"]
    # T peak at -1 V
    pkTR = peaks.find_peak(lambda x: np.asarray(jart.evaluate(1.0, jart.N_of_x(x), use_expm1=UE, oor=OOR).T),
                           lambda x: float(jart.evaluate(1.0, float(jart.N_of_x(x)), use_expm1=UE, oor=OOR).T),
                           lambda x: mpref.dT_dx_mp(-1.0, x), 0.0, 1.0, PEAK_GRID)
    TR = mech["reset"]["T"]
    sR = np.sign(np.diff(TR))
    sR = sR[sR != 0]
    claims["S2-J-06"] = C(
        ROW, quantity="RESET -1.0 V: interior maximum of |x_dot| (location, value); single local max; T(x) rises then "
                      "falls (peak x and T)",
        value=dict(x_peak=pk["reset"]["x_peak"], abs_rate_peak_per_s=pk["reset"]["value_peak"],
                   predicate_single_interior_max=bool(lmR == 1 and pk["reset"]["n_local_max_2001_interior"] == 1),
                   T_rises_then_falls=bool(int(np.sum(sR[:-1] != sR[1:])) == 1 and sR[0] > 0),
                   T_peak_x=pkTR["x_peak"], T_peak_K=pkTR["value_peak"]),
        units="-, 1/s, K", root="Chandrupatla on the 50-digit d ln|f|/dx and dT/dx",
        other="golden section + mp-derivative refinement (peaks.find_peak)",
        supporting=dict(rate_peak=pk["reset"], T_peak=pkTR), arrays=["arrays/jphys_mechanism.npz"],
        notes="validity: |v| = 1.0 V in the RESET band")

    # J-07: I(0.7,x) increasing on 601 states
    I07 = i_m(0.7, x601)
    dI = np.diff(I07)
    _, ix = deriv.port_slopes(np.full_like(x601, 0.7), x601)
    claims["S2-J-07"] = C(
        ROW, quantity="I(0.7,x) strictly increasing on 601 states AND the SET rate has an interior maximum",
        value=dict(predicate=bool(np.all(dI > 0) and np.all(ix > 0) and lmS == 1), min_dI_601_A=float(dI.min()),
                   min_analytic_dI_dx_A=float(ix.min()), rate_interior_max_x=pk["set"]["x_peak"]),
        units="A", other="jart.i_m on 601 states; analytic di/dx (deriv.port_slopes)",
        supporting=dict(I_range_A=[float(I07.min()), float(I07.max())]))

    # J-08: arrays + mp check
    worst = dict(E=0.0, T=0.0, f=0.0)
    for lab in ("set", "reset"):
        vm = mech[lab]["v"]
        for j in range(1, 2000, 20):
            xj = float(x2001[j])
            with mp.workdps(50):
                e_mp = mpref._ev_x(vm, xj)
                E_mp = abs(float(e_mp["gamma"])) * math.pi * jart.DWA / (jart.ZVO * jart.A_HOP)
                f_mp = float(e_mp["dNdt_raw"] / (mpref._N_x(xj) * mpref._LN))
            worst["E"] = max(worst["E"], abs(mech[lab]["E"][j] - E_mp) / E_mp)
            worst["T"] = max(worst["T"], abs(mech[lab]["T"][j] - float(e_mp["T"])))
            if mech[lab]["rate"][j] != 0:
                worst["f"] = max(worst["f"], abs(mech[lab]["rate"][j] - f_mp) / abs(f_mp))
    lit_mech = max(_maxrel(mech[k]["rate"], mech[k]["rate_lit"]) for k in mech)
    claims["S2-J-08"] = C(
        ROW, quantity="mechanism arrays |E|, T, f on 2001 states at +0.7 V and -1.0 V (rate panel without end samples)",
        value=dict(set=dict(absE_range=[float(mech["set"]["E"].min()), float(mech["set"]["E"].max())],
                            T_range=[float(mech["set"]["T"].min()), float(mech["set"]["T"].max())],
                            rate_interior_range=[float(mech["set"]["rate"][1:-1].min()),
                                                 float(mech["set"]["rate"][1:-1].max())]),
                   reset=dict(absE_range=[float(mech["reset"]["E"].min()), float(mech["reset"]["E"].max())],
                              T_range=[float(mech["reset"]["T"].min()), float(mech["reset"]["T"].max())],
                              abs_rate_interior_range=[float(np.abs(mech["reset"]["rate"][1:-1]).min()),
                                                       float(np.abs(mech["reset"]["rate"][1:-1]).max())])),
        units="V/m, K, 1/s", other="jart.evaluate / jart.f on linspace(0,1,2001); E = |gamma| pi W_a/(z a)",
        supporting=dict(max_rel_E_vs_mp50=worst["E"], max_abs_T_vs_mp50_K=worst["T"], max_rel_f_vs_mp50=worst["f"],
                        n_mp_points=2 * len(range(1, 2000, 20)), max_rel_rate_expm1_vs_literal=lit_mech),
        arrays=["arrays/jphys_mechanism.npz"])
    checks["mechanism_mp50"] = dict(worst, max_rel_rate_expm1_vs_literal=lit_mech)

    # J-09: I-V at five states
    states5 = [0.0, 0.25, 0.5, 0.75, 1.0]
    iv = np.array([i_m(v761, s) for s in states5])
    iv_l = np.array([i_m(v761, s, True) for s in states5])
    k07 = int(np.argmin(np.abs(v761 - 0.7)))
    k12 = int(np.argmin(np.abs(v761 + 1.2)))
    claims["S2-J-09"] = C(
        ROW, quantity="i_m(v_m) at x in {0,0.25,0.5,0.75,1} on 761 voltages: i(0,x)=0 exactly; v i >= 0; |i| increasing "
                      "with x at v=0.7 and v=-1.2",
        value=dict(predicate=bool(np.all(iv[:, zinfo["zero_index"]] == 0) and np.all(v761 * iv >= 0)
                                  and np.all(np.diff(np.abs(iv[:, k07])) > 0) and np.all(np.diff(np.abs(iv[:, k12])) > 0)),
                   i_at_v0=[float(a) for a in iv[:, zinfo["zero_index"]]], min_v_times_i=float(np.min(v761 * iv)),
                   abs_i_at_0p7_A=[float(a) for a in np.abs(iv[:, k07])],
                   abs_i_at_m1p2_A=[float(a) for a in np.abs(iv[:, k12])]),
        units="A", supporting=dict(zero_entry=zinfo, max_rel_expm1_vs_literal=_maxrel(iv, iv_l, iv != 0),
                                   panel_ylim_check_mA=[float(iv.min() * 1e3), float(iv.max() * 1e3)]),
        arrays=["fig/FIG-S2-PHYS/panel_b_iv.npz"])
    common.save_npz(fig / "panel_b_iv.npz", voltage_V=v761, states=np.array(states5), current_A=iv,
                    current_A_literal=iv_l)
    common.save_npz(fig / "panel_c_field.npz", x=x2001, absE_set_0p7V_Vpm=mech["set"]["E"],
                    absE_reset_m1p0V_Vpm=mech["reset"]["E"], peak_x_set=pk["set"]["x_peak"],
                    peak_x_reset=pk["reset"]["x_peak"])
    common.save_npz(fig / "panel_d_temperature.npz", x=x2001, T_set_0p7V_K=mech["set"]["T"],
                    T_reset_m1p0V_K=mech["reset"]["T"], T0_K=jart.T0)
    common.save_npz(fig / "panel_e_rate.npz", x_interior=x2001[1:-1], abs_rate_set_0p7V_per_s=np.abs(mech["set"]["rate"][1:-1]),
                    abs_rate_reset_m1p0V_per_s=np.abs(mech["reset"]["rate"][1:-1]),
                    peak_set=np.array([pk["set"]["x_peak"], pk["set"]["value_peak"]]),
                    peak_reset=np.array([pk["reset"]["x_peak"], pk["reset"]["value_peak"]]))

    # J-10: interpolated |E|, T at the peak state vs direct
    j10 = {}
    for lab, vm in (("set", 0.7), ("reset", -1.0)):
        xp = pk[lab]["x_peak"]
        evp = jart.evaluate(-vm, float(jart.N_of_x(xp)), use_expm1=UE, oor=OOR)
        Ed = abs(float(evp.gamma)) * math.pi * jart.DWA / (jart.ZVO * jart.A_HOP)
        Ei = float(np.interp(xp, x2001, mech[lab]["E"]))
        Td = float(evp.T)
        Ti = float(np.interp(xp, x2001, mech[lab]["T"]))
        j10[lab] = dict(x_peak=xp, E_direct=Ed, E_interp=Ei, E_rel=abs(Ei - Ed) / Ed, T_direct=Td, T_interp=Ti,
                        T_rel=abs(Ti - Td) / Td, rate_at_peak=pk[lab]["value_peak"])
    claims["S2-J-10"] = C(ROW, quantity="peak markers: |E| and T linearly interpolated on the 2001 grid at the peak "
                                        "state vs direct evaluation",
                          value=dict(set=j10["set"], reset=j10["reset"],
                                     max_rel_interp_vs_direct=max(j10[k][q] for k in j10 for q in ("E_rel", "T_rel"))),
                          units="V/m, K", other="np.interp on the 2001 grid vs jart.evaluate at the refined peak")

    # J-12: weak-bias rates
    pts = {}
    for vv in (0.1, -0.1):
        for xx in (0.1, 0.5, 0.9):
            pts[f"f({vv},{xx})"] = float(rate(vv, xx))
    pts["f(0.3,0.5)"] = float(rate(0.3, 0.5))
    vg520, vg440 = float(v761[520]), float(v761[440])
    grid_pts = {f"f(v761[520]={vg520!r},{xx})": float(rate(vg520, xx)) for xx in (0.1, 0.5, 0.9)}
    grid_pts.update({f"f(v761[440]={vg440!r},{xx})": float(rate(vg440, xx)) for xx in (0.1, 0.5, 0.9)})
    mp12 = {}
    for vv in (0.1, -0.1):
        for xx in (0.1, 0.5, 0.9):
            mp12[f"f({vv},{xx})"] = float(mpref.rate_x_mp(vv, xx))
    mp12["f(0.3,0.5)"] = float(mpref.rate_x_mp(0.3, 0.5))
    xin = x2001[1:-1]
    fp, fn = rate(0.05, xin), rate(-0.05, xin)
    pred12 = bool(np.all(fp > 0) and np.all(fn < 0) and np.all(np.isfinite(fp)) and np.all(np.isfinite(fn)))
    slices = {f"fv_{k}": rate(v761, s) for k, s in enumerate((0.1, 0.5, 0.9))}
    slices_l = {f"fv_{k}_literal": rate(v761, s, True) for k, s in enumerate((0.1, 0.5, 0.9))}
    common.save_npz(common.ARRAYS / "jphys_rate_slices.npz", voltage=v761, slice_states=np.array([0.1, 0.5, 0.9]),
                    **slices, **slices_l)
    arrays_written.append("arrays/jphys_rate_slices.npz")
    claims["S2-J-12"] = C(
        ROW, quantity="weak-bias rates f(+-0.1 V; x=0.1/0.5/0.9), f(+0.3 V; 0.5); 1 us exposure at +0.1 V, x=0.1; "
                      "sign predicate at |v|=0.05 V on interior states",
        value=dict(rates_per_s=pts, delta_x_1us_at_0p1V_x0p1=pts["f(0.1,0.1)"] * 1e-6, predicate_sign_at_0p05V=pred12),
        units="1/s", other="jart.f (A01 flags); mp50 reference; grid voltages of the 761 map also reported",
        supporting=dict(rates_mp50=mp12, rel_vs_mp50={k: abs(pts[k] - mp12[k]) / abs(mp12[k]) for k in mp12},
                        rates_at_761_grid_voltages=grid_pts,
                        rates_literal_form={k: float(rate(float(k[2:-1].split(",")[0]), float(k[2:-1].split(",")[1]), True))
                                            for k in pts},
                        min_f_0p05V=float(fp.min()), max_f_m0p05V=float(fn.max()), n_interior_states=int(xin.size)),
        arrays=["arrays/jphys_rate_slices.npz"], notes="validity: below the fitted bands (|v_m| < 0.6 V), extrapolated")
    bands.append(common.band_record("S2-J-12 weak bias +-0.1/0.05/0.3 V", -0.1, 0.3))

    out = dict(row=ROW, claims=claims, self_checks=checks, validity_bands=bands, wall_s=time.perf_counter() - t_row,
               arrays=arrays_written, a01=common.a01_record())
    common.write_json(common.PARTIAL / f"claims_{ROW}.json", out)
    print(f"{ROW}: {len(claims)} claims, {out['wall_s']:.1f} s")


if __name__ == "__main__":
    main()
