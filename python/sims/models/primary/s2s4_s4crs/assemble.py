"""Assemble the outputs of unit s4crs (primary lineage) from the checkpointed parts.

Writes, in data/s2s4/s4crs/primary/: claims_values.json, arrays/, fig/FIG-S4-CRSW/, fig/FIG-S4-CRSR/,
fig/TAB-S4-CRS/, metadata.json, validity_bands.json, self_checks.json.  Raw quantities only, no verdicts.
"""
from __future__ import annotations

import csv
import json
import math
import platform
import shutil
import sys
from pathlib import Path

import mpmath
import numpy as np
import scipy

from .common import (jart, OUT_DIR, PARTS_DIR, ARRAYS_DIR, FIG_DIR, LOG_DIR, PKG_DIR, GATE_FILES, ROOT, dump_json,
                     load_json, sha256_file, arithmetic_record, decode_state, in_on_box, BIT0, BIT1, ON_STATE,
                     SET_BAND, RESET_BAND, LEVELS, USE_EXPM1, OOR)
from .run_s4crs import _pfile, WRITES, PROD, load_dense
from . import analysis

ROWS = {
    "S4-R-CRSMOD": ["S4-A01", "S4-A02", "S4-A03", "S4-A04", "S4-A05", "S4-A06", "S4-A07"],
    "S4-R-CRSWRITE": ["S4-B01", "S4-B02", "S4-B03", "S4-B04", "S4-B05", "S4-B06", "S4-B07", "S4-B08", "S4-B09",
                      "S4-B10", "S4-B11", "S4-B12", "S4-B13", "S4-B14", "S4-B15", "S4-M03", "S4-M09", "S4-M10"],
    "S4-R-CRSREAD": ["S4-C01", "S4-C02", "S4-C03", "S4-C04", "S4-C05", "S4-C06", "S4-C07", "S4-C08"],
    "S4-R-CRSTAB": ["S4-M18"] + [f"S4-T{k:02d}" for k in range(1, 20)],
    "S4-R-METH": ["S4-M01", "S4-M02", "S4-M11", "S4-M15", "S4-M17"],
}
TABLE_ROWS = ["W+0", "W+1", "W-0", "W-1", "PW+0", "PW+1", "PW-0", "PW-1", "IW0", "IW1", "IWON", "AI0", "AI1",
              "DW0", "DW1", "RS0", "RS1", "FW0", "FW1"]
IMPLY_NOTE = dict(status="not_computed", reason="IMPLY side owned by unit s4imp")

M_STATIC = dict(integrator="none", root="safeguarded Newton with analytic dI/dv (bisection safeguard, adjacent-double "
                                         "collapse), node.py", quadrature="none", other="IM-STATIC; A01 expm1 + legacy_zero")
M_CRS = dict(integrator="scipy.integrate.BDF stepper (NDF/BDF orders 1-5): s = ln t from first-order start t0 = 1e-18 s "
                        "to 1 ns, then local physical time re-zeroed at every event-located restart (rapid-mask "
                        "boundaries); rtol 1e-12, atol 1e-17",
             root="node: safeguarded Newton (analytic dI/dv); events: Ridders on the step dense interpolant",
             quadrature="none", other="IM-CRS; events detected on accepted states; A01 expm1 + legacy_zero")
M_READ = dict(integrator="DOP853 (explicit RK 8(5,3)) in physical time on the increment d = x - x(0), rtol 1e-12, "
                         "atol 1e-30; cross-check BDF in ln t on the increment",
              root="node: safeguarded Newton (analytic dI/dv) at every evaluation", quadrature="none",
              other="IM-READ coupled-pair weak read; A01 expm1 + legacy_zero")
M_MP = dict(integrator="none", root="mpmath Ridders (50 digits) on the gate-passed node_residual_mp", quadrature="none",
            other="A01.2 extended-precision route")
M_LOGIC = dict(integrator="none", root="none", quadrature="none", other="definitional / protocol logic")


def P(name, tag=None):
    return load_json(_pfile(name, tag))


def has(name, tag=None):
    return _pfile(name, tag).exists()


def C(row, quantity, value, *, units="", precision="float64", method=None, supporting=None, arrays=None, notes="",
      status="computed"):
    return dict(row=row, status=status, quantity=quantity, value=value, units=units, precision=precision,
                method=method or M_STATIC, supporting=supporting or {}, arrays=arrays or [], notes=notes)


def seg_rows():
    """Per table code: the record needed for the 19 rows."""
    rows = {}
    for nm in ("W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0"):
        rows[nm] = dict(kind="segment", rec=P(nm))
    for grp in ("IW", "PW", "DW", "FW"):
        for nm, r in P(grp)["reads"].items():
            rows[nm] = dict(kind="read", rec=r)
    rows["RS1"] = dict(kind="hold", rec=P("RS1"))
    return rows


def table_row(code, item) -> dict:
    """One row of TAB-S4-CRS: ranges [V], peak raw T [K], shortest fixed-bin transit [ns], observed 10-90 [ns]."""
    k = item["kind"]
    r = item["rec"]
    if k == "segment":
        s = r["summary"]
        def sb(conv):
            out = {}
            for d in "AB":
                b = s[conv][d]["shortest"]
                out[d] = None if b is None else dict(bin=b["bin"], ns=b["transit_s"] * 1e9)
            return out
        o1090 = {d: (None if s["observed_10_90"][d]["value_s"] is None else s["observed_10_90"][d]["value_s"] * 1e9)
                 for d in "AB"}
        return dict(code=code, A_range_V=s["voltage_range_V"]["A"], B_range_V=s["voltage_range_V"]["B"],
                    A_peak_T_K=s["peak_T_K"]["A"]["value"], B_peak_T_K=s["peak_T_K"]["B"]["value"],
                    A_peak_T_time_s=s["peak_T_K"]["A"]["t"], B_peak_T_time_s=s["peak_T_K"]["B"]["t"],
                    shortest_bin_with_start_convention=sb("bins_with_start_convention"),
                    shortest_bin_event_only=sb("bins_event_only"),
                    shortest_bin_near_start_convention=sb("bins_with_near_start_convention"),
                    start_state=s["x0"],
                    A_fixed_bin_ns=(sb("bins_with_start_convention")["A"] or {}).get("ns"),
                    B_fixed_bin_ns=(sb("bins_with_start_convention")["B"] or {}).get("ns"),
                    A_observed_10_90_ns=o1090["A"], B_observed_10_90_ns=o1090["B"],
                    state_change=[s["x_end"][0] - s["x0"][0], s["x_end"][1] - s["x0"][1]],
                    na_pattern=dict(A_bin=sb("bins_with_start_convention")["A"] is None,
                                    B_bin=sb("bins_with_start_convention")["B"] is None,
                                    A_1090=o1090["A"] is None, B_1090=o1090["B"] is None),
                    method="IM-CRS trajectory; extrema refined on the dense output; transits from located events")
    if k == "read":
        ch = r["increment"]
        return dict(code=code, A_range_V=r["voltage_range_V"]["A"], B_range_V=r["voltage_range_V"]["B"],
                    A_peak_T_K=r["peak_T_K"]["A"], B_peak_T_K=r["peak_T_K"]["B"], A_fixed_bin_ns=None,
                    B_fixed_bin_ns=None, A_observed_10_90_ns=None, B_observed_10_90_ns=None, state_change=ch,
                    na_pattern=dict(A_bin=True, B_bin=True, A_1090=abs(ch[0]) < 1e-8, B_1090=abs(ch[1]) < 1e-8),
                    method="IM-READ weak read (quasi-static: start/end static evaluation); no level crossed; "
                           "|change| < 1e-8 so 10-90 N/A")
    # hold
    return dict(code=code, A_range_V=r["voltage_range_V"]["A"], B_range_V=r["voltage_range_V"]["B"],
                A_peak_T_K=r["peak_T_K"]["A"], B_peak_T_K=r["peak_T_K"]["B"], A_fixed_bin_ns=None, B_fixed_bin_ns=None,
                A_observed_10_90_ns=None, B_observed_10_90_ns=None,
                state_change=[r["x_end"][0] - r["start_state"][0], r["x_end"][1] - r["start_state"][1]],
                na_pattern=dict(A_bin=True, B_bin=True, A_1090=True, B_1090=True),
                method="zero-input hold U = 0 (identity; w = 0, voltages exactly 0, T = T0)")


def _in_intervals(t, ivs):
    m = np.zeros(t.size, bool)
    for a, b in ivs:
        m |= (t >= a) & (t <= b)
    return m


def _swap_compare(direct: str, mirror: str) -> dict:
    """Compare a direct -2 V integration with the swapped +2 V trajectory at EQUAL TIMES (EQ-CRS-6, R9).

    The mirror trajectory is evaluated by its own dense output (pickled SegmentDense) at the accepted and dense times
    of the direct run; pathwise differences are reported on the samples outside both runs' rapid masks; event times
    (located crossings) are the binding comparison at steep edges (T5)."""
    zd = np.load(_pfile(direct, None, "npz"))
    rd, rm = P(direct), P(mirror)
    dm = load_dense(mirror)
    td = np.unique(np.concatenate([zd["t"], zd["t_dense"]]))
    yd = load_dense(direct)(td)
    ym = dm(td)
    rapid = (_in_intervals(td, rd["summary"]["rapid_intervals"]["pair_union"]) |
             _in_intervals(td, rm["summary"]["rapid_intervals"]["pair_union"]))
    nr = ~rapid
    dA = np.abs(yd[0] - ym[1])               # A of the direct run <-> B of the mirror run
    dB = np.abs(yd[1] - ym[0])
    ed = analysis.electrical_many(rd["integration"]["U"], yd)
    em = analysis.electrical_many(rm["integration"]["U"], ym)
    isum = np.abs(ed["i_cell"] + em["i_cell"])
    wdiff = np.abs(ed["w"] - (em["w"] - rm["integration"]["U"]))
    ev = {}
    for dev in "AB":
        mdev = "B" if dev == "A" else "A"
        for lev in LEVELS:
            cd = rd["integration"]["crossings"][f"{dev}@{lev:.6g}"]["t"]
            cm = rm["integration"]["crossings"][f"{mdev}@{lev:.6g}"]["t"]
            if cd and cm:
                ev[f"{dev}@{lev:.1f} vs mirror {mdev}@{lev:.1f}"] = dict(t_direct=cd[0], t_mirror=cm[0],
                                                                        rel=abs(cd[0] - cm[0]) / cm[0])
    end_d = rd["summary"]["x_end"]
    end_m = rm["summary"]["x_end"]
    return dict(direct=direct, mirror=mirror, n_compared=int(td.size), n_non_rapid=int(nr.sum()),
                max_abs_state_diff_non_rapid=float(max(dA[nr].max(), dB[nr].max())),
                max_abs_state_diff_all=float(max(dA.max(), dB.max())),
                max_abs_current_sum_non_rapid_A=float(isum[nr].max()),
                max_rel_current_sum_non_rapid=float(np.max(isum[nr] / np.abs(em["i_cell"][nr]))),
                max_abs_w_identity_non_rapid_V=float(wdiff[nr].max()),
                endpoint_direct=end_d, endpoint_mirror_swapped=[end_m[1], end_m[0]],
                endpoint_abs_diff=[abs(end_d[0] - end_m[1]), abs(end_d[1] - end_m[0])],
                event_times=ev, max_event_rel=(max(e["rel"] for e in ev.values()) if ev else None),
                note="mirror evaluated by its own dense output at the direct run's accepted + dense times; "
                     "non-rapid = outside both runs' rapid masks (tau_loc >= 1 ns)")


def build_claims() -> dict:
    st = P("statics")
    sc = P("scans")
    W = {k: P(k) for k in WRITES}
    AI = {b: P(f"AI{b}") for b in (0, 1)}
    RS0 = P("RS0")
    RS1 = P("RS1")
    IW, PW, DW, FW = (P(g)["reads"] for g in ("IW", "PW", "DW", "FW"))
    holds = P("holds")
    claims = {}
    # ======================= S4-R-CRSMOD =======================
    row = "S4-R-CRSMOD"
    a01 = st["A01"]
    claims["S4-A01"] = C(row, "max |v_A-(U-w)| and max |v_B+w| from the schematic node potentials, and KCL closure, "
                              "over random (U, x_A, x_B)",
                         dict(max_abs_vA_minus_U_minus_w_V=max(v["max_abs_vA_minus_U_minus_w"] for v in a01.values()),
                              max_abs_vB_plus_w_V=max(v["max_abs_vB_plus_w"] for v in a01.values()),
                              max_abs_g_A=max(v["max_abs_g_A"] for v in a01.values()),
                              n_random_states=sum(v["n"] for v in a01.values())),
                         units="V, A", supporting=a01,
                         notes="U in {+2,-2,+0.1,-0.1,+1.2} V, 10^4 uniform random (x_A,x_B) each; v_j = V(OE_j) - "
                               "V(AE_j) with OE_A = U, OE_B = 0, AE_A = AE_B = w")
    scan = sc["sign_scans"]
    max_g_traj = max(max(v.get("max_abs_kcl_accepted_A", 0.0), v.get("max_abs_kcl_dense_A", 0.0),
                         v.get("max_abs_kcl_rhs_A", 0.0), v.get("max_abs_kcl_A", 0.0)) for v in scan.values())
    n_states = sum(v["n_states"] for v in scan.values())
    n_one = sum(v["n_exactly_one"] for v in scan.values())
    claims["S4-A02"] = C(row, "max |g_CRS(w)| over all verifier CRS trajectory states, and number of sign changes of g "
                              "on [min(0,U),max(0,U)] (2001-point scan) at every accepted state",
                         dict(max_abs_g_A=max_g_traj, n_states_scanned=n_states, n_with_exactly_one_sign_change=n_one,
                              all_exactly_one=bool(n_one == n_states)),
                         units="A", supporting=scan, method=dict(M_STATIC, other="Newton root per state; 2001-point "
                                                                                 "uniform scan of g; residual is the "
                                                                                 "gate-passed law"),
                         notes="max |g| includes accepted samples, dense samples and every RHS evaluation of the ODE "
                               "solves; scans on every accepted state of W+0, W+1, W-0, W-1, AI0, AI1, RS0 and the start/end "
                               "states of every weak read")
    claims["S4-A03"] = C(row, "i_cell = I(U-w,x_A) and I(-w,x_B) at the listed states and sources; their sum",
                         st["A03"], units="A", supporting=dict(mp40_route="each case also in 50 digits"),
                         notes="list order: U=0.1 at (0.1,0.8),(0.8,0.1),(0.8,0.8),(0.1,0.1); U=1.2 and U=2 at (0.1,0.8)")
    a04 = st["A04"]
    claims["S4-A04"] = C(row, "joint rate (dx_A/dt, dx_B/dt) at (0.1,0.8), U=2 V, and the 91x91 crs_field grid",
                         dict(fA_per_s=a04["point"]["fA_per_s"], fB_per_s=a04["point"]["fB_per_s"],
                              grid_fA_min=a04["grid"]["fA_min"], grid_fA_max=a04["grid"]["fA_max"],
                              grid_fB_min=a04["grid"]["fB_min"], grid_fB_max=a04["grid"]["fB_max"]),
                         units="1/s", supporting=a04, arrays=["arrays/crs_field_U2.npz"])
    claims["S4-A05"] = C(row, "number of dynamic states of the CRS model", 2, units="-", status="non_numeric",
                         method=M_LOGIC, supporting=dict(states=["x_A", "x_B"], node="algebraic (Newton solve per "
                                                         "RHS evaluation)", node_capacitance=False),
                         notes="structural: the implemented ODE has exactly 2 states; no capacitor, no third state")
    a06 = st["A06"]
    claims["S4-A06"] = C(row, "minimum of the analytic dI/dv over v in [-2,2] V x x in [0,1] (>= 801 x 201 grid), "
                              "positivity, and positivity on the voltage excursions of the CRS",
                         dict(min_dIdv_S=a06["801x201"]["min_S"], argmin_v_V=a06["801x201"]["argmin_v"],
                              argmin_x=a06["801x201"]["argmin_x"], all_positive=a06["801x201"]["all_positive"],
                              min_dIdv_fine_1601x401_S=a06["1601x401"]["min_S"],
                              fine_argmin=[a06["1601x401"]["argmin_v"], a06["1601x401"]["argmin_x"]],
                              refined_min_at_v2_S=a06["refined_min_at_v2"]["min_S"],
                              refined_argmin_x_at_v2=a06["refined_min_at_v2"]["x"],
                              excursions=sc["A06_excursions"]),
                         units="S", supporting=a06,
                         method=dict(M_STATIC, other="analytic dI/dv of (C1)-(C3) (devlaw.native_dIdV), checked against "
                                                     "50-digit mpmath.diff (A02.1)"),
                         notes="dg/dw = -(I_v,A + I_v,B) < 0 follows wherever both are positive; at v = 0 both one-sided "
                               "derivatives are reported (the law switches branch there)")
    sA = W["W+0"]["summary"]["signs"]
    sB = W["W+1"]["summary"]["signs"]
    claims["S4-A07"] = C(row, "for U=+2 V: min v_A, max v_B, range of w along both +2 V writes (accepted + dense "
                              "states) and over the 91x91 grid",
                         dict(trajectory_min_vA_V=min(sA["min_vA"], sB["min_vA"]), trajectory_max_vB_V=max(sA["max_vB"], sB["max_vB"]),
                              trajectory_min_w_V=min(sA["min_w"], sB["min_w"]), trajectory_max_w_V=max(sA["max_w"], sB["max_w"]),
                              grid_min_vA_V=st["A07_grid"]["min_vA"], grid_max_vB_V=st["A07_grid"]["max_vB"],
                              predicate_0_lt_w_lt_U_vA_pos_vB_neg=bool(min(sA["min_vA"], sB["min_vA"]) > 0 and
                                                                        max(sA["max_vB"], sB["max_vB"]) < 0 and
                                                                        min(sA["min_w"], sB["min_w"]) > 0 and
                                                                        max(sA["max_w"], sB["max_w"]) < 2.0 and
                                                                        st["A07_grid"]["all_strict"]),
                              ranges=dict(W_plus_0=W["W+0"]["summary"]["voltage_range_V"],
                                          W_plus_1=W["W+1"]["summary"]["voltage_range_V"])),
                         units="V", supporting=dict(W_plus_0=sA, W_plus_1=sB, grid=st["A07_grid"]), method=M_CRS)
    # ======================= S4-R-CRSWRITE =======================
    row = "S4-R-CRSWRITE"
    b01 = st["B01"]
    claims["S4-B01"] = C(row, "CRS state decoder truth table and prepared-pair decoding",
                         dict(prepared_bit0_decodes=b01["examples"]["(0.1, 0.8)"], prepared_bit1_decodes=b01["examples"]["(0.8, 0.1)"],
                              examples=b01["examples"],
                              grid_counts={k: dict(n_bit1=v["n_bit1"], n_bit0=v["n_bit0"], n_none=v["n_none"])
                                           for k, v in b01.items() if isinstance(v, dict) and "n_bit1" in v}),
                         units="-", method=M_LOGIC, supporting=b01,
                         notes="the 10x10 grid of the pass rule is hidden; three candidate grids are tabulated")
    def pw(k):
        return PW[f"PW{k[1:]}"]
    bits = {k: pw(k)["decoded_bit"] for k in WRITES}
    claims["S4-B02"] = C(row, "decoded bits after the four 100 us writes and the coupled-pair weak read, order "
                              "(+2,b0),(+2,b1),(-2,b0),(-2,b1)", [bits["W+0"], bits["W+1"], bits["W-0"], bits["W-1"]],
                         units="bit", method=M_CRS,
                         supporting=dict(post_read_states={k: pw(k)["x_end"] for k in WRITES},
                                         note_W_minus_1="(-2 V, bit 1) integrated directly (R9), not by exchange"))
    claims["S4-B03"] = C(row, "end-of-write states, post-read states and post-read currents i_cell(0.1 V) of the four writes",
                         {k: dict(end_of_write_state=W[k]["summary"]["x_end"], post_read_state=pw(k)["x_end"],
                                  post_read_current_A=pw(k)["i_cell_end_A"], decoded_bit=pw(k)["decoded_bit"],
                                  in_region=bool(pw(k)["decoded_bit"] is not None)) for k in WRITES},
                         units="-, A", method=M_CRS, supporting=dict(read_increments={k: pw(k)["increment"] for k in WRITES}))
    s0 = W["W+0"]["summary"]
    claims["S4-B04"] = C(row, "peak |device voltage| during the +2 V bit-0 write: max v_A and min v_B",
                         dict(max_vA_V=s0["extrema"]["max_vA"]["value"], t_max_vA_s=s0["extrema"]["max_vA"]["t"],
                              min_vB_V=s0["extrema"]["min_vB"]["value"], t_min_vB_s=s0["extrema"]["min_vB"]["t"],
                              max_abs_vB_V=-s0["extrema"]["min_vB"]["value"],
                              vA_at_t0_static_V=W["W+0"]["summary"]["voltage_range_accepted_V"]["A"][1]),
                         units="V", method=M_CRS, supporting=dict(extrema=dict(max_vA=s0["extrema"]["max_vA"], min_vB=s0["extrema"]["min_vB"])))
    claims["S4-B05"] = C(row, "peak raw algebraic quasi-steady temperature of device A during the +2 V bit-0 write "
                              "(and of B)",
                         dict(peak_T_A_K=s0["peak_T_K"]["A"]["value"], t_peak_T_A_s=s0["peak_T_K"]["A"]["t"],
                              peak_T_B_K=s0["peak_T_K"]["B"]["value"], t_peak_T_B_s=s0["peak_T_K"]["B"]["t"]),
                         units="K", method=M_CRS, supporting=s0["peak_T_K"],
                         notes="raw T = I*(V-Vseries)*Rth_eff + T0 (S13, unfloored), from jart.evaluate; maximum on "
                               "the dense output refined by golden section")
    bc = s0["bins_with_start_convention"]
    be = s0["bins_event_only"]
    a_bins = sorted(bc["A"]["bins"], key=lambda b: b["transit_s"])
    claims["S4-B06"] = C(row, "first-passage bin transits of x_A (0.1..0.9) and x_B in the +2 V bit-0 write; shortest A bin",
                         dict(shortest_A_bin=bc["A"]["shortest"]["bin"], shortest_A_s=bc["A"]["shortest"]["transit_s"],
                              two_shortest_A=[dict(bin=b["bin"], s=b["transit_s"]) for b in a_bins[:2]],
                              A_bins_s={b["bin"]: b["transit_s"] for b in bc["A"]["bins"]},
                              B_bins_s={b["bin"]: b["transit_s"] for b in bc["B"]["bins"]},
                              shortest_B_s=(bc["B"]["shortest"]["transit_s"] if bc["B"]["shortest"] else None),
                              max_A_bin_up_to_0p9_s=max(b["transit_s"] for b in bc["A"]["bins"])),
                         units="s", method=M_CRS,
                         supporting=dict(first_passages=s0["first_passages"], bins_event_only=be,
                                         convention="start-on-level counts as passage at t=0 (x_A(0)=0.1, x_B(0)=0.8)"))
    sai = AI[0]["summary"]
    bai = sai["bins_with_start_convention"]["A"]
    claims["S4-B07"] = C(row, "peak raw T of A and shortest A fixed-bin transit during the 1.2 V, 1 us interrogation of bit 0",
                         dict(peak_T_A_K=sai["peak_T_K"]["A"]["value"], t_peak_T_A_s=sai["peak_T_K"]["A"]["t"],
                              shortest_A_bin=(bai["shortest"]["bin"] if bai["shortest"] else None),
                              shortest_A_s=(bai["shortest"]["transit_s"] if bai["shortest"] else None),
                              sub_nanosecond=bool(bai["shortest"] is not None and bai["shortest"]["transit_s"] < 1e-9),
                              A_bins_s={b["bin"]: b["transit_s"] for b in bai["bins"]}),
                         units="K, s", method=M_CRS,
                         supporting=dict(start_state=AI[0]["pre_read_state"], first_passages=sai["first_passages"]["A"],
                                         bins_event_only=sai["bins_event_only"]["A"]))
    z0 = np.load(_pfile("W+0", None, "npz"))
    td, wd = z0["t_dense"], (2.0 - z0["vA_dense"])
    vBd = z0["vB_dense"]
    t_exitA = W["W+0"]["integration"]["rapid_crossings"]["A"]["t"][0] if W["W+0"]["integration"]["rapid_crossings"]["A"]["t"] else None
    def mono(mask, arr):
        dd = np.diff(arr[mask])
        return dict(n=int(mask.sum()), n_decreasing_steps=int(np.sum(dd < 0)), min_step=float(dd.min()) if dd.size else None)
    vA0 = W["W+0"]["summary"]["voltage_range_accepted_V"]["A"][1]
    kmax = int(np.argmax(-vBd))
    claims["S4-B08"] = C(row, "v_A(0)/U; time of x_A = 0.5; monotone rise of w over the SET phase; growth of |v_B|",
                         dict(vA0_over_U=vA0 / 2.0, vA0_V=vA0, t_xA_0p5_s=W["W+0"]["integration"]["crossings"]["A@0.5"]["t"][0],
                              w_monotone_up_to_1ns=mono(td <= 1e-9, wd),
                              w_monotone_up_to_rapid_exit_A=(mono(td <= t_exitA, wd) if t_exitA else None),
                              t_rapid_exit_A_s=t_exitA, max_abs_vB_V=float(-vBd.min()),
                              t_max_abs_vB_s=float(td[kmax]),
                              abs_vB_monotone_up_to_its_max=mono(td <= td[kmax], -vBd)),
                         units="-, s, V", method=M_CRS,
                         notes="monotonicity tested on the dense grid (accepted times + 3 interior points per step); "
                               "the few decreasing steps are of order 1e-14 V, i.e. inside the float64 determinacy "
                               "band of the node root (~1e-13 V), see min_step")
    claims["S4-B09"] = C(row, "ON-box (x_A>=0.7 and x_B>=0.7) entry and exit times; peak i_cell and its time; initial "
                              "and final i_cell (+2 V bit-0 write)",
                         dict(on_box_first_entry_s=s0["on_box"]["first_entry_s"], on_box_last_exit_s=s0["on_box"]["last_exit_s"],
                              on_box_intervals=s0["on_box"]["intervals"],
                              peak_i_cell_A=s0["peak_i_cell_A"]["value"], t_peak_i_cell_s=s0["peak_i_cell_A"]["t"],
                              i_cell_initial_A=s0["i_cell_initial_A"], i_cell_final_A=s0["i_cell_final_A"]),
                         units="s, A", method=M_CRS)
    s1 = W["W+1"]["summary"]
    claims["S4-B10"] = C(row, "bit-1 preparation under +2 V: end state, v_A and v_B ranges, decoded bit",
                         dict(x_end=s1["x_end"], xA_end_minus_0p8=s1["x_end"][0] - 0.8, vA_range_V=s1["voltage_range_V"]["A"],
                              vB_range_V=s1["voltage_range_V"]["B"], decoded_after_read=pw("W+1")["decoded_bit"]),
                         units="-, V", method=M_CRS)
    claims["S4-B11"] = C(row, "endpoints of the two +2 V writes, their decoding, and distance from (0.8,0.1)",
                         dict(W_plus_0_end=s0["x_end"], W_plus_1_end=s1["x_end"],
                              decoded=[decode_state(*s0["x_end"]), decode_state(*s1["x_end"])],
                              max_abs_dist_from_0p8_0p1=[max(abs(s0["x_end"][0] - 0.8), abs(s0["x_end"][1] - 0.1)),
                                                         max(abs(s1["x_end"][0] - 0.8), abs(s1["x_end"][1] - 0.1))]),
                         units="-", method=M_CRS, notes="x_B in x coordinates (never converted to N)")
    sw1 = _swap_compare("W-1", "W+0")
    sw0 = _swap_compare("W-0", "W+1")
    claims["S4-B12"] = C(row, "terminal exchange: static identity residuals (50-digit binding, float64 reported) and "
                              "direct -2 V integrations vs swapped +2 V trajectories; law asymmetry",
                         dict(static_mp40=st["B12_static"]["mp40"], static_float64=st["B12_static"]["float64"],
                              dynamic_W_minus_1_vs_swapped_W_plus_0=dict((k, sw1[k]) for k in (
                                  "max_abs_state_diff_non_rapid", "max_event_rel", "endpoint_abs_diff",
                                  "max_abs_current_sum_non_rapid_A")),
                              dynamic_W_minus_0_vs_swapped_W_plus_1=dict((k, sw0[k]) for k in (
                                  "max_abs_state_diff_non_rapid", "max_event_rel", "endpoint_abs_diff",
                                  "max_abs_current_sum_non_rapid_A")),
                              max_abs_I_v_plus_I_minus_v_A=st["B12_asymmetry"]["max_abs_I_v_plus_I_minus_v_A"]),
                         units="V, -, A", precision="mp50 (static binding), float64 (dynamic)", method=M_CRS,
                         supporting=dict(W_minus_1=sw1, W_minus_0=sw0, asymmetry=st["B12_asymmetry"]))
    claims["S4-B13"] = C(row, "max |f(0,x)| and |I(0,x)| on [0,1] (incl. endpoints); state change over 100 us zero-input "
                              "holds",
                         dict(max_abs_f0_per_s=st["B13_static"]["max_abs_f0"], max_abs_I0_A=st["B13_static"]["max_abs_I0"],
                              max_abs_hold_change=holds["max_abs_change"],
                              RS1_hold_change=max(abs(RS1["x_end"][0] - RS1["start_state"][0]),
                                                  abs(RS1["x_end"][1] - RS1["start_state"][1]))),
                         units="1/s, A, -", supporting=dict(static=st["B13_static"], holds=holds["holds"]),
                         method=dict(M_CRS, other="static evaluation + BDF zero-input integrations"))
    b14 = st["B14"]
    claims["S4-B14"] = C(row, "signs of F_A and F_B at U=+2 V on the 91x91 interior grid and a 201x201 grid with edges",
                         dict(all_interior_strict_91=b14["grid91"]["all_strict"], min_fA_91=b14["grid91"]["min_fA"],
                              max_fB_91=b14["grid91"]["max_fB"], n_points_91=b14["grid91"]["n_points"],
                              all_interior_strict_201=b14["grid201_with_edges"]["interior_all_strict"],
                              min_fA_201_interior=b14["grid201_with_edges"]["interior_min_fA"],
                              max_fB_201_interior=b14["grid201_with_edges"]["interior_max_fB"]),
                         units="1/s", supporting=b14, arrays=["arrays/crs_field_U2.npz"])
    claims["S4-B15"] = C(row, "the 19-row CRS phase table (see S4-T01..S4-T19)", dict(n_rows=19, table="fig/TAB-S4-CRS/table.csv"),
                         units="-", method=M_CRS, arrays=["fig/TAB-S4-CRS/table.csv", "fig/TAB-S4-CRS/table.json"])
    claims["S4-M03"] = C(row, "CRS waveform accounting used by this verifier", dict(
        writes="+-2 V, 100 us", weak_reads="+0.1 V, 1 us, coupled pair", interrogation="+1.2 V, 1 us",
        restoration="-2 V 100 us (decoded 0) / 0 V 100 us (decoded 1)", gaps="1 us zero-input gaps not simulated "
        "(identity, f(0,x)=0 exactly; S4-B13)", current_samples="at the end state with the source still applied",
        integrator_restart="every segment restarts from its start state at t = 0"), status="non_numeric", method=M_LOGIC)
    lnt = P("W+0", "lnt") if has("W+0", "lnt") else None
    t10 = P("W+0", "tol10") if has("W+0", "tol10") else None
    t0d = P("W+0", "t0div10") if has("W+0", "t0div10") else None
    tB = W["W+0"]["integration"]["crossings"]["B@0.4"]["t"][0]
    gate = load_json(ROOT / "data/gates/node/primary/rt_n2.json")["gate_quantities"]
    def tb_of(r):
        return r["integration"]["crossings"]["B@0.4"]["t"][0] if r else None
    claims["S4-M09"] = C(row, "event time t(x_B = 0.4, falling) of the +2 V bit-0 write; convergence spread; states on "
                              "non-rapid samples are compared by the judge",
                         dict(t_xB_0p4_s=tB, rel_change_tol_div10=(abs(tb_of(t10) - tB) / tB if t10 else None),
                              rel_change_t0_div10=(abs(tb_of(t0d) - tB) / tB if t0d else None),
                              rel_diff_pure_lnt_rtol1e10_route=(abs(tb_of(lnt) - tB) / tB if lnt else None),
                              within_lineage_gate_RT_N2_radau_t_xB_0p4_s=gate["t_xB_0p4_s"],
                              rel_diff_to_own_gate_radau=abs(gate["t_xB_0p4_s"] - tB) / tB),
                         units="s", method=M_CRS,
                         notes="the RT-N2 value is this lineage's own GATE-NODE output (Radau, original family), cited only "
                               "as a within-lineage cross-method check, not as a comparison with the original data")
    claims["S4-M10"] = C(row, "negative-drive counterpart by direct -2 V integration (R9) vs exchange of the +2 V runs",
                         dict(W_minus_1_direct_vs_swapped_W_plus_0=dict((k, sw1[k]) for k in (
                             "max_abs_state_diff_non_rapid", "max_event_rel", "endpoint_abs_diff")),
                              W_minus_0_direct_vs_swapped_W_plus_1=dict((k, sw0[k]) for k in (
                                  "max_abs_state_diff_non_rapid", "max_event_rel", "endpoint_abs_diff"))),
                         units="-", method=M_CRS, supporting=dict(W_minus_1=sw1, W_minus_0=sw0))
    # ======================= S4-R-CRSREAD =======================
    row = "S4-R-CRSREAD"
    I0, I1, ION = IW["IW0"]["i_cell_end_A"], IW["IW1"]["i_cell_end_A"], IW["IWON"]["i_cell_end_A"]
    claims["S4-C01"] = C(row, "end current of the 0.1 V, 1 us coupled-pair weak read of bit 0 and bit 1",
                         dict(I0_A=I0, I1_A=I1, I1_gt_I0=bool(I1 > I0)), units="A", method=M_READ,
                         supporting=dict(IW0=IW["IW0"], IW1=IW["IW1"]))
    claims["S4-C02"] = C(row, "weak-read current of the ON preparation (0.8,0.8) and its ratios to the stored bits",
                         dict(ION_A=ION, ratio_ON_over_I0=ION / I0, ratio_ON_over_I1=ION / I1,
                              both_ratios_ge_5=bool(ION / I0 >= 5 and ION / I1 >= 5)),
                         units="A, -", method=M_READ, supporting=dict(IWON=IW["IWON"]),
                         notes="'much less' declared as ratio >= 5 in the recipe")
    claims["S4-C03"] = C(row, "exchange identity of the weak-read currents and the non-odd law",
                         st["C03"], units="A, -", precision="float64 and mp50 (exchange)",
                         method=dict(M_STATIC, other="IM-STATIC; exchange identity also in 50 digits (A01.2)"))
    ai0, ai1 = AI[0], AI[1]
    claims["S4-C04"] = C(row, "current at the end of the 1.2 V, 1 us interrogation (source on) for bits 0 and 1; decoded bits",
                         dict(I_active_bit0_A=ai0["active_end_current_A"], I_active_bit1_A=ai1["active_end_current_A"],
                              decoded=[ai0["decoded_initial_bit"], ai1["decoded_initial_bit"]],
                              ratio_bit0_over_bit1=ai0["active_end_current_A"] / ai1["active_end_current_A"],
                              ratio_bit0_over_threshold=ai0["active_end_current_A"] / 100e-6,
                              ratio_threshold_over_bit1=100e-6 / ai1["active_end_current_A"]),
                         units="A, -", method=M_CRS,
                         supporting=dict(pre_read_states=[ai0["pre_read_state"], ai1["pre_read_state"]],
                                         pre_read_currents_A=[ai0["pre_read_current_A"], ai1["pre_read_current_A"]],
                                         static_1p2V_current_at_pre_state_A=[ai0.get("static_current_at_start_A"),
                                                                             ai1.get("static_current_at_start_A")]))
    claims["S4-C05"] = C(row, "end states of the active pulse; ON-box membership",
                         dict(bit0_end=ai0["summary"]["x_end"], bit1_end=ai1["summary"]["x_end"],
                              bit0_in_on_box=ai0["active_end_in_on_box"], bit1_in_on_box=ai1["active_end_in_on_box"]),
                         units="-", method=M_CRS)
    rs0 = RS0["summary"]
    claims["S4-C06"] = C(row, "restoration pipeline: diagnostic read, rewrite / hold, final read; final decoded bits; "
                              "crossing times inside RS0",
                         dict(decoded_after_interrogation=[ai0["decoded_initial_bit"], ai1["decoded_initial_bit"]],
                              diag_read_states=[DW["DW0"]["x_end"], DW["DW1"]["x_end"]],
                              diag_read_currents_A=[DW["DW0"]["i_cell_end_A"], DW["DW1"]["i_cell_end_A"]],
                              restored_states=[rs0["x_end"], RS1["x_end"]],
                              final_read_states=[FW["FW0"]["x_end"], FW["FW1"]["x_end"]],
                              final_read_currents_A=[FW["FW0"]["i_cell_end_A"], FW["FW1"]["i_cell_end_A"]],
                              final_decoded_bits=[FW["FW0"]["decoded_bit"], FW["FW1"]["decoded_bit"]],
                              RS0_first_passages_s={d: {l: v["first_event_t"] for l, v in rs0["first_passages"][d]["levels"].items()}
                                                    for d in "AB"}),
                         units="-, A, s", method=dict(M_CRS, other="IM-CRS for RS0, IM-READ for DW/FW, BDF U=0 hold for RS1"))
    allreads = {}
    for grp in (IW, PW, DW, FW):
        for nm, r in grp.items():
            allreads[nm] = dict(abs_change=r["abs_change"], increment=r["increment"])
    claims["S4-C07"] = C(row, "|x_end - x_start| of every weak read; zero-input holds",
                         dict(max_abs_read_change=max(max(v["abs_change"]) for v in allreads.values()),
                              per_read=allreads, n_reads_with_zero_change=sum(1 for v in allreads.values() if max(v["abs_change"]) == 0.0),
                              max_abs_hold_change=holds["max_abs_change"],
                              RS1_hold_change=claims["S4-B13"]["value"]["RS1_hold_change"]),
                         units="-", method=M_READ)
    claims["S4-C08"] = C(row, "weak-current difference (abs, rel) vs interrogation separation",
                         dict(weak_diff_A=I1 - I0, weak_diff_rel_to_I0=(I1 - I0) / I0,
                              interrogation_diff_A=ai0["active_end_current_A"] - ai1["active_end_current_A"],
                              interrogation_ratio=ai0["active_end_current_A"] / ai1["active_end_current_A"]),
                         units="A, -", method=M_LOGIC, notes="arithmetic on S4-C01 and S4-C04")
    # ======================= S4-R-CRSTAB =======================
    row = "S4-R-CRSTAB"
    segs = {nm: P(nm) for nm in ("W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0")}
    claims["S4-M18"] = C(row, "maximal intervals with tau_loc = 0.1/max|f| < 1 ns along every CRS segment (endpoints are "
                              "located events)",
                         {nm: r["summary"]["rapid_intervals"]["pair_union"] for nm, r in segs.items()},
                         units="s", method=M_CRS,
                         supporting=dict(per_device={nm: dict(A=r["summary"]["rapid_intervals"]["A"],
                                                              B=r["summary"]["rapid_intervals"]["B"]) for nm, r in segs.items()},
                                         weak_reads="no sample rapid (|f| << 1e8 /s at 0.1 V)", RS1="identity"),
                         notes="mask boundary = |f_A| or |f_B| crossing 1e8 /s, event-located; the BDF restarts there")
    rows_items = seg_rows()
    table = []
    for k, code in enumerate(TABLE_ROWS):
        tr = table_row(code, rows_items[code])
        table.append(tr)
        claims[f"S4-T{k + 1:02d}"] = C(row, f"Row {code}: A/B signed voltage range, peak raw T, shortest fixed-bin transit, "
                                            "observed 10-90 %", tr, units="V, K, ns, ns",
                                       method=(M_CRS if rows_items[code]["kind"] == "segment" else
                                               (M_READ if rows_items[code]["kind"] == "read" else
                                                dict(M_CRS, other="zero-input hold"))),
                                       notes="shortest bin with the start-on-level convention; event-only bins in "
                                             "shortest_bin_event_only")
    # ======================= S4-R-METH (CRS side) =======================
    row = "S4-R-METH"
    claims["S4-M01"] = C(row, "node accuracy on 10^4 random states per CRS source configuration: |g| and agreement "
                              "with a 200-step bisection",
                         dict(max_abs_g_A=max(v["max_abs_g_A"] for v in st["M01"].values()),
                              max_abs_w_newton_minus_bisect200_V=max(v["max_abs_w_newton_minus_bisect200_V"] for v in st["M01"].values()),
                              n_gt_1e13_V=sum(v["n_gt_1e13"] for v in st["M01"].values()),
                              per_U=st["M01"], imply_side=IMPLY_NOTE),
                         units="A, V", supporting=dict(configs="CRS U in {+2, -2, +0.1, +1.2} V (writes, read, interrogation)"),
                         notes="differences between two correct float64 bracketing roots are bounded by the float64 "
                               "determinacy band of g; the 50-digit root distances of a subsample are given per U")
    claims["S4-M02"] = C(row, "bracket sign test g(lo) >= 0 >= g(hi) for CRS [min(0,U), max(0,U)] on 201x201 states",
                         dict(all_ok=all(v["all_ok"] for v in st["M02"].values()), per_U=st["M02"], imply_side=IMPLY_NOTE),
                         units="-")
    gmax, tmin, exc = [], [], []
    for nm, r in segs.items():
        s = r["summary"]
        gmax.append(s["max_abs_gamma"])
        tmin.append(min(s["min_T_raw_accepted_K"], s["min_T_raw_dense_K"]))
        exc.append(s["excursion_beyond_01_accepted"])
    for grp in (IW, PW, DW, FW):
        for nm, r in grp.items():
            gmax.append(r["max_abs_gamma"])
            tmin.append(r["min_T_raw_K"])
    claims["S4-M11"] = C(row, "CRS trajectories: max excursion beyond [0,1] of accepted states, max |gamma|, min raw T; "
                              "no clipping",
                         dict(max_excursion_beyond_01=max(exc), max_abs_gamma=max(gmax), min_raw_T_K=min(tmin),
                              n_clipped_states=0, guards_asserted_in_every_rhs=True,
                              per_segment={nm: dict(excursion_accepted=r["summary"]["excursion_beyond_01_accepted"],
                                                    excursion_dense=r["summary"]["excursion_beyond_01_dense"],
                                                    max_abs_gamma=r["summary"]["max_abs_gamma"],
                                                    min_T_raw_K=min(r["summary"]["min_T_raw_accepted_K"], r["summary"]["min_T_raw_dense_K"]),
                                                    guard_log_all_rhs=r["integration"]["counters"]["guards_all_evaluations"])
                                           for nm, r in segs.items()},
                              imply_side=IMPLY_NOTE),
                         units="-, -, K", method=M_CRS,
                         notes="the primary JART asserts |gamma| < 0.9999 and T >= T0 on every rate evaluation (raises "
                               "otherwise) instead of clipping/flooring; states are never clipped")
    kcl = max(max(r["summary"]["max_abs_kcl_accepted_A"], r["summary"]["max_abs_kcl_dense_A"]) for r in segs.values())
    pb = max(r["summary"]["max_abs_power_balance_W"] for r in segs.values())
    pas = min(r["summary"]["min_passivity_vI_W"] for r in segs.values())
    claims["S4-M15"] = C(row, "CRS diagnostics: KCL |I_A+I_B|, power balance |U i_cell - sum v I|, passivity min(v I) "
                              "(box and trajectories), exchange identity, zero-input holds",
                         dict(max_abs_kcl_A=kcl, max_abs_power_balance_W=pb, min_vI_trajectories_W=pas,
                              min_vI_box_W=st["M15_box"]["min_vI_W"], n_negative_vI_box=st["M15_box"]["n_negative"],
                              exchange_identity_mp40=st["B12_static"]["mp40"], max_abs_hold_change=holds["max_abs_change"],
                              imply_side=IMPLY_NOTE),
                         units="A, W, -", method=M_CRS, supporting=dict(box=st["M15_box"]))
    vmax = max(max(abs(x) for x in W[k]["summary"]["voltage_range_V"]["A"] + W[k]["summary"]["voltage_range_V"]["B"])
               for k in WRITES)
    claims["S4-M17"] = C(row, "scope facts: largest branch voltage magnitude in the strong writes vs the fitted SET range "
                              "(<= 1.1 V); weak-read voltage vs the band start (0.6 V)",
                         dict(max_abs_branch_voltage_writes_V=vmax, exceeds_set_band_top_1p1=bool(vmax > 1.1),
                              max_abs_branch_voltage_weak_reads_V=max(max(abs(x) for x in r["voltage_range_V"]["A"] + r["voltage_range_V"]["B"])
                                                                     for grp in (IW, PW, DW, FW) for r in grp.values()),
                              weak_read_source_V=0.1, below_band_bottom_0p6=True, imply_side=IMPLY_NOTE),
                         units="V", method=M_LOGIC)
    return claims, table


def write_figs_and_table(table):
    # ---------------- arrays/ (copies of every part npz) ----------------
    ARRAYS_DIR.mkdir(parents=True, exist_ok=True)
    for f in PARTS_DIR.glob("*.npz"):
        shutil.copy2(f, ARRAYS_DIR / f.name)
    (ARRAYS_DIR / "README.md").write_text(
        "# arrays/ (unit s4crs, primary lineage)\n\n"
        "One npz per integrated segment or read group, copied from parts/ (same names). Segment files "
        "(Wp0, Wp1, Wm0, Wm1, AI0, AI1, RS0 and tagged reruns `__tol10`, `__t0div10`, `__lnt`) hold: `t` (accepted "
        "times, s; t[0] = 0), `y` (2 x n: x_A, x_B), `w` (node, V), `vA`, `vB` (device voltages v = V(OE) - V(AE), V), "
        "`IA`, `IB` (currents into the OEs, A; i_cell = IA), `fA`, `fB` (rates, 1/s), `TA`, `TB` (raw algebraic "
        "temperature, K), `gammaA`, `gammaB`, `kcl` (IA + IB, A), `rapid` (tau_loc < 1 ns), and the same on the dense "
        "grid (`t_dense`, `y_dense`, `vA_dense`, `vB_dense`, `i_dense`, `TA_dense`, `TB_dense`, `fA_dense`, `fB_dense`, "
        "`rapid_dense`; accepted times plus 3 interior points per step from the solver's dense output). Read groups "
        "(IW, PW, DW, FW) hold `<name>_t` (s) and `<name>_d` (2 x n increments x - x(0)). `crs_field_U2.npz`: the "
        "91 x 91 field at U = +2 V (field[i,j] at x_A = grid[j], x_B = grid[i]).\n")
    # ---------------- TAB-S4-CRS ----------------
    td = FIG_DIR / "TAB-S4-CRS"
    td.mkdir(parents=True, exist_ok=True)
    cols = ["code", "A_vmin_V", "A_vmax_V", "B_vmin_V", "B_vmax_V", "A_peak_T_K", "B_peak_T_K", "A_fixed_bin_ns",
            "B_fixed_bin_ns", "A_observed_10_90_ns", "B_observed_10_90_ns"]
    with open(td / "table.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for r in table:
            wr.writerow([r["code"], repr(r["A_range_V"][0]), repr(r["A_range_V"][1]), repr(r["B_range_V"][0]),
                         repr(r["B_range_V"][1]), repr(r["A_peak_T_K"]), repr(r["B_peak_T_K"])] +
                        [("N/A" if r[c] is None else repr(r[c])) for c in cols[7:]])
    dump_json(td / "table.json", table)
    (td / "README.md").write_text(
        "# TAB-S4-CRS arrays (unit s4crs, primary lineage)\n\n"
        "`table.csv` / `table.json`: the 19 CRS phase rows (W+0, W+1, W-0, W-1, PW+0..PW-1, IW0, IW1, IWON, AI0, AI1, "
        "DW0, DW1, RS0, RS1, FW0, FW1).\n\n"
        "| column | meaning | unit |\n|---|---|---|\n"
        "| A_vmin_V, A_vmax_V | signed device voltage range of A, v_A = V(OE_A) - V(AE_A) | V |\n"
        "| B_vmin_V, B_vmax_V | same for B | V |\n"
        "| A_peak_T_K, B_peak_T_K | peak raw algebraic quasi-steady temperature (S13, unfloored) | K |\n"
        "| A_fixed_bin_ns, B_fixed_bin_ns | shortest first-passage transit between adjacent levels of {0.1..0.9} "
        "(event-located; start-on-level counts as passage at t=0); N/A if no adjacent pair is crossed | ns |\n"
        "| A_observed_10_90_ns, B_observed_10_90_ns | time between 10 % and 90 % of the recorded change; N/A if "
        "|change| < 1e-8 | ns |\n\n"
        "Weak-read rows (PW/IW/DW/FW) are quasi-static: start/end static evaluations. RS1 is the zero-input hold "
        "(voltages exactly 0, T = 293 K). table.json also holds the event-only bins and the state changes.\n")
    # ---------------- FIG-S4-CRSW ----------------
    fw = FIG_DIR / "FIG-S4-CRSW"
    fw.mkdir(parents=True, exist_ok=True)
    fld = np.load(PARTS_DIR / "crs_field_U2.npz")
    np.savez_compressed(fw / "panel_a_field.npz", grid=fld["grid"], fA=fld["fA"], fB=fld["fB"], speed=fld["speed"],
                        log10_speed=np.log10(np.where(fld["speed"] > 0, fld["speed"], np.nan)), ux=fld["ux"], uy=fld["uy"])
    shutil.copy2(PARTS_DIR / "crs_field_U2.npz", ARRAYS_DIR / "crs_field_U2.npz")
    paths = {}
    for b, nm in ((0, "W+0"), (1, "W+1")):
        z = np.load(_pfile(nm, None, "npz"))
        r = P(nm)
        for k in ("t_dense", "y_dense", "vA_dense", "vB_dense", "TA_dense", "TB_dense", "i_dense", "rapid_dense"):
            paths[f"bit{b}_{k}"] = z[k]
        paths[f"bit{b}_rapid_intervals"] = np.array(r["summary"]["rapid_intervals"]["pair_union"], dtype=float).reshape(-1, 2)
    np.savez_compressed(fw / "panel_a_paths.npz", **{k: v for k, v in paths.items() if "y_dense" in k or "rapid" in k})
    np.savez_compressed(fw / "panel_b_states.npz", **{k: v for k, v in paths.items() if k.endswith(("t_dense", "y_dense", "rapid_dense"))})
    np.savez_compressed(fw / "panel_c_voltages.npz", set_band_V=np.array(SET_BAND), reset_band_V=np.array(RESET_BAND),
                        **{k: v for k, v in paths.items() if k.endswith(("t_dense", "vA_dense", "vB_dense", "rapid_dense"))})
    np.savez_compressed(fw / "panel_d_temperature.npz",
                        **{k: v for k, v in paths.items() if k.endswith(("t_dense", "TA_dense", "TB_dense", "rapid_dense"))})
    np.savez_compressed(fw / "panel_e_current.npz",
                        **{k: v for k, v in paths.items() if k.endswith(("t_dense", "i_dense", "rapid_dense"))})
    s0 = P("W+0")["summary"]
    dump_json(fw / "info_box.json", dict(peak_raw_T_A_K=s0["peak_T_K"]["A"]["value"],
                                         shortest_fixed_bin_transit_A_s=s0["bins_with_start_convention"]["A"]["shortest"]["transit_s"],
                                         shortest_bin=s0["bins_with_start_convention"]["A"]["shortest"]["bin"],
                                         peak_i_cell_A=s0["peak_i_cell_A"]["value"], t_peak_i_cell_s=s0["peak_i_cell_A"]["t"]))
    (fw / "README.md").write_text(
        "# FIG-S4-CRSW arrays (fig:s4_crs_write, crs_coordination), unit s4crs, primary lineage\n\n"
        "Only the +2 V writes are plotted (bit 0 = W+0 from (0.1,0.8), bit 1 = W+1 from (0.8,0.1)). Times in s "
        "(t = 0 is the initial state; plot on a log axis with t = 0 omitted). Every array is a dense output sample "
        "(accepted BDF times plus 3 interior points per step).\n\n"
        "| file | arrays | axes / units |\n|---|---|---|\n"
        "| panel_a_field.npz | grid (91), fA, fB (91x91, 1/s), speed = sqrt(fA^2+fB^2), log10_speed, ux, uy (unit "
        "direction) | field[i,j] at x_A = grid[j] (horizontal), x_B = grid[i] (vertical); U = +2 V |\n"
        "| panel_a_paths.npz | bit{0,1}_y_dense (2 x n: x_A, x_B), bit{0,1}_rapid_dense (bool, tau_loc < 1 ns), "
        "bit{0,1}_rapid_intervals (k x 2, s) | state plane paths; rapid segments drawn as formal segments |\n"
        "| panel_b_states.npz | bit{0,1}_t_dense, bit{0,1}_y_dense, rapid masks | x_A, x_B vs t |\n"
        "| panel_c_voltages.npz | bit{0,1}_vA_dense, bit{0,1}_vB_dense (V), set_band_V, reset_band_V | signed device "
        "voltages vs t, fitted bands (tutorial convention) |\n"
        "| panel_d_temperature.npz | bit{0,1}_TA_dense, bit{0,1}_TB_dense (K) | raw algebraic quasi-steady T vs t |\n"
        "| panel_e_current.npz | bit{0,1}_i_dense (A; i_cell into OE_A) | terminal current vs t |\n"
        "| info_box.json | peak raw T of A, shortest fixed-bin transit of A, peak current | K, s, A |\n")
    # ---------------- FIG-S4-CRSR ----------------
    fr = FIG_DIR / "FIG-S4-CRSR"
    fr.mkdir(parents=True, exist_ok=True)
    IW = P("IW")["reads"]
    with open(fr / "panel_a_weak_reads.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["configuration", "x_A", "x_B", "end_current_A"])
        for nm, lab in (("IW0", "bit 0"), ("IW1", "bit 1"), ("IWON", "ON")):
            r = IW[nm]
            wr.writerow([lab, r["x0"][0], r["x0"][1], repr(r["i_cell_end_A"])])
    ai = {}
    for b in (0, 1):
        z = np.load(_pfile(f"AI{b}", None, "npz"))
        r = P(f"AI{b}")
        ai[f"bit{b}_t_dense"] = z["t_dense"]
        ai[f"bit{b}_i_dense"] = z["i_dense"]
        ai[f"bit{b}_rapid_dense"] = z["rapid_dense"]
        ai[f"bit{b}_rapid_intervals"] = np.array(r["summary"]["rapid_intervals"]["pair_union"], dtype=float).reshape(-1, 2)
        ai[f"bit{b}_end_current_A"] = np.array(r["active_end_current_A"])
    np.savez_compressed(fr / "panel_b_interrogation.npz", decoder_A=np.array(100e-6), **ai)
    DW, FW = P("DW")["reads"], P("FW")["reads"]
    with open(fr / "panel_c_states.csv", "w", newline="") as fh, open(fr / "panel_d_currents.csv", "w", newline="") as fh2:
        wr = csv.writer(fh)
        wr2 = csv.writer(fh2)
        wr.writerow(["bit", "position", "x_A", "x_B"])
        wr2.writerow(["bit", "position", "weak_read_current_A"])
        for b in (0, 1):
            for pos, rec in (("before interrogation (pre-read)", IW[f"IW{b}"]), ("after active pulse (diagnostic read)", DW[f"DW{b}"]),
                             ("after restoration (final read)", FW[f"FW{b}"])):
                wr.writerow([b, pos, repr(rec["x_end"][0]), repr(rec["x_end"][1])])
                wr2.writerow([b, pos, repr(rec["i_cell_end_A"])])
    (fr / "README.md").write_text(
        "# FIG-S4-CRSR arrays (fig:s4_crs_read, crs_read_protocol), unit s4crs, primary lineage\n\n"
        "| file | content | units |\n|---|---|---|\n"
        "| panel_a_weak_reads.csv | end current of the 0.1 V, 1 us coupled-pair weak read of bit 0 (0.1,0.8), bit 1 (0.8,0.1), ON (0.8,0.8) | A |\n"
        "| panel_b_interrogation.npz | bit{0,1}_t_dense (s), bit{0,1}_i_dense (A, i_cell during the 1.2 V, 1 us pulse), "
        "bit{0,1}_rapid_dense (bool), bit{0,1}_rapid_intervals (s), bit{0,1}_end_current_A, decoder_A = 1e-4 | log time axis |\n"
        "| panel_c_states.csv | x_A, x_B at three protocol positions (categorical: pre-read, diagnostic read, final read) for both bits | - |\n"
        "| panel_d_currents.csv | weak-read current at the same positions | A |\n")


def validity_bands() -> dict:
    out = dict(rule="DEC-VALIDITY-BANDS: SET band v in [+0.6, +1.1] V, RESET band v in [-1.2, -0.9] V (tutorial convention, "
                    "DEC-VOLT-CONV); a run is inside if every sampled device voltage lies in the band of its sign",
               segments={})
    for nm in ("W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0"):
        s = P(nm)["summary"]
        out["segments"][nm] = dict(A=s["band_status"]["A"], B=s["band_status"]["B"],
                                   fraction_of_motion_in_band=s["fraction_motion_in_band"],
                                   label=("model extrapolation" if not (s["band_status"]["A"]["inside_fitted_band"] and
                                                                        s["band_status"]["B"]["inside_fitted_band"]) else "inside"))
    for grp in ("IW", "PW", "DW", "FW"):
        for nm, r in P(grp)["reads"].items():
            bs = dict(A=jart.band_status(*r["voltage_range_V"]["A"]), B=jart.band_status(*r["voltage_range_V"]["B"]))
            out["segments"][nm] = dict(A=bs["A"], B=bs["B"], label="model extrapolation (read bias below the fitted bands)")
    out["segments"]["RS1"] = dict(note="U = 0 hold: device voltages exactly 0 (no kinetics)", label="no drive")
    return out


def self_checks(claims) -> dict:
    sc = {}
    def pair(nm, tag):
        if not has(nm, tag):
            return None
        a, b = P(nm), P(nm, tag)
        out = dict(tag=tag, rtol=[a["integration"]["rtol"], b["integration"]["rtol"]],
                   atol=[a["integration"]["atol"], b["integration"]["atol"]],
                   t0=[a["integration"]["first_order_start_t0_s"], b["integration"]["first_order_start_t0_s"]],
                   t_split=[a["integration"]["t_split_s"], b["integration"]["t_split_s"]],
                   end_state_abs_change=[abs(x - y) for x, y in zip(a["summary"]["x_end"], b["summary"]["x_end"])],
                   events_rel_change={})
        out["events_abs_change_s"] = {}
        for key, c in a["integration"]["crossings"].items():
            cb = b["integration"]["crossings"][key]
            if c["t"] and cb["t"] and len(c["t"]) == len(cb["t"]):
                out["events_rel_change"][key] = max(abs(x - y) / x for x, y in zip(c["t"], cb["t"]))
                out["events_abs_change_s"][key] = max(abs(x - y) for x, y in zip(c["t"], cb["t"]))
            elif len(c["t"]) != len(cb["t"]):
                out["events_rel_change"][key] = f"crossing count differs {len(c['t'])} vs {len(cb['t'])}"
        num = [v for v in out["events_rel_change"].values() if isinstance(v, float)]
        out["max_event_rel_change"] = max(num) if num else None
        for q in ("peak_T_K",):
            out["peak_T_rel_change"] = {d: abs(a["summary"][q][d]["value"] - b["summary"][q][d]["value"]) / a["summary"][q][d]["value"]
                                        for d in "AB"}
        out["peak_i_rel_change"] = abs(a["summary"]["peak_i_cell_A"]["value"] - b["summary"]["peak_i_cell_A"]["value"]) / abs(a["summary"]["peak_i_cell_A"]["value"])
        ra, rb = a["summary"]["rapid_intervals"]["pair_union"], b["summary"]["rapid_intervals"]["pair_union"]
        if len(ra) == len(rb):
            out["rapid_interval_endpoint_rel_change"] = max([abs(x - y) / max(abs(x), 1e-300) for ia, ib in zip(ra, rb)
                                                             for x, y in zip(ia, ib) if x != 0.0] or [0.0])
        else:
            out["rapid_interval_endpoint_rel_change"] = f"interval count differs {len(ra)} vs {len(rb)}"
        if "active_end_current_A" in a and "active_end_current_A" in b:
            out["active_end_current_rel_change"] = abs(a["active_end_current_A"] - b["active_end_current_A"]) / a["active_end_current_A"]
        return out
    conv = {}
    for nm in ("W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0"):
        for tag in ("tol10", "t0div10", "lnt"):
            r = pair(nm, tag)
            if r is not None:
                conv[f"{nm}__{tag}"] = r
    sc["trajectory_convergence"] = conv
    reads = {}
    for grp in ("IW", "PW", "DW", "FW"):
        for nm, r in P(grp)["reads"].items():
            reads[nm] = dict(dop853_rtol_div10=r["rerun_rtol_div10"], bdf_increment_crosscheck=r["crosscheck_bdf_increment"],
                             read_end_vs_static_start_rel=r["rel_end_vs_static_start"])
    sc["weak_reads"] = reads
    st = P("statics")
    sc["node"] = dict(M01=st["M01"], vector_vs_scalar="checked in unit tests (bitwise equality)",
                      residual_vs_gate_function="checked in unit tests (bitwise equality)")
    sc["A02_1_jacobian_reference"] = st["A06"]["A02_1_mp_check"]
    sc["A01_2_exact_identities_mp40"] = dict(B12_exchange=st["B12_static"]["mp40"], C03_exchange_mp40=st["C03"]["exchange_rel_mp40"])
    sc["note_RS0_B_at_0p8"] = ("RS0 starts with x_B = 0.79999999637 (moved by the 1.2 V pulse), so B crosses 0.8 at "
                               "~2.07e-18 s, right after the first-order start t0 = 1e-18 s; its relative change under "
                               "tol/10 and t0/10 is large but the absolute change is ~1e-21 s (events_abs_change_s)")
    sc["restarts_per_segment"] = {nm: P(nm)["integration"]["restarts"] for nm in ("W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0")}
    ut = LOG_DIR / "unit_tests.json"
    sc["unit_tests"] = load_json(ut) if ut.exists() else "not run"
    sc["deviation_declared"] = (
        "IM-CRS cell: 'BDF/NDF in s = ln t from t0 = 1e-18 s with event location'. Used: scipy BDF in s = ln t from the "
        "first-order start at 1e-18 s up to t_split = 1 ns (a time event), then BDF in local physical time "
        "tau = t - t_r, re-zeroed at every event-located restart at the rapid-mask boundaries (R8 (iii)). Reason "
        "(pilot logs in logs/s2s4/s4crs_primary/pilot_*): pure ln t stalls with 'required step size is less than "
        "spacing between numbers' at x_B ~ 0.37 on the 14 us RESET edge for rtol <= 1e-11 (a step in s ~ 1e-9 at "
        "|s| ~ 11 carries only ~1e-6 relative precision), also after a fresh restart at the rapid entry. The pure "
        "ln-t route at rtol 1e-10 (FEAS-2 settings) is kept as a full cross-check (W+0__lnt). Family unchanged: BDF.")
    return sc


def metadata(row_walls) -> dict:
    code = sorted([p for p in PKG_DIR.rglob("*.py") if "__pycache__" not in p.parts])
    pilots = {}
    for f in sorted(LOG_DIR.glob("pilot_*.json")):
        d = load_json(f)
        pilots[f.name] = dict(status=d.get("status"), message=d.get("message"), rtol=d.get("rtol"),
                              t_split=d.get("t_split_s"), wall_total_s=d.get("wall_total_s"),
                              wall_per_rhs_ms=d.get("wall_per_rhs_ms"), nfev_solver=d.get("nfev_solver"),
                              t_xB_0p4=d.get("crossings", {}).get("B@0.4", {}).get("t"))
    try:
        import subprocess
        jv = subprocess.run(["julia", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        jv = "not used by this lineage"
    current = {str(p.relative_to(ROOT)): sha256_file(p) for p in code}
    current.update({str(p.relative_to(ROOT)): sha256_file(p) for p in GATE_FILES})
    consistency = {}
    for f in sorted(PARTS_DIR.glob("*.json")):
        rec = load_json(f)
        ph = (rec.get("produced_with") or {}).get("code_sha256", {})
        diff = sorted(k for k in set(ph) | set(current) if ph.get(k) != current.get(k))
        consistency[f.name] = "identical to the current code" if not diff else dict(files_differing=diff)
    return dict(
        unit="s4crs", lineage="primary", language="Python",
        parts_code_hash_consistency=consistency,
        code_files_written={str(p.relative_to(ROOT)): sha256_file(p) for p in code},
        gate_passed_files_imported={str(p.relative_to(ROOT)): sha256_file(p) for p in GATE_FILES},
        gate_passed_functions_used=["jart.current", "jart.evaluate", "jart.f", "jart.i_m", "jart.N_of_x",
                                    "jart.band_status", "jart.arithmetic_metadata", "jart.GuardLog", "jart.oor_regions",
                                    "jart._effective_constants", "jart._coeffs_neg", "jart._coeffs_pos",
                                    "circuits.port_current_mp", "circuits.port_rate_mp", "circuits.node_residual (test)",
                                    "circuits.node_residual_mp", "circuits.crs", "circuits.Arith", "jart_mpmath.evaluate_mp"],
        gate_functions_NOT_used="circuits.solve_node/solve_node_mp/electrical/CircuitODE/integrate_segment/"
                                "read_increment, t1r_transients, jart_transients (original families)",
        A01=dict(use_expm1=USE_EXPM1, oor=OOR, record=arithmetic_record(),
                 extended_precision="mpmath 50 digits (jart_mpmath sets mp.dps = 50) for A01.2 identities and A02.1"),
        method_families={
            "S4-R-CRSMOD": "IM-STATIC: safeguarded Newton with analytic dI/dv (not Brent/TOMS748); trajectories for A07 "
                           "by IM-CRS",
            "S4-R-CRSWRITE": "IM-CRS: scipy BDF (s = ln t to 1 ns, then local physical time with event-located restarts at "
                             "rapid-mask boundaries), events by Ridders on the step interpolant, Newton node per RHS; R9 "
                             "direct -2 V integration; weak reads IM-READ (DOP853 on the increment)",
            "S4-R-CRSREAD": "IM-READ for reads (DOP853 increment, Newton node), IM-CRS for the 1.2 V interrogation and the "
                            "-2 V rewrite, BDF U = 0 hold",
            "S4-R-CRSTAB": "IM-CRS / IM-READ as above; transits from event-located crossings; extrema on the dense output",
            "S4-R-METH": "IM-STATIC (Newton) evaluated along this lineage's CRS trajectories; IMPLY side owned by s4imp"},
        original_families_avoided="Radau, LSODA, RK45 (integrators); brentq, TOMS748, 56-step bisection (node)",
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         mpmath=mpmath.__version__, platform=platform.platform(), julia=jv,
                         threads="single (tools/slot.sh)"),
        production_settings=dict(PROD, read_rtol=1e-12, read_atol=1e-30, levels=list(LEVELS), rapid_rate_per_s=1e8),
        wall_time_per_row_s=row_walls, pilot_timings=pilots,
        slot_rule="every simulation through tools/slot.sh, one slot at a time, each command < 5 min")


def main():
    claims, table = build_claims()
    write_figs_and_table(table)
    expected = [c for ids in ROWS.values() for c in ids]
    missing = [c for c in expected if c not in claims]
    if missing:
        raise SystemExit(f"missing claims {missing}")
    walls = {}
    def w(nm, tag=None):
        try:
            r = P(nm, tag)
        except FileNotFoundError:
            return 0.0
        return float(r.get("wall_total_s", r.get("wall_time_s", 0.0)) or 0.0)
    walls["S4-R-CRSMOD"] = w("statics") * 0.5 + w("scans") * 0.5
    walls["S4-R-CRSWRITE"] = sum(w(k) for k in WRITES) + w("PW") + w("holds")
    walls["S4-R-CRSREAD"] = w("IW") + w("AI0") + w("AI1") + w("DW") + w("RS0") + w("FW")
    walls["S4-R-CRSTAB"] = "shares the CRSWRITE and CRSREAD trajectories (no extra integration)"
    walls["S4-R-METH"] = w("statics") * 0.5 + w("scans") * 0.5
    walls["self_check_reruns_s"] = sum(w(k, t) for k in ("W+0", "W+1", "W-0", "W-1", "AI0", "AI1", "RS0")
                                       for t in ("tol10", "t0div10", "lnt"))
    walls["note"] = "statics/scans split evenly between CRSMOD and METH"
    out = dict(unit="s4crs", lineage="primary", rows=ROWS, claims={k: claims[k] for k in expected}, new_rows={},
               conventions=dict(voltage="tutorial wrapper v = V(OE) - V(AE), positive = SET (DEC-VOLT-CONV)",
                                currents="into the OE; i_cell = I(U - w, x_A)",
                                first_passage="a level equal to the initial state counts as passed at t = 0 when the "
                                              "device moves away from it (event-only tables also stored)",
                                arithmetic="A01: use_expm1=True, oor='legacy_zero' at every JART call"))
    dump_json(OUT_DIR / "claims_values.json", out)
    dump_json(OUT_DIR / "validity_bands.json", validity_bands())
    dump_json(OUT_DIR / "self_checks.json", self_checks(claims))
    dump_json(OUT_DIR / "metadata.json", metadata(walls))
    print("assembled", len(expected), "claims;", sum(1 for c in claims.values() if c["status"] == "computed"), "computed")


if __name__ == "__main__":
    main()
