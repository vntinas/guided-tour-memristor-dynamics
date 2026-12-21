"""S7-C0 additions of amendment A07 (A07.9) for the primary (Python) lineage.

Items generated and checked here (A07.9, "S7-C0 item 3 gains three items" and "Item 5"):

* 3(c')  grazing-z JMP vectors: the WT1 ``eps`` inputs and the WT3(b) constructed states
  (inputs from ``verify/s07_tolerances.json``, group ``wt_limits``);
* 3(f)   N4-K4 vectors (i)-(v);
* 3(g)   U-floor vectors (i)-(iv) for N6F-K4 and N6F-JMP;
* 5      pre-contact identity extended to N4-K4, N6F-K4 and N6F-JMP on the item's random states,
  restricted to ``x < 1`` (the item-5 states of ``gate_neu.run_items_456``, seed 20261031,
  replayed draw by draw and cross-checked against a capture of that function's own states).

References: the 50-digit mpmath transcription ``neuron_mpref`` (A07 additions), separate from
the integration code; the 3(c') rows at 80 digits (>= 50), with ``w = -W_0(-exp(-(1 + Lambda)))``
(A07.8). Every reference is computed from the exact binary64 value of each input, and every input
is written with ``repr`` (round-trip exact), as the WT3(b) block prescribes for constructed states.

Acceptance (frozen, read from ``verify/s07_tolerances.json``, never edited): M-NEU 8 limits
(rel 1e-10, abs 1e-12 at exact zeros, NaN as a domain flag, flags exact) for every bound entry;
for the 3(c') rows also the WT1 / WT3(b) limits; item 5 exact (bit-identical, otherwise rel 1e-14).

Outputs (``data/s7/c0_primary/``): ``testvec_s07_contact_A07_rows.csv`` (reference rows, the
schema of ``specs/testvec_s07_contact.csv``), ``c0_primary_vectors.csv`` (every row with the
primary value, error, limit and verdict, including report-only rows), ``c0_primary_item5.json``,
``c0_primary_summary.json``. With ``--append-specs`` the bound reference rows are appended to
``specs/testvec_s07_contact.csv`` (A07.9), and the existing rows are verified byte-identical.

No trajectory is integrated here (A07.13: both codes pass S7-C0 before any trajectory).

Run from ``PartII_sims/models/primary``::

    nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 \\
        -m partii_models.s7_c0 [--append-specs]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy

from . import neuron as nm
from . import neuron_mpref as M

HERE = Path(__file__).resolve().parent
SIMS = HERE.parents[2]                                   # PartII_sims/
SPECS = SIMS / "specs"
TOL_PATH = SIMS / "verify" / "s07_tolerances.json"
OUT_DEFAULT = SIMS / "data" / "s7" / "c0_primary"
SPECS_CSV = SPECS / "testvec_s07_contact.csv"
KEY_COLS = ["item", "profile", "point_id", "law", "rho", "Vin_V", "F", "R", "V_V", "quantity", "unit"]
NEW_ITEM_PREFIXES = ("3c'_", "3f", "3g")

DPS_LAWS = M.DPS          # 50 digits (S07 S7-C0 item 3)
DPS_W = 80                # 3(c') rows (>= 50; the near-branch-point lambertw)
ITEM5_SEED = 20261031     # gate_neu.run_items_456 default

TOL = json.loads(TOL_PATH.read_text())
C0 = TOL["s07_limits"]["acceptance"]["S7-C0"]
REL = float(C0["vectors_rel"])
ABS0 = float(C0["vectors_abs_at_zero"])
ITEM456_REL = float(C0["items_4_to_6"]["rel_otherwise"])
WT = TOL["wt_limits"]
U_ROUND = float(WT["u"]["value"])

# M-NEU section 8 points (specs/model_1m1t1r_neuron.md table, T7 and T1 rows use the same state).
POINT1 = dict(Vin="0.5", F="0.0", R="0.0", V="0.0")
POINT5 = dict(Vin="0.5", F="0.888929036", R="0.111070964", V="0.00956256516")
POINT12 = dict(Vin="0.2", F="0.0", R="0.5", V="0.21")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _r(x: float) -> str:
    """Round-trip decimal of a binary64 value ('nan' for NaN)."""
    f = float(x)
    return "nan" if math.isnan(f) else repr(f)


def _mpstr(x) -> str:
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return str(int(x))
    if mp.isnan(x):
        return "nan"
    return mp.nstr(x, 20)


def tol_w(lam_ref) -> float:
    """``tol_w(Lambda) = max(1e-13, 4 u (1 + Lambda))`` (wt_limits.tol_w)."""
    return max(float(WT["tol_w"]["floor"]), float(WT["tol_w"]["factor"]) * U_ROUND * (1.0 + float(lam_ref)))


# ---------------------------------------------------------------------------------------------
# rows and comparison
# ---------------------------------------------------------------------------------------------

class Rows:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, item, prof, pid, law, inputs, qty, unit, ref, prim, *, bound=True, flag=False,
            wt=None, note=""):
        """``inputs`` = (Vin, F, R, V) as binary64 floats or None; ``wt`` = extra limit dict."""
        Vin, F, R, V = inputs if inputs is not None else (None, None, None, None)
        self.rows.append(dict(item=item, profile=prof, point_id=pid, law=law, rho="",
                              Vin_V="" if Vin is None else _r(Vin), F="" if F is None else _r(F),
                              R="" if R is None else _r(R), V_V="" if V is None else _r(V),
                              quantity=qty, unit=unit, ref=ref, prim=prim, bound=bound, flag=flag,
                              wt=wt, note=note))


def m_neu8(ref, prim) -> tuple[bool, str, float]:
    """M-NEU 8 rule with the reference at full mpmath precision."""
    if mp.isnan(ref):
        return math.isnan(prim), "nan_flag", 0.0 if math.isnan(prim) else math.inf
    if math.isnan(prim):
        return False, "unexpected_nan", math.inf
    if ref == 0:
        return abs(prim) <= ABS0, "abs_at_zero", abs(prim)
    with mp.workdps(DPS_W):
        err = float(abs(mp.mpf(prim) - ref) / abs(ref))
    return err <= REL, "rel", err


def wt_check(ref, prim, wt: dict) -> tuple[bool, str, float, float]:
    """WT limits: ``kind`` rel / exact."""
    if wt["kind"] == "exact":
        return prim == float(wt["value"]), "exact", abs(prim - float(wt["value"])), 0.0
    with mp.workdps(DPS_W):
        err = float(abs(mp.mpf(prim) - ref) / abs(ref))
    return err <= wt["value"], "rel", err, wt["value"]


def evaluate(rows: Rows) -> None:
    for row in rows.rows:
        ref, prim = row["ref"], row["prim"]
        if row["flag"]:
            ok = int(prim) == int(ref)
            row.update(kind="flag", err=0.0 if ok else 1.0, ok_mneu=ok)
        else:
            ok, kind, err = m_neu8(ref, float(prim))
            row.update(kind=kind, err=err, ok_mneu=ok)
        if row["wt"] is not None:
            okw, kw, ew, lw = wt_check(ref, float(prim), row["wt"])
            row.update(wt_kind=kw, wt_err=ew, wt_limit=lw, ok_wt=okw)
        else:
            row.update(wt_kind="", wt_err="", wt_limit="", ok_wt=None)
        row["ok"] = row["ok_mneu"] and (row["ok_wt"] is not False)
        row["ref_str"] = _mpstr(ref) if not row["flag"] else str(int(ref))


# ---------------------------------------------------------------------------------------------
# 3(c'): grazing-z JMP vectors (WT1 inputs, WT3(b) states)
# ---------------------------------------------------------------------------------------------

def item_c_prime(rows: Rows) -> dict:
    wt1 = WT["WT1"]
    nr, pc = wt1["normal_range"], wt1["past_cutoff"]
    lim13 = {q: dict(kind="rel", value=float(nr[q]["value"])) for q in ("Lambda", "ln_w", "delta")}
    n1 = 0
    with mp.workdps(DPS_W):
        for s in wt1["eps_inputs_exact_decimal"]:
            eps = float(s)
            o = nm.jmp_w_solver(eps)
            ref = M.w_closed_form(mp.mpf(eps))        # exact binary value of the float input
            pid = f"WT1_eps={s}"
            law = "JMP w solver (S07 A.3c, A07.8)"
            cut = int(ref["cutoff"])
            if cut == 0:
                tw = dict(kind="rel", value=tol_w(ref["Lambda"]))
                rows.add("3c'_WT1", "", pid, law, None, "Lambda", "1", ref["Lambda"], o["Lambda"],
                         wt=lim13["Lambda"])
                rows.add("3c'_WT1", "", pid, law, None, "w", "1", ref["w"], o["w"], wt=tw)
                rows.add("3c'_WT1", "", pid, law, None, "delta", "1", ref["delta"], o["delta"],
                         wt=lim13["delta"] if ref["w"] > 0.5 else None)
                rows.add("3c'_WT1", "", pid, law, None, "ln_w", "1", ref["ln_w"], o["ln_w"],
                         wt=lim13["ln_w"])
            else:
                rows.add("3c'_WT1", "", pid, law, None, "Lambda", "1", ref["Lambda"], o["Lambda"])
                rows.add("3c'_WT1", "", pid, law, None, "w", "1", ref["w"], o["w"],
                         wt=dict(kind="exact", value=float(pc["w"]["value"])))
                rows.add("3c'_WT1", "", pid, law, None, "delta", "1", ref["delta"], o["delta"])
                rows.add("3c'_WT1", "", pid, law, None, "ln_w", "1", ref["ln_w"], o["ln_w"],
                         wt=dict(kind="rel", value=float(pc["ln_w"]["value"])))
            rows.add("3c'_WT1", "", pid, law, None, "cutoff_applied", "flag", cut,
                     int(o["w_method"] == pc["w_method"]), flag=True,
                     note=f"w_method={o['w_method']}, newton_steps={o['newton_steps']}")
            n1 += 1
    # WT3(b): constructed grazing states (F_c, R_c of point 5, Vin of point 5, V_c = Vin - z d/c)
    lb = WT["WT3"]["b_grazing_states"]
    n3 = 0
    for prof in ("T7", "T1"):
        p = nm.profile(prof)
        F, R, Vin = float(POINT5["F"]), float(POINT5["R"]), float(POINT5["Vin"])
        d = p.gamma1 * F + p.gamma2 * R
        c = p.mu / p.alpha
        for zs in lb["z_values"]:
            z_nom = sum(float(tk) for tk in zs.split("+"))
            V = Vin - z_nom * d / c                             # float64 construction (WT3(b))
            o = nm.jmp_map(F, R, V, Vin, p)
            with mp.workdps(DPS_W):
                pm = M.P(prof)
                ref = M.jmp_closed_form(*(mp.mpf(q) for q in (F, R, V, Vin)), pm)
                pid = f"WT3b_z={zs}"
                ins = (Vin, F, R, V)
                law = "N4-JMP (S07 A.3 map, A.3c w)"
                tw = dict(kind="rel", value=tol_w(ref["Lambda"]))
                rows.add("3c'_WT3b", prof, pid, law, ins, "w", "1", ref["w"], o["w"], wt=tw)
                rows.add("3c'_WT3b", prof, pid, law, ins, "u_plus", "V", ref["u_plus"], o["u_plus"],
                         wt=dict(kind="rel", value=float(lb["u_plus"]["value"])))
                rows.add("3c'_WT3b", prof, pid, law, ins, "V_plus", "V", ref["V_plus"], o["V_plus"],
                         wt=dict(kind="rel", value=float(lb["V_plus"]["value"])))
                for q in ("z", "Lambda", "delta", "ln_w", "d", "a"):
                    rows.add("3c'_WT3b", prof, pid, law, ins, q, "1/s" if q == "d" else "1", ref[q], o[q],
                             bound=False, note="reported, not bound (WT3(b): Lambda reported; z, delta, "
                                               "ln_w cancellation-limited near z = 1; d, a informational)")
            n3 += 1
    return dict(n_WT1_inputs=n1, n_WT3b_states=n3)


# ---------------------------------------------------------------------------------------------
# 3(f): N4-K4 vectors
# ---------------------------------------------------------------------------------------------

RHS_Q = (("Rd_ohm", "ohm"), ("dFdt_per_s", "1/s"), ("dRdt_per_s", "1/s"), ("dVdt_V_per_s", "V/s"))


def _free_rows(rows, item, prof, pid, law, ins, ref_free, p, v, Vin, F, R, V, bound=True):
    dF, dR, dV, Rd = nm.mode_rhs(Vin, F, R, V, p, v, nm.MODE_FREE)
    E = nm.field_E(F + R, V, Vin, p, v.field)
    prim = dict(Rd_ohm=Rd, E_V=E, dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV)
    for q, u in (("Rd_ohm", "ohm"), ("E_V", "V"), ("dFdt_per_s", "1/s"), ("dRdt_per_s", "1/s"),
                 ("dVdt_V_per_s", "V/s")):
        rows.add(item, prof, pid, law, ins, q, u, ref_free[q], prim[q], bound=bound)
    rows.add(item, prof, pid, law, ins, "domain_ok", "flag", int(ref_free["domain_ok"]), int(Rd > 0.0),
             flag=True, bound=bound)


def _hold_rows(rows, item, prof, pid, law, ins, ref_hold, p, Vin, F, R, V, bound=True):
    dF, dR, dV = nm.hold_rhs(Vin, F, R, V, p)
    prim = dict(Rd_ohm=p.Ron, dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV)
    for q, u in RHS_Q:
        rows.add(item, prof, pid, law, ins, q, u, ref_hold[q], prim[q], bound=bound)


def _contact_states() -> list[tuple[str, str, tuple[float, float, float, float]]]:
    """Item (f)(1) states: M-NEU point 5 at 0.5 V (T7, T1) and the 0.8 V T7 state of S7-C0 3(c)
    (the existing ``3c_JMP`` rows of ``specs/testvec_s07_contact.csv``)."""
    out = [(prof, "point5_DC0.50V", tuple(float(POINT5[k]) for k in ("Vin", "F", "R", "V")))
           for prof in ("T7", "T1")]
    with open(SPECS_CSV, newline="") as fh:
        st = {(r["profile"], r["point_id"], r["Vin_V"], r["F"], r["R"], r["V_V"])
              for r in csv.DictReader(fh) if r["item"] == "3c_JMP" and r["Vin_V"] == "0.8"}
    if len(st) != 1:
        raise RuntimeError(f"expected one 0.8 V 3c_JMP state in {SPECS_CSV}, found {st}")
    prof, pid, Vin_s, F_s, R_s, V_s = st.pop()
    out.append((prof, pid, (float(Vin_s), float(F_s), float(R_s), float(V_s))))
    return out


def item_f(rows: Rows) -> dict:
    v = nm.variant("N4-K4")
    states = _contact_states()
    info = dict(states=[dict(profile=a, point_id=b, Vin=c[0], F=c[1], R=c[2], V=c[3],
                             x_float64=c[1] + c[2]) for a, b, c in states])
    with mp.workdps(DPS_LAWS):
        for prof, pid0, (Vin, F, R, V) in states:
            p = nm.profile(prof)
            pm = M.P(prof)
            mF, mR, mV, mVin = (mp.mpf(q) for q in (F, R, V, Vin))
            # (i) hold and free RHS, and H, at the contact state
            ins = (Vin, F, R, V)
            pid = f"f1_{pid0}"
            Href = M.H_contact(mF, mR, mV, mVin, pm, "G")
            rows.add("3f1_K4", prof, pid, "N4-K4", ins, "H", "1/s", Href, nm.contact_H(F, R, V, Vin, p, "G"))
            rows.add("3f1_K4", prof, pid, "N4-K4 (touch rule)", ins, "mode_hold_at_touch", "flag",
                     int(Href > 0), int(nm.k4_mode_at_touch(F, R, V, Vin, p, v) == nm.MODE_HOLD), flag=True)
            _hold_rows(rows, "3f1_K4", prof, pid, "N4-K4 hold", ins, M.k4_hold_rhs(mVin, mF, mR, mV, pm),
                       p, Vin, F, R, V)
            _free_rows(rows, "3f1_K4", prof, pid, "N4-K4 free", ins, M.k4_free_rhs(mVin, mF, mR, mV, pm),
                       p, v, Vin, F, R, V)
            # (ii) the same (F, R, V) at Vin = 0 (pulse-off): H = -d < 0, the free RHS applies
            ins0 = (0.0, F, R, V)
            pid = f"f2_{pid0}_Vin0"
            H0 = M.H_contact(mF, mR, mV, mp.mpf(0), pm, "G")
            rows.add("3f2_K4", prof, pid, "N4-K4", ins0, "H", "1/s", H0, nm.contact_H(F, R, V, 0.0, p, "G"))
            rows.add("3f2_K4", prof, pid, "N4-K4 (edge rule)", ins0, "hold_kept_at_edge", "flag",
                     int(H0 > 0), int(nm.k4_mode_after_edge(F, R, V, 0.0, p, v, nm.MODE_HOLD) == nm.MODE_HOLD),
                     flag=True)
            _free_rows(rows, "3f2_K4", prof, pid, "N4-K4 free", ins0, M.k4_free_rhs(mp.mpf(0), mF, mR, mV, pm),
                       p, v, 0.0, F, R, V)
            # (iv) closed-form hold segment from this state (values of the hold flow)
            for tau in (1e-6, 1e-4, 1e-2):
                cf = nm.hold_closed_form(tau, R, V, Vin, p)
                cfm = M.hold_closed_form(mp.mpf(tau), mR, mV, mVin, pm)
                pid = f"f4_{pid0}_tau={tau:g}s"
                for q, u in (("R", "1"), ("F", "1"), ("V", "V")):
                    rows.add("3f4_K4", prof, pid, "N4-K4 hold (closed form)", ins, q, u, cfm[q], cf[q])
                rows.add("3f4_K4", prof, pid, "N4-K4 hold (closed form)", ins, "H_on_closed_form", "1/s",
                         M.H_contact(cfm["F"], cfm["R"], cfm["V"], mVin, pm, "G"),
                         nm.contact_H(cf["F"], cf["R"], cf["V"], Vin, p, "G"), bound=False,
                         note="diagnostic: the closed form describes the hold only while H > 0")
            cf = nm.hold_closed_form(0.0, R, V, Vin, p)
            cfm = M.hold_closed_form(mp.mpf(0), mR, mV, mVin, pm)
            for q, u in (("R_h", "1"), ("V_h", "V"), ("tau_h", "s")):
                rows.add("3f4_K4", prof, f"f4_{pid0}_constants", "N4-K4 hold (closed form)", ins, q, u,
                         cfm[q], cf[q])
        # (iii) point-5 (F, R) with V set by formula so that H = +1e-6 d and H = -1e-6 d
        f3 = []
        for prof in ("T7", "T1"):
            p = nm.profile(prof)
            pm = M.P(prof)
            Vin, F, R = (float(POINT5[k]) for k in ("Vin", "F", "R"))
            d = p.gamma1 * F + p.gamma2 * R
            for sgn, tag in ((1.0, "+1e-6"), (-1.0, "-1e-6")):
                V = Vin - p.alpha * d * (1.0 + sgn * 1e-6) / p.mu     # float64 construction
                ins = (Vin, F, R, V)
                mF, mR, mV, mVin = (mp.mpf(q) for q in (F, R, V, Vin))
                Href = M.H_contact(mF, mR, mV, mVin, pm, "G")
                dref = pm["gamma1"] * mF + pm["gamma2"] * mR
                Hp = nm.contact_H(F, R, V, Vin, p, "G")
                pid = f"f3_point5_H={tag}d"
                mode_p = nm.k4_mode_at_touch(F, R, V, Vin, p, v)
                rows.add("3f3_K4", prof, pid, "N4-K4 (touch rule)", ins, "mode_hold_at_touch", "flag",
                         int(Href > 0), int(mode_p == nm.MODE_HOLD), flag=True)
                rows.add("3f3_K4", prof, pid, "N4-K4", ins, "H", "1/s", Href, Hp, bound=False,
                         note="report-only: H = +-1e-6 d is cancellation-limited in binary64 (about "
                              "u d / |H| = 1e6 u); the bound entries are the mode flag and the RHS")
                rows.add("3f3_K4", prof, pid, "N4-K4", ins, "H_over_d", "1", Href / dref, Hp / d, bound=False,
                         note="report-only (construction check)")
                if Href > 0:
                    _hold_rows(rows, "3f3_K4", prof, pid, "N4-K4 hold (selected)", ins,
                               M.k4_hold_rhs(mVin, mF, mR, mV, pm), p, Vin, F, R, V)
                else:
                    _free_rows(rows, "3f3_K4", prof, pid, "N4-K4 free (selected)", ins,
                               M.k4_free_rhs(mVin, mF, mR, mV, pm), p, v, Vin, F, R, V)
                # the RHS the primary itself selects (law_eval resolves the mode from the state)
                le = nm.law_eval(Vin, F, R, V, p, v)
                f3.append(dict(profile=prof, case=tag, V=V, H_ref=float(Href), H_primary=Hp,
                               H_over_d_ref=float(Href / dref), mode_ref="hold" if Href > 0 else "free",
                               mode_primary=mode_p, law_eval_mode=le["mode"]))
        info["f3_states"] = f3
        # (v) the corner F = 0, R = 1, V of point 5, Vin = 0.5 V: hold RHS as a function
        for prof in ("T7", "T1"):
            p = nm.profile(prof)
            pm = M.P(prof)
            Vin, V = float(POINT5["Vin"]), float(POINT5["V"])
            F, R = 0.0, 1.0
            ins = (Vin, F, R, V)
            mF, mR, mV, mVin = (mp.mpf(q) for q in (F, R, V, Vin))
            _hold_rows(rows, "3f5_K4", prof, "f5_corner_F0_R1", "N4-K4 hold", ins,
                       M.k4_hold_rhs(mVin, mF, mR, mV, pm), p, Vin, F, R, V)
            rows.add("3f5_K4", prof, "f5_corner_F0_R1", "N4-K4", ins, "H", "1/s",
                     M.H_contact(mF, mR, mV, mVin, pm, "G"), nm.contact_H(F, R, V, Vin, p, "G"), bound=False,
                     note="reported: the vector evaluates the hold RHS whatever H is (A07.9 (f)(v))")
    return info


# ---------------------------------------------------------------------------------------------
# 3(g): U-floor vectors (N6F-K4 and N6F-JMP)
# ---------------------------------------------------------------------------------------------

def item_g(rows: Rows) -> dict:
    cases = [
        ("g1_point12", POINT12["V"], "point 12: F = 0, V > Vin, f < 0 (floor RHS)"),
        ("g2_point12_V=Vin-0.01", None, "point 12 with V = Vin - 0.01 V, f > 0 (free RHS)"),
        ("g3_point12_V=Vin", POINT12["Vin"], "point 12 with V = Vin, f = 0 (dF/dt = 0 in either mode)"),
        ("g4_point1", None, "point 1: F = 0, V < Vin (free RHS, equal to N4)"),
    ]
    info = []
    with mp.workdps(DPS_LAWS):
        for vname in ("N6F-K4", "N6F-JMP"):
            v = nm.variant(vname)
            for prof in ("T7", "T1"):
                p = nm.profile(prof)
                pm = M.P(prof)
                for k, (pid, Vs, desc) in enumerate(cases, start=1):
                    item = f"3g{k}_Ufloor"
                    if pid.startswith("g4"):
                        Vin, F, R, V = (float(POINT1[q]) for q in ("Vin", "F", "R", "V"))
                    else:
                        Vin, F, R = (float(POINT12[q]) for q in ("Vin", "F", "R"))
                        V = float(Vs) if Vs is not None else Vin - 0.01
                    ins = (Vin, F, R, V)
                    mF, mR, mV, mVin = (mp.mpf(q) for q in (F, R, V, Vin))
                    fref = M.floor_f(mR, mV, mVin, pm, "U")
                    fp = nm.floor_rate(R, V, Vin, p, v.field)
                    rows.add(item, prof, pid, vname, ins, "f", "1/s", fref, fp)
                    # mode rule at F = 0 from each mode: f < 0 floor, f > 0 free, f = 0 unchanged
                    for frm, tag in ((nm.MODE_FREE, "from_free"), (nm.MODE_FLOOR, "from_floor")):
                        if fref < 0:
                            ref_floor = 1
                        elif fref > 0:
                            ref_floor = 0
                        else:
                            ref_floor = int(frm == nm.MODE_FLOOR)
                        rows.add(item, prof, pid, f"{vname} (floor rule)", ins, f"mode_floor_{tag}", "flag",
                                 ref_floor, int(nm.floor_mode_at_F0(R, V, Vin, p, v, frm) == nm.MODE_FLOOR),
                                 flag=True)
                    if fref < 0 or fref == 0:
                        ref_fl = M.floor_rhs(mVin, mF, mR, mV, pm)
                        dF, dR, dV, Rd = nm.mode_rhs(Vin, F, R, V, p, v, nm.MODE_FLOOR)
                        prim = dict(Rd_ohm=Rd, dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV)
                        for q, u in RHS_Q:
                            rows.add(item, prof, pid, f"{vname} floor", ins, q, u, ref_fl[q], prim[q])
                    if fref > 0 or fref == 0:
                        _free_rows(rows, item, prof, pid, f"{vname} free", ins,
                                   M.k4_free_rhs(mVin, mF, mR, mV, pm, "U"), p, v, Vin, F, R, V)
                    le = nm.law_eval(Vin, F, R, V, p, v)
                    rec = dict(law=vname, profile=prof, case=pid, description=desc, Vin=Vin, F=F, R=R, V=V,
                               f_ref=float(fref), f_primary=fp, law_eval_mode=le["mode"])
                    if pid.startswith("g4"):
                        n4 = nm.core_eval(Vin, F, R, V, p, nm.variant("N4"))
                        rec["bit_identical_to_N4_core_eval"] = bool(
                            (le["dFdt_per_s"], le["dRdt_per_s"], le["dVdt_V_per_s"]) ==
                            (n4["dFdt_per_s"], n4["dRdt_per_s"], n4["dVdt_V_per_s"]))
                    info.append(rec)
    return dict(cases=info)


# ---------------------------------------------------------------------------------------------
# item 5: pre-contact identity on the item's random states, extended (x < 1)
# ---------------------------------------------------------------------------------------------

ITEM4_LAWS = [("N4", None), ("N6C", None), ("LEG", None), ("N4L", None), ("N4-JMP", None), ("N6C-JMP", None),
              ("GUARD", None)] + [("N4-FLR", r) for r in (1.0, 0.1, 0.01, 0.001, 1e-4)] + [("N6C-FLR", 0.01)]
ITEM5_OLD = [("N6C", None), ("LEG", None), ("N4L", None), ("N4-JMP", None)] + \
            [("N4-FLR", r) for r in (1.0, 0.1, 0.01, 0.001, 1e-4)]
ITEM5_NEW = ["N4-K4", "N6F-K4", "N6F-JMP"]


def item5_states(seed: int = ITEM5_SEED) -> list[tuple[float, float, float, float]]:
    """The 1000 item-5 states of ``gate_neu.run_items_456``: the item-4 draws are replayed first
    (same law list and order, same ``continue`` rule), then the item-5 draws."""
    rng = np.random.default_rng(seed)
    for prof in ("T1", "T7P"):
        p = nm.profile(prof)
        xs = nm.x_star(p)
        for vn, rho in ITEM4_LAWS:
            v = nm.variant(vn, rho)
            for _Vin in (0.1, 0.5, 1.0):
                xmax_hi = xs if v.resistance == "S4" else 1.05
                for lo, hi in ((0.0, 1.0), (1.0, xmax_hi)):
                    for _ in range(5):
                        x = lo + (hi - lo) * rng.uniform(0.0, 1.0) if hi > lo else lo
                        if v.resistance == "S4" and x >= xs:
                            continue
                        rng.uniform(0.0, 1.0)
    states = []
    for i in range(1000):
        Vin = rng.uniform(0.0, 1.2)
        x = rng.uniform(0.0, 1.0)
        if i % 10 == 0:
            x = 1.0
        f = rng.uniform(0.0, 1.0)
        V = rng.uniform(0.0, Vin)
        if i % 10 == 1:
            V = Vin
        if i % 10 == 2:
            V = 0.0
        states.append((Vin, f * x, x - f * x, V))
    return states


class _Abort(Exception):
    pass


def captured_gate_states(scratch: Path) -> list[tuple[float, float, float, float]]:
    """Cross-check of :func:`item5_states`: run ``gate_neu.run_items_456`` with ``core_eval``
    wrapped to record its calls and ``simulate`` replaced by an abort, so items 4 and 5 run as
    written and the item-6 trajectory is never integrated (nothing is written: the function
    writes its JSON only after item 6). Returns the item-5 states of profile T1."""
    from . import gate_neu
    calls = []
    orig_core, orig_sim = nm.core_eval, nm.simulate

    def core_rec(Vin, F, R, V, p, v):
        calls.append((Vin, F, R, V, v.name, p.name))
        return orig_core(Vin, F, R, V, p, v)

    def sim_abort(*a, **k):
        raise _Abort()

    nm.core_eval, nm.simulate = core_rec, sim_abort
    try:
        gate_neu.run_items_456(scratch, seed=ITEM5_SEED)
    except _Abort:
        pass
    finally:
        nm.core_eval, nm.simulate = orig_core, orig_sim
    n4 = len(calls) - 20000 - 6000          # item 5: 2 x 1000 x 10 calls; item 6: 2 x 1000 x 3 calls
    sl = calls[n4:n4 + 10000:10]
    if not all(c[4] == "N4" and c[5] == "T1" for c in sl):
        raise RuntimeError("captured call layout differs from the expected item-5 layout")
    return [c[:4] for c in sl]


def item5(scratch: Path) -> dict:
    states = item5_states()
    cap = captured_gate_states(scratch)
    same_states = len(cap) == len(states) and all(
        a == b and all(math.copysign(1.0, x) == math.copysign(1.0, y) for x, y in zip(a, b))
        for a, b in zip(states, cap))
    res = dict(seed=ITEM5_SEED, n_states=len(states), states_match_gate_neu_capture=bool(same_states),
               restriction_new_laws="generator x < 1 (i % 10 != 0) and F + R < 1 in binary64",
               rule="identical RHS (bit-identical, same arithmetic; otherwise rel 1e-14) for the new laws "
                    "against N4 (S07 S7-C0 item 5, A07.9)")
    old = dict(laws=[f"{n}{'' if r is None else f'({r:g})'}" for n, r in ITEM5_OLD], n_compared=0,
               n_bit_identical=0, max_rel_diff=0.0)
    new = {n: dict(n_compared=0, n_bit_identical=0, max_rel_diff=0.0, modes={}, n_states_excluded_x1=0)
           for n in ITEM5_NEW}
    for prof in ("T1", "T7P"):
        p = nm.profile(prof)
        for i, (Vin, F, R, V) in enumerate(states):
            refd = nm.core_eval(Vin, F, R, V, p, nm.variant("N4"))
            ref = np.array([refd["dFdt_per_s"], refd["dRdt_per_s"], refd["dVdt_V_per_s"]])
            for vn, rho in ITEM5_OLD:
                d = nm.core_eval(Vin, F, R, V, p, nm.variant(vn, rho))
                vec = np.array([d["dFdt_per_s"], d["dRdt_per_s"], d["dVdt_V_per_s"]])
                old["n_compared"] += 1
                old["n_bit_identical"] += int(np.array_equal(vec, ref))
                nz = np.abs(ref) > 0
                if nz.any():
                    old["max_rel_diff"] = max(old["max_rel_diff"],
                                              float(np.max(np.abs(vec - ref)[nz] / np.abs(ref[nz]))))
            in_range = (i % 10 != 0) and (F + R < 1.0)
            for vn in ITEM5_NEW:
                if not in_range:
                    new[vn]["n_states_excluded_x1"] += 1
                    continue
                le = nm.law_eval(Vin, F, R, V, p, nm.variant(vn))       # own mode dispatch
                vec = np.array([le["dFdt_per_s"], le["dRdt_per_s"], le["dVdt_V_per_s"]])
                r_ = new[vn]
                r_["modes"][le["mode"]] = r_["modes"].get(le["mode"], 0) + 1
                r_["n_compared"] += 1
                r_["n_bit_identical"] += int(np.array_equal(vec, ref))
                nz = np.abs(ref) > 0
                if nz.any():
                    r_["max_rel_diff"] = max(r_["max_rel_diff"],
                                             float(np.max(np.abs(vec - ref)[nz] / np.abs(ref[nz]))))
    old["passed"] = old["n_bit_identical"] == old["n_compared"] or old["max_rel_diff"] <= ITEM456_REL
    for vn in ITEM5_NEW:
        r_ = new[vn]
        r_["n_states_excluded_x1"] //= 2          # counted once per profile
        r_["passed"] = (r_["n_compared"] > 0 and r_["modes"] == {nm.MODE_FREE: r_["n_compared"]} and
                        (r_["n_bit_identical"] == r_["n_compared"] or r_["max_rel_diff"] <= ITEM456_REL))
    res["existing_laws_regression"] = old
    res["new_laws"] = new
    res["passed"] = bool(same_states and old["passed"] and all(new[vn]["passed"] for vn in ITEM5_NEW))
    return res


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------

def _rows_csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")     # the specs CSV uses CRLF (csv default)
    for row in rows:
        w.writerow([row[c] for c in KEY_COLS] + [row["ref_str"]])
    return buf.getvalue()


def append_specs(bound_rows: list[dict]) -> dict:
    """A07.9: append the new rows to ``specs/testvec_s07_contact.csv``; existing rows unchanged."""
    old = SPECS_CSV.read_bytes()
    old_sha = hashlib.sha256(old).hexdigest()
    text = old.decode()
    existing = list(csv.DictReader(io.StringIO(text)))
    present = [r for r in existing if r["item"].startswith(NEW_ITEM_PREFIXES)]
    new_text = _rows_csv_text(bound_rows)
    if present:
        tail = "".join(_rows_csv_text([dict(r, ref_str=r["value_mp50"])]) for r in present)
        if tail != new_text:
            raise RuntimeError("A07 rows already present in the specs CSV and they differ; not appended")
        return dict(appended=False, reason="identical A07 rows already present", sha256=old_sha,
                    n_rows_total=len(existing))
    if not text.endswith("\r\n"):
        raise RuntimeError("specs CSV does not end with a newline")
    blob = old + new_text.encode()
    SPECS_CSV.write_bytes(blob)
    after = SPECS_CSV.read_bytes()
    prefix_ok = after[:len(old)] == old and hashlib.sha256(after[:len(old)]).hexdigest() == old_sha
    return dict(appended=True, n_rows_before=len(existing), n_rows_appended=len(bound_rows),
                n_rows_after=len(existing) + len(bound_rows), sha256_before=old_sha,
                sha256_after=hashlib.sha256(after).hexdigest(), existing_bytes_unchanged=bool(prefix_ok))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--append-specs", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "_scratch_item5"
    scratch.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    rows = Rows()
    info_c = item_c_prime(rows)
    info_f = item_f(rows)
    info_g = item_g(rows)
    evaluate(rows)
    res5 = item5(scratch)
    try:
        scratch.rmdir()
    except OSError:
        pass
    groups = {"3(c')": ("3c'_",), "3(f)": ("3f",), "3(g)": ("3g",)}
    verdict = {}
    for g, pref in groups.items():
        rs = [r for r in rows.rows if r["item"].startswith(pref)]
        b = [r for r in rs if r["bound"]]
        fails = [f"{r['item']}|{r['profile']}|{r['point_id']}|{r['law']}|{r['quantity']}" for r in b if not r["ok"]]
        verdict[g] = dict(n_bound=len(b), n_report_only=len(rs) - len(b), n_fail=len(fails), fails=fails,
                          max_rel_err_bound=max((r["err"] for r in b if r["kind"] == "rel"), default=0.0),
                          max_abs_err_at_zero=max((r["err"] for r in b if r["kind"] == "abs_at_zero"), default=0.0),
                          wt_checked=sum(1 for r in b if r["ok_wt"] is not None),
                          wt_fail=sum(1 for r in b if r["ok_wt"] is False),
                          passed=not fails)
    verdict["5"] = dict(passed=res5["passed"])
    bound = [r for r in rows.rows if r["bound"]]
    # files ---------------------------------------------------------------------------------------
    ref_path = out / "testvec_s07_contact_A07_rows.csv"
    with open(ref_path, "w", newline="") as fh:
        fh.write(",".join(KEY_COLS + ["value_mp50"]) + "\r\n")
        fh.write(_rows_csv_text(bound))
    vec_path = out / "c0_primary_vectors.csv"
    with open(vec_path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(KEY_COLS + ["value_mp50", "primary_float64", "bound", "err_kind", "err", "pass_mneu8",
                               "wt_kind", "wt_limit", "wt_err", "pass_wt", "pass", "note"])
        for r in rows.rows:
            prim = str(int(r["prim"])) if r["flag"] else _r(r["prim"])
            w.writerow([r[c] for c in KEY_COLS] + [r["ref_str"], prim, int(r["bound"]), r["kind"], _r(r["err"]),
                        int(r["ok_mneu"]), r["wt_kind"], "" if r["wt_limit"] == "" else _r(r["wt_limit"]),
                        "" if r["wt_err"] == "" else _r(r["wt_err"]),
                        "" if r["ok_wt"] is None else int(r["ok_wt"]), int(r["ok"]), r["note"]])
    (out / "c0_primary_item5.json").write_text(json.dumps(res5, indent=1))
    spec_append = append_specs(bound) if a.append_specs else dict(appended=False, reason="--append-specs not given")
    files_hash = {"PartII_sims/" + str(pth.relative_to(SIMS)): _sha(pth) for pth in
                  (SPECS / "newspec_section07.md", SPECS / "model_1m1t1r_neuron.md",
                   SIMS / "verify" / "amendments" / "A07_section7_rulings.md",
                   SIMS / "verify" / "amendments" / "A07_runlist.md", TOL_PATH,
                   HERE / "neuron.py", HERE / "neuron_mpref.py", Path(__file__).resolve())}
    frozen = TOL["sources_sha256"]
    summary = dict(
        task="S7-C0 items 3(c'), 3(f), 3(g) and item 5 (A07.9), primary",
        verdict=verdict, all_passed=all(v_["passed"] for v_ in verdict.values()),
        acceptance=dict(vectors=C0["vectors"], items_4_to_6=C0["items_4_to_6"]["rule"],
                        wt="WT1 / WT3(b) limits of verify/s07_tolerances.json (wt_limits) on the 3(c') rows"),
        reference=f"neuron_mpref (mpmath {mp.__version__}): {DPS_LAWS} digits for 3(f), 3(g); {DPS_W} digits for "
                  "3(c') (A07.8 closed form, principal-branch lambertw); exact binary64 inputs",
        n_rows=len(rows.rows), n_bound=len(bound),
        info={"3(c')": info_c, "3(f)": info_f, "3(g)": info_g},
        item5=dict(passed=res5["passed"], states_match_gate_neu_capture=res5["states_match_gate_neu_capture"],
                   new_laws={k: dict(n_compared=v_["n_compared"], n_bit_identical=v_["n_bit_identical"],
                                     modes=v_["modes"], passed=v_["passed"]) for k, v_ in res5["new_laws"].items()},
                   existing_laws_regression=dict(n_compared=res5["existing_laws_regression"]["n_compared"],
                                                 n_bit_identical=res5["existing_laws_regression"]["n_bit_identical"],
                                                 passed=res5["existing_laws_regression"]["passed"])),
        specs_csv_append=spec_append,
        files_sha256=files_hash,
        frozen_source_hashes_match={k: (files_hash.get(k) == h_) if k in files_hash else "not hashed here"
                                    for k, h_ in frozen.items()},
        tolerances_sha256_file=(SIMS / "verify" / "s07_tolerances.sha256").read_text().strip(),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         mpmath=mp.__version__, platform=platform.platform()),
        trajectories_integrated=0,
        wall_time_s=time.perf_counter() - t0,
        outputs=[str(pth) for pth in (ref_path, vec_path, out / "c0_primary_item5.json",
                                                        out / "c0_primary_summary.json")],
    )
    (out / "c0_primary_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(dict(verdict={k: v_["passed"] for k, v_ in verdict.items()},
                          counts={k: (v_.get("n_bound"), v_.get("n_fail")) for k, v_ in verdict.items()},
                          item5_states_match=res5["states_match_gate_neu_capture"],
                          specs_csv_append=spec_append, wall_s=summary["wall_time_s"]), indent=1))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
