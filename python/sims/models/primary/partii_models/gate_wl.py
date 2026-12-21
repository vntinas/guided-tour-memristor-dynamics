"""GATE-WL runner for the primary (Python) Wei Lu / Du 2017 implementation.

Implements inventory.md section 2.6 (GATE-WL), model spec ``model_weilu_du2017.md``:

* TV-W1   ``specs/testvec_weilu_du2017.csv``  (289 rows, groups G1-G10)       -> ``tv_w1.csv``
* TV-W2   B5-E0 unit vectors, ``newspec_box5.md`` 7.2                          -> ``tv_w2.json`` / ``tv_w2_flat.csv``
          bare I / dI/dV / dI/dw / f / df/dw: w x V declared grid for the Du law (variants I, II) AND PI-ref
          (PI-ref also at 0.5 and 2.0 V for the x*(V) check); loaded V_m / residual / dV_m/dw / F / dF/dw:
          variants I, II and PI-ref x OP-A, OP-P x rho pilot grid (PI-ref with its own R_ref, S-1)
* RT-W1   G5: 10 write pulses 1.5 V / 1 ms at 500, 100, 20 Hz, DU_nat + DU_lit   -> ``rt_w1.json``
* RT-W2   G6: 100 Hz write + read train, DU_nat + DU_lit                         -> ``rt_w2.json``
* RT-W3   loaded node, rho = 1, 50 periods at 500 Hz, variant I (DU_nat), from rest (OP-A and OP-P)
                                                                                   -> ``rt_w3.json``

Plus ``tv_w1_selfcheck.csv`` / ``selfcheck.json`` (comparison with the testvec acceptance column using
the tolerances of model_weilu_du2017.md section 8; nothing is tuned), ``reconciliation.json`` (the pre-coding
newspec_box5 vs model_weilu_du2017 comparison) and ``metadata.json``.

The primary value of every time-evolution row (G4-G6) is the exact segment solution (E1); the ODE route
(DOP853, B5:7) is reported next to it.  JART guards do not apply to this model.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq

from . import weilu as W
from . import weilu_mpref as M

# ---------------------------------------------------------------------------
# tolerances (model_weilu_du2017.md section 8, inventory.md 2.6; never relaxed)
# ---------------------------------------------------------------------------
TOLERANCES = {
    "TV-W1": {
        "G1_G2_G3_G8_G9_G10": {"rel": 1e-12, "abs_where_ref_is_zero": 1e-15},
        "G4_G5_G6_closed_form": {"rel": 1e-9, "abs_where_ref_is_exactly_0_or_1": 1e-9},
        "G4_G5_G6_ode": {"rel": 1e-6, "abs_where_ref_is_exactly_0_or_1": 1e-9},
        "G7_voltage": {"abs_V": 1e-9, "NO_SOLUTION": "must be reported as no solution, never as a number"},
        "G7_dxdt": {"rel": 1e-9, "abs_where_ref_is_zero": 1e-15,
                    "note": "NOT declared in section 8; the G7 voltage tolerance (1e-9) is propagated"},
    },
    "TV-W2": {
        "primary_vs_independent_rel": 1e-12,
        "derivative_vs_central_difference": {"rel": 1e-7, "applies_where": "|value| > 1e-6 * grid_max",
                                            "abs_otherwise": "1e-6 * grid_max"},
        "kvl_residual_V": 1e-12,
        "PI_xstar_vs_90sinh_rel": 1e-14,
        "dI_dw_positive_for_V_gt_0": True,
        "closed_form_vs_numeric_Vs_sat_V": 1e-10,
    },
    "RT-W1": {"closed_form_rel": 1e-9, "ode_rel": 1e-6, "bound_rows_abs": 1e-9},
    "RT-W2": {"closed_form_rel": 1e-9, "ode_rel": 1e-6, "bound_rows_abs": 1e-9},
    "RT-W3": {"w_n_abs": 1e-8, "y_n_rel": 1e-7, "source": "inventory.md 2.6 / newspec_box5.md 8 (V1)"},
}

#: primary integrator settings (newspec_box5.md section 7: DOP853, rtol 1e-10, atol 1e-13, Brent xtol 1e-15 V)
ODE = W.OdeSettings(method="DOP853", rtol=1e-10, atol=1e-13, kvl_xtol=1e-15)

W1_TIME_GROUPS = ("G4_segment", "G5_train", "G6_readtrain")


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _f(s: str):
    return float(s) if s != "" else None


def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, (int, str)):
        return str(x)
    return repr(float(x))


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(v) for v in r])


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, mp.mpf):
        return float(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _relerr(a: float, b: float) -> float:
    """|a - b| / |b|, or |a - b| when b == 0."""
    return abs(a - b) / abs(b) if b != 0.0 else abs(a - b)


# ---------------------------------------------------------------------------
# TV-W1
# ---------------------------------------------------------------------------
_RATE_RE = re.compile(r"(\d+)\s*Hz")
_N_RE = re.compile(r"n=(\d+)")

G5_PULSE = dict(Vw=1.5, tw=1.0e-3)                    # W:8 group table: 1.5 V / 1 ms write pulses
G6_PULSE = dict(Vw=1.5, tw=1.0e-3, Vr=0.6, tr=0.5e-3, tg1=0.0, T=0.01)   # 100 Hz, read immediately after


class _TrainCache:
    """Trains of groups G5 / G6 built once from the group definition (not from per-row columns)."""

    def __init__(self, settings: W.OdeSettings):
        self.settings = settings
        self.cf, self.ode, self.mp = {}, {}, {}

    def protocol(self, group: str, rate: int) -> W.Protocol:
        if group == "G5_train":
            return W.Protocol(T=1.0 / rate, read=False, **G5_PULSE)
        assert group == "G6_readtrain" and rate == 100
        return W.Protocol(read=True, **G6_PULSE)

    def get(self, group: str, conv: str, rate: int):
        key = (group, conv, rate)
        if key not in self.cf:
            p, proto = W.CONVENTIONS[conv], self.protocol(group, rate)
            self.cf[key] = W.train_closed_form(p, proto, 10, 0.0)
            node = W.Node(p, 0.0, replace(self.settings, max_step=proto.max_step))
            self.ode[key] = W.run_train(node, proto, 10, 0.0)
            self.mp[key] = M.train(p, proto.stages(), 10, 0.0)
        return self.cf[key], self.ode[key], self.mp[key]


def _train_pick(q: str, tr: dict, n: int):
    """Select the quantity named by a G5/G6 quantity string from a train record (index n-1)."""
    if q.startswith("x end of write pulse"):
        return tr["x_after_write"][n - 1] if "x_after_write" in tr else tr["w_after_write"][n - 1]
    if q.startswith("x end of period"):
        return tr["x_end_period"][n - 1] if "x_end_period" in tr else tr["w_end_period"][n - 1]
    if q.startswith("x end of read pulse") or q.startswith("I_read end of read pulse"):
        return tr["x_end_read"][n - 1] if "x_end_read" in tr else tr["w_end_read"][n - 1]
    raise KeyError(q)


def _mp_stage_key(q: str) -> str:
    return "W" if "write" in q else ("R" if "read" in q else "Z")


def _ode_segment(x0: float, V: float, dt: float, p: W.WLParams, settings: W.OdeSettings) -> float:
    node = W.Node(p, 0.0, replace(settings, max_step=min(dt, 1.0e-3) / 20.0))
    return W.integrate_stage(node, x0, V, dt).w_end


def _mp_dxdt(x, V, p) -> float:
    d = M.drift(V, p) - M._m(x) / M._m(p.tau)
    if x == 1.0 and d > 0:
        d = mp.mpf(0)
    elif x == 0.0 and d < 0:
        d = mp.mpf(0)
    return d


def compute_row(r: dict, tc: _TrainCache) -> dict:
    """Primary value (float64), optional ODE value, and the 40-digit transcription for one TV-W1 row."""
    g, conv, q = r["group"], r["convention"], r["quantity"]
    p = W.CONVENTIONS.get(conv)               # 'DU_SI' (group G10) has no device parameters, only R(w)
    assert p is not None or g == "G10_Rw", f"unknown convention {conv}"
    x, V, i_in, RL, t, x0 = (_f(r[k]) for k in ("x", "V_V", "I_in_A", "R_L_ohm", "t_s", "x0"))
    out = {"value": None, "value_ode": None, "value_mp": None, "method": ""}
    if g == "G1_I":
        out.update(value=W.conduction(x, V, p), value_mp=M.conduction(x, V, p), method="C1")
    elif g == "G2_dxdt":
        out.update(value=W.dxdt_partI(x, V, p, win=True), value_mp=_mp_dxdt(x, V, p), method="W3.4 guard")
    elif g == "G3_xstar":
        if q.startswith("x*"):
            out.update(value=W.x_star(V, p), value_mp=M.x_star(V, p), method="tau*D(V)")
        else:
            out.update(value=W.v_sat(p), value_mp=M.v_sat(p), method="asinh(1/(2 lam tau))/eta")
    elif g == "G4_segment":
        cf, _ = W.segment_closed_form(x0, V, t, p)
        mp_val = M.segment(x0, V, t, p)
        out.update(value=cf, value_ode=_ode_segment(x0, V, t, p, tc.settings), value_mp=mp_val,
                   method="E1 closed form; ODE=DOP853")
    elif g in ("G5_train", "G6_readtrain"):
        if g == "G6_readtrain":
            rate = 100                          # W:8 group table: G6 is the 100 Hz train (I_read rows carry no rate note)
        else:
            rate = int(_RATE_RE.search(r["notes"]).group(1))     # G5: "500 Hz, period 2 ms" etc.
        n = int(_N_RE.search(q).group(1))
        cf, ode, mpt = tc.get(g, conv, rate)
        proto = tc.protocol(g, rate)
        # sanity: the t_s column must equal the protocol's time for this sample
        if q.startswith("x end of write pulse"):
            t_exp = (n - 1) * proto.T + proto.tw
        elif q.startswith("x end of period"):
            t_exp = n * proto.T
        else:
            t_exp = (n - 1) * proto.T + proto.tw + proto.tg1 + proto.tr
        assert abs(t_exp - t) <= 1e-12, f"{r['id']}: t_s {t} != protocol time {t_exp}"
        key = _mp_stage_key(q)
        xcf, xode = _train_pick(q, cf, n), _train_pick(q, ode, n)
        xmp = mpt[n - 1][key]
        if q.startswith("I_read"):
            Vr = proto.Vr
            out.update(value=W.conduction(xcf, Vr, p), value_ode=W.conduction(xode, Vr, p),
                       value_mp=M.conduction(xmp, Vr, p), method="C1 at 0.6 V on E1 state; ODE=DOP853")
        else:
            out.update(value=xcf, value_ode=xode, value_mp=xmp, method="E1 chain; ODE=DOP853")
    elif g == "G7_inverse":
        v = W.inverse_voltage(x, i_in, p, xtol=1e-15)
        if q.startswith("V solving"):
            vm = M.inverse_voltage(x, i_in, p)
            out.update(value="NO_SOLUTION" if v is None else v,
                       value_mp="NO_SOLUTION" if vm is None else vm, method="Brent, doubling bracket")
        else:
            assert v is not None, f"{r['id']}: dxdt requested at a NO_SOLUTION input"
            vm = M.inverse_voltage(x, i_in, p)
            out.update(value=W.dxdt_partI(x, v, p, win=True), value_mp=_mp_dxdt(x, vm, p),
                       method="dxdt_partI at Brent V")
    elif g == "G8_loaded":
        Vm, res = W.solve_kvl(x, V, RL, p, xtol=1e-15)
        Vm_mp = M.loaded_vm(x, V, RL, p)
        if q.startswith("V_m"):
            out.update(value=Vm, value_mp=Vm_mp, method="Brent+Newton on [min(0,Vin),max(0,Vin)]")
        elif q.startswith("I "):
            out.update(value=W.conduction(x, Vm, p), value_mp=M.conduction(x, Vm_mp, p), method="I(x,V_m)")
        else:
            out.update(value=W.dxdt_partI(x, Vm, p, win=True), value_mp=_mp_dxdt(x, Vm_mp, p),
                       method="dxdt_partI at V_m")
    elif g == "G9_Rm":
        out.update(value=W.r_m(x, V, p), value_mp=M._m(V) / M.conduction(x, V, p), method="V/I(x,V)")
    elif g == "G10_Rw":
        out.update(value=W.window_R(x), value_mp=1 - mp.exp(3 * M._m(x)) / mp.exp(3), method="SI Eq. 4")
    else:
        raise KeyError(g)
    return out


def tolerance_for(group: str, quantity: str, ref, route: str) -> dict:
    """Acceptance rule for one row (model_weilu_du2017.md section 8)."""
    if ref == "NO_SOLUTION":
        return {"kind": "string", "tol": None}
    if group == "G7_inverse":
        if quantity.startswith("V solving"):
            return {"kind": "abs", "tol": 1e-9}
        return {"kind": "abs0_rel", "rel": 1e-9, "abs": 1e-15}
    if group in W1_TIME_GROUPS:
        rel = 1e-9 if route == "closed" else 1e-6
        if ref in (0.0, 1.0):
            return {"kind": "abs", "tol": 1e-9}
        return {"kind": "rel", "tol": rel}
    return {"kind": "abs0_rel", "rel": 1e-12, "abs": 1e-15}


def judge(value, ref, tol: dict) -> tuple[float, float, bool]:
    """Return ``(abs_err, rel_err, pass)``."""
    if tol["kind"] == "string":
        ok = isinstance(value, str) and value == ref
        return (0.0 if ok else math.inf), (0.0 if ok else math.inf), ok
    if isinstance(value, str):
        return math.inf, math.inf, False
    a = abs(value - ref)
    rel = a / abs(ref) if ref != 0.0 else a
    if tol["kind"] == "abs":
        return a, rel, a <= tol["tol"]
    if tol["kind"] == "rel":
        return a, rel, rel <= tol["tol"]
    # abs0_rel: relative, or absolute where the reference is exactly zero
    return a, rel, (a <= tol["abs"]) if ref == 0.0 else (rel <= tol["rel"])


def run_tv_w1(rows: list[dict]) -> tuple[list[str], list[list], list[str], list[list], dict]:
    """Evaluate all TV-W1 rows; returns output table, self-check table and a summary."""
    tc = _TrainCache(ODE)
    tc_rerun = _TrainCache(ODE.divided(10.0))
    per = {}
    out_rows, chk_rows = [], []
    mp_worst = {}
    for r in rows:
        res = compute_row(r, tc)
        g = r["group"]
        ref_raw = r["value"]
        ref = ref_raw if ref_raw == "NO_SOLUTION" else float(ref_raw)
        # self-check against the testvec acceptance column
        route = "closed"
        tol = tolerance_for(g, r["quantity"], ref, route)
        ea, er, ok = judge(res["value"], ref, tol)
        ode_cols = [None, None, None, None]
        if res["value_ode"] is not None:
            tol_o = tolerance_for(g, r["quantity"], ref, "ode")
            ea_o, er_o, ok_o = judge(res["value_ode"], ref, tol_o)
            ode_cols = [res["value_ode"], ea_o, er_o, ok_o]
        else:
            ok_o = True
        # 40-digit transcription of the equations
        if isinstance(res["value"], str):
            mp_err = 0.0 if res["value_mp"] == "NO_SOLUTION" else math.inf
        else:
            mp_err = float(abs(mp.mpf(repr(res["value"])) - res["value_mp"])
                           / (abs(res["value_mp"]) if res["value_mp"] != 0 else 1))
        s = per.setdefault(g, {"n": 0, "n_pass": 0, "worst_abs": ("", 0.0), "worst_rel": ("", 0.0),
                               "n_ode": 0, "n_ode_pass": 0, "worst_ode_rel": ("", 0.0),
                               "worst_ode_abs": ("", 0.0), "worst_mp_rel": ("", 0.0)})
        s["n"] += 1
        s["n_pass"] += int(ok)
        if math.isfinite(ea) and ea > s["worst_abs"][1]:
            s["worst_abs"] = (r["id"], ea)
        if math.isfinite(er) and er > s["worst_rel"][1]:
            s["worst_rel"] = (r["id"], er)
        if res["value_ode"] is not None:
            s["n_ode"] += 1
            s["n_ode_pass"] += int(ok_o)
            if ode_cols[2] > s["worst_ode_rel"][1]:
                s["worst_ode_rel"] = (r["id"], ode_cols[2])
            if ode_cols[1] > s["worst_ode_abs"][1]:
                s["worst_ode_abs"] = (r["id"], ode_cols[1])
        if mp_err > s["worst_mp_rel"][1]:
            s["worst_mp_rel"] = (r["id"], mp_err)
        out_rows.append([r["id"], g, r["convention"], r["quantity"], r["x"], r["V_V"], r["I_in_A"],
                         r["R_L_ohm"], r["t_s"], r["x0"], r["unit"], res["value"], res["value_ode"],
                         res["method"], "ok"])
        chk_rows.append([r["id"], g, r["convention"], r["quantity"], res["value"], ref_raw, ea, er,
                         tol["kind"], tol.get("tol", tol.get("rel")), ok, *ode_cols, mp_err])
    # tolerance rerun (ODE route divided by 10): change in every G4-G6 ODE value
    rerun_changes = []
    for r in rows:
        if r["group"] in W1_TIME_GROUPS:
            base = compute_row(r, tc)["value_ode"]
            alt = compute_row(r, tc_rerun)["value_ode"]
            rerun_changes.append((r["id"], abs(alt - base), _relerr(alt, base)))
    summary = {"groups": per, "n_rows": len(rows),
               "pass": all(s["n_pass"] == s["n"] and s["n_ode_pass"] == s["n_ode"] for s in per.values()),
               "rerun_ode_tolerances_div10": {
                   "ode_settings_primary": ODE.as_dict(), "ode_settings_rerun": ODE.divided(10.0).as_dict(),
                   "max_step_rule_used": {"G4_segment": "min(t, 1e-3 s)/20 per segment", "G5_train": "t_w/20 = 5e-5 s",
                                          "G6_readtrain": "min(t_w, t_r)/20 = 2.5e-5 s",
                                          "note": "the as_dict() 'max_step_s: null' entries above are the base "
                                                  "settings; the per-run limits are these rules (B5:7)"},
                   "rerun_note": "Zero change is genuine: segments are step-limited by max_step and DOP853 is 8th "
                                 "order, so the error sits at the rounding floor and the tolerance is not binding.",
                   "n_values": len(rerun_changes),
                   "max_abs_change": max(c[1] for c in rerun_changes),
                   "max_abs_change_id": max(rerun_changes, key=lambda c: c[1])[0],
                   "max_rel_change": max(c[2] for c in rerun_changes),
                   "max_rel_change_id": max(rerun_changes, key=lambda c: c[2])[0]}}
    summary["n_pass"] = sum(s["n_pass"] for s in per.values())
    hdr_out = ["id", "group", "convention", "quantity", "x", "V_V", "I_in_A", "R_L_ohm", "t_s", "x0", "unit",
               "value", "value_ode", "method", "status"]
    hdr_chk = ["id", "group", "convention", "quantity", "value", "value_testvec", "abs_err", "rel_err",
               "tol_kind", "tol", "pass", "value_ode", "ode_abs_err", "ode_rel_err", "ode_pass",
               "mp40_rel_diff"]
    return hdr_out, out_rows, hdr_chk, chk_rows, summary


# ---------------------------------------------------------------------------
# TV-W2  (newspec_box5.md 7.2)
# ---------------------------------------------------------------------------
W_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
V_GRID = [0.0, 0.3, 0.6, 0.8, 1.0, 1.2, 1.4, 1.5, 1.8]
RHO_GRID = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]          # B5:6.6 pilot grid
#: PI-ref voltage list = the declared B5-E0 grid (7.2 'Inputs') plus the V values of the x*(V) regression check
#: (V in {0.5, 1, 2} V, 7.2 'Outputs'); 1.0 V is already on the grid, so 0.5 V and 2.0 V are the additions.
V_XSTAR = (0.5, 1.0, 2.0)
V_PI = sorted(set(V_GRID) | set(V_XSTAR))
FD_H = 1e-3


def _stencil4(fun, x, h, lo, hi):
    """Fourth-order derivative estimate with step ``h``: central when [x-2h, x+2h] lies in [lo, hi],
    otherwise fourth-order one-sided (needed at w = 0 and w = 1, where w outside [0,1] has no meaning:
    I(w<0, V) < 0 at large V and the KVL bracket fails)."""
    if lo is not None and x - 2 * h < lo:
        f = [fun(x + k * h) for k in range(5)]
        return (-25 * f[0] + 48 * f[1] - 36 * f[2] + 16 * f[3] - 3 * f[4]) / (12 * h)
    if hi is not None and x + 2 * h > hi:
        f = [fun(x - k * h) for k in range(5)]
        return -(-25 * f[0] + 48 * f[1] - 36 * f[2] + 16 * f[3] - 3 * f[4]) / (12 * h)
    return W.central_diff4(fun, x, h)


def diff4(fun, x, lo=None, hi=None):
    """Finite-difference derivative with a self-selected step (the step is NOT tuned on the analytic value).

    Ladder ``h_k = 1e-3 / 4^k`` (k = 0..5, down to about 1e-6, above the rounding-noise floor).  The estimate whose neighbour on the ladder differs least is
    returned (truncation and rounding errors balanced).  Needed because ``V_m(w)`` of the loaded node varies
    on scales of order 1e-4 in w at small w and large R_L, where a fixed h = 1e-3 stencil is invalid.
    Returns ``(derivative, h_used)``.
    """
    hs = [FD_H / 4.0 ** k for k in range(6)]
    d = [_stencil4(fun, x, h, lo, hi) for h in hs]
    k = min(range(len(hs) - 1), key=lambda i: abs(d[i] - d[i + 1]))
    return d[k + 1], hs[k + 1]


def _fd_acceptance(pairs: list[tuple[str, float, float]]) -> dict:
    """Section 7.2 rule: rel <= 1e-7 where |value| > 1e-6 grid max, else abs <= 1e-6 grid max."""
    gmax = max(abs(a) for _, a, _ in pairs) or 1.0
    worst_ratio, worst_key, n_fail, n_rel, n_abs = 0.0, None, 0, 0, 0
    for key, a, fd in pairs:
        if abs(a) > 1e-6 * gmax:
            n_rel += 1
            ratio = (abs(a - fd) / abs(a)) / 1e-7
        else:
            n_abs += 1
            ratio = abs(a - fd) / (1e-6 * gmax)
        if ratio > worst_ratio:
            worst_ratio, worst_key = ratio, key
        n_fail += int(ratio > 1.0)
    return {"n": len(pairs), "grid_max": gmax, "n_rel_rule": n_rel, "n_abs_rule": n_abs, "n_fail": n_fail,
            "worst_err_over_tol": worst_ratio, "worst_key": worst_key}


def build_tv_w2(kvl_xtol: float = 1e-15) -> dict:
    """All B5-E0 algebraic unit vectors.  Variant II is the ODE surrogate (algebra only, not adopted)."""
    vp = W.VARIANT_II
    du, pi = W.DU_NAT, W.PI
    rec_cond, rec_state, rec_loaded, rec_dc = [], [], [], []
    fd = {}

    # --- conduction law (common to variants I, II) and PI-ref -----------------------------------
    for pname, p in (("DU", du), ("PI", pi)):
        pv, pw = [], []
        for w in W_GRID:
            for V in V_GRID if pname == "DU" else V_PI:
                I, dV, dw = W.conduction(w, V, p), W.dI_dV(w, V, p), W.dI_dx(w, V, p)
                rec_cond.append({"param_set": pname, "w": w, "V": V, "I": I, "dI_dV": dV, "dI_dw": dw})
                key = f"{pname}|w={w}|V={V}"
                pv.append((key, dV, diff4(lambda v: W.conduction(w, v, p), V)[0]))
                pw.append((key, dw, diff4(lambda ww: W.conduction(ww, V, p), w, lo=0.0, hi=1.0)[0]))
        fd[f"dI_dV[{pname}]"] = _fd_acceptance(pv)
        fd[f"dI_dw[{pname}]"] = _fd_acceptance(pw)
    rec_dIdw_sign = [(r["param_set"], r["w"], r["V"], r["dI_dw"]) for r in rec_cond if r["V"] > 0]
    dIdw_positive = all(v > 0 for *_, v in rec_dIdw_sign)

    # --- state law f and df/dw (bare) -------------------------------------------------------------
    for vname, fun, dfun, guard in (
            ("I", lambda w, V: W.f_smooth(w, V, du), lambda w, V: -1.0 / du.tau,
             lambda w, V: W.dxdt_partI(w, V, du)),
            ("PI-ref", lambda w, V: W.f_smooth(w, V, pi), lambda w, V: -1.0 / pi.tau,
             lambda w, V: W.dxdt_partI(w, V, pi)),
            ("II", lambda w, V: W.f_II(w, V, vp), lambda w, V: W.df_II_dw(w, V, vp), None)):
        pf = []
        for w in W_GRID:
            for V in V_GRID if vname != "PI-ref" else V_PI:
                rec = {"variant": vname, "w": w, "V": V, "f": fun(w, V), "df_dw": dfun(w, V)}
                if guard is not None:
                    rec["f_guarded"] = guard(w, V)
                if vname == "II":
                    rec["note"] = "ODE surrogate of Du's SI model, not Du's SI form, not adopted (W:3.5, D12)"
                rec_state.append(rec)
                pf.append((f"{vname}|w={w}|V={V}", rec["df_dw"],
                           diff4(lambda ww: fun(ww, V), w, lo=0.0, hi=1.0)[0]))
        fd[f"df_dw[{vname}]"] = _fd_acceptance(pf)

    # --- R_ref and loaded cases ----------------------------------------------------------------------
    r_refs = {}
    for opn, op in W.OPERATING_POINTS.items():
        Iref = W.conduction(W.W_REF, op.Vw, du)
        r_refs[opn] = {"V_w": op.Vw, "t_w": op.tw, "w_ref": W.W_REF, "I_ref_A": Iref, "R_ref_ohm": op.Vw / Iref}
    # S-1 resolution (loaded PI-ref cases).  B5:7.2 lists PI-ref among the input variants "x rho in pilot grid x both
    # operating points", so the loaded node is also evaluated with the PI-ref parameters (same state law as variant I,
    # B5:4.2 WL-PI-ref).  R_ref is defined (B5:6.6) as V_w / I(w_ref = 0.1, V_w) with I the device's own conduction
    # law; for PI-ref that is the PI-ref conduction law (the two Du variants I and II share the Du law, which is why
    # B5:6.6 says "both variants" for one number).  R_L = rho * R_ref(PI-ref) is therefore a different resistor from
    # the Du one for the same rho; the Du R_ref is NOT reused for PI-ref.  Record label: "PI" (the same label as
    # the conduction records' param_set "PI"; it denotes WL-PI-ref).
    r_refs_pi = {}
    for opn, op in W.OPERATING_POINTS.items():
        Iref = W.conduction(W.W_REF, op.Vw, pi)
        r_refs_pi[opn] = {"V_w": op.Vw, "t_w": op.tw, "w_ref": W.W_REF, "I_ref_A": Iref, "R_ref_ohm": op.Vw / Iref}
    loaded_variants = {            # label -> (conduction/state parameters, R_ref table, loaded-law function)
        "I": (du, r_refs, lambda w, Vs, RL: W.loaded_F_I(w, Vs, RL, du, kvl_xtol)),
        "II": (du, r_refs, lambda w, Vs, RL: W.loaded_F_II(w, Vs, RL, du, vp, kvl_xtol)),
        "PI": (pi, r_refs_pi, lambda w, Vs, RL: W.loaded_F_I(w, Vs, RL, pi, kvl_xtol)),
    }
    max_res = 0.0
    fam = {f"{q}[{v}]": [] for q in ("dVm_dw", "dF_dw") for v in loaded_variants}
    for vname, (pv, rtab, law) in loaded_variants.items():
        for opn in W.OPERATING_POINTS:
            Rref = rtab[opn]["R_ref_ohm"]
            for rho in RHO_GRID:
                RL = rho * Rref
                for w in W_GRID:
                    for Vs in V_GRID:
                        d = law(w, Vs, RL)
                        max_res = max(max_res, d["residual"])
                        rec = {"variant": vname, "op": opn, "rho": rho, "R_L_ohm": RL, "w": w, "V_s": Vs, **d}
                        rec_loaded.append(rec)
                        key = f"{vname}|{opn}|rho={rho}|w={w}|V={Vs}"
                        Vm_fun = lambda ww: W.solve_kvl(ww, Vs, RL, pv, kvl_xtol)[0]            # noqa: E731
                        F_fun = lambda ww: law(ww, Vs, RL)["F"]                                # noqa: E731
                        fam[f"dVm_dw[{vname}]"].append((key, d["dVm_dw"], diff4(Vm_fun, w, lo=0.0, hi=1.0)[0]))
                        fam[f"dF_dw[{vname}]"].append((key, d["dF_dw"], diff4(F_fun, w, lo=0.0, hi=1.0)[0]))
    for k, v in fam.items():
        fd[k] = _fd_acceptance(v)

    # --- DC operating points and V_s,sat (variant I closed form; numerics as cross-check) -----------------
    vs_sat = []
    for opn in W.OPERATING_POINTS:
        Rref = r_refs[opn]["R_ref_ohm"]
        for rho in RHO_GRID:
            RL = rho * Rref
            cf = W.vs_sat_closed_form(RL, du)
            if RL == 0.0:
                num = W.v_sat(du)            # bare: V_m = V_s, so the numeric root is the V_sat equation itself
            else:
                num = brentq(lambda Vs: W.loaded_F_I(1.0, Vs, RL, du, 1e-16)["F"], 0.5, cf + 1.0,
                             xtol=1e-14, rtol=4 * W.EPS, maxiter=500)
            vs_sat.append({"op": opn, "rho": rho, "R_L_ohm": RL, "Vs_sat_closed_form_V": cf,
                           "Vs_sat_numeric_V": num, "abs_diff_V": abs(cf - num),
                           "V_sat_device_V": W.v_sat(du)})
    for vname in ("I", "II"):
        for opn in W.OPERATING_POINTS:
            Rref = r_refs[opn]["R_ref_ohm"]
            for rho in RHO_GRID:
                RL = rho * Rref
                for Vs in V_GRID:
                    Ffun = (lambda w: W.loaded_F_I(w, Vs, RL, du, kvl_xtol)["F"]) if vname == "I" \
                        else (lambda w: W.loaded_F_II(w, Vs, RL, du, vp, kvl_xtol)["F"])
                    wdc, kind = W.w_dc_numeric(Ffun)
                    rec = {"variant": vname, "op": opn, "rho": rho, "V_s": Vs, "w_DC_numeric": wdc, "kind": kind}
                    if vname == "I" and rho == 0.0:
                        rec["w_DC_closed_form"] = W.w_dc_bare_I(Vs, du)
                        rec["abs_diff_closed_vs_numeric"] = abs(rec["w_DC_closed_form"] - wdc)
                    rec_dc.append(rec)

    # --- PI-ref equilibrium ----------------------------------------------------------------------------
    pi_x = []
    for V in V_XSTAR:
        a = W.x_star(V, pi)
        b = 90.0 * math.sinh(4e-3 * V)
        pi_x.append({"V": V, "x_star": a, "90_sinh_4e-3_V": b, "rel_diff": abs(a - b) / abs(b),
                     "mp40_value": str(M.x_star(V, pi))})
    checks = {
        "finite_difference": fd,
        "fd_note": "4th-order stencils on a step ladder h = 1e-3/4^k (k = 0..5); the step with the smallest "
                   "disagreement between neighbouring steps is used (never chosen against the analytic value). "
                   "Central where [x-2h, x+2h] lies in w in [0,1] (all V derivatives and interior w), 4th-order "
                   "one-sided at w = 0 and w = 1",
        "kvl_residual_max_V": max_res, "kvl_residual_limit_V": 1e-12, "kvl_ok": max_res <= 1e-12,
        "dI_dw_positive_for_V_gt_0": dIdw_positive,
        "PI_xstar_max_rel_diff": max(r["rel_diff"] for r in pi_x), "PI_xstar_ok": all(r["rel_diff"] <= 1e-14 for r in pi_x),
        "Vs_sat_max_abs_diff_V": max(r["abs_diff_V"] for r in vs_sat),
        "Vs_sat_ok": max(r["abs_diff_V"] for r in vs_sat) <= 1e-10,
        "w_DC_bare_closed_vs_numeric_max_abs": max(r.get("abs_diff_closed_vs_numeric", 0.0) for r in rec_dc),
        "R_ref_OP-A_matches_G9_Rm_003_chord": r_refs["OP-A"]["R_ref_ohm"],
        "R_ref_PI-ref_ohm": {k: v["R_ref_ohm"] for k, v in r_refs_pi.items()},
        "n_cond_rows": {"DU": sum(1 for r in rec_cond if r["param_set"] == "DU"),
                        "PI": sum(1 for r in rec_cond if r["param_set"] == "PI")},
        "n_state_rows": {v: sum(1 for r in rec_state if r["variant"] == v) for v in ("I", "II", "PI-ref")},
        "n_loaded_rows": {v: sum(1 for r in rec_loaded if r["variant"] == v) for v in loaded_variants},
        "FD_all_ok": all(v["n_fail"] == 0 for v in fd.values()),
    }
    checks["pass"] = bool(checks["kvl_ok"] and checks["dI_dw_positive_for_V_gt_0"] and checks["PI_xstar_ok"]
                          and checks["Vs_sat_ok"] and checks["FD_all_ok"])
    return {"flat_key_schema": "tv_w2_flat.csv rows are 'key,value'.  Keys: "
                               "cond|<DU|PI>|w=<w>|V=<V>|<I|dI_dV|dI_dw>; "
                               "state|<I|II|PI-ref>|w=<w>|V=<V>|<f|df_dw|f_guarded>; "
                               "loaded|<I|II|PI>|<OP-A|OP-P>|rho=<rho>|w=<w>|V=<V_s>|<R_L_ohm|V_m|residual|dVm_dw|F|dF_dw|F_guarded>  "
                               "(loaded variant label PI = WL-PI-ref, PI-ref conduction law and its own R_ref_PI; I and II use the Du law); "
                               "wDC|<I|II>|<op>|rho=<rho>|V=<V_s>|<w_DC_numeric|w_DC_closed_form|abs_diff_closed_vs_numeric>; "
                               "Vs_sat|<op>|rho=<rho>|<Vs_sat_closed_form_V|Vs_sat_numeric_V|abs_diff_V|V_sat_device_V|R_L_ohm>; "
                               "PI_xstar|V=<V>|<x_star|90_sinh_4e-3_V|rel_diff>; "
                               "R_ref|<OP>|<V_w|t_w|w_ref|I_ref_A|R_ref_ohm> (Du law, variants I and II); "
                               "R_ref_PI|<OP>|<same fields> (PI-ref law).  Floats are full-precision reprs.  "
                               "'f' is the unguarded smooth law, 'f_guarded' applies the Part I bound guard "
                               "(variants I and PI-ref only; variant II has no guard).",
            "grids": {"w": W_GRID, "V": V_GRID, "V_PI_ref_bare": V_PI, "V_xstar_check": list(V_XSTAR),
                      "rho_pilot": RHO_GRID, "fd_h_ladder_start": FD_H,
                      "operating_points": {k: vars(v) for k, v in W.OPERATING_POINTS.items()}},
            "parameters": {"DU_nat": vars(du), "PI": vars(pi), "variant_II": vars(vp),
                           "variant_II_label": "ODE surrogate of Du's SI model, not Du's SI form, not adopted"},
            "R_ref": r_refs, "R_ref_PI": r_refs_pi,
            "R_ref_convention": "R_ref = V_w / I(w_ref = 0.1, V_w) (newspec_box5.md 6.6) with I the conduction law of the "
                                "variant being evaluated: Du law for variants I and II (key R_ref), PI-ref law for the "
                                "loaded PI-ref records (key R_ref_PI); R_L = rho * R_ref of the same variant",
            "conduction": rec_cond, "state_law": rec_state, "loaded": rec_loaded,
            "w_DC": rec_dc, "Vs_sat": vs_sat, "PI_ref_xstar": pi_x, "checks": checks,
            "kvl_brent_xtol_V": kvl_xtol}


def flatten_tv_w2(tv: dict) -> list[list]:
    rows = []
    def add(prefix, rec, skip):
        for k, v in rec.items():
            if k in skip or isinstance(v, (str, dict, list)) or v is None:
                continue
            rows.append([f"{prefix}|{k}", v])
    for r in tv["conduction"]:
        add(f"cond|{r['param_set']}|w={r['w']}|V={r['V']}", r, {"param_set", "w", "V"})
    for r in tv["state_law"]:
        add(f"state|{r['variant']}|w={r['w']}|V={r['V']}", r, {"variant", "w", "V"})
    for r in tv["loaded"]:
        add(f"loaded|{r['variant']}|{r['op']}|rho={r['rho']}|w={r['w']}|V={r['V_s']}", r,
            {"variant", "op", "rho", "w", "V_s"})
    for r in tv["w_DC"]:
        add(f"wDC|{r['variant']}|{r['op']}|rho={r['rho']}|V={r['V_s']}", r, {"variant", "op", "rho", "V_s"})
    for r in tv["Vs_sat"]:
        add(f"Vs_sat|{r['op']}|rho={r['rho']}", r, {"op", "rho"})
    for r in tv["PI_ref_xstar"]:
        add(f"PI_xstar|V={r['V']}", r, {"V"})
    for k, r in tv["R_ref"].items():
        add(f"R_ref|{k}", r, set())
    for k, r in tv["R_ref_PI"].items():
        add(f"R_ref_PI|{k}", r, set())
    return rows


# ---------------------------------------------------------------------------
# reference transients
# ---------------------------------------------------------------------------
def _train_summary(tr: dict, keys: list[str]) -> dict:
    return {k: list(tr[k]) for k in keys}


def _max_changes(a: list[float], b: list[float]) -> tuple[float, float]:
    d = [abs(x - y) for x, y in zip(a, b)]
    r = [_relerr(x, y) for x, y in zip(a, b)]
    return max(d), max(r)


def _alt_family_check(p: W.WLParams, proto: W.Protocol, n: int, cf: dict) -> dict:
    """Same bare train with other scipy ODE families (Radau, LSODA; rtol 1e-12, atol 1e-15) against the
    closed form, compared on every stage-end state that the closed-form chain records."""
    pairs = (("x_after_write", "w_after_write"), ("x_end_period", "w_end_period"), ("x_end_read", "w_end_read"))
    out = {}
    for method in ("Radau", "LSODA"):
        sets = W.OdeSettings(method=method, rtol=1e-12, atol=1e-15, max_step=proto.max_step)
        tr = W.run_train(W.Node(p, 0.0, sets), proto, n, 0.0)
        a, b = [], []
        for ck, ok in pairs:
            if cf[ck]:
                a += cf[ck]
                b += tr[ok]
        da, dr = _max_changes(a, b)
        out[method] = {"settings": sets.as_dict(), "max_abs_diff_vs_closed_form": da,
                       "max_rel_diff_vs_closed_form": dr, "n_rhs_evaluations": tr["n_rhs_evaluations"]}
    return out


def build_rt_w1() -> tuple[dict, dict]:
    t_start = time.perf_counter()
    cases = []
    ok_all = True
    for conv in ("DU_nat", "DU_lit"):
        p = W.CONVENTIONS[conv]
        for rate in (500, 100, 20):
            proto = W.Protocol(T=1.0 / rate, read=False, **G5_PULSE)
            t0 = time.perf_counter()
            cf = W.train_closed_form(p, proto, 10, 0.0)
            t_cf = time.perf_counter() - t0
            sets = replace(ODE, max_step=proto.max_step)
            t0 = time.perf_counter()
            ode = W.run_train(W.Node(p, 0.0, sets), proto, 10, 0.0)
            t_ode = time.perf_counter() - t0
            t0 = time.perf_counter()
            ode_r = W.run_train(W.Node(p, 0.0, sets.divided(10.0)), proto, 10, 0.0)
            t_rr = time.perf_counter() - t0
            # E2 independent cross-check of the closed-form chain while no bound is reached
            e2, x = [], 0.0
            for n in range(1, 11):
                x = W.pulse_map_E2(x, p, proto.Vw, proto.tw, proto.T)
                e2.append(x)
            n_free = cf["first_clamp_pulse"] - 1 if cf["first_clamp_pulse"] else 10
            e2_dev = max([abs(a - b) for a, b in zip(cf["x_end_period"][:n_free], e2[:n_free])] or [0.0])
            d_a, d_r = _max_changes(cf["x_after_write"] + cf["x_end_period"], ode["w_after_write"] + ode["w_end_period"])
            bound_abs = max([abs(a - b) for a, b in zip(cf["x_after_write"] + cf["x_end_period"],
                                                        ode["w_after_write"] + ode["w_end_period"])
                             if a in (0.0, 1.0)] or [0.0])
            rr_a, rr_r = _max_changes(ode["w_after_write"] + ode["w_end_period"],
                                      ode_r["w_after_write"] + ode_r["w_end_period"])
            case_ok = (d_r <= 1e-6 or d_a <= 1e-9) and bound_abs <= 1e-9
            ok_all &= bool(case_ok)
            cases.append({
                "convention": conv, "rate_Hz": rate, "T_s": proto.T, "Vw_V": proto.Vw, "tw_s": proto.tw, "x0": 0.0,
                "n_pulses": 10,
                "closed_form": {"method": "E1 segment chain with bound rule", "wall_time_s": t_cf,
                                "x_after_pulse": cf["x_after_write"], "x_end_period": cf["x_end_period"],
                                "first_upper_bound_contact_pulse": cf["first_clamp_pulse"],
                                "stage_clamp_info": cf["clamp"]},
                "ode": {"solver": f"scipy.integrate.solve_ivp {sets.method}", "settings": sets.as_dict(),
                        "wall_time_s": t_ode, "x_after_pulse": ode["w_after_write"],
                        "x_end_period": ode["w_end_period"], "n_rhs_evaluations": ode["n_rhs_evaluations"],
                        "first_upper_bound_contact_pulse": ode["first_clamp_pulse"]},
                "other_ode_families_vs_closed_form": _alt_family_check(p, proto, 10, cf),
                "ode_minus_closed_form": {"max_abs": d_a, "max_rel": d_r, "max_abs_on_bound_rows": bound_abs},
                "rerun_ode_tolerances_div10": {"settings": sets.divided(10.0).as_dict(), "wall_time_s": t_rr,
                                               "n_rhs_evaluations": ode_r["n_rhs_evaluations"],
                                               "x_after_pulse": ode_r["w_after_write"],
                                               "x_end_period": ode_r["w_end_period"],
                                               "max_abs_change": rr_a, "max_rel_change": rr_r},
                "closed_form_note": "the closed form has no tolerance parameter; the rerun applies to the ODE route",
                "rerun_note": "Zero or rounding-level change is genuine: the stage steps are limited by max_step (min(t_w, t_r)/20, B5:7) and DOP853 is 8th order, so the local error is at the rounding floor and the tolerance is not the binding constraint (see n_rhs_evaluations of both runs; RT-W3 carries a run with the step limit removed)",
                "E2_pulse_map_check": {"pulses_without_bound_contact": n_free, "max_abs_dev_vs_closed_form": e2_dev},
                "case_pass": bool(case_ok)})
    summary = {"pass": bool(ok_all), "n_rows": sum(2 * c["n_pulses"] for c in cases), "n_cases": len(cases),
               "wall_time_s": time.perf_counter() - t_start}
    doc = {"transient": "RT-W1", "definition": "TV-W1 group G5: 10 write pulses 1.5 V / 1 ms at 500, 100, 20 Hz "
           "from x0 = 0, no read pulse; x at the end of each pulse and each period; DU_nat and DU_lit",
           "model_variant": "Part I form with Part I guard (WL-D17-I = DU_nat; DU_lit negative control)",
           "tolerance_gate_primary_vs_verifier": TOLERANCES["RT-W1"], "cases": cases,
           "overall_internal_consistency_pass": bool(ok_all),
           "pass_meaning": "ODE vs closed form within the gate tolerances and E2 consistent; the gate comparison "
                           "with the verifier is made outside this code", "wall_time_s": summary["wall_time_s"]}
    return doc, summary


def build_rt_w2() -> tuple[dict, dict]:
    t_start = time.perf_counter()
    cases, ok_all = [], True
    for conv in ("DU_nat", "DU_lit"):
        p = W.CONVENTIONS[conv]
        proto = W.Protocol(read=True, **G6_PULSE)
        t0 = time.perf_counter()
        cf = W.train_closed_form(p, proto, 10, 0.0)
        t_cf = time.perf_counter() - t0
        sets = replace(ODE, max_step=proto.max_step)
        t0 = time.perf_counter()
        ode = W.run_train(W.Node(p, 0.0, sets), proto, 10, 0.0)
        t_ode = time.perf_counter() - t0
        t0 = time.perf_counter()
        ode_r = W.run_train(W.Node(p, 0.0, sets.divided(10.0)), proto, 10, 0.0)
        t_rr = time.perf_counter() - t0
        I_cf = [W.conduction(x, proto.Vr, p) for x in cf["x_end_read"]]
        I_ode = [W.conduction(x, proto.Vr, p) for x in ode["w_end_read"]]
        I_rr = [W.conduction(x, proto.Vr, p) for x in ode_r["w_end_read"]]
        d_x = _max_changes(cf["x_end_read"], ode["w_end_read"])
        d_i = _max_changes(I_cf, I_ode)
        rr_x = _max_changes(ode["w_end_read"], ode_r["w_end_read"])
        rr_i = _max_changes(I_ode, I_rr)
        ok = d_x[1] <= 1e-6 and d_i[1] <= 1e-6
        ok_all &= bool(ok)
        cases.append({
            "convention": conv, "rate_Hz": 100, "T_s": proto.T, "write": {"V": proto.Vw, "t_s": proto.tw},
            "read": {"V": proto.Vr, "t_s": proto.tr, "gap_s": proto.tg1}, "x0": 0.0, "n_periods": 10,
            "closed_form": {"method": "E1 segment chain (W, R, Z) with bound rule", "wall_time_s": t_cf,
                            "x_after_write": cf["x_after_write"], "x_end_read": cf["x_end_read"],
                            "I_read_A": I_cf, "x_end_period": cf["x_end_period"],
                            "first_upper_bound_contact_pulse": cf["first_clamp_pulse"]},
            "ode": {"solver": f"scipy.integrate.solve_ivp {sets.method}", "settings": sets.as_dict(),
                    "wall_time_s": t_ode, "x_after_write": ode["w_after_write"], "x_end_read": ode["w_end_read"],
                    "I_read_A": I_ode, "x_end_period": ode["w_end_period"],
                    "y_bar_read_window_avg_A": ode["y_bar"], "n_rhs_evaluations": ode["n_rhs_evaluations"],
                    "first_upper_bound_contact_pulse": ode["first_clamp_pulse"]},
            "ode_minus_closed_form": {"x_end_read_max_abs": d_x[0], "x_end_read_max_rel": d_x[1],
                                      "I_read_max_rel": d_i[1]},
            "other_ode_families_vs_closed_form": _alt_family_check(p, proto, 10, cf),
            "rerun_ode_tolerances_div10": {"settings": sets.divided(10.0).as_dict(), "wall_time_s": t_rr,
                                           "n_rhs_evaluations": ode_r["n_rhs_evaluations"],
                                           "x_end_read": ode_r["w_end_read"], "I_read_A": I_rr,
                                           "max_abs_change_x": rr_x[0], "max_rel_change_x": rr_x[1],
                                           "max_rel_change_I_read": rr_i[1]},
            "closed_form_note": "the closed form has no tolerance parameter; the rerun applies to the ODE route",
            "rerun_note": "Zero or rounding-level change is genuine: the stage steps are limited by max_step (min(t_w, t_r)/20, B5:7) and DOP853 is 8th order, so the local error is at the rounding floor and the tolerance is not the binding constraint (see n_rhs_evaluations of both runs; RT-W3 carries a run with the step limit removed)",
            "case_pass": bool(ok)})
    summary = {"pass": bool(ok_all), "n_rows": sum(4 * c["n_periods"] for c in cases) // 2,
               "n_cases": len(cases), "wall_time_s": time.perf_counter() - t_start}
    doc = {"transient": "RT-W2", "definition": "TV-W1 group G6: 100 Hz train, each period 1.5 V / 1 ms write, "
           "0.6 V / 0.5 ms read immediately after, 0 V / 8.5 ms rest; x and I(x, 0.6 V) at the end of each read "
           "pulse; DU_nat and DU_lit",
           "tolerance_gate_primary_vs_verifier": TOLERANCES["RT-W2"], "cases": cases,
           "overall_internal_consistency_pass": bool(ok_all), "wall_time_s": summary["wall_time_s"]}
    return doc, summary


def _ybar_bare_closed_form(w_start: float, p: W.WLParams, Vr: float, tr: float) -> float:
    """Read-window average ``(1/t_r) int I(w(t), V_r) dt`` for the bare node from the exact E1 state (quad)."""
    xinf = p.tau * W.drift(Vr, p)
    assert 0.0 <= xinf <= 1.0                       # no bound contact at the read level
    wt = lambda t: w_start * math.exp(-t / p.tau) - xinf * math.expm1(-t / p.tau)        # noqa: E731
    val, err = quad(lambda t: W.conduction(wt(t), Vr, p), 0.0, tr, epsabs=0.0, epsrel=1e-13, limit=200)
    return val / tr


def stage_by_quadrature(node: W.Node, w0: float, Vs: float, dt: float) -> tuple[float, float]:
    """Independent cross-check of ``integrate_stage`` for a stage without bound contact.

    The stage ODE is scalar and autonomous, ``dw/dt = F(w)`` with ``F`` of one sign between ``w0`` and its
    equilibrium, so time is a quadrature in state: ``t(w) = int_{w0}^{w} dw'/F(w')``.  The end state solves
    ``t(w_end) = dt`` (Brent), and the integral of the device current is
    ``int I dt = int_{w0}^{w_end} I(w', V_m(w'))/F(w') dw'``.  Uses ``scipy.integrate.quad`` and
    ``scipy.optimize.brentq`` only (no ODE integrator).  Returns ``(w_end, int_I)``.
    """
    p = node.p
    F = lambda w: node.f(w, Vs)                                     # noqa: E731
    F0 = F(w0)
    if F0 == 0.0:
        return w0, node.current(w0, Vs) * dt
    w_eq, kind = W.w_dc_numeric(F)
    assert kind == "interior" or (kind == "bound_lower" and F0 < 0.0 and w_eq == 0.0), \
        f"quadrature cross-check does not cover bound contact (kind={kind})"
    def t_of(w):
        val, _ = quad(lambda u: 1.0 / F(u), w0, w, epsabs=0.0, epsrel=1e-13, limit=200)
        return val
    # bracket between w0 and the equilibrium: t(w) grows from 0 to infinity as w -> w_eq
    d = (w_eq - w0) if F0 > 0 else (w0 - w_eq)
    fr = 0.5
    while True:
        w_try = w0 + math.copysign(1.0, F0) * d * (1.0 - fr)
        if t_of(w_try) >= dt:
            break
        fr *= 0.5
        assert fr > 1e-30, "bracket not found"
    w_end = brentq(lambda w: t_of(w) - dt, w0, w_try, xtol=1e-16, rtol=4 * W.EPS, maxiter=500)
    cur, _ = quad(lambda u: node.current(u, Vs) / F(u), w0, w_end, epsabs=0.0, epsrel=1e-13, limit=200)
    return w_end, cur


def quadrature_train_check(op: W.OperatingPoint, rho: float, n_periods: int, T: float) -> dict:
    """RT-W3 protocol advanced with ``stage_by_quadrature`` (no ODE solver); returns the deviations from
    the primary DOP853 train."""
    p = W.DU_NAT
    RL = rho * W.r_ref(op, p)
    proto = W.op_protocol(op, T, read=True)
    node = W.Node(p, RL, replace(ODE, max_step=proto.max_step))
    w = 0.0
    w_n, y_bar = [], []
    for _ in range(n_periods):
        w_n.append(w)
        for name, Vs, dt in proto.stages():
            w, cur = stage_by_quadrature(node, w, Vs, dt)
            if name == "R":
                y_bar.append(cur / dt)
    w_n.append(w)
    return {"w_n": w_n, "y_bar": y_bar}


def run_rt_w3_case(op: W.OperatingPoint, rho: float, n_periods: int, T: float, settings: W.OdeSettings,
                   w0: float = 0.0, restrict_step: bool = True) -> dict:
    p = W.DU_NAT
    RL = rho * W.r_ref(op, p)
    proto = W.op_protocol(op, T, read=True)
    sets = replace(settings, max_step=proto.max_step if restrict_step else math.inf)
    node = W.Node(p, RL, sets)
    t0 = time.perf_counter()
    ref = W.reference_read(node, proto, w0)
    tr = W.run_train(node, proto, n_periods, w0)
    wall = time.perf_counter() - t0
    w_n = tr["w_before"] + [tr["w_end_period"][-1]]           # w_1 .. w_{N+1}
    return {"op": op.name, "rho": rho, "R_L_ohm": RL, "R_ref_ohm": W.r_ref(op, p), "T_s": T,
            "n_periods": n_periods, "protocol": {"Vw": op.Vw, "tw_s": op.tw, "Vr": op.Vr, "tr_s": op.tr,
                                                 "tg1_s": op.tg1, "tz_s": proto.tz},
            "settings": sets.as_dict(), "wall_time_s": wall, "node": node, "train": tr, "ref_read": ref,
            "w_n": w_n}


def _w3_public(c: dict) -> dict:
    tr = c["train"]
    return {"w_n_state_before_write_n_1_to_N_plus_1": c["w_n"], "w_plus_n": tr["w_after_write"],
            "w_end_read_n": tr["w_end_read"], "y_bar_n_A": tr["y_bar"], "y_start_n_A": tr["y_start"],
            "y_mid_n_A": tr["y_mid"], "y_end_n_A": tr["y_end"], "y_frozen_n_A": tr["y_frozen"],
            "Vm_write_start_V": tr["Vm_write_start"], "Vm_write_end_V": tr["Vm_write_end"],
            "Vm_write_time_avg_V": tr["Vm_write_avg"], "Vm_read_avg_V": tr["Vm_read_avg"],
            "frac_write_time_outside_0p8_1p8_V": tr["frac_write_outside_stim_range"]}


def build_rt_w3() -> tuple[dict, dict]:
    t_start = time.perf_counter()
    n_periods, T = 50, 2.0e-3
    p = W.DU_NAT
    runs, ok_all = [], True
    for op in (W.OP_A, W.OP_P):
        rho = 1.0
        base = run_rt_w3_case(op, rho, n_periods, T, ODE)
        rer = run_rt_w3_case(op, rho, n_periods, T, ODE.divided(10.0))
        rad = run_rt_w3_case(op, rho, n_periods, T, replace(ODE, method="Radau", rtol=1e-12, atol=1e-15))
        lso = run_rt_w3_case(op, rho, n_periods, T, replace(ODE, method="LSODA", rtol=1e-12, atol=1e-15))
        free = run_rt_w3_case(op, rho, n_periods, T, ODE, restrict_step=False)
        dw_f = max(abs(a - b) for a, b in zip(base["w_n"], free["w_n"]))
        dy_f = max(_relerr(a, b) for a, b in zip(base["train"]["y_bar"], free["train"]["y_bar"]))
        tr, tr_r, tr_d = base["train"], rer["train"], rad["train"]
        dw_l = max(abs(a - b) for a, b in zip(base["w_n"], lso["w_n"]))
        dy_l = max(_relerr(a, b) for a, b in zip(tr["y_bar"], lso["train"]["y_bar"]))
        dw_r = max(abs(a - b) for a, b in zip(base["w_n"], rer["w_n"]))
        dy_r = max(_relerr(a, b) for a, b in zip(tr["y_bar"], tr_r["y_bar"]))
        dw_d = max(abs(a - b) for a, b in zip(base["w_n"], rad["w_n"]))
        dy_d = max(_relerr(a, b) for a, b in zip(tr["y_bar"], tr_d["y_bar"]))
        t_q = time.perf_counter()
        quad_chk = quadrature_train_check(op, rho, n_periods, T)
        t_q = time.perf_counter() - t_q
        dw_q = max(abs(a - b) for a, b in zip(base["w_n"], quad_chk["w_n"]))
        dy_q = max(_relerr(a, b) for a, b in zip(tr["y_bar"], quad_chk["y_bar"]))
        # machinery check: same code at rho = 0 against the exact bare chain (including bound contact, B5-E1)
        bare = run_rt_w3_case(op, 0.0, n_periods, T, ODE)
        proto = W.op_protocol(op, T, read=True)
        cf = W.train_closed_form(p, proto, n_periods, 0.0)
        cf_w = cf["x_before"] + [cf["x_end_period"][-1]]
        bare_dw = max(abs(a - b) for a, b in zip(bare["w_n"], cf_w))
        cf_y = [_ybar_bare_closed_form(w_after, p, op.Vr, op.tr) for w_after in cf["x_after_write"]]
        bare_dy = max(_relerr(a, b) for a, b in zip(bare["train"]["y_bar"], cf_y))
        # guards / flags
        no_clamp = tr["first_clamp_pulse"] is None
        frac = tr["frac_write_outside_stim_range"]
        flag = any(f > 0.0 for f in frac)
        guards_ok = (base["node"].max_kvl_residual <= 1e-12 and no_clamp
                     and all(0.0 <= w <= 1.0 for w in base["w_n"]) and all(np.isfinite(tr["y_bar"])))
        ok = bool(guards_ok and dw_r <= 1e-8 and dy_r <= 1e-7 and dw_d <= 1e-8 and dy_d <= 1e-7
                  and dw_l <= 1e-8 and dy_l <= 1e-7 and dw_f <= 1e-8 and dy_f <= 1e-7 and dw_q <= 1e-8 and dy_q <= 1e-7 and bare_dw <= 1e-9 and bare_dy <= 1e-9)
        ok_all &= ok
        run = {
            "operating_point": op.name, "rho": rho, "R_L_ohm": base["R_L_ohm"], "R_ref_ohm": base["R_ref_ohm"],
            "R_ref_definition": "R_ref = V_w / I(w_ref = 0.1, V_w), newspec_box5.md 6.6",
            "rate_Hz": 1.0 / T, "T_s": T, "n_periods": n_periods, "variant": "WL-D17-I (DU_nat, Part I guard)",
            "start": "rest state w = 0", "protocol": base["protocol"],
            "primary": {"solver": f"scipy.integrate.solve_ivp {ODE.method}", "settings": base["settings"],
                        "kvl": "scipy.optimize.brentq on [0, V_s] + Newton polish", "wall_time_s": base["wall_time_s"],
                        "n_kvl_solves": base["node"].n_kvl_solves, "n_rhs_evaluations": base["node"].n_rhs,
                        "max_kvl_residual_V": base["node"].max_kvl_residual, **_w3_public(base)},
            "y_bar_0_reference_read_of_rest_state_A": base["ref_read"]["y_bar_0"],
            "bound_contact": {"first_upper_contact_pulse": tr["first_clamp_pulse"], "any": not no_clamp},
            "flags": {"OUTSIDE_DU_STIM_RANGE": flag,
                      "max_fraction_of_write_time_outside": max(frac),
                      "write_Vm_min_V": min(tr["Vm_write_end"]), "write_Vm_max_V": max(tr["Vm_write_start"])},
            "rerun_tolerances_div10": {"settings": rer["settings"], "wall_time_s": rer["wall_time_s"],
                                       "n_rhs_evaluations": rer["node"].n_rhs,
                                       "w_n": rer["w_n"], "y_bar_n_A": tr_r["y_bar"],
                                       "max_abs_change_w_n": dw_r, "max_rel_change_y_n": dy_r,
                                       "within_gate_tolerance": bool(dw_r <= 1e-8 and dy_r <= 1e-7)},
            "cross_solver_radau": {"settings": rad["settings"], "wall_time_s": rad["wall_time_s"],
                                   "n_rhs_evaluations": rad["node"].n_rhs,
                                   "max_abs_diff_w_n": dw_d, "max_rel_diff_y_n": dy_d,
                                   "within_gate_tolerance": bool(dw_d <= 1e-8 and dy_d <= 1e-7)},
            "no_max_step_limit_same_tolerances": {
                "settings": free["settings"], "wall_time_s": free["wall_time_s"],
                "n_rhs_evaluations": free["node"].n_rhs, "max_abs_diff_w_n": dw_f, "max_rel_diff_y_n": dy_f,
                "note": "max_step (<= min(t_w,t_r)/20, B5:7) is what limits the primary steps; with it removed the "
                        "tolerances alone control the steps"},
            "cross_solver_lsoda": {"settings": lso["settings"], "wall_time_s": lso["wall_time_s"],
                                   "n_rhs_evaluations": lso["node"].n_rhs,
                                   "max_abs_diff_w_n": dw_l, "max_rel_diff_y_n": dy_l,
                                   "within_gate_tolerance": bool(dw_l <= 1e-8 and dy_l <= 1e-7)},
            "cross_method_quadrature": {
                "method": "t(w) = int dw/F(w) by scipy quad, end state by brentq; int I dt = int I/F dw "
                          "(no ODE solver)",
                "wall_time_s": t_q, "max_abs_diff_w_n": dw_q, "max_rel_diff_y_n": dy_q,
                "within_gate_tolerance": bool(dw_q <= 1e-8 and dy_q <= 1e-7)},
            "bare_limit_check_rho0_vs_exact_chain": {
                "max_abs_diff_w_n": bare_dw, "max_rel_diff_y_n_vs_quad_of_E1": bare_dy,
                "bare_first_upper_contact_pulse": bare["train"]["first_clamp_pulse"],
                "closed_form_first_upper_contact_pulse": cf["first_clamp_pulse"],
                "note": "same integrator and event code at R_L = 0; exercises the bound clamp for OP-A"},
            "gate_tolerance_primary_vs_verifier": TOLERANCES["RT-W3"],
            "internal_consistency_pass": ok,
        }
        runs.append(run)
    doc = {"transient": "RT-W3",
           "definition": "loaded node, rho = R_L/R_ref = 1 (R_ref per newspec_box5.md 6.6), 50 periods at 500 Hz, "
                         "variant I (WL-D17-I), protocol R-each from rest",
           "operating_point_note": "inventory.md 2.6 does not name the operating point.  OP-A (1.5 V / 1 ms, SI "
                                   "Table 2) is listed first and is the reading used for the other reference "
                                   "transients; OP-P (1.4 V / 0.5 ms) is reported as a labelled second run.",
           "protocol_assumptions": "inventory.md 2.6 gives only 'loaded node, rho=1, 50 periods at 500 Hz, variant I, "
                                   "from rest'.  Taken from newspec_box5.md 6.1-6.3: protocol R-each (write V_w/t_w, "
                                   "zero gap, read 0.6 V / 0.5 ms applied THROUGH R_L with V_m from the KVL at "
                                   "V_s = 0.6 V, then 0 V recovery to T = 2 ms), segments restarted at every edge, "
                                   "ideal rectangular edges, y_n = read-window average of the device current.  "
                                   "R-none or end-of-read sampling would give different y_n/w_n.",
           "sampling": "w_n = state just before write n (n = 1..51); y_bar_n = read-window average of the "
                       "device current of read n (n = 1..50) (newspec_box5.md 6.2)",
           "runs": runs, "overall_internal_consistency_pass": bool(ok_all),
           "wall_time_s": time.perf_counter() - t_start}
    return doc, {"pass": bool(ok_all), "n_rows": sum(len(r["primary"]["y_bar_n_A"]) for r in runs),
                 "wall_time_s": doc["wall_time_s"]}


# ---------------------------------------------------------------------------
# pre-coding reconciliation  (inventory.md 2.6: newspec_box5.md 4 vs model_weilu_du2017.md 3)
# ---------------------------------------------------------------------------
def build_reconciliation() -> dict:
    """Item-by-item comparison of the two specs, with the numbers the newspec quotes as sizing recomputed here.

    The model spec is authoritative; a conflict would stop the run.  The sizing comparisons are
    informational (newspec_box5.md says its sizing numbers are not acceptance evidence).
    """
    du = W.DU_NAT
    items = [
        {"item": "conduction law (C1)", "W": "3.1", "B5": "4.1", "result": "identical form; alpha, beta, gamma, delta "
         "= 1e-8, 0.5, 1e-5, 4 in both; PI-ref values identical (0.5e-6, 0.5, 4e-6, 2)"},
        {"item": "state law, variant I", "W": "3.2, 3.3 (S1, DU_nat)", "B5": "4.2 WL-D17-I", "result": "identical: "
         "dw/dt = 2 lambda_PI sinh(eta V) - w/tau, lambda_PI = lambda_Du/2 = 5e-4 1/s, eta = 8 1/V, tau = 0.05 s"},
        {"item": "bound rule", "W": "3.4", "B5": "4.2, 7", "result": "identical: velocity zero at w = 1 when f > 0 and "
         "at w = 0 when f < 0; implemented as terminal event + hold; DynAMem Window not reproduced"},
        {"item": "rest state", "W": "2, 4", "B5": "4.2, 6.4", "result": "variant I rest state 0 in both"},
        {"item": "loaded node KVL", "W": "3.6b (L1): V_in - V_m - R_L I = 0", "B5": "5.2: V_m + R_L I - V_s = 0",
         "result": "same equation with opposite sign; bracket [min(0,V_in), max(0,V_in)] contains B5's [0, V_s]"},
        {"item": "V_sat", "W": "3.4, 3.7", "B5": "5.3", "result": f"asinh(1/(2 lambda tau))/eta; recomputed {W.v_sat(du)!r} V"},
        {"item": "read model", "W": "7 item 6, 8 G6", "B5": "6.3 R-each", "result": "consistent: read is a segment; "
         "G6 samples the state at the end of the read pulse (frozen I(x, 0.6 V)), B5 uses the read-window average "
         "(both implemented: TV-W1 G6 and RT-W3 respectively)"},
        {"item": "variant II", "W": "3.5, D12 (not Du's SI form, do not implement by default)",
         "B5": "4.2 WL-D17-II (ODE surrogate)", "result": "status difference, not an equation conflict (B5 carries the "
         "[DuSI] correction itself).  Only algebra (f_II, df/dw, loaded F) implemented, for the TV-W2 input list; "
         "no variant II transient; WL-D17-SI map not implemented"},
        {"item": "label map", "result": "WL-D17-I = DU_nat; WL-PI-ref = PI; DU_lit has no Box 5 label (negative control)"},
    ]
    sizing = {}
    sizing["R_ref_OP-A_ohm"] = {"newspec": "about 7436", "recomputed": W.r_ref(W.OP_A)}
    sizing["R_ref_OP-P_ohm"] = {"newspec": "about 10.35 kohm", "recomputed": W.r_ref(W.OP_P)}
    sizing["a_tau_at_1.5V"] = {"newspec": "about 4.07", "recomputed": W.x_star(1.5, du)}
    sizing["Vs_sat_OP-A_rho1_V"] = {"newspec": "about 8.8", "recomputed": W.vs_sat_closed_form(W.r_ref(W.OP_A), du)}
    bare = {}
    for op in (W.OP_A, W.OP_P):
        for T in (2e-3, 10e-3, 50e-3):
            cf = W.train_closed_form(du, W.op_protocol(op, T), 400, 0.0)
            bare[f"{op.name}_T{T * 1e3:g}ms"] = {"w_n_after_400_periods": cf["x_before"][-1],
                                                 "first_upper_contact_pulse": cf["first_clamp_pulse"]}
    sizing["bare_variant_I_R-each_w_star"] = {
        "newspec": "OP-A 2 ms saturates at 0.98023 (clamp from pulse 17 recomputed); OP-P w* about 0.451, 0.083, 0.0107 "
                   "at 2, 10, 50 ms", "recomputed": bare}
    proto = W.op_protocol(W.OP_A, 2e-3)
    node = W.Node(du, 0.1 * W.r_ref(W.OP_A), W.OdeSettings(max_step=proto.max_step))
    tr = W.run_train(node, proto, 250, 0.0)
    sizing["loaded_OP-A_rho0.1_500Hz_w_star"] = {"newspec": "w* about 0.35 or less", "recomputed": tr["w_before"][-1]}
    return {"rule": "model_weilu_du2017.md is authoritative; any conflict stops the run",
            "unresolved_differences": 0, "items": items, "informational_sizing_recomputed": sizing}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    """Run GATE-WL (primary) and write all outputs below ``out_dir``."""
    root, out_dir = root.resolve(), out_dir.resolve()
    if root not in out_dir.parents and out_dir != root:
        raise RuntimeError(f"refusing to write outside {root}: {out_dir}")
    specs = root / "specs"
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = {
        "model_weilu_du2017.md": specs / "model_weilu_du2017.md",
        "newspec_box5.md": specs / "newspec_box5.md",
        "testvec_weilu_du2017.csv": specs / "testvec_weilu_du2017.csv",
        "decisions.md": specs / "decisions.md",
    }
    rows = read_csv(inputs["testvec_weilu_du2017.csv"])

    # TV-W1
    t0 = time.perf_counter()
    hdr_o, out_rows, hdr_c, chk_rows, s1 = run_tv_w1(rows)
    s1["wall_time_s"] = time.perf_counter() - t0
    write_csv(out_dir / "tv_w1.csv", hdr_o, out_rows)
    write_csv(out_dir / "tv_w1_selfcheck.csv", hdr_c, chk_rows)

    # TV-W2
    t0 = time.perf_counter()
    tv2 = build_tv_w2(ODE.kvl_xtol)
    tv2_rerun = build_tv_w2(ODE.kvl_xtol / 10.0)
    loaded_changes = [(abs(a["V_m"] - b["V_m"]), abs(a["F"] - b["F"]), abs(a["dF_dw"] - b["dF_dw"]))
                      for a, b in zip(tv2["loaded"], tv2_rerun["loaded"])]
    tv2["rerun_kvl_xtol_div10"] = {
        "kvl_xtol_V": ODE.kvl_xtol / 10.0,
        "max_abs_change_V_m": max(c[0] for c in loaded_changes),
        "max_abs_change_F": max(c[1] for c in loaded_changes),
        "max_abs_change_dF_dw": max(c[2] for c in loaded_changes),
        "note": "TV-W2 is algebraic; the only tolerance is the Brent xtol of the KVL root"}
    s2 = {"pass": bool(tv2["checks"]["pass"]), "n_rows": len(flatten_tv_w2(tv2)),
          "wall_time_s": time.perf_counter() - t0, "checks": tv2["checks"]}
    write_json(out_dir / "tv_w2.json", tv2)
    write_csv(out_dir / "tv_w2_flat.csv", ["key", "value"], flatten_tv_w2(tv2))

    # reference transients
    t0 = time.perf_counter()
    rt1, s_rt1 = build_rt_w1()
    write_json(out_dir / "rt_w1.json", rt1)
    rt2, s_rt2 = build_rt_w2()
    write_json(out_dir / "rt_w2.json", rt2)
    rt3, s_rt3 = build_rt_w3()
    write_json(out_dir / "rt_w3.json", rt3)

    write_json(out_dir / "reconciliation.json", build_reconciliation())

    summary_keys = ("TV-W1", "TV-W2", "RT-W1", "RT-W2", "RT-W3")
    overall = bool(s1["pass"] and s2["pass"] and s_rt1["pass"] and s_rt2["pass"] and s_rt3["pass"])
    selfcheck = {
        "gate": "GATE-WL", "lineage": "primary",
        "note": "Self-check against the testvec acceptance column with the tolerances of "
                "model_weilu_du2017.md section 8; nothing was tuned.  Per-row comparisons are in "
                "tv_w1_selfcheck.csv.  RT-W1/2/3 'pass' is internal consistency (ODE vs closed form, "
                "tolerance rerun, cross-solver); the primary-vs-verifier comparison is made outside this code.",
        "tolerances": TOLERANCES, "ode_settings": ODE.as_dict(),
        "TV-W1": s1, "TV-W2": s2, "RT-W1": s_rt1, "RT-W2": s_rt2, "RT-W3": s_rt3,
        "summary_keys": list(summary_keys), "overall_pass": overall,
    }
    write_json(out_dir / "selfcheck.json", selfcheck)

    code_files = {
        "partii_models/__init__.py": root / "models/primary/partii_models/__init__.py",
        "partii_models/weilu.py": root / "models/primary/partii_models/weilu.py",
        "partii_models/weilu_mpref.py": root / "models/primary/partii_models/weilu_mpref.py",
        "partii_models/gate_wl.py": root / "models/primary/partii_models/gate_wl.py",
        "run_gate.py": root / "models/primary/run_gate.py",
        "tests/test_weilu.py": root / "models/primary/tests/test_weilu.py",
    }
    meta = {
        "gate": "GATE-WL", "lineage": "primary", "language": "python", "date": date,
        "command_line": argv,
        "code_sha256": {k: sha256_file(p) for k, p in code_files.items() if p.exists()},
        "input_sha256": {k: sha256_file(p) for k, p in inputs.items()},
        "input_notes": {
            "model_weilu_du2017.md": "inventory.md section 0 lists 683 lines / sha256 prefix 4bf7f4e19913ed4e; the "
                                     "file read for this run is longer (1024 lines) and has the hash above "
                                     "(spec edited after the inventory was built)",
            "newspec_box5.md": "inventory.md section 0 lists 671 lines / 41c218ca3f75378c; the file read has 712 "
                               "lines (edited after the inventory was built)",
            "testvec_weilu_du2017.csv": "289 rows; md5 per model spec section 8 is 3dcf592c831dda763e0be0b8476e718c "
                                        "(the _preSI copy was not used)"},
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "mpmath": mp.__version__, "platform": platform.platform()},
        "environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "JULIA_NUM_THREADS")},
        "nice_level": os.nice(0),
        "parameters": {k: vars(v) for k, v in W.CONVENTIONS.items() if k != "DU"},
        "parameters_variant_II_surrogate": vars(W.VARIANT_II),
        "tolerances": TOLERANCES,
        "solver": {"ode": ODE.as_dict(), "closed_form": "E1 segment chain (primary for G4-G6)",
                   "kvl": "scipy.optimize.brentq (xtol 1e-15 V, rtol 4 eps) + <=3 Newton polish steps",
                   "current_inversion": "scipy.optimize.brentq with doubling bracket (xtol 1e-15 V)",
                   "mp_reference": "mpmath 40 digits (weilu_mpref.py)"},
        "wall_time_s": {k: selfcheck[k]["wall_time_s"] for k in summary_keys},
        "guards": {"asserted_in_weilu.py": W.GUARDS,
                   "not_applicable": ["JART |gamma|<0.9999", "JART T>=T0", "JART voltage-band log "
                                      "(no JART device in the Wei Lu node)"]},
        "outputs": ["tv_w1.csv", "tv_w1_selfcheck.csv", "tv_w2.json", "tv_w2_flat.csv", "rt_w1.json",
                    "rt_w2.json", "rt_w3.json", "reconciliation.json", "selfcheck.json", "metadata.json"],
        "overall_pass": overall,
    }
    write_json(out_dir / "metadata.json", meta)
    return selfcheck
