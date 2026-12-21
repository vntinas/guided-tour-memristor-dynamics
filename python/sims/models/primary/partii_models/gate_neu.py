"""GATE-NEU driver (specs/inventory.md section 2.7) for the primary (Python) lineage.

Produces, under ``data/gates/neu/primary/``:

* ``tv_u1_core.csv``       TV-U1: M-NEU core vectors (specs/testvec_1m1t1r_neuron.csv) recomputed;
* ``tv_u2_readout.csv``    TV-U2: readout vectors (specs/testvec_1m1t1r_neuron_readout.csv);
* ``tv_u3_s07_contact.csv`` TV-U3: S7-C0 item 3 vectors, 50-digit mpmath reference + float64 values;
  the reference-only copy is written to ``specs/testvec_s07_contact.csv`` (the path named by
  inventory.md 2.7 and S07 S7-C0 item 3);
* ``tv_u3_items456.json``  S7-C0 items 4-6 (boundary signs, pre-contact identity, Vth independence);
* ``rt_u1.json``, ``rt_u2.json``, ``rt_u3.json`` (+ ``.npz`` accepted steps) reference transients
  with the tolerance/10 reruns; ``aux_t7_dc080_contact.json`` (input state of TV-U3 item 3c);
* ``gate_neu_summary.json`` and ``metadata.json``.

Comparison rule for vectors (M-NEU 8, inventory 2.7): finite entries rel <= 1e-10, entries whose
reference is exactly 0 abs <= 1e-12, NaN reproduced as a domain flag.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import neuron as nm

REL_TOL = 1e-10
ABS_TOL_ZERO = 1e-12
ITEM456_REL = 1e-14
TOL_FACTOR_RERUN = 0.1
EXCLUDE_WINDOW_S = 10e-6          # S07 4.9: equal-time states compared outside +-10 us of events
SNAP_CODES = ("EV-OUT", "EV-BIN", "EV-X")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def _jsonable(o):
    """Convert numpy scalars/arrays; non-finite floats become the strings 'nan', 'inf', '-inf'."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=1, allow_nan=False) + "\n")


def _fmt(v) -> str:
    """Round-trip float formatting for CSV ('nan' for NaN)."""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    f = float(v)
    return "nan" if math.isnan(f) else repr(f)


def compare_entry(ref, mine, rel=REL_TOL, abs0=ABS_TOL_ZERO):
    """M-NEU 8 rule. Returns (ok, kind, err)."""
    ref = float(ref)
    mine = float(mine)
    if math.isnan(ref):
        return (math.isnan(mine), "nan_flag", 0.0 if math.isnan(mine) else math.inf)
    if math.isnan(mine):
        return (False, "unexpected_nan", math.inf)
    if ref == 0.0:
        return (abs(mine) <= abs0, "abs_at_zero", abs(mine))
    err = abs(mine - ref) / abs(ref)
    return (err <= rel, "rel", err)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _SetSummary:
    """Accumulates per-entry comparisons for one vector set."""

    def __init__(self, name):
        self.name = name
        self.n = 0
        self.n_fail = 0
        self.worst_rel = (0.0, None)
        self.worst_abs0 = (0.0, None)
        self.n_nan_flags = 0
        self.failures = []

    def add(self, ok, kind, err, where):
        self.n += 1
        if kind == "rel" and err > self.worst_rel[0]:
            self.worst_rel = (err, where)
        if kind == "abs_at_zero" and err > self.worst_abs0[0]:
            self.worst_abs0 = (err, where)
        if kind == "nan_flag":
            self.n_nan_flags += 1
        if not ok:
            self.n_fail += 1
            self.failures.append(dict(where=where, kind=kind, err=err))

    def as_dict(self, **extra):
        d = dict(set=self.name, n_entries=self.n, n_fail=self.n_fail, passed=self.n_fail == 0,
                 worst_rel_err=self.worst_rel[0], worst_rel_at=self.worst_rel[1],
                 worst_abs_err_at_zero=self.worst_abs0[0], worst_abs_at=self.worst_abs0[1],
                 n_nan_reproduced=self.n_nan_flags, failures=self.failures[:50])
        d.update(extra)
        return d


# ---------------------------------------------------------------------------------------------
# TV-U1 (M-NEU 8 core vectors)
# ---------------------------------------------------------------------------------------------

TVU1_VARIANTS = ("N4", "LEG", "N6C")
TVU1_QTY = ("Rd_ohm", "E_V", "dFdt_per_s", "dRdt_per_s", "dVdt_V_per_s", "Id_A", "domain_ok")


def _core_profile(name: str) -> nm.NeuronParams:
    """CSV profile label -> core parameters (M-NEU 8: T7 and T1 rows)."""
    return nm.profile({"T7": "T7", "T1": "T1"}[name])


def run_tv_u1(specs: Path, out: Path) -> dict:
    t0 = time.perf_counter()
    rows = list(csv.DictReader(open(specs / "testvec_1m1t1r_neuron.csv", newline="")))
    keys = ["profile", "point_id", "purpose", "Vin_V", "F", "R", "V_V", "x"]
    vcols = [c for c in rows[0].keys() if c not in keys]
    S = _SetSummary("TV-U1")
    out_rows = []
    for r in rows:
        p = _core_profile(r["profile"])
        Vin, F, R, V = (float(r[k]) for k in ("Vin_V", "F", "R", "V_V"))
        mine = {}
        for vn in TVU1_VARIANTS:
            ce = nm.core_eval(Vin, F, R, V, p, nm.variant(vn))
            for q in TVU1_QTY:
                mine[f"{vn}_{q}"] = ce[q]
            mine["Ic_A"] = ce["Ic_A"]
        for rd_at in ("old", "new"):
            F1, R1, V1 = nm.note6_step(Vin, F, R, V, p, 1e-6, rd_at)
            tag = "Rdold" if rd_at == "old" else "Rdnew"
            mine[f"N6step_dt1us_{tag}_F1"] = F1
            mine[f"N6step_dt1us_{tag}_R1"] = R1
            mine[f"N6step_dt1us_{tag}_V1"] = V1
        mine_x = F + R
        where0 = f"{r['profile']}#{r['point_id']}"
        ok, kind, err = compare_entry(r["x"], mine_x)
        S.add(ok, kind, err, where0 + ":x")
        row_errs = []
        for c in vcols:
            if c.endswith("domain_ok"):
                ok = int(r[c]) == int(mine[c])
                S.add(ok, "flag", 0.0 if ok else 1.0, f"{where0}:{c}")
                continue
            ok, kind, err = compare_entry(r[c], mine[c])
            if kind == "nan_flag":
                # NaN must be reproduced as a domain flag (M-NEU 8): the variant's domain_ok = 0.
                vn = c.split("_")[0]
                if vn in TVU1_VARIANTS:
                    ok = ok and int(mine[f"{vn}_domain_ok"]) == 0
            S.add(ok, kind, err, f"{where0}:{c}")
            row_errs.append((kind, err, ok))
        o = {k: r[k] for k in keys}
        o["x_primary"] = mine_x
        o.update({c: mine[c] for c in vcols})
        o["max_rel_err"] = max([e for k, e, _ in row_errs if k == "rel"] + [0.0])
        o["max_abs_err_at_zero"] = max([e for k, e, _ in row_errs if k == "abs_at_zero"] + [0.0])
        o["row_pass"] = int(all(okk for _, _, okk in row_errs))
        out_rows.append(o)
    cols = keys + ["x_primary"] + vcols + ["max_rel_err", "max_abs_err_at_zero", "row_pass"]
    with open(out / "tv_u1_core.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for o in out_rows:
            w.writerow([_fmt(o[c]) for c in cols])
    return S.as_dict(n_rows=len(rows), wall_time_s=time.perf_counter() - t0,
                     tolerance=f"rel {REL_TOL}, abs {ABS_TOL_ZERO} at exact zeros, NaN as domain flag")


# ---------------------------------------------------------------------------------------------
# TV-U2 (readout vectors)
# ---------------------------------------------------------------------------------------------

def run_tv_u2(specs: Path, out: Path) -> dict:
    t0 = time.perf_counter()
    rows = list(csv.DictReader(open(specs / "testvec_1m1t1r_neuron_readout.csv", newline="")))
    S = _SetSummary("TV-U2")
    keys = ["readout_profile", "convention", "Vth_V", "K_A_per_V2", "Rl_ohm", "Vdd_V", "Vgs_V"]
    out_rows = []
    for r in rows:
        Vth, K, Rl, Vdd, Vgs = (float(r[k]) for k in ("Vth_V", "K_A_per_V2", "Rl_ohm", "Vdd_V", "Vgs_V"))
        Vds, Ids, br = nm.readout_vds(Vgs, Vth, K, Rl, Vdd, r["convention"])
        where = f"{r['readout_profile']}/{r['convention']}/Vgs={r['Vgs_V']}"
        oks = []
        for c, m in (("Vds_V", Vds), ("Ids_A", Ids)):
            ok, kind, err = compare_entry(r[c], m)
            if kind == "nan_flag":
                ok = ok and br == "none_self_consistent"
            S.add(ok, kind, err, f"{where}:{c}")
            oks.append((kind, err, ok))
        okb = br == r["branch"]
        S.add(okb, "label", 0.0 if okb else 1.0, f"{where}:branch")
        o = {k: r[k] for k in keys}
        o.update(Vds_V=Vds, Ids_A=Ids, branch=br,
                 max_rel_err=max([e for k, e, _ in oks if k == "rel"] + [0.0]),
                 row_pass=int(okb and all(x[2] for x in oks)))
        out_rows.append(o)
    cols = keys + ["Vds_V", "Ids_A", "branch", "max_rel_err", "row_pass"]
    with open(out / "tv_u2_readout.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for o in out_rows:
            w.writerow([_fmt(o[c]) for c in cols])
    return S.as_dict(n_rows=len(rows), wall_time_s=time.perf_counter() - t0,
                     tolerance=f"rel {REL_TOL}, abs {ABS_TOL_ZERO} at exact zeros, NaN as flag, labels exact")


# ---------------------------------------------------------------------------------------------
# Reference transients (inventory 2.7 RT-U1..RT-U3; S07 4.4-4.9)
# ---------------------------------------------------------------------------------------------

def _event_lists(res: dict) -> dict:
    """Per-code event time lists (and observer spike lists) for cross-code comparison."""
    out = {}
    for e in res["events"]:
        out.setdefault(e["code"], []).append(dict(t=e["t"], direction=e["direction"],
                                                  pulse_index=e["pulse_index"]))
    spikes = dict(
        EV_OUT_h0=nm.spike_times(res["events"], "EV-OUT", "EV-OUT"),
        EV_OUT_h5mV=nm.spike_times(res["events"], "EV-OUT", "EV-OUT-h5mV"),
        EV_OUT_h20mV=nm.spike_times(res["events"], "EV-OUT", "EV-OUT-h20mV"),
        EV_BIN=nm.spike_times(res["events"], "EV-BIN", "EV-BIN"),
        EV_X_up=[e["t"] for e in res["events"] if e["code"] == "EV-X" and e["direction"] > 0],
    )
    return dict(by_code=out, observer_spikes=spikes,
                counts={k: len(v) for k, v in out.items()} | {f"spikes_{k}": len(v) for k, v in spikes.items()})


def _compare_runs(a: dict, b: dict) -> dict:
    """Equal-time state change on the common uniform grid outside +-10 us of EV-OUT/EV-BIN/EV-X
    events (S07 4.9) and event-time changes between two runs of the same case."""
    ta, tb = a["grid"]["t"], b["grid"]["t"]
    n = min(len(ta), len(tb))
    t = ta[:n]
    ev_t = [e["t"] for r in (a, b) for e in r["events"] if e["code"] in SNAP_CODES]
    mask = np.ones(n, bool)
    for te in ev_t:
        mask &= np.abs(t - te) > EXCLUDE_WINDOW_S
    t_lim = min(a["t_final"], b["t_final"])
    mask &= t <= t_lim
    d = {}
    for k in ("F", "R", "V"):
        diff = np.abs(np.asarray(a["grid"][k][:n]) - np.asarray(b["grid"][k][:n]))[mask]
        d[f"max_abs_d{k}"] = float(diff.max()) if diff.size else 0.0
    ea, eb = _event_lists(a), _event_lists(b)
    dt_ev = {}
    counts_equal = True
    for code in sorted(set(ea["by_code"]) | set(eb["by_code"])):
        la, lb = ea["by_code"].get(code, []), eb["by_code"].get(code, [])
        if len(la) != len(lb):
            counts_equal = False
            dt_ev[code] = dict(count_a=len(la), count_b=len(lb))
            continue
        dt_ev[code] = dict(count=len(la), max_abs_dt_s=max([abs(x["t"] - y["t"]) for x, y in zip(la, lb)]
                                                          + [0.0]))
    d.update(n_grid_points_compared=int(mask.sum()), event_time_changes=dt_ev,
             event_counts_identical=counts_equal, d_t_final_s=abs(a["t_final"] - b["t_final"]),
             d_y_final=[abs(x - y) for x, y in zip(a["y_final"], b["y_final"])],
             same_stop_reason=a["stop_reason"] == b["stop_reason"])
    return d


def _run_record(res: dict, settings: nm.SolverSettings, include_grid: bool = True) -> dict:
    rec = dict(solver="scipy.integrate.solve_ivp " + settings.method, settings=settings.as_dict(),
               stop_reason=res["stop_reason"], t_final_s=res["t_final"], y_final_FRV=res["y_final"],
               events=res["events"], event_summary=_event_lists(res), audit=res["audit"],
               stats=res["stats"], wall_time_s=res["wall_time_s"], strobes_at_pulse_onsets=res["strobes"])
    steps = res["steps"]["y"]
    xs = steps[0] + steps[1]
    rec["derived"] = dict(max_x=float(xs.max()), max_V=float(steps[2].max()), min_F=float(steps[0].min()),
                          min_R=float(steps[1].min()))
    if include_grid:
        rec["uniform_grid_25kSps"] = dict(t_s=res["grid"]["t"], F=res["grid"]["F"], R=res["grid"]["R"],
                                          V_V=res["grid"]["V"])
    return rec


def _rt_case(case_id, definition, prof_name, vname, protocol, y0, t_end, out: Path, extra_ids=None,
             identity_variants=()):
    """Run one reference-transient case: Radau reference, Radau tol/10, LSODA reference."""
    p = nm.profile(prof_name)
    obs = nm.observers_for(p)
    v = nm.variant(vname)
    base_set = nm.REFERENCE
    fine_set = base_set.scaled(TOL_FACTOR_RERUN)
    lsoda_set = nm.SolverSettings(method="LSODA")
    # A07.14 switch: these runs stop at the first contact, so no JMP map is reached and the value is
    # inert; "root_only" is the S07 4.4 convention under which the GATE-NEU records were made.
    base = nm.simulate(p, v, protocol, y0, t_end, observer_jump_events="root_only", settings=base_set,
                       observers=obs, stop_at_contact=True)
    fine = nm.simulate(p, v, protocol, y0, t_end, observer_jump_events="root_only", settings=fine_set,
                       observers=obs, stop_at_contact=True)
    lso = nm.simulate(p, v, protocol, y0, t_end, observer_jump_events="root_only", settings=lsoda_set,
                      observers=obs, stop_at_contact=True)
    rec = dict(case=case_id, definition=definition, profile=prof_name, params=nm.PROFILES[prof_name].__dict__,
               observers=dict(Vth_V=obs.Vth, V_half_V=obs.V_half, h_values_V=list(obs.h_values)),
               variant=v.__dict__, protocol=protocol.describe(), initial_state_FRV=list(y0),
               horizon_s=t_end, stop_rule="first upward EV-X (pre-contact) or horizon",
               reference=_run_record(base, base_set),
               rerun_tol_div10=_run_record(fine, fine_set, include_grid=True),
               change_tol_div10=_compare_runs(base, fine),
               lsoda_reference_level=_run_record(lso, lsoda_set, include_grid=False),
               change_radau_vs_lsoda=_compare_runs(base, lso))
    contact = [e for e in base["events"] if e["code"] == "EV-X" and e["direction"] > 0]
    rec["first_contact"] = contact[0] if contact else None
    if identity_variants:
        ident = {}
        for vn in identity_variants:
            r2 = nm.simulate(p, nm.variant(vn[0], vn[1]) if isinstance(vn, tuple) else nm.variant(vn),
                             protocol, y0, t_end, observer_jump_events="root_only",   # inert: stops at contact
                             settings=base_set, observers=obs, stop_at_contact=True)
            c = _compare_runs(base, r2)
            name = f"{vn[0]}({vn[1]:g})" if isinstance(vn, tuple) else vn
            ident[name] = dict(max_abs_dF=c["max_abs_dF"], max_abs_dR=c["max_abs_dR"], max_abs_dV=c["max_abs_dV"],
                               d_contact_time_s=c["d_t_final_s"], d_contact_state=c["d_y_final"],
                               stop_reason=r2["stop_reason"],
                               passes_1e_9=max(c["max_abs_dF"], c["max_abs_dR"], c["max_abs_dV"],
                                               *c["d_y_final"]) <= 1e-9)
        rec["pre_contact_identity_vs_N4_S7C3_item2"] = ident
    stem = "".join(ch if ch.isalnum() else "_" for ch in f"{case_id}_{vname}".lower()).strip("_")
    rec["accepted_steps_file"] = f"{stem}_steps.npz"
    np.savez_compressed(out / f"{stem}_steps.npz",
                        t=base["steps"]["t"], F=base["steps"]["y"][0], R=base["steps"]["y"][1],
                        V=base["steps"]["y"][2])
    return rec, base


def run_reference_transients(out: Path) -> dict:
    t0 = time.perf_counter()
    summary = {}
    ident = ("N6C", "LEG", "N4L", ("N4-FLR", 1e-2), "N4-JMP", "GUARD")
    # RT-U1
    rec, _ = _rt_case("RT-U1", "T7P, DC 0.5 V from IC-0 to the first EV-X upward crossing, or 0.1 s",
                      "T7P", "N4", nm.Protocol("DC", 0.5), (0.0, 0.0, 0.0), 0.1, out,
                      identity_variants=ident)
    fc = rec["first_contact"]
    rec["informational_not_acceptance"] = dict(
        source="M-NEU 8 (PartII_work pre-contact time 'about 15.561324 ms') and M-NEU point 5 (9 digits)",
        d_contact_time_vs_15p561324ms_s=fc["t"] - 15.561324e-3,
        d_state_vs_point5=[fc["F"] - 0.888929036, fc["R"] - 0.111070964, fc["V"] - 0.00956256516])
    summary_info = rec["informational_not_acceptance"]
    _write_json(out / "rt_u1.json", rec)
    summary["RT-U1"] = _rt_summary(rec) | dict(informational_not_acceptance=summary_info)
    # RT-U2
    rec, _ = _rt_case("RT-U2", "T1, DC 0.8 V from IC-0 to the first EV-X upward crossing, or 0.1 s",
                      "T1", "N4", nm.Protocol("DC", 0.8), (0.0, 0.0, 0.0), 0.1, out,
                      identity_variants=ident)
    _write_json(out / "rt_u2.json", rec)
    summary["RT-U2"] = _rt_summary(rec)
    # RT-U3: N4 (gated) and N6C (ungated), IC-0 (S07 R3 default) and supplementary IC-R(0.4) (S7-C4 iii)
    pt = nm.Protocol("PT", 0.8, 2e-3, 0.5, 5)
    rt3 = dict(case="RT-U3", definition="T1, PT(0.8 V, 2 ms, 0.5), first 5 pulses under N4 (gated) and "
                                        "N6C (ungated), pre-contact; horizon declared = 5 T = 10 ms",
               runs={})
    for ic_name, y0 in (("IC-0", (0.0, 0.0, 0.0)), ("IC-R(0.4)", (0.0, 0.4, 0.0))):
        for vn in ("N4", "N6C"):
            rec, base = _rt_case(f"RT-U3-{ic_name}", rt3["definition"], "T1", vn, pt, y0, 5 * 2e-3, out)
            f0 = [e for e in base["events"] if e["code"] in ("EV-F0", "EV-DOM-F")]
            steps = base["steps"]
            after = steps["t"] >= 1e-3
            rec["first_F0_exit"] = f0[0] if f0 else None
            rec["min_F_after_first_pulse_on"] = float(steps["y"][0][after].min()) if after.any() else None
            rt3["runs"][f"{ic_name}/{vn}"] = rec
    _write_json(out / "rt_u3.json", rt3)
    summary["RT-U3"] = {k: _rt_summary(v) | dict(first_F0_exit=v["first_F0_exit"],
                                                  min_F_after_first_pulse_on=v["min_F_after_first_pulse_on"])
                        for k, v in rt3["runs"].items()}
    summary["wall_time_s"] = time.perf_counter() - t0
    return summary


def _rt_summary(rec: dict) -> dict:
    ref = rec["reference"]
    ch = rec["change_tol_div10"]
    out = dict(stop_reason=ref["stop_reason"], t_final_s=ref["t_final_s"], y_final_FRV=ref["y_final_FRV"],
               event_counts=ref["event_summary"]["counts"], audit_violations=ref["audit"]["n_violations"],
               audit_min_F=ref["audit"]["min_F"], wall_time_s=ref["wall_time_s"],
               change_tol_div10=dict(max_abs_dF=ch["max_abs_dF"], max_abs_dR=ch["max_abs_dR"],
                                     max_abs_dV=ch["max_abs_dV"], d_t_final_s=ch["d_t_final_s"],
                                     event_counts_identical=ch["event_counts_identical"]),
               change_radau_vs_lsoda=dict(max_abs_dF=rec["change_radau_vs_lsoda"]["max_abs_dF"],
                                          max_abs_dR=rec["change_radau_vs_lsoda"]["max_abs_dR"],
                                          max_abs_dV=rec["change_radau_vs_lsoda"]["max_abs_dV"],
                                          d_t_final_s=rec["change_radau_vs_lsoda"]["d_t_final_s"]))
    if rec.get("first_contact"):
        out["first_contact"] = {k: rec["first_contact"][k] for k in ("t", "F", "R", "V", "x", "dFdt", "dRdt",
                                                                     "dVdt", "dxdt", "Rd")}
    if "pre_contact_identity_vs_N4_S7C3_item2" in rec:
        out["pre_contact_identity_all_pass_1e_9"] = all(
            v["passes_1e_9"] for v in rec["pre_contact_identity_vs_N4_S7C3_item2"].values())
    return out


# ---------------------------------------------------------------------------------------------
# TV-U3 (S7-C0 item 3) and items 4-6
# ---------------------------------------------------------------------------------------------

def _contact_state_t7_08(out: Path) -> dict:
    """T7 (core = T7P) DC 0.8 V from IC-0 to the first EV-X: the 0.8 V contact state of TV-U3 item
    3c (not printed in the readable specs; M-NEU 3.6 prints only u0 = 0.793844, A.3/C.5 d = 582.636)."""
    p = nm.profile("T7P")
    obs = nm.observers_for(p)
    # A07.14 switch inert here (N4 stops at the first contact); "root_only" = S07 4.4 (GATE-NEU records)
    base = nm.simulate(p, nm.variant("N4"), nm.Protocol("DC", 0.8), (0, 0, 0), 0.1,
                       observer_jump_events="root_only", settings=nm.REFERENCE, observers=obs)
    fine = nm.simulate(p, nm.variant("N4"), nm.Protocol("DC", 0.8), (0, 0, 0), 0.1,
                       observer_jump_events="root_only", settings=nm.REFERENCE.scaled(TOL_FACTOR_RERUN),
                       observers=obs)
    ev = [e for e in base["events"] if e["code"] == "EV-X" and e["direction"] > 0][0]
    evf = [e for e in fine["events"] if e["code"] == "EV-X" and e["direction"] > 0][0]
    d = p.gamma1 * ev["F"] + p.gamma2 * ev["R"]
    rec = dict(definition="T7 core (identical to T7P), N4, DC 0.8 V, IC-0, first upward EV-X",
               reference=_run_record(base, nm.REFERENCE, include_grid=False),
               rerun_tol_div10_contact=evf,
               change_tol_div10=dict(dt_s=abs(ev["t"] - evf["t"]), dF=abs(ev["F"] - evf["F"]),
                                     dR=abs(ev["R"] - evf["R"]), dV=abs(ev["V"] - evf["V"])),
               contact_state=dict(t_s=ev["t"], F=ev["F"], R=ev["R"], V=ev["V"], Vin=0.8),
               derived=dict(u0=0.8 - ev["V"], d=d,
                            spec_informational=dict(u0_M_NEU_3_6=0.793844, d_S07_C5=582.636,
                                                    contact_time_M_NEU_8_s=3.993e-3)))
    _write_json(out / "aux_t7_dc080_contact.json", rec)
    return rec


def _eigs2(tr, det):
    """Eigenvalues of a real 2x2 matrix from trace and determinant (stable real branch), ordered by
    real part then imaginary part (descending)."""
    disc = 0.25 * tr * tr - det
    if disc >= 0:
        big = 0.5 * tr - math.copysign(math.sqrt(disc), tr) if tr != 0 else math.sqrt(disc)
        small = det / big if big != 0 else 0.0
        e = sorted([(big, 0.0), (small, 0.0)], key=lambda z: (z[0], z[1]), reverse=True)
    else:
        im = math.sqrt(-disc)
        e = [(0.5 * tr, im), (0.5 * tr, -im)]
    return e


def run_tv_u3(specs: Path, out: Path, specs_out: Path | None) -> dict:
    import mpmath as mp
    from . import neuron_mpref as M
    t0 = time.perf_counter()
    mp.mp.dps = M.DPS
    core_rows = list(csv.DictReader(open(specs / "testvec_1m1t1r_neuron.csv", newline="")))
    rows = []      # dicts with reference and primary values

    def add(item, prof, pid, law, rho, Vin, F, R, V, qty, unit, ref, prim, exact=False):
        rows.append(dict(item=item, profile=prof, point_id=pid, law=law, rho=rho, Vin_V=Vin, F=F, R=R,
                         V_V=V, quantity=qty, unit=unit, ref=ref, prim=prim, exact=exact))

    def mpstr(x):
        if isinstance(x, int):
            return str(x)
        if isinstance(x, mp.mpc):
            raise TypeError
        if mp.isnan(x):
            return "nan"
        return mp.nstr(x, 20)

    qunits = dict(Rd_ohm="ohm", E_V="V", dFdt_per_s="1/s", dRdt_per_s="1/s", dVdt_V_per_s="V/s", Id_A="A",
                  domain_ok="flag", floor_active="flag")
    # (a) N4L at M-NEU points 1-13, profiles T7 and T1 -----------------------------------------
    for r in core_rows:
        prof = r["profile"]
        pf = _core_profile(prof)
        pm = M.P(prof)
        sv = [r[k] for k in ("Vin_V", "F", "R", "V_V")]
        Vin, F, R, V = (float(s) for s in sv)
        ref = M.core(*(mp.mpf(s) for s in sv), pm, "G", "H")
        prim = nm.core_eval(Vin, F, R, V, pf, nm.variant("N4L"))
        for q in TVU1_QTY:
            add("3a_N4L", prof, r["point_id"], "N4L", "", *sv, q, qunits[q], ref[q], prim[q],
                exact=(q == "domain_ok"))
    # (b) FLR(rho) at points 5, 7, 8 (both profiles) and x_rho ----------------------------------
    rhos = ("1", "0.1", "0.01", "0.001", "0.0001")
    for r in core_rows:
        if r["point_id"] not in ("5", "7", "8"):
            continue
        prof = r["profile"]
        pf = _core_profile(prof)
        pm = M.P(prof)
        sv = [r[k] for k in ("Vin_V", "F", "R", "V_V")]
        Vin, F, R, V = (float(s) for s in sv)
        for rs in rhos:
            ref = M.core(*(mp.mpf(s) for s in sv), pm, "G", "FLR", rho=mp.mpf(rs))
            prim = nm.core_eval(Vin, F, R, V, pf, nm.variant("N4-FLR", float(rs)))
            prim["floor_active"] = int(nm.rd_s4(F + R, pf) < float(rs) * pf.Ron)
            for q in TVU1_QTY + ("floor_active",):
                add("3b_FLR", prof, r["point_id"], "N4-FLR", rs, *sv, q, qunits[q], ref[q], prim[q],
                    exact=q in ("domain_ok", "floor_active"))
    pm7, pf7 = M.P("T7"), nm.profile("T7")
    add("3b_contact_constants", "T1-T7", "", "S4", "", "", "", "", "", "x_star", "-", M.xstar(pm7),
        nm.x_star(pf7))
    add("3b_contact_constants", "T1-T7", "", "S4", "", "", "", "", "", "xstar_minus_1", "-", M.s0(pm7),
        nm.xstar_minus_one(pf7))
    add("3b_contact_constants", "T1-T7", "", "S4", "", "", "", "", "", "k_slope_at_xstar", "ohm",
        M.k_slope(pm7), nm.k_slope(pf7))
    for rs in rhos:
        sr = M.s_rho(mp.mpf(rs), pm7) if rs != "1" else M.s0(pm7)
        add("3b_xrho", "T1-T7", "", "FLR", rs, "", "", "", "", "x_rho", "-", M.xstar(pm7) - sr,
            nm.x_rho(float(rs), pf7))
        add("3b_xrho", "T1-T7", "", "FLR", rs, "", "", "", "", "xstar_minus_x_rho", "-", sr,
            nm.s_rho(float(rs), pf7) if rs != "1" else nm.xstar_minus_one(pf7))
    # (c) JMP map and IV-A at the T7 0.5 V and 0.8 V contact states -----------------------------
    aux = _contact_state_t7_08(out)
    cs = aux["contact_state"]
    states = [("point5_DC0.50V", "0.5", "0.888929036", "0.111070964", "0.00956256516"),
              ("contact_DC0.80V_primary_run", "0.8", repr(cs["F"]), repr(cs["R"]), repr(cs["V"]))]
    layer_checks = {}
    for pid, *sv in states:
        Vin_s, F_s, R_s, V_s = sv
        Vin, F, R, V = (float(s) for s in sv)
        ref = M.jmp(mp.mpf(F_s), mp.mpf(R_s), mp.mpf(V_s), mp.mpf(Vin_s), pm7)
        prim = nm.jmp_map(F, R, V, Vin, pf7)
        for q in ("u0", "d", "c", "z", "Lambda", "k", "a", "w", "u_plus_Rc_term", "u_plus_w_term", "u_plus",
                  "V_plus", "F_plus", "R_plus", "ln_sturn_over_s0_firstintegral"):
            add("3c_JMP", "T7", pid, "N4-JMP", "", Vin_s, F_s, R_s, V_s, q, "", ref[q], prim[q])
        t1 = time.perf_counter()
        ref_iva = M.iva(mp.mpf(F_s), mp.mpf(R_s), mp.mpf(V_s), mp.mpf(Vin_s), pm7, dps=25)
        wall_mp = time.perf_counter() - t1
        prim_iva = nm.layer_iva(F, R, V, Vin, pf7)
        prim_iva_radau = nm.layer_iva(F, R, V, Vin, pf7, method="Radau", rtol=1e-13)
        for q in ("sigma0", "tau_turn", "sigma_min", "ln_sturn_over_s0", "u_turn", "tau_exit", "u_exit",
                  "V_exit", "first_integral_residual_at_turn"):
            add("3c_IVA", "T7", pid, "IV-A", "", Vin_s, F_s, R_s, V_s, q, "", ref_iva[q], prim_iva[q])
        u_plus, u_exit = prim["u_plus"], prim_iva["u_exit"]
        rel = abs(u_plus - u_exit) / abs(u_exit)
        lim_ok = (abs(u_plus - u_exit) <= 1e-8) if u_plus < 1e-6 else (rel <= 1e-2)
        layer_checks[pid] = dict(
            Lambda=prim["Lambda"], z=prim["z"], u_plus_JMP=u_plus, u_exit_IVA_float64=u_exit,
            u_exit_IVA_float64_Radau=prim_iva_radau["u_exit"], u_exit_IVA_mpmath=float(ref_iva["u_exit"]),
            rel_diff_JMP_vs_IVA=rel, S7C3_item3_limit="rel 1e-2 (abs 1e-8 V if u_+ < 1e-6 V) when Lambda >= 10",
            S7C3_item3_pass=bool(lim_ok and prim["Lambda"] >= 10),
            rel_diff_IVA_DOP853_vs_Radau=abs(prim_iva_radau["u_exit"] - u_exit) / u_exit,
            rel_diff_IVA_float64_vs_mpmath=abs(float(ref_iva["u_exit"]) - u_exit) / u_exit,
            mpmath_iva_wall_s=wall_mp, float64_iva=prim_iva, float64_iva_radau=prim_iva_radau,
            informational_S07_C5=dict(u_exit=2.7463e-6 if pid.startswith("point5") else 4.0286e-6,
                                      u_plus=2.7461e-6 if pid.startswith("point5") else 4.0282e-6,
                                      min_ln_s=-4204.96 if pid.startswith("point5") else -7133.91),
            informational_M_NEU_3_6=dict(ln_sturn_over_s0=-4193.91 if pid.startswith("point5") else -7122.43))
    # (d) V_half -----------------------------------------------------------------------------------
    for prof, pname in (("T1", "T1"), ("T2-T5", "T2"), ("T7P", "T7P")):
        pm = M.P(prof)
        pf = nm.profile(pname)
        vh, ok = nm.v_half(pf.Vth, pf.K, pf.Rl, pf.Vdd)
        add("3d_Vhalf", prof, "", "halfK", "", "", "", "", "", "V_half", "V", M.v_half(pm), vh)
        add("3d_Vhalf", prof, "", "halfK", "", "", "", "", "", "V_half_valid", "flag", 1, int(ok), exact=True)
        vds, _, br = nm.readout_vds(vh, pf.Vth, pf.K, pf.Rl, pf.Vdd, "halfK")
        add("3d_Vhalf", prof, "", "halfK", "", "", "", "", "", "Vds_at_V_half", "V", pm["Vdd"] / 2, vds)
    # (e) frozen-R fast Jacobian at points 2, 3, 4, 11 ----------------------------------------------
    jac_check = {}
    for r in core_rows:
        if r["point_id"] not in ("2", "3", "4", "11"):
            continue
        prof = r["profile"]
        pm, pf = M.P(prof), _core_profile(prof)
        sv = [r[k] for k in ("Vin_V", "F", "R", "V_V")]
        Vin, F, R, V = (float(s) for s in sv)
        mv = [mp.mpf(s) for s in sv]
        Jm = M.jac_frozen(mv[0], mv[1], mv[2], mv[3], pm)
        Jn = M.jac_frozen_numeric(mv[0], mv[1], mv[2], mv[3], pm)
        jac_check[f"{prof}#{r['point_id']}"] = float(max(abs(Jm[i, j] - Jn[i, j]) / abs(Jm[i, j])
                                                       for i in range(2) for j in range(2)))
        Jf = nm.jacobian_frozen_R(Vin, F, R, V, pf, nm.variant("N4"))
        trm, detm = Jm[0, 0] + Jm[1, 1], Jm[0, 0] * Jm[1, 1] - Jm[0, 1] * Jm[1, 0]
        trf, detf = Jf[0, 0] + Jf[1, 1], Jf[0, 0] * Jf[1, 1] - Jf[0, 1] * Jf[1, 0]
        disc_m = trm ** 2 / 4 - detm
        if disc_m >= 0:
            em = sorted([trm / 2 + mp.sqrt(disc_m), trm / 2 - mp.sqrt(disc_m)], reverse=True)
            em = [(em[0], mp.mpf(0)), (em[1], mp.mpf(0))]
        else:
            em = [(trm / 2, mp.sqrt(-disc_m)), (trm / 2, -mp.sqrt(-disc_m))]
        ef = _eigs2(trf, detf)
        names = (("J_FF", 0, 0, "1/s"), ("J_FV", 0, 1, "1/(V s)"), ("J_VF", 1, 0, "V/s"), ("J_VV", 1, 1, "1/s"))
        for q, i, j, u in names:
            add("3e_frozenR_jacobian", prof, r["point_id"], "N4 (R frozen)", "", *sv, q, u, Jm[i, j], Jf[i, j])
        add("3e_frozenR_jacobian", prof, r["point_id"], "N4 (R frozen)", "", *sv, "trace", "1/s", trm, trf)
        add("3e_frozenR_jacobian", prof, r["point_id"], "N4 (R frozen)", "", *sv, "det", "1/s^2", detm, detf)
        for n_, (mre, mim), (fre, fim) in zip((1, 2), em, ef):
            add("3e_frozenR_jacobian", prof, r["point_id"], "N4 (R frozen)", "", *sv, f"eig{n_}_re", "1/s", mre, fre)
            add("3e_frozenR_jacobian", prof, r["point_id"], "N4 (R frozen)", "", *sv, f"eig{n_}_im", "1/s", mim, fim)
    # ---- compare, write ---------------------------------------------------------------------------
    S = _SetSummary("TV-U3 (S7-C0 item 3)")
    for row in rows:
        refv = row["ref"]
        refs = mpstr(refv) if not isinstance(refv, int) else str(refv)
        row["ref_str"] = refs
        if row["exact"]:
            ok = int(row["prim"]) == int(refv)
            kind, err = "flag", 0.0 if ok else 1.0
        else:
            ok, kind, err = compare_entry(refs, row["prim"])
            if kind == "nan_flag" and row["quantity"] in ("dVdt_V_per_s", "Id_A"):
                pass  # the domain_ok row of the same point carries the flag and is compared exactly
        row.update(ok=ok, kind=kind, err=err)
        S.add(ok, kind, err, f"{row['item']}:{row['profile']}#{row['point_id']}:{row['law']}{row['rho']}:"
                             f"{row['quantity']}")
    key_cols = ["item", "profile", "point_id", "law", "rho", "Vin_V", "F", "R", "V_V", "quantity", "unit"]
    ref_path = out / "testvec_s07_contact_reference.csv"
    targets = [ref_path] + ([specs_out] if specs_out is not None else [])
    for path in targets:
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(key_cols + ["value_mp50"])
            for row in rows:
                w.writerow([row[c] for c in key_cols] + [row["ref_str"]])
    with open(out / "tv_u3_s07_contact.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(key_cols + ["value_mp50", "primary_float64", "err_kind", "err", "pass"])
        for row in rows:
            w.writerow([row[c] for c in key_cols] + [row["ref_str"], _fmt(row["prim"]), row["kind"],
                                                     _fmt(row["err"]), int(row["ok"])])
    return S.as_dict(n_rows=len(rows), wall_time_s=time.perf_counter() - t0,
                     tolerance=f"rel {REL_TOL}, abs {ABS_TOL_ZERO} at exact zeros, NaN as flag, flags exact",
                     reference="neuron_mpref (mpmath, 50 digits; IV-A rows: mpmath odefun Taylor at 25 digits "
                               "+ closed-form inner phase)",
                     files=[str(p_) for p_ in targets] + [str(out / "tv_u3_s07_contact.csv")],
                     layer_map_check_S7C3_item3=layer_checks,
                     frozenR_jacobian_analytic_vs_mpdiff_maxrel=jac_check,
                     aux_contact_state_t7_dc080=aux["contact_state"],
                     aux_contact_change_tol_div10=aux["change_tol_div10"])


def run_items_456(out: Path, seed: int = 20261031) -> dict:
    """S7-C0 items 4-6: boundary signs, pre-contact identity on 1000 random states, Vth independence."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    laws = [("N4", None), ("N6C", None), ("LEG", None), ("N4L", None), ("N4-JMP", None), ("N6C-JMP", None),
            ("GUARD", None)] + [("N4-FLR", r) for r in (1.0, 0.1, 0.01, 0.001, 1e-4)] + [("N6C-FLR", 0.01)]
    res = dict(seed=seed)
    # ---- item 4 ----------------------------------------------------------------------------------
    item4 = dict(n_checks=0, n_sign_fail=0, n_value_fail=0, max_rel_dev=0.0, cases=[])
    for prof in ("T1", "T7P"):
        p = nm.profile(prof)
        xs = nm.x_star(p)
        for vn, rho in laws:
            v = nm.variant(vn, rho)
            for Vin in (0.1, 0.5, 1.0):
                # 5 states with x in [0, 1] (DC-admissible, S07 R4) for every law, plus 5 with x above 1
                # inside the law's positive domain (x < x* for S4-based laws, x <= 1.05 otherwise).
                xmax_hi = xs if v.resistance == "S4" else 1.05
                pts = []
                for lo, hi in ((0.0, 1.0), (1.0, xmax_hi)):
                    for _ in range(5):
                        x = lo + (hi - lo) * rng.uniform(0.0, 1.0) if hi > lo else lo
                        if v.resistance == "S4" and x >= xs:
                            continue
                        f = rng.uniform(0.0, 1.0)
                        pts.append((f * x, (1 - f) * x))
                for (F, R) in pts:
                    for Vb, expect in ((0.0, Vin / (nm.resistance(F + R, p, v)[0] * p.Cg)), (Vin, -Vin / (p.Rc * p.Cg))):
                        dV = nm.core_eval(Vin, F, R, Vb, p, v)["dVdt_V_per_s"]
                        sign_ok = dV >= 0 if Vb == 0.0 else dV <= 0
                        dev = abs(dV - expect) / abs(expect)
                        item4["n_checks"] += 1
                        item4["n_sign_fail"] += int(not sign_ok)
                        item4["n_value_fail"] += int(dev > ITEM456_REL)
                        item4["max_rel_dev"] = max(item4["max_rel_dev"], dev)
        item4["cases"].append(prof)
    item4["passed"] = item4["n_sign_fail"] == 0 and item4["n_value_fail"] == 0
    item4["rule"] = "dV/dt(V=0) = Vin/(Rd Cg) >= 0 and dV/dt(V=Vin) = -Vin/(Rc Cg) <= 0 (S07 R4), rel 1e-14"
    res["item4_boundary_signs"] = item4
    # ---- item 5 ----------------------------------------------------------------------------------
    pre = [("N4", None), ("N6C", None), ("LEG", None), ("N4L", None), ("N4-JMP", None)] + \
          [("N4-FLR", r) for r in (1.0, 0.1, 0.01, 0.001, 1e-4)]
    item5 = dict(n_states=1000, profiles=["T1", "T7P"], n_bit_identical=0, n_compared=0, max_abs_diff=0.0,
                 max_rel_diff=0.0)
    states = []
    for i in range(1000):
        Vin = rng.uniform(0.0, 1.2)
        x = rng.uniform(0.0, 1.0)
        if i % 10 == 0:
            x = 1.0                                # include the contact surface x = 1 itself
        f = rng.uniform(0.0, 1.0)
        V = rng.uniform(0.0, Vin)
        if i % 10 == 1:
            V = Vin                                # gate boundary V = Vin (E = 0 in every law)
        if i % 10 == 2:
            V = 0.0
        states.append((Vin, f * x, x - f * x, V))
    for prof in ("T1", "T7P"):
        p = nm.profile(prof)
        for (Vin, F, R, V) in states:
            refd = nm.core_eval(Vin, F, R, V, p, nm.variant("N4"))
            ref = np.array([refd["dFdt_per_s"], refd["dRdt_per_s"], refd["dVdt_V_per_s"]])
            for vn, rho in pre[1:]:
                d = nm.core_eval(Vin, F, R, V, p, nm.variant(vn, rho))
                vec = np.array([d["dFdt_per_s"], d["dRdt_per_s"], d["dVdt_V_per_s"]])
                item5["n_compared"] += 1
                item5["n_bit_identical"] += int(np.array_equal(vec, ref))
                ad = float(np.max(np.abs(vec - ref)))
                item5["max_abs_diff"] = max(item5["max_abs_diff"], ad)
                nz = np.abs(ref) > 0
                if nz.any():
                    item5["max_rel_diff"] = max(item5["max_rel_diff"], float(np.max(np.abs(vec - ref)[nz] / np.abs(ref[nz]))))
    item5["passed"] = (item5["n_bit_identical"] == item5["n_compared"]) or (item5["max_rel_diff"] <= ITEM456_REL)
    item5["rule"] = "identical RHS (bit-identical, same arithmetic) for x <= 1, 0 <= V <= Vin (S07 S7-C0 item 5)"
    res["item5_pre_contact_identity"] = item5
    # ---- item 6 ----------------------------------------------------------------------------------
    item6 = dict(rhs_n_compared=0, rhs_n_bit_identical=0)
    for prof in ("T1", "T7P"):
        base = nm.profile(prof)
        for (Vin, F, R, V) in states:
            outs = []
            for vth in (0.0, 0.20, 0.22):
                p = nm.profile(prof, Vth=vth)
                d = nm.core_eval(Vin, F, R, V, p, nm.variant("N4"))
                outs.append((d["dFdt_per_s"], d["dRdt_per_s"], d["dVdt_V_per_s"]))
            item6["rhs_n_compared"] += 2
            item6["rhs_n_bit_identical"] += int(outs[1] == outs[0]) + int(outs[2] == outs[0])
    # trajectory: RT-U2 case (T1 DC 0.8 V to first contact) with observers at each Vth
    trajs = []
    for vth in (0.0, 0.20, 0.22):
        p = nm.profile("T1", Vth=vth)
        r = nm.simulate(p, nm.variant("N4"), nm.Protocol("DC", 0.8), (0, 0, 0), 0.1,
                        observer_jump_events="root_only",          # A07.14 switch inert: N4 stops at contact
                        settings=nm.REFERENCE, observers=nm.Observers(Vth=vth, V_half=nm.v_half(vth, p.K, p.Rl, p.Vdd)[0]))
        trajs.append(r)
    same = all(np.array_equal(trajs[0]["steps"]["t"], t_["steps"]["t"]) and
               np.array_equal(trajs[0]["steps"]["y"], t_["steps"]["y"]) for t_ in trajs[1:])
    item6.update(trajectory_case="T1, N4, DC 0.8 V, IC-0 to first EV-X, Radau reference level, observers active",
                 trajectory_bit_identical=bool(same), n_steps=int(len(trajs[0]["steps"]["t"])),
                 passed=bool(same) and item6["rhs_n_bit_identical"] == item6["rhs_n_compared"],
                 rule="RHS and core trajectory independent of Vth in {0, 0.20, 0.22} V (S07 R6, S7-C0 item 6)")
    res["item6_Vth_independence"] = item6
    res["passed"] = item4["passed"] and item5["passed"] and item6["passed"]
    res["wall_time_s"] = time.perf_counter() - t0
    _write_json(out / "tv_u3_items456.json", res)
    return res


# ---------------------------------------------------------------------------------------------
# entry point used by run_gate.py
# ---------------------------------------------------------------------------------------------

def run(root: Path, out_dir: Path, date: str, argv: list[str]) -> dict:
    root = Path(root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = root / "specs"
    t0 = time.perf_counter()
    result = {}
    result["TV-U1"] = run_tv_u1(specs, out)
    result["TV-U2"] = run_tv_u2(specs, out)
    result["TV-U3"] = run_tv_u3(specs, out, specs / "testvec_s07_contact.csv")
    result["TV-U3-items456"] = run_items_456(out)
    result["reference_transients"] = run_reference_transients(out)
    for k in ("TV-U1", "TV-U2", "TV-U3"):
        result[k]["pass"] = result[k]["passed"]          # key read by run_gate.py
    items = result["TV-U3-items456"]
    result["overall_vectors_pass"] = all(result[k]["passed"] for k in ("TV-U1", "TV-U2", "TV-U3")) and items["passed"]
    rts = result["reference_transients"]
    audit_ok = all(v["audit_violations"] == 0 for k, v in rts.items() if k in ("RT-U1", "RT-U2")) and \
        all(v["audit_violations"] == 0 for v in rts["RT-U3"].values())
    result["reference_transients_audit_clean"] = audit_ok
    result["overall_pass"] = result["overall_vectors_pass"] and audit_ok
    result["summary_keys"] = ("TV-U1", "TV-U2", "TV-U3")      # printed by run_gate.py
    result["wall_time_total_s"] = time.perf_counter() - t0
    _write_json(out / "gate_neu_summary.json", {k: v for k, v in result.items() if k != "summary_keys"})
    _write_metadata(root, out, date, argv, result)
    return result


def _write_metadata(root: Path, out: Path, date: str, argv: list[str], result: dict) -> None:
    import scipy
    import mpmath
    here = Path(__file__).resolve().parent
    code_files = [here / "neuron.py", here / "neuron_mpref.py", here / "gate_neu.py", here / "__init__.py",
                  here.parent / "run_gate.py", here.parent / "tests" / "test_neuron.py"]
    spec_files = [root / "specs" / n for n in ("model_1m1t1r_neuron.md", "newspec_section07.md", "inventory.md",
                                               "decisions.md", "testvec_1m1t1r_neuron.csv",
                                               "testvec_1m1t1r_neuron_readout.csv")]
    meta = dict(
        gate="GATE-NEU (inventory.md 2.7)", lineage="primary (Python)", date=date,
        command_line=" ".join(argv), cwd=os.getcwd(),
        environment=dict(OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                         OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS"),
                         JULIA_NUM_THREADS=os.environ.get("JULIA_NUM_THREADS"),
                         niceness=os.nice(0) if hasattr(os, "nice") else None),
        versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, mpmath=mpmath.__version__,
                      platform=platform.platform()),
        code_sha256={str(f.relative_to(root)): _sha256(f) for f in code_files if f.exists()},
        spec_sha256={str(f.relative_to(root)): _sha256(f) for f in spec_files if f.exists()},
        tolerances_file="verify/neu_tolerances.json",
        tolerances_sha256=_sha256(root / "verify" / "neu_tolerances.json") if (root / "verify" / "neu_tolerances.json").exists() else None,
        outputs=sorted(p.name for p in out.iterdir() if p.is_file()),
        json_note="non-finite floats are written as the strings 'nan', 'inf', '-inf'",
        wall_time_total_s=result["wall_time_total_s"],
        overall_vectors_pass=result["overall_vectors_pass"], overall_pass=result["overall_pass"])
    if (root / "specs" / "testvec_s07_contact.csv").exists():
        meta["generated_vector_file_sha256"] = {"specs/testvec_s07_contact.csv":
                                                _sha256(root / "specs" / "testvec_s07_contact.csv")}
    _write_json(out / "metadata.json", meta)
