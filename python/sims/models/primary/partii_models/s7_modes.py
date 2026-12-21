"""Pre-S7-C3 check of the primary ``simulate()`` modes (hold, floor, JMP) on the S7-C0 states.

Task: "verify the primary simulate() hold/floor/JMP modes on the S7-C0 states before S7-C3"
(Section 7 wave 1, primary). The S7-C0 report (``reports/s7/c0_primary.md``) flagged that the A07
mode logic of ``neuron.simulate`` had never been run. This driver runs it from the S7-C0 states
and checks every mode rule of A07.1.3, A07.1.6 and A07.4 and the JMP map of S07 A.3 / A07.8 on
the integrated output. It is an implementation check: **no run here is a Section 7 result**,
nothing is classified and no claim is drawn (A07.1.8: no post-touch result is cited before
S7-C0 and S7-C3 acceptance 6 pass in both codes).

States (S7-C0, A07.9 and S07 S7-C0 3(c)): M-NEU point 5 (x = 1 exactly in binary64), the T7 0.8 V
contact state of the 3c_JMP rows (x = 1 - 4.45e-13), the 3(f)(iii) states (H = +-1e-6 d), the
3(f)(v) corner (F = 0, R = 1), M-NEU point 12 and its 3(g) variants (V = Vin - 0.01 V, V = Vin),
and M-NEU point 1. The input states of the 3(f)(iii) rows are read from
``data/s7/c0_primary/testvec_s07_contact_A07_rows.csv`` and the 3c_JMP reference values from
``specs/testvec_s07_contact.csv``. Profiles: ``profile_s7("T7P")`` (T7 core, Section 7 readout,
A07.5) and ``profile_s7("T1")``; observers ``observers_s7`` (T7P: 0.20 V primary and the 0.22 V
row, DR-11). Solver: the S07 4.6 reference level (``nm.REFERENCE``).

Checks and limits (declared in this file before the first run; DR-6 values are read from
``verify/s07_tolerances.json``, never edited):

* audit: ``stop_reason == "t_end"`` and zero S07 R4 audit violations.
* hold entry (A07.1.3, S7-C3 acceptance 6 rule 1): every hold entry has ``H > 0``; it is a
  located EV-X root, except an entry at ``t = 0`` from a state with ``x >= 1`` (the restart path,
  flagged, expected only for the exact point-5 and corner states).
* release (A07.1.3, acceptance 6 rule 2): at a located EV-REL root ``|H| <= 1e-6 d`` and
  ``dH/dt < 0``; at an edge ``H <= 0``. After every release the next accepted state is free with
  ``x <= 1``; after every pulse-off edge the mode is not hold.
* hold flow (DR-6): every accepted hold step and every release state match the closed form of
  A07.1.3 to a state difference <= 1e-9 (``dr_6.hold_closed_form_match``); ``abs(F + R - 1)``
  <= 1e-12 (``dr_6.hold_invariant_three_states``; reported, since the primary integrates
  ``(R, V)`` with ``F = 1 - R``); the EV-REL time equals the root of ``H`` along the closed form
  to <= 1e-9 s.
* free steps of K4 and JMP laws: ``x - 1 <= 1e-10`` (only the located root residual may exceed 1).
* floor (A07.4): every floor entry has ``f < 0`` at a located EV-F0 root (or at a restart with
  ``F <= 0``); every floor step has ``F == 0.0`` exactly; ``R`` matches ``R_e exp(-gamma2 (t - t_e))``
  to <= 1e-9 and ``V`` matches an independent integration of S5 at ``Rd_S4(R(t))`` (scipy DOP853,
  rtol 1e-13) to <= 1e-9 V; a root exit has ``|Vin - V| <= 1e-9 V`` and its time equals the
  independent root to <= 1e-9 s; an edge exit has ``f > 0``.
* JMP (S07 A.3, A07.8): the post-map state is bit-identical to ``jmp_map`` at the located EV-X
  state; at the S7-C0 3(c) states the map outputs match the 3c_JMP rows to M-NEU 8 limits
  (rel 1e-10); after the map no EV-X is recorded within 1e-9 s (restart guard) and the next
  accepted states have ``x < 1``.
* observers (A07.5, DR-11): every located observer event has ``|V - level| <= 1e-9 V``; T7P runs
  locate all four levels; the trajectory (accepted steps) is bit-identical with
  ``observers_s7``, with the legacy 0.22 V observers and with no observers (S07 R6, S7-C0 item 6).
* N6F free-mode identity: with ``V < Vin`` throughout (DC from point 1), N4-K4, N6F-K4, N4-JMP
  and N6F-JMP give bit-identical accepted steps (A07.4: the laws differ only for ``V > Vin``).

Changes after the first run (recorded in ``run1_before_floor_fix/`` and in the report):

* The first run failed "every floor step has ``F == 0.0`` exactly" on F1 and F1J: ``simulate()``
  integrated three states in floor mode with ``dF/dt = 0`` and so carried the EV-F0 root residual
  (up to ``-2.3e-14``). ``simulate()`` now integrates ``(R, V)`` with ``F = 0`` in floor mode (A07.4
  "F stays at 0"), recording the dropped residual; this file then also checks that the residual
  is within the R4 audit scale 1e-12.
* The first run failed "zero R4 audit violations" on the four F2 runs. Point 12 has
  ``V0 = 0.21 V`` above its only input 0.2 V, and S07 R4's ``Vmax`` is the largest input applied,
  so the audit flags every step until ``V < Vin + 1e-9 V``. Those runs are now reported as
  "R4 audit flags the IC" when every violation is of that kind and lies before the floor exit;
  any other audit violation still fails. The declared check is reported as not met by
  construction, not as passed.

Changes after A07.14 (27 Nov 2026, before any run of this version; this version has not been run):

* ``simulate()`` now requires ``observer_jump_events`` (A07.14, no default). This driver passes
  ``"jump_crossing"`` (A07.14 (J), DECIDED). The wave-1 run of 26 Nov (``data/s7/modes_precheck/
  primary/``) was made before the switch existed, under the literal S07 4.4 (a JMP map recorded no
  observer event, i.e. ``"root_only"``). To keep that record, this version writes to
  ``data/s7/modes_precheck/primary_a0714/``.
* ``check_observers``: an event with ``at_jump = True`` (A07.14) is not a root, so the root-level
  test ``|V - level| <= 1e-9 V`` does not apply to it. It is checked instead against the A07.14
  rule: its ``level`` is the level of its code, ``V_before`` and ``V_after`` straddle the level in
  its ``direction`` (``V_before < L <= V_after`` upward, ``V_before > L >= V_after`` downward), and
  ``V == V_after``. Counts and spike counts use the union of root-found and jump events (A07.14).

Outputs (``data/s7/modes_precheck/primary_a0714/``; the wave-1 outputs stay in
``data/s7/modes_precheck/primary/``): ``modes_summary.json`` (every check with value, limit and
verdict), ``modes_cases.json`` (per-case events, contact and floor logs), ``SHA256SUMS``.

Run from ``PartII_sims/models/primary``::

    nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 \\
        -B -m partii_models.s7_modes
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import neuron as nm

HERE = Path(__file__).resolve().parent
SIMS = HERE.parents[2]
TOL_PATH = SIMS / "verify" / "s07_tolerances.json"
SPECS_CSV = SIMS / "specs" / "testvec_s07_contact.csv"
C0_ROWS = SIMS / "data" / "s7" / "c0_primary" / "testvec_s07_contact_A07_rows.csv"
OUT = SIMS / "data" / "s7" / "modes_precheck" / "primary_a0714"    # wave-1 record kept in .../primary
OBSERVER_JUMP_EVENTS = "jump_crossing"                              # A07.14 (J), DECIDED 27 Nov 2026

TOL = json.loads(TOL_PATH.read_text())
LIM_HOLD_CF = float(TOL["dr_6"]["hold_closed_form_match"]["value"])        # 1e-9
LIM_HOLD_X = float(TOL["dr_6"]["hold_invariant_three_states"]["value"])    # 1e-12
LIM_VEC_REL = float(TOL["s07_limits"]["m_neu_8_test_vector_limits"]["finite_entries"]["value"])  # 1e-10
# declared here (before the first run)
LIM_REL_H = 1e-6          # |H| <= 1e-6 d at a located EV-REL root
LIM_T = 1e-9              # s, event time vs independent root (EV-REL, floor exit)
LIM_FREE_X = 1e-10        # x - 1 on free K4 / JMP steps (located-root residual)
LIM_FLOOR = 1e-9          # floor R (1) and V (V) vs closed form / independent integration
LIM_FLOOR_EXIT_V = 1e-9   # V
LIM_OBS_V = 1e-9          # V, observer event level
LIM_GUARD_T = 1e-9        # s, no EV-X within this time after a JMP map

P5 = (0.888929036, 0.111070964, 0.00956256516)
S08 = (0.9708164505998306, 0.029183549399724378, 0.006155609485522873)
P12 = (0.0, 0.5, 0.21)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _f3_states() -> dict:
    """3(f)(iii) input states (H = +-1e-6 d) from the S7-C0 A07 rows (repr-exact)."""
    out = {}
    with C0_ROWS.open() as fh:
        for r in csv.DictReader(fh):
            if r["item"] == "3f3_K4":
                key = (r["profile"], "plus" if "H=+1e-6d" in r["point_id"] else "minus")
                out[key] = (float(r["F"]), float(r["R"]), float(r["V_V"]))
    return out


def _jmp_refs() -> dict:
    """3c_JMP reference values (specs/testvec_s07_contact.csv) by (Vin, quantity)."""
    out = {}
    with SPECS_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["item"] == "3c_JMP":
                out.setdefault(float(r["Vin_V"]), {})[r["quantity"]] = dict(
                    value=float(r["value_mp50"]), state=(float(r["F"]), float(r["R"]), float(r["V_V"])))
    return out


def _cases(*, include_grazing_hold=True) -> list[dict]:
    PT_EDGE = nm.Protocol("PT", 0.5, 2e-5, 0.5, 1)          # on [0, 10 us), then 0 V
    PT_FLOOR = nm.Protocol("PT", 0.5, 4e-3, 0.0025, 2)      # on 10 us, off ~4 ms, twice
    C = []
    add = lambda **k: C.append(k)
    # hold (N4-K4)
    add(id="H1_T7P_P5_DC0.5", law="N4-K4", prof="T7P", proto=nm.Protocol("DC", 0.5), y0=P5, t_end=1e-3,
        entry_restart_ok=True, purpose="point 5 (x = 1 exactly): hold from t = 0 (restart path), EV-REL")
    add(id="H2_T7P_S08_DC0.8", law="N4-K4", prof="T7P", proto=nm.Protocol("DC", 0.8), y0=S08, t_end=1e-3,
        purpose="0.8 V contact state (x = 1 - 4.45e-13): located EV-X touch, hold, EV-REL")
    add(id="H3_T7P_P5m_DC0.5", law="N4-K4", prof="T7P", proto=nm.Protocol("DC", 0.5),
        y0=(P5[0] - 1e-12, P5[1], P5[2]), t_end=1e-3,
        purpose="point 5 with F lowered by 1e-12 (x = 1 - 1e-12): located EV-X touch")
    add(id="H4_T1_P5_DC0.5", law="N4-K4", prof="T1", proto=nm.Protocol("DC", 0.5), y0=P5, t_end=1e-3,
        entry_restart_ok=True, purpose="T1 point 5: hold from t = 0, EV-REL")
    add(id="H5_T7P_P5_PTedge", law="N4-K4", prof="T7P", proto=PT_EDGE, y0=P5, t_end=5e-4,
        entry_restart_ok=True, purpose="hold released at the pulse-off edge (10 us), H = -d < 0 (3(f)(ii))")
    if include_grazing_hold:
        f3 = _f3_states()
        add(id="H6_T7P_f3plus", law="N4-K4", prof="T7P", proto=nm.Protocol("DC", 0.5), y0=f3[("T7", "plus")],
            t_end=1e-4, entry_restart_ok=True, purpose="3(f)(iii) H = +1e-6 d: hold at t = 0, EV-REL within ~1e-12 s")
        add(id="H7_T7P_f3minus", law="N4-K4", prof="T7P", proto=nm.Protocol("DC", 0.5), y0=f3[("T7", "minus")],
            t_end=1e-4, purpose="3(f)(iii) H = -1e-6 d: no hold (free right-hand side)")
        add(id="H8_T1_f3plus", law="N4-K4", prof="T1", proto=nm.Protocol("DC", 0.5), y0=f3[("T1", "plus")],
            t_end=1e-4, entry_restart_ok=True, purpose="T1 3(f)(iii) H = +1e-6 d")
        add(id="H9_T1_f3minus", law="N4-K4", prof="T1", proto=nm.Protocol("DC", 0.5), y0=f3[("T1", "minus")],
            t_end=1e-4, purpose="T1 3(f)(iii) H = -1e-6 d")
    add(id="H10_T7P_corner", law="N4-K4", prof="T7P", proto=nm.Protocol("DC", 0.5), y0=(0.0, 1.0, P5[2]),
        t_end=2e-4, entry_restart_ok=True, expect_k4c=True,
        purpose="3(f)(v) corner F = 0, R = 1 (unreachable on declared states): guard (0, 0), EV-K4C record")
    add(id="H11_T7P_P5_PTfloor_N4K4", law="N4-K4", prof="T7P", proto=PT_FLOOR, y0=P5, t_end=8e-3,
        entry_restart_ok=True, purpose="G-field twin of F1: edge release, no floor under G")
    # floor (N6F)
    add(id="F1_T7P_P5_PTfloor_N6FK4", law="N6F-K4", prof="T7P", proto=PT_FLOOR, y0=P5, t_end=8e-3,
        entry_restart_ok=True, purpose="hold, edge release, EV-F0 root -> floor, exit at the next on-edge, floor again")
    add(id="F1J_T7P_P5_PTfloor_N6FJMP", law="N6F-JMP", prof="T7P", proto=PT_FLOOR, y0=P5, t_end=8e-3,
        purpose="JMP at t = 0, then EV-F0 root -> floor, exit at the on-edge, floor again")
    for prof in ("T7P", "T1"):
        for law in ("N6F-K4", "N6F-JMP"):
            add(id=f"F2_{prof}_P12_{law}", law=law, prof=prof, proto=nm.Protocol("DC", 0.2), y0=P12, t_end=2e-3,
                ic_V_above_input=True,
                purpose="point 12 (F = 0, V > Vin, f < 0): floor at t = 0 (restart), exit at the Vin - V root")
    add(id="F3_T7P_P12_V0.19", law="N6F-K4", prof="T7P", proto=nm.Protocol("DC", 0.2), y0=(0.0, 0.5, 0.19),
        t_end=1e-3, purpose="3(g)(ii) f > 0: free, no floor")
    add(id="F4_T7P_P12_VeqVin", law="N6F-K4", prof="T7P", proto=nm.Protocol("DC", 0.2), y0=(0.0, 0.5, 0.2),
        t_end=1e-3, purpose="3(g)(iii) f = 0: mode unchanged (free), F stays >= 0")
    # JMP
    add(id="J1_T7P_S08_N4JMP", law="N4-JMP", prof="T7P", proto=nm.Protocol("DC", 0.8), y0=S08, t_end=1e-3,
        jmp_ref_vin=0.8, purpose="located EV-X -> JMP map at the 3(c) 0.8 V state")
    add(id="J2_T7P_P5_N4JMP", law="N4-JMP", prof="T7P", proto=nm.Protocol("DC", 0.5), y0=P5, t_end=1e-3,
        jmp_ref_vin=0.5, purpose="point 5 (x = 1 exactly): EV-X at t = 0 -> JMP map at the 3(c) 0.5 V state")
    add(id="J3_T7P_P5_N6FJMP", law="N6F-JMP", prof="T7P", proto=nm.Protocol("DC", 0.5), y0=P5, t_end=1e-3,
        jmp_ref_vin=0.5, twin_of="J2_T7P_P5_N4JMP", purpose="N6F-JMP twin of J2 (V < Vin: identical to N4-JMP)")
    # free-mode identity (point 1, IC-0 at 0.5 V; pre-contact only)
    for law in ("N4-K4", "N6F-K4", "N4-JMP", "N6F-JMP"):
        add(id=f"P1_T7P_{law}", law=law, prof="T7P", proto=nm.Protocol("DC", 0.5), y0=(0.0, 0.0, 0.0),
            t_end=1e-3, identity_group="P1", purpose="point 1 / IC-0, free mode only (pre-contact)")
    return C


# ---------------------------------------------------------------------------------------------


def check_hold(res: dict, p, case: dict) -> dict:
    st, sy, sm = res["steps"]["t"], res["steps"]["y"], res["steps"]["mode"]
    con = res["contact"]
    touches = con["touches"]
    releases = con["releases"]
    out = dict(n_touches=len(touches), n_releases=len(releases), n_tangencies=len(con["tangencies"]),
               n_holds=con["n_holds"], total_hold_time_s=con["total_hold_time_s"], t_touch1=con["t_touch1"])
    bad = []
    # entry rule
    for tc in touches:
        at = tc.get("at", "")
        if not (tc["H"] > 0.0):
            bad.append(f"hold entry with H = {tc['H']!r} at t = {tc['t']!r}")
        if at != "root":
            if not (case.get("entry_restart_ok") and tc["t"] == 0.0):
                bad.append(f"hold entry not at a located EV-X root: {at!r} at t = {tc['t']!r}")
    # release rule
    max_rel_H = 0.0
    for rl in releases:
        d = nm.contact_d(rl["F"], rl["R"], p)
        if rl["at"] == "root":
            max_rel_H = max(max_rel_H, abs(rl["H"]) / d)
            if abs(rl["H"]) > LIM_REL_H * d:
                bad.append(f"EV-REL root with |H|/d = {abs(rl['H']) / d:.3e}")
            if not (rl["dHdt_before"] < 0.0):
                bad.append(f"EV-REL root with dH/dt = {rl['dHdt_before']!r} >= 0")
        elif not (rl["H"] <= 0.0):
            bad.append(f"edge release with H = {rl['H']!r} > 0")
    out["max_abs_H_over_d_at_root_release"] = max_rel_H
    # after release: next accepted state free with x <= 1
    for rl in releases:
        j = int(np.searchsorted(st, rl["t"], side="right"))
        if j < len(st):
            x_next = sy[0, j] + sy[1, j]
            if sm[j] != nm.MODE_CODE[nm.MODE_FREE] or x_next > 1.0:
                bad.append(f"after release at {rl['t']!r}: mode {int(sm[j])}, x - 1 = {x_next - 1.0:.3e}")
    # mode before / after pulse-off edges
    for e in con["mode_before_pulse_off_edges"]:
        rel_here = [r for r in releases if r["t"] == e["t"] and r["at"] == "edge"]
        if e["mode_left"] == nm.MODE_HOLD and not rel_here:
            bad.append(f"hold at the pulse-off edge {e['t']!r} not released")
        j = int(np.searchsorted(st, e["t"], side="right"))
        if j < len(st) and sm[j] == nm.MODE_CODE[nm.MODE_HOLD]:
            bad.append(f"hold mode after the pulse-off edge {e['t']!r}")
    out["mode_before_pulse_off_edges"] = con["mode_before_pulse_off_edges"]
    # hold flow vs closed form
    rel_times = sorted(r["t"] for r in releases)
    max_cf, max_rel_state, max_trel = 0.0, 0.0, 0.0
    seg_rows = []
    for tc in sorted(touches, key=lambda e: e["t"]):
        t0 = tc["t"]
        t1 = next((t for t in rel_times if t > t0), res["t_final"])
        Vin = tc["Vin"]
        R_c, V_c = tc["R"], tc["V"]
        # A07.1.3: the closed form holds for R_c < 1 (then F > 0 throughout). At F_c = 1 - R_c <= 0
        # (the 3(f)(v) corner) Kim's guard freezes (F, R) = (1 - R_c, R_c) exactly, and only the V
        # part of the closed form applies (dV/dt depends on V alone in hold).
        guard = not (1.0 - R_c > 0.0)

        def cf_state(tau):
            cf = nm.hold_closed_form(tau, R_c, V_c, Vin, p)
            if guard:
                return 1.0 - R_c, R_c, cf["V"]
            return cf["F"], cf["R"], cf["V"]

        m = (st >= t0) & (st <= t1) & (sm == nm.MODE_CODE[nm.MODE_HOLD])
        dmax = 0.0
        for tt, F_, R_, V_ in zip(st[m], sy[0, m], sy[1, m], sy[2, m]):
            Fc, Rc_, Vc_ = cf_state(tt - t0)
            dmax = max(dmax, abs(F_ - Fc), abs(R_ - Rc_), abs(V_ - Vc_))
        max_cf = max(max_cf, dmax)
        row = dict(t_entry=t0, t_exit=t1, n_steps=int(m.sum()), max_state_diff_vs_closed_form=dmax,
                   entry_at=tc.get("at"), Vin=Vin, guard_segment=guard)
        rl = next((r for r in releases if r["t"] == t1), None)
        if rl is not None:
            Fc, Rc_, Vc_ = cf_state(t1 - t0)
            ds = max(abs(rl["F"] - Fc), abs(rl["R"] - Rc_), abs(rl["V"] - Vc_))
            max_rel_state = max(max_rel_state, ds)
            row.update(release_at=rl["at"], release_state_diff_vs_closed_form=ds)
            if rl["at"] == "root":
                Hcf = lambda tau: nm.contact_H(*cf_state(tau), Vin, p)
                lo, hi = 0.0, (t1 - t0) * 2.0 + 1e-12
                if Hcf(lo) > 0.0 and Hcf(hi) < 0.0:
                    tau_r = brentq(Hcf, lo, hi, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
                    dt = abs((t0 + tau_r) - t1)
                    row.update(release_time_closed_form=t0 + tau_r, release_time_diff_s=dt)
                    max_trel = max(max_trel, dt)
                else:
                    bad.append(f"closed-form H has no bracketed root for the hold at {t0!r}")
        seg_rows.append(row)
    out.update(hold_segments=seg_rows, max_hold_step_diff_vs_closed_form=max_cf,
               max_release_state_diff_vs_closed_form=max_rel_state, max_release_time_diff_s=max_trel,
               hold_audit=con["hold_audit"], k4c=con["k4c"])
    if max_cf > LIM_HOLD_CF:
        bad.append(f"hold step vs closed form {max_cf:.3e} > {LIM_HOLD_CF}")
    if max_rel_state > LIM_HOLD_CF:
        bad.append(f"release state vs closed form {max_rel_state:.3e} > {LIM_HOLD_CF}")
    if max_trel > LIM_T:
        bad.append(f"EV-REL time vs closed-form root {max_trel:.3e} s > {LIM_T}")
    if con["hold_audit"]["max_abs_x_minus_1"] > LIM_HOLD_X:
        bad.append(f"hold |x - 1| {con['hold_audit']['max_abs_x_minus_1']:.3e} > {LIM_HOLD_X}")
    if case.get("expect_k4c") and con["k4c"]["n_steps"] == 0:
        bad.append("expected an EV-K4C record (F <= 1e-12 in hold), none recorded")
    if not case.get("expect_k4c") and con["k4c"]["n_steps"] > 0:
        bad.append("unexpected EV-K4C record")
    out["failures"] = bad
    return out


def _vin_at(proto: nm.Protocol, t: float, t_end: float) -> float:
    for (a, b, vin, *_r) in proto.segments(t_end):
        if a <= t < b:
            return vin
    return proto.segments(t_end)[-1][2]


def check_floor(res: dict, p, v, case: dict) -> dict:
    st, sy, sm = res["steps"]["t"], res["steps"]["y"], res["steps"]["mode"]
    fl = res.get("floor", dict(entries=[], exits=[], total_floor_time_s=0.0))
    bad = []
    for en in fl["entries"]:
        if not (en["f"] < 0.0):
            bad.append(f"floor entry with f = {en['f']!r}")
        # added after the first run (see the report): the dropped EV-F0 root residual stays within
        # the S07 R4 audit scale 1e-12
        if abs(en.get("F_residual_dropped", 0.0)) > 1e-12:
            bad.append(f"floor entry F residual {en.get('F_residual_dropped')!r} beyond 1e-12")
        if en["at"] not in ("root", "restart"):
            bad.append(f"floor entry at {en['at']!r}")
        if en["at"] == "restart" and not (en["F"] <= 0.0):
            bad.append("restart floor entry with F > 0")
    exits = sorted(fl["exits"], key=lambda e: e["t"])
    segs = []
    max_R, max_V, max_texit, nonzero_F = 0.0, 0.0, 0.0, 0
    proto_edges = [a for (a, *_r) in case["proto"].segments(case["t_end"])]
    for en in sorted(fl["entries"], key=lambda e: e["t"]):
        t0 = en["t"]
        ex = next((e for e in exits if e["t"] >= t0), None)
        t1 = ex["t"] if ex is not None else res["t_final"]
        m = (st >= t0) & (st <= t1) & (sm == nm.MODE_CODE[nm.MODE_FLOOR])
        nonzero_F += int(np.count_nonzero(sy[0, m] != 0.0))
        R_e, V_e = en["R"], en["V"]
        Rcf = lambda tt: R_e * math.exp(-p.gamma2 * (tt - t0))
        # independent integration of S5 in floor mode, piecewise in Vin (edges inside the segment)
        knots = [t0] + [b for b in proto_edges if t0 < b < t1] + [t1]
        Vfun = []
        Vcur = V_e
        for a, b in zip(knots[:-1], knots[1:]):
            vin = _vin_at(case["proto"], 0.5 * (a + b), case["t_end"])
            rhs = lambda tt, y, vin=vin: [(vin - y[0]) / (nm.rd_s4(Rcf(tt), p) * p.Cg) - y[0] / (p.Rc * p.Cg)]
            if b > a:
                s = solve_ivp(rhs, (a, b), [Vcur], method="DOP853", rtol=1e-13, atol=1e-16, dense_output=True)
                Vfun.append((a, b, s.sol, vin))
                Vcur = float(s.y[0, -1])
        dR = dV = 0.0
        for tt, R_, V_ in zip(st[m], sy[1, m], sy[2, m]):
            dR = max(dR, abs(R_ - Rcf(tt)))
            for (a, b, sol, vin) in Vfun:
                if a <= tt <= b:
                    dV = max(dV, abs(V_ - float(sol(tt)[0])))
                    break
        max_R, max_V = max(max_R, dR), max(max_V, dV)
        row = dict(t_entry=t0, entry_at=en["at"], t_exit=t1, n_steps=int(m.sum()),
                   max_R_diff=dR, max_V_diff=dV)
        if ex is not None:
            row.update(exit_at=ex["at"], exit_f=ex["f"])
            if ex["at"].startswith("root"):
                gap = abs(ex["Vin"] - ex["V"])
                row["exit_abs_Vin_minus_V"] = gap
                if gap > LIM_FLOOR_EXIT_V:
                    bad.append(f"floor exit with |Vin - V| = {gap:.3e}")
                # independent exit time: root of Vin - V on the independent solution
                for (a, b, sol, vin) in Vfun:
                    g = lambda tt: vin - float(sol(tt)[0])
                    if g(a) < 0.0 <= g(b):
                        te = brentq(g, a, b, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
                        row["exit_time_independent"] = te
                        row["exit_time_diff_s"] = abs(te - ex["t"])
                        max_texit = max(max_texit, abs(te - ex["t"]))
                        break
            else:
                if not (ex["f"] > 0.0):
                    bad.append(f"edge floor exit with f = {ex['f']!r}")
        segs.append(row)
    if nonzero_F:
        bad.append(f"{nonzero_F} floor steps with F != 0")
    if max_R > LIM_FLOOR:
        bad.append(f"floor R vs closed form {max_R:.3e}")
    if max_V > LIM_FLOOR:
        bad.append(f"floor V vs independent integration {max_V:.3e}")
    if max_texit > LIM_T:
        bad.append(f"floor exit time {max_texit:.3e} s")
    return dict(n_entries=len(fl["entries"]), n_exits=len(exits), total_floor_time_s=fl["total_floor_time_s"],
                floor_segments=segs, max_R_diff=max_R, max_V_diff=max_V, max_exit_time_diff_s=max_texit,
                n_floor_steps_F_nonzero=nonzero_F, failures=bad)


def check_jmp(res: dict, p, case: dict, refs: dict) -> dict:
    ev = res["events"]
    st, sy = res["steps"]["t"], res["steps"]["y"]
    bad, rows = [], []
    for i, e in enumerate(ev):
        if e["code"] != "EV-JMP":
            continue
        xr = next(x for x in reversed(ev[:i]) if x["code"] == "EV-X" and x["t"] == e["t"])
        jm = nm.jmp_map(xr["F"], xr["R"], xr["V"], e["Vin"], p)
        same = (jm["F_plus"] == e["F"] and jm["R_plus"] == e["R"] and jm["V_plus"] == e["V"])
        if not same:
            bad.append(f"post-map state at {e['t']!r} differs from jmp_map at the located state")
        row = dict(t=e["t"], Vin=e["Vin"], located_state=[xr["F"], xr["R"], xr["V"]],
                   x_minus_1_located=xr["F"] + xr["R"] - 1.0, post_map_state=[e["F"], e["R"], e["V"]],
                   post_map_bit_identical_to_jmp_map=same, z=jm["z"], Lambda=jm["Lambda"],
                   u_plus=jm["u_plus"], w_method=jm["w_method"], edge_within_1us=e.get("edge_within_1us"))
        # outer flow: dx/dt at the post-map state (free RHS) must be negative (S07 A.3)
        dF, dR, dV, Rd = nm.mode_rhs(e["Vin"], e["F"], e["R"], e["V"], p, nm.variant(case["law"]))
        row["dxdt_after_map"] = dF + dR
        if not (dF + dR < 0.0):
            bad.append(f"dx/dt after the map = {dF + dR!r} >= 0")
        nxt = [x for x in ev[i + 1:] if x["code"] == "EV-X"]       # events after the map, in order
        row["next_EV_X_t"] = nxt[0]["t"] if nxt else None
        if nxt and nxt[0]["t"] - e["t"] <= LIM_GUARD_T:
            bad.append(f"EV-X {nxt[0]['t'] - e['t']:.3e} s after the map (restart guard)")
        j = int(np.searchsorted(st, e["t"], side="right"))
        xs = sy[0, j:j + 20] + sy[1, j:j + 20]
        row["max_x_minus_1_next_20_steps"] = float((xs - 1.0).max()) if xs.size else None
        if xs.size and (xs >= 1.0).any():
            bad.append("x >= 1 on the accepted steps right after the map")
        rows.append(row)
    # 3(c) vector comparison at the first map of the run
    vin_ref = case.get("jmp_ref_vin")
    vec = None
    if vin_ref is not None and rows:
        ref = refs[vin_ref]
        r0 = rows[0]
        loc = r0["located_state"]
        st_ref = ref["u_plus"]["state"]
        jm = nm.jmp_map(*loc, vin_ref, p)
        cmp = {}
        for q in ("z", "Lambda", "a", "w", "u_plus", "V_plus", "F_plus", "R_plus", "d", "u0"):
            rv = ref[q]["value"]
            pv = jm[q]
            rel = abs(pv - rv) / abs(rv) if rv != 0.0 else abs(pv - rv)
            cmp[q] = dict(ref=rv, primary_at_located_state=pv, rel=rel, pass_=rel <= LIM_VEC_REL)
            if rel > LIM_VEC_REL:
                bad.append(f"3c_JMP {q}: rel {rel:.3e} > {LIM_VEC_REL}")
        vec = dict(ref_state=st_ref, located_state=loc,
                   located_minus_ref=[a - b for a, b in zip(loc, st_ref)], quantities=cmp)
    if case["law"].endswith("JMP") and case.get("jmp_ref_vin") is not None and not rows:
        bad.append("no JMP map applied")
    return dict(n_maps=len(rows), maps=rows, vector_check=vec, failures=bad)


def check_observers(res: dict, obs: nm.Observers | None, prof: str) -> dict:
    if obs is None:
        return dict(failures=[])
    bad = []
    levels = dict(obs.levels())
    n_by = {}
    n_jump_by = {}
    first_up = {}
    maxdev = 0.0
    for e in res["events"]:
        if e["code"] in levels:
            lev = levels[e["code"]]
            if e.get("at_jump"):
                # A07.14 jump event: not a root; check it against the A07.14 rule instead
                n_jump_by[e["code"]] = n_jump_by.get(e["code"], 0) + 1
                vb, va = e["V_before"], e["V_after"]
                rule_ok = (vb < lev <= va) if e["direction"] > 0 else (vb > lev >= va)
                if not (e["level"] == lev and rule_ok and e["V"] == va and e["direction"] in (1, -1)):
                    bad.append(f"at_jump event {e['code']} at t = {e['t']!r} breaks the A07.14 rule "
                               f"(V_before {vb!r}, V_after {va!r}, level {lev!r}, direction {e['direction']})")
            else:
                dev = abs(e["V"] - lev)
                maxdev = max(maxdev, dev)
            n_by[e["code"]] = n_by.get(e["code"], 0) + 1           # union of root-found and jump events
            if e["direction"] > 0 and e["code"] not in first_up:
                first_up[e["code"]] = e["t"]
    if maxdev > LIM_OBS_V:
        bad.append(f"observer event level deviation {maxdev:.3e} V")
    spikes = {c: len(nm.spike_times(res["events"], c, c)) for c in levels if not c.startswith("EV-OUT-h")}
    return dict(levels=obs.as_dict()["levels"], n_events_by_code=n_by, n_at_jump_events_by_code=n_jump_by,
                first_upward=first_up, max_abs_V_minus_level_root_found=maxdev, spike_counts_h0=spikes,
                failures=bad)


def _steps_equal(a: dict, b: dict) -> bool:
    sa, sb = a["steps"], b["steps"]
    return (sa["t"].shape == sb["t"].shape and np.array_equal(sa["t"], sb["t"])
            and np.array_equal(sa["y"], sb["y"]) and np.array_equal(sa["mode"], sb["mode"]))


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return o


def main() -> int:
    t_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = _jmp_refs()
    cases = _cases()
    results, per_case, store = {}, [], {}
    for c in cases:
        p = nm.profile_s7(c["prof"])
        v = nm.variant(c["law"])
        obs = nm.observers_s7(p)
        res = nm.simulate(p, v, c["proto"], c["y0"], c["t_end"], observer_jump_events=OBSERVER_JUMP_EVENTS,
                          settings=nm.REFERENCE, observers=obs, stop_at_contact=False, wall_cap_s=600.0)
        results[c["id"]] = res
        fails, audit_flags = [], []
        st, sy, sm = res["steps"]["t"], res["steps"]["y"], res["steps"]["mode"]
        if res["stop_reason"] != "t_end":
            fails.append(f"stop_reason {res['stop_reason']}")
        if res["audit"]["n_violations"] != 0:
            msg = f"R4 audit violations {res['audit']['n_violations']}"
            # Point 12 has V0 = 0.21 V above its only input 0.2 V, and S07 R4's Vmax is the largest
            # input applied, so the audit flags every accepted step until V < Vin + 1e-9 V. That is
            # the audit working as written on an IC outside S07 4.2 (a constructed S7-C0 state).
            # Classified after the first run (see the report); the flag is kept and reported.
            a = res["audit"]
            over = (sy[2, 1:] > 0.2 + nm.AUDIT_V_MARGIN)       # the audit covers accepted steps (j >= 1)
            only_v_over = (a["min_F"] >= -nm.AUDIT_FR_MARGIN and a["min_R"] >= -nm.AUDIT_FR_MARGIN
                           and a["min_V"] >= -nm.AUDIT_V_MARGIN and a["min_Rd"] > 0.0)
            t_last_over = float(st[1:][over].max()) if over.any() else None
            exits = res.get("floor", {}).get("exits", [])
            t_exit = exits[0]["t"] if exits else None
            explained = (c.get("ic_V_above_input") and only_v_over and int(over.sum()) == a["n_violations"]
                         and t_exit is not None and t_last_over is not None and t_last_over < t_exit)
            if explained:
                audit_flags.append(msg + f": every one is V > Vmax + 1e-9 V from the constructed IC "
                                         f"(V0 = {c['y0'][2]} V > Vin = 0.2 V), last at t = {t_last_over!r} "
                                         f"before the floor exit at {t_exit!r}")
            else:
                fails.append(msg)
        free = sm == nm.MODE_CODE[nm.MODE_FREE]
        max_free_x = float((sy[0, free] + sy[1, free] - 1.0).max()) if free.any() else None
        if v.contact in ("K4", "JMP") and max_free_x is not None and max_free_x > LIM_FREE_X:
            fails.append(f"free step with x - 1 = {max_free_x:.3e}")
        row = dict(id=c["id"], law=c["law"], profile=c["prof"], protocol=c["proto"].describe(),
                   y0=list(c["y0"]), t_end=c["t_end"], purpose=c["purpose"], stop_reason=res["stop_reason"],
                   wall_time_s=res["wall_time_s"], n_accepted_steps=res["stats"]["n_accepted_steps"],
                   n_restarts=res["stats"]["n_restarts"], n_retries=res["stats"]["n_retries"],
                   n_domain_nan_rhs=res["stats"]["n_domain_nan_rhs"], mode_final=res["mode_final"],
                   y_final=res["y_final"], audit=res["audit"], max_x_minus_1_free_steps=max_free_x,
                   modes_visited=sorted({int(m) for m in sm}))
        if v.contact == "K4":
            row["hold"] = check_hold(res, p, c)
            fails += row["hold"]["failures"]
        if v.floor:
            row["floor"] = check_floor(res, p, v, c)
            fails += row["floor"]["failures"]
            if res["audit"]["min_F"] < -1e-12:
                fails.append(f"min F {res['audit']['min_F']!r}")
        if v.contact == "JMP":
            row["jmp"] = check_jmp(res, p, c, refs)
            fails += row["jmp"]["failures"]
        row["observers"] = check_observers(res, obs, c["prof"])
        fails += row["observers"]["failures"]
        if c["prof"] == "T7P":
            need = {"EV-BIN", "EV-OUT", "EV-BIN-Vth0.22", "EV-OUT-Vth0.22"}
            row["observers"]["all_four_levels_armed"] = need <= set(dict(obs.levels()))
            if not row["observers"]["all_four_levels_armed"]:
                fails.append("T7P run without all four observer levels")
        row["failures"] = fails
        row["r4_audit_flags_ic"] = audit_flags
        row["verdict"] = ("PASS" if not audit_flags else "PASS (mode checks; R4 audit flags the IC)") \
            if not fails else "FAIL"
        per_case.append(row)
        store[c["id"]] = dict(events=res["events"], contact=res["contact"], floor=res.get("floor"),
                              strobes=res["strobes"])
        print(f"{row['verdict']}  {c['id']:32s} steps {row['n_accepted_steps']:6d}  holds "
              f"{res['contact']['n_holds']:3d}  floor {len(res.get('floor', {}).get('entries', [])):2d}  "
              f"wall {res['wall_time_s']:.2f} s  {'; '.join(fails)[:200]}")

    # cross-case checks -----------------------------------------------------------------------
    cross = []
    # observer bit-identity (S07 R6, S7-C0 item 6): H1 and J2 with legacy 0.22 V observers and none
    for cid in ("H1_T7P_P5_DC0.5", "J2_T7P_P5_N4JMP", "F1_T7P_P5_PTfloor_N6FK4"):
        c = next(x for x in cases if x["id"] == cid)
        p = nm.profile_s7(c["prof"])
        v = nm.variant(c["law"])
        legacy = nm.observers_for(nm.profile("T7P"))
        r_leg = nm.simulate(p, v, c["proto"], c["y0"], c["t_end"], observer_jump_events=OBSERVER_JUMP_EVENTS,
                            settings=nm.REFERENCE, observers=legacy, stop_at_contact=False, wall_cap_s=600.0)
        r_none = nm.simulate(p, v, c["proto"], c["y0"], c["t_end"], observer_jump_events=OBSERVER_JUMP_EVENTS,
                             settings=nm.REFERENCE, observers=None, stop_at_contact=False, wall_cap_s=600.0)
        nonobs = lambda r: [(e["code"], e["t"]) for e in r["events"]
                            if not (e["code"].startswith("EV-BIN") or e["code"].startswith("EV-OUT"))]
        ok = (_steps_equal(results[cid], r_leg) and _steps_equal(results[cid], r_none)
              and nonobs(results[cid]) == nonobs(r_leg) == nonobs(r_none))
        cross.append(dict(check=f"observer independence of the trajectory ({cid}): observers_s7 vs "
                                f"legacy 0.22 V vs none", bit_identical=ok, verdict="PASS" if ok else "FAIL"))
    # free-mode identity (A07.4: the N6F laws differ only for V > Vin)
    grp = [r for r in per_case if r["id"].startswith("P1_")]
    base = results[grp[0]["id"]]
    ok = all(_steps_equal(base, results[r["id"]]) for r in grp[1:])
    cross.append(dict(check="free-mode identity, point 1 DC 0.5 V for 1 ms: N4-K4 = N6F-K4 = N4-JMP = N6F-JMP "
                            "(accepted steps bit-identical)", laws=[r["law"] for r in grp], bit_identical=ok,
                      verdict="PASS" if ok else "FAIL"))
    # J3 twin of J2
    ok = _steps_equal(results["J2_T7P_P5_N4JMP"], results["J3_T7P_P5_N6FJMP"])
    cross.append(dict(check="N6F-JMP twin of N4-JMP at point 5 DC 0.5 V (V < Vin throughout)",
                      bit_identical=ok, verdict="PASS" if ok else "FAIL"))

    n_fail = sum(r["verdict"] == "FAIL" for r in per_case) + sum(c["verdict"] == "FAIL" for c in cross)
    n_flag = sum(bool(r["r4_audit_flags_ic"]) for r in per_case)
    summary = dict(
        task="pre-S7-C3 verification of the primary simulate() hold / floor / JMP modes on the S7-C0 states",
        status_note="implementation check only; no run is a Section 7 result and nothing is cited (A07.1.8)",
        date=time.strftime("%Y-%m-%d"),          # run date (the wave-1 record of 26 Nov is in .../primary)
        observer_jump_events=OBSERVER_JUMP_EVENTS,
        settings=nm.REFERENCE.as_dict(),
        limits=dict(hold_closed_form=LIM_HOLD_CF, hold_abs_x_minus_1=LIM_HOLD_X, rel_H_at_EV_REL=LIM_REL_H,
                    event_time_vs_independent_root_s=LIM_T, free_x_minus_1=LIM_FREE_X, floor_state=LIM_FLOOR,
                    floor_exit_abs_Vin_minus_V=LIM_FLOOR_EXIT_V, observer_level_V=LIM_OBS_V,
                    jmp_restart_guard_s=LIM_GUARD_T, jmp_vector_rel=LIM_VEC_REL,
                    sources=dict(dr_6="verify/s07_tolerances.json dr_6", m_neu_8="s07_limits",
                                 others="declared in s7_modes.py before the first run")),
        cases=per_case, cross_checks=cross,
        verdict=("PASS" if n_fail == 0 else f"FAIL ({n_fail})")
        + (f"; {n_flag} case(s) with R4 audit flags on the constructed point-12 IC (declared audit check "
           f"not met by construction, see r4_audit_flags_ic)" if n_flag else ""),
        inputs=dict(tolerances_sha256=_sha(TOL_PATH), specs_testvec_s07_contact_sha256=_sha(SPECS_CSV),
                    c0_primary_rows_sha256=_sha(C0_ROWS)),
        code=dict(s7_modes_py=_sha(Path(__file__)), neuron_py=_sha(HERE / "neuron.py")),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                         platform=platform.platform()),
        wall_time_s=time.perf_counter() - t_all,
    )
    (OUT / "modes_summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    (OUT / "modes_cases.json").write_text(json.dumps(_jsonable(store), indent=0))
    files = [OUT / "modes_summary.json", OUT / "modes_cases.json"]
    (OUT / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.name}\n" for f in files))
    for c in cross:
        print(f"{c['verdict']}  {c['check']}")
    print(f"overall {summary['verdict']}  wall {summary['wall_time_s']:.1f} s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
