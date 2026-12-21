"""A07.15: S7-C3 acceptance 3, timing part, in the primary (Python) lineage. Pure functions only.

Normative text: ``verify/amendments/A07_15_c3_acceptance3.md`` (Text block; DECIDED, Vasilis
28 Nov 2026, "I agree but everything must be tested"), with ``A07_14_jmp_observer_events.md``
(A07.14 (J) "jump_crossing") and ``specs/newspec_section07.md`` (S07 S7-C3, acceptance 3).

This module integrates nothing. It holds:

* the seeded start state of A07.15 item 2 (:func:`seeded_start_state`);
* the seeded-run stop rule of A07.15 item 2 (:func:`seeded_stop`, :func:`cut_record`);
* the comparator of A07.15 item 1 (:func:`compare_first_postcontact`), with the
  NOT APPLICABLE path;
* the unchanged layer-map part of acceptance 3 (:func:`layer_map_check`, S07: ``u_+`` against the
  IV-A exit).

The integration of a seeded run is :func:`partii_models.s7_c3.run_seeded_outer`.

Comparand readings follow A07.15 and A07.16.

R1. **Comparands.** "The first EV-OUT event" is the first event record whose code is exactly
    ``"EV-OUT"`` (the primary EV-OUT, ``h = 0``, ``Vth = 0.20 V``), in either direction; the same
    for ``"EV-BIN"``. A07.14 calls both the upward and the downward record an "event". The ``h``
    re-arm codes (``EV-OUT-h5mV``, ``EV-OUT-h20mV``) and the T7P 0.22 V sensitivity codes
    (``EV-OUT-Vth0.22``, ``EV-BIN-Vth0.22``) are other codes and are never comparands of the
    clause. :data:`ACC3_SENSITIVITY_CODES` can be passed for a diagnostic row only. The direction
    of each comparand is returned beside its time.
R2. **Strictly after the contact.** Only records with ``t > t_c`` count (A07.15 item 1). Every
    record with ``at_jump = True`` is excluded from the comparands, on both sides (A07.15 item 1;
    the task text: "excluding at_jump records"). The at-jump records of the contact itself are
    stamped at ``t_c`` and so are excluded twice over; at-jump records of a later map are excluded
    too. They stay in every event count (this module counts nothing).
R3. **The JMP side** is its first comparand after ``t_c`` anywhere in the JMP run, up to that
    run's end. It is not cut at the JMP run's next contact (that would be a looser check: a
    seeded comparand found before its own stop would then never be compared with a later JMP
    one). Whether it lies after the JMP run's next contact is reported as a flag.
R4. **Found before the stop** means ``t_c < t <= t_stop``: a comparand stamped at the stop time
    counts as found. If the later comparand and the next touch fall at the same time, the stop
    reason is "both comparands found".
R5. **Stop.** The seeded integration has terminal stops at its next upward EV-X, the step
    bracketing both comparands, or the case horizon. The precise A07.15 stop
    ``t_stop = min(t of the later comparand, t of the next touch, horizon)`` is applied to the
    record afterwards (:func:`cut_record`): every event, accepted step and grid point after
    ``t_stop`` is dropped and never used. Root-finding uses the accepted step that brackets
    the final comparand. Any other integrator end (budget, domain exit, solver failure, restart limit)
    is a stop of its own, reported as "integrator stop: <reason>".
R6. **Contact verdict.** Per code: PASS if directions agree and ``|dt| <= limit``, FAIL otherwise, NOT APPLICABLE if a
    comparand is missing (with the reason). Per contact: NOT APPLICABLE if either code is NOT
    APPLICABLE (A07.15 item 2), else FAIL if either fails, else PASS. When one code is NOT
    APPLICABLE and the other has a measured ``|dt|`` above the limit, the flag
    ``na_with_measured_fail`` is set and the measured value is reported (never hidden).
R7. **Limit.** ``|dt| <= 1 us`` read from ``verify/s07_tolerances.json``
    (``s07_limits.acceptance.S7-C3.acc_3_layer_map.first_postcontact_event_times``), applied with
    ``<=``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .s7_contacts import ev_x_contact_list

#: The two comparand codes of the clause (R1).
ACC3_CODES = ("EV-OUT", "EV-BIN")
#: T7P 0.22 V sensitivity codes: a diagnostic row only, never the clause (R1).
ACC3_SENSITIVITY_CODES = ("EV-OUT-Vth0.22", "EV-BIN-Vth0.22")
#: Laws with a JMP map whose contacts are compared (A07.15 item 2: N4-JMP, or N6F-JMP for the
#: F1-type cases). N6C-JMP is not named by A07.15.
SEEDED_LAWS = ("N4-JMP", "N6F-JMP")

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NA = "NOT APPLICABLE"

STOP_BOTH = "both comparands found"
STOP_TOUCH = "next EV-X touch"
STOP_HORIZON = "end of the case horizon"
STOP_INTEGRATOR = "integrator stop"
#: ``neuron.simulate`` stop reason when ``stop_at_contact`` ends the run at an upward EV-X.
SIM_STOP_CONTACT = "contact (first upward EV-X)"

_SIMS = Path(__file__).resolve().parents[3]
TOL_PATH = _SIMS / "verify" / "s07_tolerances.json"


def _acc3_block(path: Path | None = None) -> dict:
    d = json.loads(Path(path or TOL_PATH).read_text(encoding="utf-8"))
    return d["s07_limits"]["acceptance"]["S7-C3"]["acc_3_layer_map"]


def acc3_limit_s(path: Path | None = None) -> float:
    """The frozen timing limit of acceptance 3 [s] (R7): 1e-6, kind ``abs``, unit ``s``."""
    blk = _acc3_block(path)["first_postcontact_event_times"]
    if blk["kind"] != "abs" or blk["unit"] != "s":
        raise ValueError(f"unexpected acceptance-3 timing block in {path or TOL_PATH}: {blk}")
    return float(blk["value"])


def layer_map_limits(path: Path | None = None) -> dict:
    """The frozen layer-map limits of acceptance 3 (S07, unchanged by A07.15): ``Lambda_min``,
    ``rel``, ``abs_fallback_V`` and ``fallback_below_V``."""
    blk = _acc3_block(path)
    um = blk["u_plus_vs_iva_exit"]
    return dict(Lambda_min=float(blk["Lambda_min"]), rel=float(um["value"]),
                abs_fallback_V=float(um["fallback"]["value"]),
                fallback_below_V=float(um["u_plus_fallback_threshold_V"]))


# --- A07.15 item 2: the seeded start ------------------------------------------------------------

def seeded_start_state(R_c: float, Vin: float, u_exit: float) -> tuple[float, float, float]:
    """IV-A exit state at the contact (A07.15 item 2): ``x = 1``, ``V = Vin - u_exit`` and ``R``
    as at the contact (frozen ``(F, R)`` in the layer), so ``(F, R, V) = (1 - R_c, R_c,
    Vin - u_exit)``. These are the ``F+`` and ``R+`` of the JMP map (S07 A.3), so the seeded start
    differs from the JMP run's post-map state in ``V`` only. ``u_exit`` [V] must be finite and
    positive (``u = Vin - V > 0`` throughout the layer, S07 A.3)."""
    R_c, Vin, u_exit = float(R_c), float(Vin), float(u_exit)
    if not (math.isfinite(u_exit) and u_exit > 0.0):
        raise ValueError(f"u_exit must be finite and > 0 V, got {u_exit!r}")
    if not (math.isfinite(R_c) and math.isfinite(Vin)):
        raise ValueError(f"non-finite contact state: R_c={R_c!r}, Vin={Vin!r}")
    return (1.0 - R_c, R_c, Vin - u_exit)


# --- event selection ----------------------------------------------------------------------------

def is_comparand(ev: dict, code: str, t_c: float, t_max: float | None = None) -> bool:
    """True if ``ev`` can be a comparand of ``code`` for the contact at ``t_c`` (R1, R2, R4):
    code exactly ``code``, not ``at_jump``, ``t > t_c`` and (if given) ``t <= t_max``."""
    if ev.get("code") != code or ev.get("at_jump", False):
        return False
    t = float(ev["t"])
    return t > t_c and (t_max is None or t <= t_max)


def first_postcontact_event(events: list[dict], code: str, t_c: float,
                            t_max: float | None = None) -> tuple[int, dict] | None:
    """``(index, record)`` of the first comparand of ``code`` after ``t_c`` (smallest ``t``; on a
    tie, the earlier list position), or ``None``."""
    best = None
    for i, ev in enumerate(events):
        if is_comparand(ev, code, t_c, t_max) and (best is None or float(ev["t"]) < float(best[1]["t"])):
            best = (i, ev)
    return best


def next_touch(events: list[dict], t_c: float, *, law=None, rho=None) -> tuple[int, dict] | None:
    """Winner index and record of the first canonical upward contact after t_c."""
    contacts = ev_x_contact_list(events, law, rho)["contacts"]
    return next(((c["src_index"], c["record"]) for c in contacts if c["direction"] > 0 and c["t"] > t_c),
                None)


def acceptance4_events(events: list[dict]) -> list[dict]:
    """First five primary observer records in time order, including crossings at maps."""
    return sorted((e for e in events if e["code"] in ACC3_CODES), key=lambda e: e["t"])[:5]


# --- A07.15 item 2: the stop of the seeded run --------------------------------------------------

def seeded_stop(events: list[dict], t_c: float, horizon: float, sim_stop_reason: str,
                sim_t_final: float, codes=ACC3_CODES) -> dict:
    """The A07.15 stop of a seeded run whose integration (``stop_at_contact = True``,
    ``t_end = horizon``) produced ``events`` and ended with ``(sim_stop_reason, sim_t_final)``
    (R5). Returns ``t_stop``, ``reason`` (one of :data:`STOP_BOTH`, :data:`STOP_TOUCH`,
    :data:`STOP_HORIZON`, ``"integrator stop: <reason>"``), the candidate times and the comparand
    times found before the stop. Raises ``ValueError`` on inconsistent inputs."""
    t_c, horizon, sim_t_final = float(t_c), float(horizon), float(sim_t_final)
    if not (horizon > t_c):
        raise ValueError(f"horizon {horizon!r} must lie after t_c {t_c!r}")
    firsts = {c: first_postcontact_event(events, c, t_c) for c in codes}
    touch = next_touch(events, t_c)
    cands = []
    t_both = None
    if all(f is not None for f in firsts.values()):
        t_both = max(float(f[1]["t"]) for f in firsts.values())
        cands.append((t_both, 0, STOP_BOTH))
    t_touch = float(touch[1]["t"]) if touch is not None else None
    if t_touch is not None:
        cands.append((t_touch, 1, STOP_TOUCH))
    if sim_stop_reason == "t_end":
        if sim_t_final != horizon:
            raise ValueError(f"integration ended at t_end but t_final {sim_t_final!r} != horizon {horizon!r}")
        cands.append((horizon, 2, STOP_HORIZON))
    elif sim_stop_reason == SIM_STOP_CONTACT:
        if t_touch is None or t_touch != sim_t_final:
            raise ValueError("integration stopped at a contact, but no upward EV-X after t_c is recorded "
                             "at t_final")
    else:
        cands.append((sim_t_final, 3, f"{STOP_INTEGRATOR}: {sim_stop_reason}"))
    if not cands:
        raise ValueError("no stop candidate")
    t_stop, _prio, reason = min(cands, key=lambda c: (c[0], c[1]))
    found = {c: (float(f[1]["t"]) if f is not None and float(f[1]["t"]) <= t_stop else None)
             for c, f in firsts.items()}
    return dict(t_c=t_c, t_stop=t_stop, reason=reason, horizon=horizon, t_both_found=t_both,
                t_next_touch=t_touch, next_touch_event_index=touch[0] if touch else None,
                integrator_stop_reason=sim_stop_reason,
                integrator_t_final=sim_t_final, comparand_t_found_before_stop=found,
                integration_beyond_stop_s=sim_t_final - t_stop)


def cut_record(res: dict, t_stop: float) -> dict:
    """The record of a ``neuron.simulate`` result cut at ``t_stop`` (R5): events, accepted steps
    and grid points with ``t <= t_stop``. Returns new objects; ``res`` is not modified."""
    t_stop = float(t_stop)
    ev = [e for e in res["events"] if float(e["t"]) <= t_stop]
    out = dict(events=ev, n_events_dropped=len(res["events"]) - len(ev))
    st = res.get("steps")
    if st is not None:
        m = np.asarray(st["t"]) <= t_stop
        out["steps"] = dict(t=np.asarray(st["t"])[m], y=np.asarray(st["y"])[:, m],
                            mode=np.asarray(st["mode"])[m])
        out["n_steps_dropped"] = int((~m).sum())
    gr = res.get("grid")
    if gr is not None:
        m = np.asarray(gr["t"]) <= t_stop
        out["grid"] = {k: np.asarray(v)[m] for k, v in gr.items()}
    return out


# --- A07.15 item 1: the comparator --------------------------------------------------------------

def compare_first_postcontact(jmp_events: list[dict], t_c: float, seeded_events: list[dict],
                              stop: dict, *, jmp_t_final: float, jmp_stop_reason: str,
                              limit_s: float, codes=ACC3_CODES,
                              jmp_next_contact_t: float | None = None) -> dict:
    """Acceptance 3, timing part (A07.15 item 1), at the contact at ``t_c``.

    ``jmp_events``: the JMP run's event list. ``seeded_events``: the seeded run's events (cut or
    not; only ``t <= stop["t_stop"]`` is read). ``stop``: :func:`seeded_stop` of the seeded run.
    ``jmp_t_final`` / ``jmp_stop_reason``: the end of the JMP run (for the reason text).
    ``jmp_next_contact_t``: the JMP run's next upward EV-X after ``t_c`` (flag R3 only).

    Returns ``verdict`` (PASS / FAIL / NOT APPLICABLE, R6), ``reasons`` and one row per code with
    both times, ``dt = t_seeded - t_jmp``, ``|dt|``, the limit, both directions and the status."""
    t_c, t_stop = float(t_c), float(stop["t_stop"])
    if float(stop["t_c"]) != t_c:
        raise ValueError(f"stop record is for t_c {stop['t_c']!r}, not {t_c!r}")
    rows = {}
    for code in codes:
        j = first_postcontact_event(jmp_events, code, t_c, t_max=jmp_t_final)
        s = first_postcontact_event(seeded_events, code, t_c, t_max=t_stop)
        reasons = []
        if s is None:
            reasons.append(f"seeded run: no {code} event with t_c < t <= t_stop = {t_stop!r} "
                           f"(stop: {stop['reason']})")
        if j is None:
            reasons.append(f"JMP run: no {code} event (at_jump records excluded) with t > t_c up to its "
                           f"end t_final = {float(jmp_t_final)!r} (run stop: {jmp_stop_reason})")
        n_aj_tc = sum(1 for e in jmp_events if e.get("code") == code and e.get("at_jump", False)
                      and float(e["t"]) == t_c)
        row = dict(code=code, n_at_jump_records_of_code_at_t_c_excluded=n_aj_tc, limit_s=float(limit_s),
                   t_jmp=float(j[1]["t"]) if j else None, t_seeded=float(s[1]["t"]) if s else None,
                   direction_jmp=int(j[1]["direction"]) if j else None,
                   direction_seeded=int(s[1]["direction"]) if s else None,
                   jmp_event_index=j[0] if j else None, seeded_event_index=s[0] if s else None,
                   dt_s=None, abs_dt_s=None, directions_agree=None, reasons=reasons)
        if j and s:
            dt = float(s[1]["t"]) - float(j[1]["t"])
            row.update(dt_s=dt, abs_dt_s=abs(dt),
                       directions_agree=int(j[1]["direction"]) == int(s[1]["direction"]))
        if j and jmp_next_contact_t is not None:
            row["jmp_comparand_after_jmp_next_contact"] = bool(float(j[1]["t"]) > float(jmp_next_contact_t))
        if j is None or s is None:
            row["status"] = STATUS_NA
        else:
            if not row["directions_agree"]:
                reasons.append(f"{code}: crossing directions differ (JMP {row['direction_jmp']}, "
                               f"seeded {row['direction_seeded']})")
            passes = row["directions_agree"] and row["abs_dt_s"] <= float(limit_s)
            row["status"] = STATUS_PASS if passes else STATUS_FAIL
        rows[code] = row
    statuses = [r["status"] for r in rows.values()]
    if STATUS_NA in statuses:
        verdict = STATUS_NA
    elif STATUS_FAIL in statuses:
        verdict = STATUS_FAIL
    else:
        verdict = STATUS_PASS
    na_fail = verdict == STATUS_NA and STATUS_FAIL in statuses
    return dict(t_c=t_c, verdict=verdict, reasons=[x for r in rows.values() for x in r["reasons"]],
                na_with_measured_fail=bool(na_fail), seeded_stop=stop, rows=rows,
                seeded_has_at_jump_records=any(e.get("at_jump", False) for e in seeded_events),
                limit_s=float(limit_s), codes=list(codes))


# --- acceptance 3, layer-map part (S07, unchanged by A07.15) ------------------------------------

def layer_map_check(u_plus: float, u_exit: float, Lambda: float, limits: dict | None = None) -> dict:
    """S07 S7-C3 acceptance 3, layer map: JMP's ``u_+`` against the IV-A exit ``u_exit``, relative
    ``rel`` (1e-2) or absolute ``abs_fallback_V`` (1e-8 V) when ``u_+ < fallback_below_V``
    (1e-6 V), applied when ``Lambda >= Lambda_min`` (10). Below that, ``status`` is NOT
    APPLICABLE and the discrepancy is reported with ``Lambda`` (S07: "Otherwise report Lambda and
    the discrepancy"). The relative difference is taken against ``u_exit``."""
    lim = limits or layer_map_limits()
    u_plus, u_exit, Lambda = float(u_plus), float(u_exit), float(Lambda)
    diff = abs(u_plus - u_exit)
    rel = diff / abs(u_exit) if u_exit != 0.0 else math.inf
    use_abs = u_plus < lim["fallback_below_V"]
    ok = (diff <= lim["abs_fallback_V"]) if use_abs else (rel <= lim["rel"])
    applies = Lambda >= lim["Lambda_min"]
    status = (STATUS_PASS if ok else STATUS_FAIL) if applies else STATUS_NA
    return dict(u_plus=u_plus, u_exit=u_exit, Lambda=Lambda, abs_diff_V=diff, rel_diff=rel,
                limit_kind="abs" if use_abs else "rel",
                limit=lim["abs_fallback_V"] if use_abs else lim["rel"], within_limit=bool(ok),
                applies=bool(applies), status=status,
                reason=None if applies else f"Lambda = {Lambda!r} < {lim['Lambda_min']!r}: reported only")
