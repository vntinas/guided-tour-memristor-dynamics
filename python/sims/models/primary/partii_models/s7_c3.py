"""Section 7 S7-C3 entry points of the primary (Python) lineage, under A07 and A07.14.

Sources: ``specs/newspec_section07.md`` (S07: S7-C3, 4.4 events, R6 readout, A.3 JMP map, with its
dated A07 notes), ``verify/amendments/A07_section7_rulings.md`` (A07.5 readout threshold, A07.9 S7-C3
additions, A07.12 OPEN-2, DR-11) and ``verify/amendments/A07_14_jmp_observer_events.md`` (A07.14,
DECIDED (J) "jump_crossing", Vasilis 27 Nov 2026; its Text block is normative).

Every S7-C3 trajectory of the primary goes through :func:`run_s7c3`. The pilot and full S07 cases,
the A07.9 N4-K4 rows, IV-A-seeded outer runs and the constructed contact states J1, J2 and F1J
(:func:`run_constructed_state`) all take this path. It fixes, with no parameter that could change
them:

* the profile: :func:`neuron.profile_s7` by name (A07.5: ``Vth = 0.20 V`` for every profile, T7P
  included, so T7P EV-OUT is at ``V_half = 0.438197 V``). A :class:`neuron.NeuronParams` object is
  refused, so the pre-A07 ``profile("T7P")`` at 0.22 V cannot enter;
* the observers: :func:`neuron.observers_s7` (A07.5, OPEN-2 default, DR-11). T7P locates EV-BIN at
  0.20 V (primary) and 0.22 V (``EV-BIN-Vth0.22``, sensitivity), and EV-OUT at 0.438197 V (primary)
  and 0.458197 V (``EV-OUT-Vth0.22``, sensitivity), plus the S07 4.4 ``h`` re-arm levels of the
  primary EV-OUT (``EV-OUT-h5mV``, ``EV-OUT-h20mV``). T1 has no sensitivity row;
* ``observer_jump_events = "jump_crossing"`` (A07.14 (J)): at every applied JMP map each of those
  levels that the jump carries ``V`` across gets one event at the map time, flagged
  ``at_jump = True`` (:func:`neuron.jump_crossing_events`). Root finding on the continuous segments
  is unchanged;
* ``stop_at_contact = False``: S7-C3 continues past the touch for every law. GUARD still stops at
  its guard, as S07 A.3 defines it.

Importing this module integrates nothing, and no function here runs unless called. This file was
written on 27 Nov 2026 and no function of it has been run on a trajectory (task rule: the judge runs
the S7-C3 / S7-E trajectories and the constructed-state checks). No result is drawn here.

Judge entry points (summary; details in each docstring)::

    from partii_models import s7_c3
    s7_c3.entry_config("T7P", "N4-JMP")                     # configuration only, no integration
    res = s7_c3.run_constructed_state("J1_T7P_S08_N4JMP")   # also J2_T7P_P5_N4JMP, F1J_T7P_P5_PTfloor_N6FJMP
    res = s7_c3.run_s7c3("T7P", "N4-JMP", nm.Protocol("DC", 0.5), (0.0, 0.0, 0.0), 0.1)
    res = s7_c3.run_s7c3("T1", "N4-FLR", nm.Protocol("DC", 0.8), (0.0, 0.0, 0.0), 0.1, rho=1e-2)

Run from ``PartII_sims/models/primary`` with ``nice -n 10 env OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 python3 -B``.

**A07.15 (added 28 Nov 2026): the IV-A-seeded outer run** (:func:`run_seeded_outer`). It is the one
S7-C3 path with ``stop_at_contact = True`` (constant :data:`SEEDED_STOP_AT_CONTACT`): A07.15 item 2
ends the seeded run "at its next EV-X touch", before any map. It starts at the contact time
``t_c`` from the IV-A exit state (``x = 1``, ``V = Vin - u_exit``, ``R`` as at the contact), under
the same law, profile, observers, switch value, protocol and solver settings as the JMP run it is
compared with. The stop rule and the comparator are the pure functions of
:mod:`partii_models.s7_c3_acc3`. Not run on any trajectory when written (28 Nov 2026).
"""
from __future__ import annotations

from . import neuron as nm
from . import s7_c3_acc3 as acc3
from .s7_event_windows import event_windows
from .s7_contacts import ev_x_contact_list, first_touch_time, jmp_map_after_contact

#: A07.14 (J), DECIDED 27 Nov 2026. Fixed for the S7-C3 path; not a parameter of any entry point.
S7C3_OBSERVER_JUMP_EVENTS = "jump_crossing"
#: S7-C3 continues past the touch for every law (S07 S7-C3; A07.9).
S7C3_STOP_AT_CONTACT = False
#: The constructed contact states named by A07.14 ("J1, J2 and F1J are re-checked code against code
#: under (J)"); their definitions are the ones of ``s7_modes._cases()`` (pre-S7-C3 mode check).
CONSTRUCTED_STATES_A0714 = ("J1_T7P_S08_N4JMP", "J2_T7P_P5_N4JMP", "F1J_T7P_P5_PTfloor_N6FJMP")


def s7c3_setup(profile_name: str, law: str, rho: float | None = None, *, with_observers=True):
    """``(p, v, obs)`` for an S7-C3 run: :func:`neuron.profile_s7`, :func:`neuron.variant` and
    :func:`neuron.observers_s7`. Pure (no integration).

    ``profile_name`` must be a profile name with a readout block (T1-T5, T7P); a
    :class:`neuron.NeuronParams` object is refused (``TypeError``), and ``observers_s7`` refuses any
    profile not at ``Vth = 0.20 V``. ``law`` is a :func:`neuron.variant` name; ``rho`` is required
    for ``N4-FLR`` / ``N6C-FLR`` and refused for every other law (``ValueError``)."""
    if not isinstance(profile_name, str):
        raise TypeError("S7-C3 entry points take a profile name (A07 profile via profile_s7), "
                        f"not {type(profile_name).__name__}")
    flr = law in ("N4-FLR", "N6C-FLR")
    if rho is not None and not flr:
        raise ValueError(f"rho is defined for the FLR laws only, not for {law}")
    p = nm.profile_s7(profile_name)
    v = nm.variant(law, rho) if flr else nm.variant(law)
    obs = nm.observers_s7(p) if with_observers else None
    return p, v, obs


def entry_config(profile_name: str, law: str, rho: float | None = None, *, with_observers=True) -> dict:
    """The S7-C3 configuration that :func:`run_s7c3` uses for ``(profile_name, law, rho)``, without
    integrating: profile name and ``Vth``, variant, every observer level, the A07.14 switch value
    and ``stop_at_contact``."""
    p, v, obs = s7c3_setup(profile_name, law, rho, with_observers=with_observers)
    return dict(profile=p.name, Vth_V=p.Vth, variant=v.name, field=v.field, resistance=v.resistance,
                contact=v.contact, floor=v.floor, rho=v.rho if v.resistance == "FLR" else None,
                observers=obs.as_dict() if obs is not None else None,
                observer_jump_events=S7C3_OBSERVER_JUMP_EVENTS,
                stop_at_contact=S7C3_STOP_AT_CONTACT)


def run_s7c3(profile_name: str, law: str, protocol: nm.Protocol, y0, t_end: float, *,
             rho: float | None = None, settings: nm.SolverSettings = nm.REFERENCE,
             grid_dt: float = 40e-6, wall_cap_s: float = 600.0, max_restarts: int | None = 100000,
             wall_deadline: float | None = None, with_observers=True, keep_dense=False) -> dict:
    """One S7-C3 trajectory: :func:`neuron.simulate` with the A07 profile and observers of
    ``profile_name`` (see the module docstring), ``observer_jump_events = "jump_crossing"``
    (A07.14) and ``stop_at_contact = False``.

    Arguments: ``profile_name`` (``"T7P"`` or ``"T1"`` for S7-C3), ``law`` (``"GUARD"``, ``"LEG"``,
    ``"N4L"``, ``"N4-JMP"``, ``"N4-FLR"`` with ``rho``, ``"N4-K4"``; also ``"N6F-JMP"``,
    ``"N6F-K4"``, ``"N6C-JMP"`` for constructed states), ``protocol`` (:class:`neuron.Protocol`),
    ``y0 = (F, R, V)``, ``t_end`` [s]. ``settings`` defaults to the S07 4.6 reference level, which
    S7-C3 prescribes. ``grid_dt``, ``wall_cap_s`` and ``max_restarts`` are passed through
    (``max_restarts = None``: no restart limit, A07.19.11 (ii), for S7-C3 full and S7-E runs; the
    default 100000 is the pilot's).

    Returns the :func:`neuron.simulate` dict (which echoes ``observer_jump_events``) with the key
    ``s7c3_entry`` = :func:`entry_config` added. Jump events are the records with
    ``at_jump = True``; every other observer record is root-found."""
    p, v, obs = s7c3_setup(profile_name, law, rho, with_observers=with_observers)
    res = nm.simulate(p, v, protocol, y0, t_end, observer_jump_events=S7C3_OBSERVER_JUMP_EVENTS,
                      settings=settings, observers=obs, stop_at_contact=S7C3_STOP_AT_CONTACT,
                      grid_dt=grid_dt, wall_cap_s=wall_cap_s, max_restarts=max_restarts,
                      wall_deadline=wall_deadline, keep_dense=keep_dense)
    res["s7c3_entry"] = entry_config(profile_name, law, rho, with_observers=with_observers)
    return res


def constructed_state(case_id: str) -> dict:
    """Definition of a constructed state of the pre-S7-C3 mode check (``s7_modes._cases()``, the
    S7-C0 contact states): ``id``, ``law``, ``prof``, ``proto``, ``y0``, ``t_end``, ``purpose`` and
    the check flags. :data:`CONSTRUCTED_STATES_A0714` lists the three that A07.14 names. Reading the
    definitions reads ``verify/s07_tolerances.json`` and the primary's S7-C0 rows (no integration)."""
    from . import s7_modes                      # deferred: s7_modes reads its input files on import
    cases = {c["id"]: c for c in s7_modes._cases(include_grazing_hold=False)}
    if case_id not in cases:
        raise KeyError(f"unknown constructed state {case_id!r}; known: {sorted(cases)}")
    return cases[case_id]


def run_constructed_state(case_id: str, *, settings: nm.SolverSettings = nm.REFERENCE,
                          wall_cap_s: float = 600.0) -> dict:
    """Run constructed state ``case_id`` through :func:`run_s7c3`, with the profile, law, protocol,
    ``y0`` and ``t_end`` of :func:`constructed_state` and the solver settings of the pre-S7-C3 mode
    check (reference level, ``wall_cap_s = 600 s``, default ``grid_dt``). For the A07.14 re-check:
    ``J1_T7P_S08_N4JMP`` (T7P, N4-JMP, DC 0.8 V, ``y0`` = the S7-C0 3(c) 0.8 V contact state, 1 ms),
    ``J2_T7P_P5_N4JMP`` (T7P, N4-JMP, DC 0.5 V, ``y0`` = M-NEU point 5, 1 ms) and
    ``F1J_T7P_P5_PTfloor_N6FJMP`` (T7P, N6F-JMP, PT(0.5 V, 4 ms, 0.0025, 2), ``y0`` = point 5,
    8 ms)."""
    c = constructed_state(case_id)
    res = run_s7c3(c["prof"], c["law"], c["proto"], c["y0"], c["t_end"], settings=settings,
                   wall_cap_s=wall_cap_s)
    res["constructed_state"] = dict(id=c["id"], law=c["law"], profile=c["prof"],
                                    protocol=c["proto"].describe(), y0=list(c["y0"]), t_end=c["t_end"],
                                    purpose=c["purpose"])
    return res


# --- A07.15: the IV-A-seeded outer run --------------------------------------------------------------

#: A07.15 item 2: the seeded run ends "at its next EV-X touch" (before any map is applied).
SEEDED_STOP_AT_CONTACT = True


def protocol_vin_at(protocol: nm.Protocol, t: float, t_end: float) -> float:
    """Input ``Vin(t)`` of ``protocol`` [V] (the segment ``[a, b)`` that contains ``t``)."""
    for (a, b, vin, *_r) in protocol.segments(t_end):
        if a <= t < b:
            return float(vin)
    raise ValueError(f"t = {t!r} lies outside the protocol segments up to {t_end!r}")


def run_seeded_outer(profile_name: str, law: str, protocol: nm.Protocol, contact: dict, u_exit: float,
                     horizon: float, *, settings: nm.SolverSettings = nm.REFERENCE,
                     grid_dt: float = 40e-6, wall_cap_s: float = 120.0, max_restarts: int | None = 100000,
                     codes=acc3.ACC3_CODES, seed_V=None, with_observers=True, keep_dense=False) -> dict:
    """A07.15 item 2: the outer run seeded from the IV-A exit at one contact of a JMP run.

    Arguments:

    * ``profile_name``, ``law``, ``protocol``: those of the JMP run (``law`` in
      :data:`s7_c3_acc3.SEEDED_LAWS`: ``"N4-JMP"``, or ``"N6F-JMP"`` for the F1-type cases).
    * ``contact``: the located upward EV-X record of the JMP run at the contact (the record that
      precedes its EV-JMP record): keys ``t`` (= ``t_c``), ``F``, ``R``, ``V``, ``Vin``.
    * ``u_exit`` [V]: the IV-A exit ``u`` at that contact state (an input; IV-A is the third
      implementation, A07.15 item 5).
    * ``horizon`` [s]: the end of the case horizon (the realised end of the JMP run).
    * ``settings``, ``grid_dt``: as the JMP run (reference level for S7-C3). ``wall_cap_s``: the
      S07 4.7 pilot cap, 120 s.

    The run starts at ``t_c`` from :func:`s7_c3_acc3.seeded_start_state` ``= (1 - R_c, R_c,
    Vin - u_exit)``, with ``neuron.simulate(..., t_start=t_c, start_on_contact_exit=True,
    stop_at_contact=True, observer_jump_events="jump_crossing")`` and the A07 observers of the
    profile, and ``t_end = horizon``. Its record is then cut at the A07.15 stop
    (:func:`s7_c3_acc3.seeded_stop`: the later of the two first comparands, the next touch or the
    horizon, whichever comes first). The solver ends on the accepted step bracketing the later
    comparand if both are found first. The stored trajectory ends at the located root time.

    Returns ``seed`` (contact, ``u_exit``, start state), ``stop``, ``events``, ``steps``, ``grid``
    (all cut at ``t_stop``), ``integration`` (the uncut run's stop reason, ``t_final``, wall time,
    stats, audit and the number of dropped events and steps), ``s7c3_entry`` and
    ``observer_jump_events``."""
    if law not in acc3.SEEDED_LAWS:
        raise ValueError(f"the seeded outer run is defined for {acc3.SEEDED_LAWS} (A07.15), not {law!r}")
    t_c = float(contact["t"])
    horizon = float(horizon)
    if not (horizon > t_c):
        raise ValueError(f"horizon {horizon!r} must lie after t_c {t_c!r}")
    Vin = float(contact["Vin"])
    vin_proto = protocol_vin_at(protocol, t_c, horizon)
    if vin_proto != Vin:
        raise ValueError(f"contact Vin {Vin!r} differs from the protocol input {vin_proto!r} at t_c")
    if contact.get("code", "EV-X") != "EV-X" or int(contact.get("direction", 1)) <= 0:
        raise ValueError("the contact must be a located upward EV-X record")
    p, v, obs = s7c3_setup(profile_name, law, with_observers=with_observers)
    y0 = acc3.seeded_start_state(float(contact["R"]), Vin, float(u_exit))
    if seed_V is not None:
        if float(seed_V) != y0[2]:
            raise ValueError(f"IV-A seed_V_V {seed_V!r} disagrees with Vin - u_exit_V {y0[2]!r}")
        y0 = (*y0[:2], float(seed_V))
    res = nm.simulate(p, v, protocol, y0, horizon, observer_jump_events=S7C3_OBSERVER_JUMP_EVENTS,
                      settings=settings, observers=obs, stop_at_contact=SEEDED_STOP_AT_CONTACT,
                      grid_dt=grid_dt, wall_cap_s=wall_cap_s, max_restarts=max_restarts,
                      t_start=t_c, start_on_contact_exit=True, keep_dense=keep_dense,
                      stop_after_observers=tuple(codes))
    stop = acc3.seeded_stop(res["events"], t_c, horizon, res["stop_reason"], res["t_final"], codes)
    cut = acc3.cut_record(res, stop["t_stop"])
    seed = dict(t_c=t_c, contact_state=dict(F=float(contact["F"]), R=float(contact["R"]),
                                            V=float(contact["V"]), Vin=Vin),
                u_exit_V=float(u_exit), start_state=list(y0), x0_minus_1=y0[0] + y0[1] - 1.0,
                profile=profile_name, law=law, protocol=protocol.describe(), horizon=horizon)
    integ = dict(stop_reason=res["stop_reason"], t_final=res["t_final"], wall_time_s=res["wall_time_s"],
                 stats=res["stats"], audit=res["audit"], t_touch1=first_touch_time(res["events"], ev_x_contact_list(res["events"], law)),
                 n_events_dropped=cut["n_events_dropped"], n_steps_dropped=cut.get("n_steps_dropped"),
                 t_start=res.get("t_start"), start_on_contact_exit=res.get("start_on_contact_exit"),
                 # A07.19.11 graze guard: present only when the guard handled a crossing or left a
                 # candidate unresolved
                 **{k: res[k] for k in ("graze_guard_crossings", "graze_guard_dropped") if k in res})
    touch_index = stop["next_touch_event_index"]
    if touch_index is not None and stop["t_next_touch"] > stop["t_stop"]:
        integ["next_touch_raw_record"] = res["events"][touch_index]
    result = dict(seed=seed, stop=stop, events=cut["events"], steps=cut.get("steps"), grid=cut.get("grid"),
                  integration=integ, s7c3_entry=entry_config(profile_name, law, with_observers=with_observers),
                  observer_jump_events=res["observer_jump_events"])
    if keep_dense:
        result["event_windows"] = event_windows(res, cut["events"], stop["t_stop"], p, v)
    return result


def acc3_at_contact(profile_name: str, law: str, protocol: nm.Protocol, jmp_events: list, event_index: int,
                    u_exit: float, *, jmp_t_final: float, jmp_stop_reason: str,
                    settings: nm.SolverSettings = nm.REFERENCE, grid_dt: float = 40e-6, wall_cap_s: float = 120.0,
                    codes=acc3.ACC3_CODES, sensitivity_codes=None, seed_V=None,
                    with_observers=True, keep_dense=False, max_restarts: int | None = 100000) -> dict:
    """S7-C3 acceptance 3 at one contact of a JMP run (A07.15 items 1-3, plus the unchanged layer-map
    part): the layer-map check of the run's ``u_+`` against ``u_exit``, the seeded outer run
    (:func:`run_seeded_outer`, horizon = ``jmp_t_final``, reading D5 of the pilot driver) and the
    comparator (:func:`s7_c3_acc3.compare_first_postcontact`).

    ``jmp_events``: the JMP run's event list; ``event_index``: the index of its located upward EV-X
    record at the contact; ``u_exit``: the IV-A exit there [V]; ``jmp_t_final`` /
    ``jmp_stop_reason``: the end of the JMP run. ``sensitivity_codes`` (e.g.
    :data:`s7_c3_acc3.ACC3_SENSITIVITY_CODES` for T7P) adds a diagnostic comparison of those codes on
    the same seeded record. NOT APPLICABLE without a seeded run when no map was applied at the
    contact (``z <= 1``) or when the contact lies at the end of the horizon.

    ``max_restarts`` is passed to the seeded run (``None``: no restart limit, A07.19.11 (ii), for
    the S7-C3 full seeded runs; the default 100000 is the pilot's).

    Returns ``verdict``, ``reasons``, ``layer_map``, ``z``, ``Lambda``, ``Lambda_ge_10``,
    ``comparison``, ``seeded`` (the :func:`run_seeded_outer` dict) and the contact data."""
    contact = jmp_events[event_index]
    contacts = ev_x_contact_list(jmp_events, law)["contacts"]
    if not any(c["direction"] > 0 and c["src_index"] == event_index for c in contacts):
        raise ValueError(f"event {event_index} is not a canonical upward EV-X contact")
    t_c = float(contact["t"])
    nxt = jmp_map_after_contact(jmp_events, event_index)
    applied = nxt is not None
    nt = next((c["t"] for c in contacts if c["direction"] > 0 and c["t"] > t_c), None)
    out = dict(t_c=t_c, event_index=int(event_index), u_exit_V=float(u_exit), map_applied=bool(applied),
               horizon=float(jmp_t_final), jmp_run_stop_reason=jmp_stop_reason,
               jmp_next_contact_t=nt, profile=profile_name, law=law,
               protocol=protocol.describe())
    if not applied:
        out.update(verdict=acc3.STATUS_NA, reasons=["no JMP map applied at this contact (z <= 1, tangency)"],
                   jmp_record=contact.get("jmp"))
        return out
    out.update(layer_map=acc3.layer_map_check(nxt["u_plus"], u_exit, nxt["Lambda"]), z=float(nxt["z"]),
               Lambda=float(nxt["Lambda"]), Lambda_ge_10=bool(float(nxt["Lambda"]) >= 10.0),
               edge_within_1us=nxt.get("edge_within_1us"))
    if not (float(jmp_t_final) > t_c):
        out.update(verdict=acc3.STATUS_NA, reasons=[f"contact at the end of the case horizon (t_c = {t_c!r})"])
        return out
    sr = run_seeded_outer(profile_name, law, protocol, contact, u_exit, jmp_t_final, settings=settings,
                          grid_dt=grid_dt, wall_cap_s=wall_cap_s, codes=codes, seed_V=seed_V,
                          with_observers=with_observers, keep_dense=keep_dense, max_restarts=max_restarts)
    limit = acc3.acc3_limit_s()
    cmp_ = acc3.compare_first_postcontact(jmp_events, t_c, sr["events"], sr["stop"], jmp_t_final=jmp_t_final,
                                          jmp_stop_reason=jmp_stop_reason, limit_s=limit, codes=codes,
                                          jmp_next_contact_t=out["jmp_next_contact_t"])
    out.update(verdict=cmp_["verdict"], reasons=cmp_["reasons"], comparison=cmp_, seeded=sr)
    if sensitivity_codes:
        out["sensitivity_rows_diagnostic"] = acc3.compare_first_postcontact(
            jmp_events, t_c, sr["events"], sr["stop"], jmp_t_final=jmp_t_final, jmp_stop_reason=jmp_stop_reason,
            limit_s=limit, codes=tuple(sensitivity_codes), jmp_next_contact_t=out["jmp_next_contact_t"])
    return out


def acc3_constructed_state(case_id: str, jmp_res: dict, event_index: int, u_exit: float, *,
                           settings: nm.SolverSettings = nm.REFERENCE, wall_cap_s: float = 120.0) -> dict:
    """:func:`acc3_at_contact` for a constructed state (J1, J2, F1J; A07.15 item 6: "the seeded-run
    start and stop logic, on those same states"): ``jmp_res`` is the :func:`run_constructed_state`
    result of ``case_id``, ``event_index`` the index of its upward EV-X record in
    ``jmp_res["events"]``, ``u_exit`` the IV-A exit there. Profile, law and protocol are those of
    :func:`constructed_state` (N6F-JMP under PT for F1J)."""
    c = constructed_state(case_id)
    return acc3_at_contact(c["prof"], c["law"], c["proto"], jmp_res["events"], event_index, u_exit,
                           jmp_t_final=jmp_res["t_final"], jmp_stop_reason=jmp_res["stop_reason"],
                           settings=settings, wall_cap_s=wall_cap_s,
                           sensitivity_codes=acc3.ACC3_SENSITIVITY_CODES if c["prof"] == "T7P" else None)
