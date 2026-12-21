"""Canonical S7 EV-X contacts (A07.19.1, .2 and .6)."""

CONTACT_MERGE_S = 1e-9


def is_rho1_union(law: str, rho) -> bool:
    """True only for N4-FLR with rho = 1, the one law where x_rho = 1 (S07 A.3)."""
    return law == "N4-FLR" and rho is not None and float(rho) == 1.0


def primary_x_direction(code, native_direction):
    """Primary EV-FLR roots use Rd_S4, which decreases with x."""
    return -native_direction if code == "EV-FLR" else native_direction


def sorted_contact_candidates(records, union):
    """Select the EV-X stream (or the coincident union) and stably sort by time."""
    return sorted((r for r in records if r["code"] == "EV-X" or (union and r["code"] == "EV-FLR")),
                  key=lambda r: float(r["t"]))


def _new_contact(r, pos):
    t = float(r["t"])
    return dict(t=t, direction=r["direction"], code=r["code"], state=dict(r.get("state") or {}),
                src_index=r.get("src_index"), n_records=1, codes=[r["code"]], t_last=t, span_s=0.0,
                _pos=pos)


def _absorb(c, r):
    t = float(r["t"])
    c["n_records"] += 1
    c["codes"].append(r["code"])
    c["t_last"] = t
    c["span_s"] = t - c["t"]


def same_direction_flags(contacts, tol):
    """A07.19.1 flag: two consecutive contacts (in the time-interleaved list) of the same direction
    more than ``tol`` apart.  Reported, never repaired."""
    flags = []
    for a, b in zip(contacts, contacts[1:]):
        if a["direction"] == b["direction"] and b["t"] - a["t"] > tol:
            flags.append(dict(direction=a["direction"], t_prev=a["t"], t_next=b["t"],
                              dt=b["t"] - a["t"]))
    return flags


def merge_per_direction(used, tol: float = CONTACT_MERGE_S) -> list[dict]:
    """NORMATIVE merge, A07.19.6 (reading of "consecutive" in A07.19.1 / A07.19.2).

    ``used`` is the stable time-sorted list of candidates in x direction.
    1. Split by x direction; each direction's subsequence keeps the time order of ``used``.
    2. Within one direction, an entry merges into the current contact when its time minus the
       previous entry *of that direction* is <= ``tol`` (pairwise, so a contact can chain).
       Records of the opposite direction lying in between do not separate the entries.
    3. The merged contact keeps the earliest record's time, state and code.
    4. The two directions' contacts are interleaved by time.  Ordering of an up and a down contact
       with identical earliest times is NOT fixed by A07.19.6; the implementer choice here is the
       position of each contact's earliest record in the stable time-sorted input (file / input
       order), which is deterministic.
    """
    per_dir = {1: [], -1: []}
    last_t = {1: None, -1: None}
    for pos, r in enumerate(used):
        d = r["direction"]
        t = float(r["t"])
        if last_t[d] is not None and t - last_t[d] <= tol:
            _absorb(per_dir[d][-1], r)
        else:
            per_dir[d].append(_new_contact(r, pos))
        last_t[d] = t
    return sorted(per_dir[1] + per_dir[-1], key=lambda c: (c["t"], c["_pos"]))


def ev_x_contact_list(events, law=None, rho=None, merge_s: float = CONTACT_MERGE_S, *, variant=None) -> dict:
    """Build contacts from primary event records. Each contact retains its winning raw index."""
    if variant is not None:
        law, rho = variant.name.partition("(")[0], variant.rho
    union = is_rho1_union(law, rho)
    raw = dict(EV_X_up=0, EV_X_down=0)
    if union:
        raw.update(EV_FLR_up=0, EV_FLR_down=0)
    records = []
    for i, e in enumerate(events):
        code, native = e.get("code"), e.get("direction", 0)
        if code not in ("EV-X", "EV-FLR") or not native:
            continue
        if code == "EV-X" or union:
            raw[f"{code.replace('-', '_')}_{'up' if native > 0 else 'down'}"] += 1
        d = primary_x_direction(code, 1 if native > 0 else -1)
        records.append(dict(t=e["t"], direction=d, code=code, src_index=i))
    merged = merge_per_direction(sorted_contact_candidates(records, union), merge_s)
    contacts = [dict(t=c["t"], direction=c["direction"], code=c["code"],
                     record=events[c["src_index"]], n_records=c["n_records"], src_index=c["src_index"])
                for c in merged]
    flags = [dict(kind="possibly missed crossing", direction=f["direction"], t_first=f["t_prev"],
                  t_second=f["t_next"], dt_s=f["dt"])
             for f in same_direction_flags(contacts, merge_s)]
    up = [c["t"] for c in contacts if c["direction"] > 0]
    rule = ("A07.19.1 (rho = 1 union of EV-X and EV-FLR)" if union else "A07.19.2 (EV-X records)") + \
        ", merged per direction (A07.19.6)"
    return dict(rule=rule, merge_s=merge_s, contacts=contacts, up_times=up, n_raw=raw, n_up=len(up),
                n_down=sum(1 for c in contacts if c["direction"] < 0), flags=flags)


def first_touch_time(events, contacts):
    """A07.3 first touch, including a K4 restart directly into hold."""
    restart = next((float(e["t"]) for e in events if e.get("code") == "EV-TOUCH-RESTART"), None)
    upward = next(iter(contacts["up_times"]), None)
    return min((t for t in (restart, upward) if t is not None), default=None)


def jmp_map_after_contact(events, src_index):
    """Return the raw EV-JMP at the winning contact time, after its winning record."""
    t = events[src_index]["t"]
    for i in range(src_index + 1, len(events)):
        e = events[i]
        if e["t"] != t:
            break
        if e["code"] == "EV-JMP":
            return e
    return None
