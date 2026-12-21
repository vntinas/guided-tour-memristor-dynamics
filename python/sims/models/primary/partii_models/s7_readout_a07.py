"""A07.5 readout threshold in the primary: record and check (Section 7 wave 1, step 1).

A07.5 (DECIDED): ``Vth = 0.20 V`` for the Section 7 readout, for every profile. T7P's EV-OUT uses
0.20 V (``V_half = 0.438197 V``) and 0.22 V (``V_half = 0.458197 V``) is a T7P sensitivity row.
OPEN-2 default (A07.12 item 2): EV-BIN on T7P is primary at 0.20 V, 0.22 V its sensitivity level.
DR-11 (A07.5(a)): every T7P run locates both EV-BIN levels and both EV-OUT levels.

Implementation (``neuron.py``): ``S7_VTH``, ``S7_VTH_T7P_SENSITIVITY``, ``profile_s7``,
``observers_s7`` and ``Observers.sensitivity`` / ``Observers.levels()``; ``simulate()`` arms every
level of ``Observers.levels()``. ``PROFILES["T7P"]`` keeps the S07 0.22 V so that the pre-A07 gate
drivers and the S7-C0 3(d) rows reproduce; ``observers_s7`` refuses a profile that is not at 0.20 V.

Checks here (no trajectory; the trajectory-independence check runs in ``s7_modes.py``):

* the S7 levels of every profile with a readout block (T1-T5, T7P);
* ``V_half`` against the S7-C0 3(d) rows of ``specs/testvec_s07_contact.csv`` (M-NEU 8 limit,
  rel 1e-10): T7P primary = the T2-T5 row (same Rl, K, Vdd, Vth 0.2 V), T7P sensitivity = the
  T7P row (Vth 0.22 V), T1 = the T1 row;
* ``observers_s7(profile("T7P"))`` (0.22 V profile) is refused;
* the legacy ``observers_for`` levels are unchanged (GATE-NEU reproduction).

Output: ``data/s7/readout_a07/primary/readout_a07_summary.json`` and ``SHA256SUMS``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

from . import neuron as nm

HERE = Path(__file__).resolve().parent
SIMS = HERE.parents[2]
SPECS_CSV = SIMS / "specs" / "testvec_s07_contact.csv"
OUT = SIMS / "data" / "s7" / "readout_a07" / "primary"
REL = 1e-10


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ref = {}
    with SPECS_CSV.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["item"] == "3d_Vhalf" and r["quantity"] == "V_half":
                ref[r["profile"]] = float(r["value_mp50"])
    fails = []
    prof_rows = []
    for name in ("T1", "T2", "T3", "T4", "T5", "T7P"):
        p = nm.profile_s7(name)
        o = nm.observers_s7(p)
        prof_rows.append(dict(profile=name, Vth_profile_s7=p.Vth, observers=o.as_dict()))
        if p.Vth != 0.20:
            fails.append(f"{name}: Vth {p.Vth}")
    o7 = nm.observers_s7(nm.profile_s7("T7P"))
    checks = []

    def chk(label, val, refv):
        rel = abs(val - refv) / abs(refv)
        ok = rel <= REL
        checks.append(dict(check=label, value=val, reference=refv, rel=rel, limit=REL, pass_=ok))
        if not ok:
            fails.append(label)

    chk("T7P EV-OUT primary V_half (Vth 0.20) = 3(d) T2-T5 row", o7.V_half, ref["T2-T5"])
    chk("T7P EV-OUT sensitivity V_half (Vth 0.22) = 3(d) T7P row", o7.sensitivity[0][2], ref["T7P"])
    chk("T1 EV-OUT V_half (Vth 0.20) = 3(d) T1 row", nm.observers_s7(nm.profile_s7("T1")).V_half, ref["T1"])
    codes = [c for c, _ in o7.levels()]
    need = ["EV-BIN", "EV-OUT", "EV-BIN-Vth0.22", "EV-OUT-Vth0.22"]
    four = all(c in codes for c in need)
    if not four:
        fails.append("T7P observer set lacks a level")
    if dict(o7.levels())["EV-BIN"] != 0.20 or dict(o7.levels())["EV-BIN-Vth0.22"] != 0.22:
        fails.append("T7P EV-BIN levels")
    try:
        nm.observers_s7(nm.profile("T7P"))
        refused = False
    except ValueError as e:
        refused = str(e)
    if not refused:
        fails.append("observers_s7 accepted the 0.22 V T7P profile")
    legacy = nm.observers_for(nm.profile("T7P")).levels()
    legacy_expected = [("EV-BIN", 0.22), ("EV-OUT", nm.v_half(0.22, 3.75e-4, 47e3, 1.0)[0]),
                       ("EV-OUT-h5mV", nm.v_half(0.22, 3.75e-4, 47e3, 1.0)[0] - 0.005),
                       ("EV-OUT-h20mV", nm.v_half(0.22, 3.75e-4, 47e3, 1.0)[0] - 0.02)]
    if legacy != legacy_expected:
        fails.append("legacy observers_for levels changed")
    summary = dict(
        step="Section 7 wave 1, step 1: T7P EV-OUT / EV-BIN at 0.20 V primary, 0.22 V sensitivity (A07.5)",
        profiles=prof_rows, t7p_levels=[dict(code=c, level_V=v) for c, v in o7.levels()],
        t7p_four_levels_armed=four, vhalf_checks=checks,
        refusal_of_022_profile=refused, legacy_observers_for_T7P=legacy,
        trajectory_independence="see data/s7/modes_precheck/primary/modes_summary.json cross_checks "
                                "(observers_s7 vs legacy 0.22 V vs none: accepted steps bit-identical)",
        verdict="PASS" if not fails else f"FAIL: {fails}",
        inputs=dict(specs_testvec_s07_contact_sha256=_sha(SPECS_CSV)),
        code=dict(neuron_py=_sha(HERE / "neuron.py"), s7_readout_a07_py=_sha(Path(__file__))),
    )
    f = OUT / "readout_a07_summary.json"
    f.write_text(json.dumps(summary, indent=1))
    (OUT / "SHA256SUMS").write_text(f"{_sha(f)}  {f.name}\n")
    print(json.dumps(dict(verdict=summary["verdict"], levels=summary["t7p_levels"], checks=checks), indent=1))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
