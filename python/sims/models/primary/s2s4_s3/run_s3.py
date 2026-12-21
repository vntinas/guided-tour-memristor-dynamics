"""Entry point of the unit-s3 task driver (primary lineage).

Usage (from models/primary, through the slot limiter, one task per command):
    tools/slot.sh --wait 240 -- python3 -B -m s2s4_s3.run_s3 <task> [args]

Exit codes: 0 done, 3 partial (wall budget used up, re-run the same command to resume), 1 error.
Static tasks (tasks_static): declare, read, map_static, mp_checks.
Trajectory tasks (tasks_dyn): map_dop, map_radau, map_var_radau, map_misc, map_tol10, misc_radau,
traces <DOP853|DOP853_tol10|Radau|GL> [sched:x0,...], ctrl_gl_separate, ctrl_noread, expo, expo_trains, valid.
``python3 -B -m s2s4_s3.assemble`` writes the deliverables.
"""
from __future__ import annotations

import json
import sys
import time
import traceback

from . import flows, tasks_dyn, tasks_static  # noqa: F401  (register the tasks)
from .common import CK, TASKS, Partial, now


def _code_hashes() -> dict:
    """sha256 (first 16 hex) of every module of this package at run time (checkpoint provenance)."""
    import hashlib
    from pathlib import Path
    pkg = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(pkg.glob("*.py"))}


def main(argv) -> int:
    if not argv or argv[0] not in TASKS:
        print("tasks:", ", ".join(sorted(TASKS)))
        return 2
    name = argv[0]
    t0 = time.perf_counter()
    status, rc = "ok", 0
    try:
        TASKS[name](argv[1:])
    except Partial as p:
        status, rc = f"partial ({p})", 3
    except Exception:  # noqa: BLE001
        status, rc = "error", 1
        traceback.print_exc()
    wall = time.perf_counter() - t0
    wt = CK / "walltimes.json"
    hist = json.loads(wt.read_text()) if wt.exists() else []
    hist.append(dict(task=name, args=argv[1:], wall_s=wall, status=status, finished=now(),
                     gl_stats=dict(flows.GL_STATS), code_sha256=_code_hashes()))
    wt.write_text(json.dumps(hist, indent=1))
    print(f"[{name} {' '.join(argv[1:])}] {status} in {wall:.1f} s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
