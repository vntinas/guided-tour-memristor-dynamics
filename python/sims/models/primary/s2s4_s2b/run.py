"""CLI of unit s2b (primary).  Every task is short and writes parts/<task>.json; long jobs are batched.

Usage (from PartII_sims, through the slot limiter; see slotrun.sh, which adds a hard 290 s limit):
    python3 -B -m s2s4_s2b.run <task>[:<arg>][,<task>[:<arg>]...] [--skip-done]
with ``PYTHONPATH=models/primary``.  Several short tasks may be bundled in one process (one slot acquisition); with
``--skip-done`` a task whose parts/<name>.json already exists is skipped (resumable batches).
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from . import common


def _dispatch(name: str, arg: str | None):
    if name == "jdyn_map":
        from .jdyn import task_map
        return "jdyn_map", lambda: task_map()
    if name == "jdyn_traj":
        from .jdyn import task_traj
        return f"jdyn_traj_{int(arg)}", lambda: task_traj(int(arg))
    if name == "jdyn_amp":
        from .jdyn import task_amp
        return "jdyn_amp", lambda: task_amp()
    if name == "jdyn_timing":
        from .jdyn import task_timing
        return "jdyn_timing", lambda: task_timing()
    if name == "jdyn_misc":
        from .jdyn import task_misc
        return "jdyn_misc", lambda: task_misc()
    if name == "m1":
        from .jdyn import task_m1
        return "m1", lambda: task_m1()
    if name == "setnom":
        from . import settle
        return f"setnom_{arg}", lambda: settle.task_nominal(arg)
    if name == "swp_pilot":
        from . import settle
        return "swp_pilot", lambda: settle.task_sweep_pilot()
    if name == "swp":                                     # swp:<family>-<chunk>
        from . import settle
        fam, chunk = arg.split("-")
        return f"swp_{fam}_{int(chunk):02d}", lambda: settle.task_sweep(fam, int(chunk))
    if name == "swpchk":
        from . import settle
        return f"swpchk_{arg}", lambda: settle.task_sweep_window_check(arg)
    if name == "tests":
        from .tests import test_s2b

        def _tests():
            if test_s2b.main():
                raise RuntimeError("unit tests failed (see logs/s2s4/s2b_primary/tests.json)")
        return "tests_done", _tests
    if name == "meth":
        from . import meth
        return f"meth_{arg}", lambda: meth.task(arg)
    if name == "assemble":
        from . import assemble
        return "assemble_done", lambda: assemble.main()
    raise SystemExit(f"unknown task {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--budget", type=float, default=130.0, help="stop starting new tasks after this many seconds")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    rc = 0
    for spec in args.tasks.split(","):
        name, _, arg = spec.partition(":")
        part, fn = _dispatch(name, arg or None)
        if args.skip_done and common.part_path(part).exists():
            print(f"skip {part} (done)")
            continue
        if time.perf_counter() - t_start > args.budget:
            print(f"budget reached before {part}; rerun to resume")
            rc = 3
            break
        t0 = time.perf_counter()
        log = common.LOG_DIR / "runs.log"
        try:
            fn()
            wall = time.perf_counter() - t0
            with open(log, "a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {part} wall_s={wall:.2f} OK\n")
            print(f"OK {part} wall {wall:.2f} s", flush=True)
        except Exception:
            tb = traceback.format_exc()
            with open(log, "a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {part} FAILED\n{tb}\n")
            print(tb, file=sys.stderr, flush=True)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
