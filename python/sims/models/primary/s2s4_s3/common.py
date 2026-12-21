"""Shared constants, checkpoint helpers, the task registry and the wall-time budget of unit s3.

Every long task works item by item, saves ``checkpoints/<name>.partial.json`` after each item, and stops by itself
(``Partial`` -> exit code 3) once ``S3_BUDGET_S`` seconds (default 200) have elapsed, so that one command stays well
under the 5-minute laptop rule even on a loaded machine; re-invoking the same command resumes from the partial file.
The final checkpoint ``checkpoints/<name>.json`` is written when every item is done.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import time
from pathlib import Path

import mpmath as mp
import numpy as np

from . import flows

ROOT = Path(__file__).resolve().parents[3]                  # PartII_sims
DATA = ROOT / "data" / "s2s4" / "s3" / "primary"
CK = DATA / "checkpoints"
ARR = DATA / "arrays"
CK.mkdir(parents=True, exist_ok=True)
ARR.mkdir(parents=True, exist_ok=True)

GRID151 = np.linspace(0.06, 0.5, 151)
ANCHORS = [0.06, 0.1, 0.14, 0.2, 0.3, 0.4, 0.5]
CLOCK_X = np.linspace(0.2 + 1e-6, 0.38, 140)
TAU_W = 5e-6
EXPO_U = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
#: Radau subset of the 151-state map (declared): every 5th grid index
RADAU_MAP_IDX = list(range(0, 151, 5))
CASES = {
    "id_0.06": ("fixed", "identical", 0.06, 0.02), "id_0.10": ("fixed", "identical", 0.10, 0.02),
    "id_0.14": ("fixed", "identical", 0.14, 0.02),
    "st_0.06": ("fixed", "stepped", 0.06, 0.02), "st_0.10": ("fixed", "stepped", 0.10, 0.02),
    "st_0.14": ("fixed", "stepped", 0.14, 0.02),
    "wv_0.06": ("verify", "stepped", 0.06, 0.02), "wv_0.10": ("verify", "stepped", 0.10, 0.02),
    "wv_0.14": ("verify", "stepped", 0.14, 0.02),
    "nw_0.06": ("verify", "stepped", 0.06, 0.01), "nw_0.10": ("verify", "stepped", 0.10, 0.01),
    "nw_0.14": ("verify", "stepped", 0.14, 0.01),
    "coarse_0.10": ("verify", "coarse", 0.10, 0.02),
}
PRINCIPAL = [k for k in CASES if k.split("_")[0] in ("id", "st", "wv")]
#: deterministic traces (schedule, x0) from which every case is a prefix
TRACES = [("identical", 0.10), ("stepped", 0.10), ("identical", 0.06), ("identical", 0.14), ("stepped", 0.06),
          ("stepped", 0.14), ("coarse", 0.10)]

BUDGET_S = float(os.environ.get("S3_BUDGET_S", "200"))
_T0 = time.perf_counter()


class Partial(Exception):
    """Raised when the wall-time budget of one command is used up; progress is in the partial checkpoint."""


def over_budget() -> bool:
    return time.perf_counter() - _T0 > BUDGET_S


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return jsonable(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, mp.mpf):
        return mp.nstr(o, 40)
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return o


def _write(p: Path, obj) -> Path:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1))
    os.replace(tmp, p)
    return p


def save(name: str, obj) -> Path:
    p = _write(CK / f"{name}.json", obj)
    part = CK / f"{name}.partial.json"
    if part.exists():
        part.unlink()
    return p


def load(name: str):
    return json.loads((CK / f"{name}.json").read_text())


def exists(name: str) -> bool:
    return (CK / f"{name}.json").exists()


def load_partial(name: str) -> dict:
    p = CK / f"{name}.partial.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_partial(name: str, obj) -> None:
    _write(CK / f"{name}.partial.json", obj)


def run_items(name: str, items) -> dict:
    """Run ``items`` (iterable of ``(key, zero-arg function)``) with per-item checkpointing and the wall budget."""
    st = load_partial(name)
    for key, fn in items:
        if key in st:
            continue
        if over_budget():
            save_partial(name, st)
            raise Partial(f"{name}: {len(st)} items done")
        t0 = time.perf_counter()
        val = fn()
        if isinstance(val, dict):
            val.setdefault("item_wall_s", time.perf_counter() - t0)
        st[key] = jsonable(val)
        save_partial(name, st)
        print(f"  {name}[{key}] {time.perf_counter() - t0:.1f} s", flush=True)
    return st


def mon_dict(m: flows.Monitor) -> dict:
    return m.as_dict()


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


TASKS: dict = {}


def task(fn):
    TASKS[fn.__name__.replace("t_", "", 1)] = fn
    return fn


def x_band():
    """Read-task results needed downstream (I_*, band, x_lo, x_hi)."""
    r = load("read")
    return r["I_star_A"], r["lower_A"], r["upper_A"], r["x_lo"], r["x_hi"]
