"""Shared paths, declared settings, A01 flags and small I/O helpers of unit s2b (primary lineage)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------
# Paths (everything derived from this file's location)
# ---------------------------------------------------------------------------------------------
PKG_DIR = Path(__file__).resolve().parent                    # models/primary/s2s4_s2b
PRIMARY_DIR = PKG_DIR.parent                                 # models/primary
ROOT = PRIMARY_DIR.parent.parent                             # PartII_sims
if str(PRIMARY_DIR) not in sys.path:
    sys.path.insert(0, str(PRIMARY_DIR))

OUT_DIR = ROOT / "data" / "s2s4" / "s2b" / "primary"
ARR_DIR = OUT_DIR / "arrays"
PARTS_DIR = OUT_DIR / "parts"
FIG_DIR = OUT_DIR / "fig"
LOG_DIR = ROOT / "logs" / "s2s4" / "s2b_primary"
for _d in (OUT_DIR, ARR_DIR, PARTS_DIR, FIG_DIR / "FIG-S2-DYN", FIG_DIR / "FIG-S2-SETTLE", LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

from partii_models import jart, mosfet  # noqa: E402  (gate-passed, read-only)

# ---------------------------------------------------------------------------------------------
# Amendment A01 (binding for every circuit-level JART evaluation): set EXPLICITLY at every call site
# ---------------------------------------------------------------------------------------------
USE_EXPM1: bool = True              # A01.1 expm1 ExpLin form
OOR: str = "legacy_zero"            # A01.5 legacy-zero out-of-range policy
assert USE_EXPM1 == jart.A01_CIRCUIT_USE_EXPM1 and OOR == jart.A01_CIRCUIT_OOR

# ---------------------------------------------------------------------------------------------
# Declared Section 2 settings (claims_section02.md sections 2, 5)
# ---------------------------------------------------------------------------------------------
U_WRITE = 0.7                       # V
X_I = 0.1                           # initial state
RS_NOM = 5000.0                     # ohm
K0 = 3.75e-4                        # A/V^2
VTH = 0.22                          # V
VG_NOM = 0.6                        # V
DELTA_X = 1e-5                      # settling allowance
TAU_NOM = 1e-2                      # s
TAUS = (1e-3, 1e-2, 1e-1)           # s
X_TERM = 0.99999999                 # isolated terminal state (1 - 1e-8)
T_END_LOADED = 0.01                 # s

# Tolerances of the blind families (declared before running; claims_section02.md 7.3)
ODE_RTOL = 1e-12                    # trajectories / events (<= 1e-11 required)
ODE_ATOL_X = 1e-17                  # absolute tolerance on x or on the increment Delta
QUAD_RTOL = 1e-13                   # tanh-sinh panel tolerance

SET_BAND = jart.SET_BAND_VM         # (0.6, 1.1) tutorial v_m
RESET_BAND = jart.RESET_BAND_VM     # (-1.2, -0.9)


def a01_record() -> dict:
    rec = jart.arithmetic_metadata(use_expm1=USE_EXPM1, oor=OOR)
    rec["set_explicitly_at_every_call_site"] = True
    return rec


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------
def sha256_file(p: Path | str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(o):
    """Make an object JSON-serialisable (numpy scalars/arrays, inf/nan as strings)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    return o


def write_json(path: Path | str, obj) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(_clean(obj), fh, indent=1, sort_keys=False)
    os.replace(tmp, path)


def read_json(path: Path | str):
    with open(path) as fh:
        return json.load(fh)


def save_npz(path: Path | str, **arrays) -> None:
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def part_path(name: str) -> Path:
    return PARTS_DIR / f"{name}.json"


def rel(p: Path | str) -> str:
    return str(Path(p).resolve().relative_to(OUT_DIR))


def environment() -> dict:
    import scipy
    import mpmath
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                numpy=np.__version__, scipy=scipy.__version__, mpmath=mpmath.__version__,
                platform=platform.platform(), executable=sys.executable,
                julia="not used (the primary lineage is Python only)",
                threads=dict(OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                             OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS")))


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0


def band_record(run_id: str, v_min: float, v_max: float, *, rows, claims, frac_in_band=None, note="") -> dict:
    """DEC-VALIDITY-BANDS entry for one JART run (device voltage range on the tutorial axis)."""
    st = jart.band_status(float(v_min), float(v_max))
    out = dict(run_id=run_id, rows=list(rows), claims=list(claims), v_m_min_V=float(v_min), v_m_max_V=float(v_max),
               inside_fitted_band=st["inside_fitted_band"], band_note=st["note"],
               set_band_vm_V=list(SET_BAND), reset_band_vm_V=list(RESET_BAND))
    if frac_in_band is not None:
        out["fraction_in_band"] = frac_in_band
    if note:
        out["note"] = note
    return out


def in_band_mask(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return ((v >= SET_BAND[0]) & (v <= SET_BAND[1])) | ((v >= RESET_BAND[0]) & (v <= RESET_BAND[1]))
