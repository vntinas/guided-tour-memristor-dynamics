"""Shared settings of unit s4crs (primary lineage): paths, the A01 arithmetic, hashing and JSON helpers.

Amendment A01 (binding): every circuit-level JART evaluation of this unit uses the expm1 ExpLin form (A01.1,
``use_expm1=True``) and the legacy-zero out-of-range policy (A01.5, ``oor='legacy_zero'``).  Both are passed
EXPLICITLY at every call (``USE_EXPM1``, ``OOR`` below) and recorded through :func:`jart.arithmetic_metadata`.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
PRIMARY_DIR = PKG_DIR.parent                       # models/primary
ROOT = PRIMARY_DIR.parent.parent                   # PartII_sims
if str(PRIMARY_DIR) not in sys.path:
    sys.path.insert(0, str(PRIMARY_DIR))

from partii_models import jart                      # noqa: E402  (gate-passed, read-only)
from partii_models import circuits as gate_circuits  # noqa: E402  (gate-passed, read-only: model functions only)
from partii_models import jart_mpmath               # noqa: E402  (gate-passed, read-only; sets mp.dps = 50)

#: A01.1 / A01.5 values, passed explicitly at every JART call of this unit.
USE_EXPM1 = True
OOR = "legacy_zero"
#: The Arith record of the gate-passed circuits module with the same two values (used only to call its model
#: functions port_current_mp / port_rate_mp / node_residual_mp, which take it as a required argument).
ARITH = gate_circuits.Arith(use_expm1=USE_EXPM1, oor=OOR)

OUT_DIR = ROOT / "data" / "s2s4" / "s4crs" / "primary"
PARTS_DIR = OUT_DIR / "parts"
ARRAYS_DIR = OUT_DIR / "arrays"
FIG_DIR = OUT_DIR / "fig"
LOG_DIR = ROOT / "logs" / "s2s4" / "s4crs_primary"

#: Gate-passed files imported by this unit (hashed into metadata.json).
GATE_FILES = [
    PRIMARY_DIR / "partii_models" / "__init__.py",
    PRIMARY_DIR / "partii_models" / "jart.py",
    PRIMARY_DIR / "partii_models" / "jart_mpmath.py",
    PRIMARY_DIR / "partii_models" / "circuits.py",
]

EPS = float(np.finfo(float).eps)

# Protocol constants (claims_section04.md 4, 6)
BIT0 = (0.1, 0.8)
BIT1 = (0.8, 0.1)
ON_STATE = (0.8, 0.8)
U_WRITE = 2.0
T_WRITE = 1e-4
U_READ = 0.1
T_READ = 1e-6
U_INTERROGATE = 1.2
T_INTERROGATE = 1e-6
DECODER_A = 100e-6
U_RESTORE = {0: -2.0, 1: 0.0}
T_RESTORE = 1e-4
LEVELS = tuple(round(0.1 * k, 1) for k in range(1, 10))
RAPID_RATE = 1e8          # 1/s, tau_loc = 0.1/max|f| < 1 ns  <=>  max|f| > 1e8 /s (EQ-LOC-1)
T0_START = 1e-18          # first-order start of the ln(t) integration (R8, FEAS-2)
SET_BAND = tuple(jart.SET_BAND_VM)
RESET_BAND = tuple(jart.RESET_BAND_VM)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arithmetic_record() -> dict:
    """A01 record from the gate-passed JART API with the values this unit passes."""
    return jart.arithmetic_metadata(use_expm1=USE_EXPM1, oor=OOR)


def _clean(o):
    """Make an object JSON-safe (numpy scalars/arrays, inf/nan as strings)."""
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
        x = float(o)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return x
    return o


def dump_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(_clean(obj), fh, indent=1, allow_nan=False)
    tmp.replace(path)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def decode_state(xA: float, xB: float):
    """CRS_decode_state (claims_section04.md 5): 1 iff x_A>=0.7 and x_B<=0.2 (checked first); 0 iff x_B>=0.7 and
    x_A<=0.2; otherwise None."""
    if xA >= 0.7 and xB <= 0.2:
        return 1
    if xB >= 0.7 and xA <= 0.2:
        return 0
    return None


def decode_current(i_active: float) -> int:
    """CRS_decode_current: initial bit 0 iff active current >= 100e-6 A, else 1."""
    return 0 if i_active >= DECODER_A else 1


def in_on_box(xA: float, xB: float) -> bool:
    """CRS_regions "ON" = [0.7,1] x [0.7,1]."""
    return bool(0.7 <= xA <= 1.0 and 0.7 <= xB <= 1.0)
