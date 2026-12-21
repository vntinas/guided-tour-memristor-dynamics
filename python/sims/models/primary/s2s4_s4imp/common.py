"""Shared paths, A01 settings, parameters and small helpers of unit s4imp (primary lineage).

Parameters are those of specs/redacted/claims_section04.md section 6 (and _context.json "parameters").
"""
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

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent                                   # models/primary
ROOT = PRIMARY.parent.parent                            # PartII_sims
if str(PRIMARY) not in sys.path:
    sys.path.insert(0, str(PRIMARY))

from partii_models import jart                          # noqa: E402  (gate-passed, read-only)
from partii_models import jart_mpmath as jm             # noqa: E402  (gate-passed, read-only, 50-digit route)

DATA = ROOT / "data" / "s2s4" / "s4imp" / "primary"
CASES = DATA / "cases_v2"            # production per-case outputs (rtol 1e-12, restart at the P-branch kink)
ARRAYS = DATA / "arrays"
FIG = DATA / "fig"
LOGS = ROOT / "logs" / "s2s4" / "s4imp_primary"

# ---- Amendment A01: explicit arithmetic of every circuit-level JART evaluation ------------------------------------
USE_EXPM1 = True              # A01.1 (jart.A01_CIRCUIT_USE_EXPM1)
OOR = "legacy_zero"           # A01.5 (jart.A01_CIRCUIT_OOR)
assert USE_EXPM1 is jart.A01_CIRCUIT_USE_EXPM1 and OOR == jart.A01_CIRCUIT_OOR
MP_DIGITS_MIN = 40            # A01.2 / A02.1

# ---- IMPLY parameters (claims_section04.md 6) -------------------------------------------------------------------
V_P = 1.5                     # V, condition source
V_Q = 2.0                     # V, set source
R_SEL = 28000.0               # Ohm, selected load (D-01)
LOADS = [25000.0, 26000.0, 26500.0, 27000.0, 27500.0, 28000.0, 29000.0, 30000.0, 35000.0]
PREP_LOADS = [26000.0, 27000.0, 28000.0]       # D-02
ENC = {0: 0.1, 1: 0.8}
OFFSETS = [-0.01, 0.0, 0.01]
OFF_CODE = {-0.01: "m", 0.0: "z", 0.01: "p"}
T_MAX = 1e-3                  # s, horizon
T_PROVISIONAL = 0.0001221296  # s, provisional duration (failure demonstration), section 6
Q_LO, Q_HI = 0.2, 0.4         # logic thresholds on state
DELTA_P = 0.02                # condition drift allowance
READ_V, READ_T = 0.1, 1e-6    # isolated read amplitude / duration
SET_BAND = (0.6, 1.1)         # fitted SET band (tutorial convention, DEC-VOLT-CONV)
RESET_BAND = (-1.2, -0.9)
V_LIMITS = (-1.2, 1.1)        # voltage screen
RATE_LIMIT = 1e8              # 1/s, local-rate screen (0.1 / 1 ns)
BIN_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
T0_START = 1e-15              # s, first-order start (R2)

INPUTS = ["00", "01", "10", "11"]


def case_name(R, pq, dp=0.0, dq=0.0):
    return f"R{int(round(R))}_{pq}_{OFF_CODE[dp]}{OFF_CODE[dq]}"


def case_x0(pq, dp=0.0, dq=0.0):
    p, q = int(pq[0]), int(pq[1])
    return (ENC[p] + dp, ENC[q] + dq)


def all_cases():
    """The 132 distinct operations: 9 loads x 4 nominal + 3 preparation loads x 32 extra offset pairs (S4-M13)."""
    out = []
    for R in LOADS:
        for pq in INPUTS:
            out.append((R, pq, 0.0, 0.0))
    for R in PREP_LOADS:
        for pq in INPUTS:
            for dp in OFFSETS:
                for dq in OFFSETS:
                    if dp == 0.0 and dq == 0.0:
                        continue
                    out.append((R, pq, dp, dq))
    return out


def duration_grid_943():
    """Display grid {0} U 481 log points 1 ps..1 ms U 461 linear points 20..250 us (D-04, S4-M12)."""
    g = np.unique(np.r_[0.0, np.geomspace(1e-12, 1e-3, 481), np.linspace(20e-6, 250e-6, 461)])
    assert g.size == 943
    return g


def scan_grid():
    """Window scan grid of R-J/R5 (inventory S4-R-IMPWIN cell): 2001 log durations 1e-12..1e-3 s, 0.5 us spacing
    on 20-250 us, the 943 display grid and 0."""
    g = np.unique(np.r_[0.0, np.geomspace(1e-12, 1e-3, 2001), np.linspace(20e-6, 250e-6, 461),
                        duration_grid_943()])
    return g


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gate_files():
    """Gate-passed files imported by this unit (read-only)."""
    pm = PRIMARY / "partii_models"
    return [pm / "jart.py", pm / "jart_mpmath.py", pm / "__init__.py"]


def code_files():
    return sorted(p for p in HERE.rglob("*.py") if "__pycache__" not in p.parts)


def env_record() -> dict:
    import scipy
    import mpmath
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                mpmath=mpmath.__version__, platform=platform.platform(),
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def arith_record() -> dict:
    r = jart.arithmetic_metadata(use_expm1=USE_EXPM1, oor=OOR)
    r["mp_route_digits"] = int(jm.mp.mp.dps)
    return r


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def _clean(o):
    """Replace non-finite floats by strings so the JSON stays strict."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(_clean(obj), fh, indent=1, cls=NumpyEncoder)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self):
        return time.perf_counter() - self.t0
