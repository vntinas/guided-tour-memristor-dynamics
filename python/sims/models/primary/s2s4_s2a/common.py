"""Shared paths, Amendment A01 settings, JSON output and provenance helpers of unit s2a (primary lineage)."""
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

PKG_DIR = Path(__file__).resolve().parent                    # models/primary/s2s4_s2a
PRIMARY_DIR = PKG_DIR.parent                                 # models/primary
ROOT = PRIMARY_DIR.parent.parent                             # PartII_sims
if str(PRIMARY_DIR) not in sys.path:
    sys.path.insert(0, str(PRIMARY_DIR))

from partii_models import jart, mosfet  # noqa: E402  (gate-passed, read-only)

DATA = ROOT / "data" / "s2s4" / "s2a" / "primary"
PARTIAL = DATA / "partial"
ARRAYS = DATA / "arrays"
FIG = DATA / "fig"
LOGS = ROOT / "logs" / "s2s4" / "s2a_primary"
for _d in (DATA, PARTIAL, ARRAYS, FIG, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------------
# Amendment A01 (binding): every circuit-level JART evaluation uses the expm1 ExpLin form and the legacy-zero
# out-of-range policy, passed EXPLICITLY at every call site.  These are the values passed; they are not defaults.
# ---------------------------------------------------------------------------------------------
USE_EXPM1: bool = True
OOR: str = "legacy_zero"
assert USE_EXPM1 == jart.A01_CIRCUIT_USE_EXPM1 and OOR == jart.A01_CIRCUIT_OOR

#: diagnostic arithmetic (literal ExpLin bracket of (C1)), never binding; reported next to the A01 values
LITERAL = False

#: Nominal Section 2 circuit values (claims_section02.md section 2 table)
U_NOM = 0.7
RS_NOM = 5000.0
X_INIT = 0.1
T_END = 0.01
X_TERM = 0.99999999
K_NOM = mosfet.K_NOMINAL
VTH_NOM = mosfet.VTH_NOMINAL
VG_NOM = 0.6
VG_FAMILY = (0.5, 0.6, 0.8)
EVENT_LEVELS = (0.2, 0.3, 0.5, 0.8, 0.9)
EPS = float(np.finfo(float).eps)


def a01_record() -> dict:
    """JSON record of the A01 settings, from the gate-passed ``jart.arithmetic_metadata``."""
    rec = jart.arithmetic_metadata(use_expm1=USE_EXPM1, oor=OOR)
    rec["A01_flags_set_explicitly"] = dict(use_expm1=USE_EXPM1, oor=OOR)
    rec["diagnostic_arithmetic"] = "literal ExpLin bracket (use_expm1=False), reported as a diagnostic only"
    return rec


# ---------------------------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------------------------
def _clean(o):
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
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(_clean(obj), fh, indent=1, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def read_json(path: Path):
    with open(path) as fh:
        return json.load(fh)


def save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp, path)


def rel(path: Path) -> str:
    """Path relative to the data dir (for claims_values.json 'arrays')."""
    return str(Path(path).resolve().relative_to(DATA.resolve()))


# ---------------------------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


GATE_FILES_IMPORTED = ("partii_models/__init__.py", "partii_models/jart.py", "partii_models/mosfet.py",
                       "partii_models/jart_mpmath.py", "partii_models/t1r_mpref.py")


def environment() -> dict:
    import scipy
    import mpmath
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__, mpmath=mpmath.__version__,
                platform=platform.platform(),
                threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                        "VECLIB_MAXIMUM_THREADS")})


class Timer:
    """Wall-clock bookkeeping of named units of work."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.items: dict[str, float] = {}

    def lap(self, name: str, t_start: float) -> float:
        dt = time.perf_counter() - t_start
        self.items[name] = self.items.get(name, 0.0) + dt
        return dt

    def total(self) -> float:
        return time.perf_counter() - self.t0


def band_record(label: str, vm_min: float, vm_max: float, **extra) -> dict:
    """DEC-VALIDITY-BANDS record of one JART run (gate-passed ``jart.band_status``)."""
    rec = dict(run=label, **jart.band_status(float(vm_min), float(vm_max)))
    rec.update(extra)
    return rec


def in_fitted_band(vm) -> np.ndarray:
    """Elementwise: device voltage inside the SET band [0.6, 1.1] V or the RESET band [-1.2, -0.9] V (DEC-VOLT-CONV)."""
    vm = np.asarray(vm, dtype=float)
    s0, s1 = jart.SET_BAND_VM
    r0, r1 = jart.RESET_BAND_VM
    return ((vm >= s0) & (vm <= s1)) | ((vm >= r0) & (vm <= r1))


# ---------------------------------------------------------------------------------------------
# claim records (claims_values.json schema of the task)
# ---------------------------------------------------------------------------------------------
def claim(row: str, *, quantity: str, value, units: str = "", status: str = "computed", precision: str = "float64",
          integrator: str = "n/a", root: str = "n/a", quadrature: str = "n/a", other: str = "",
          supporting: dict | None = None, arrays: list | None = None, notes: str = "") -> dict:
    return dict(row=row, status=status, quantity=quantity, value=value, units=units, precision=precision,
                method=dict(integrator=integrator, root=root, quadrature=quadrature, other=other),
                supporting=supporting or {}, arrays=arrays or [], notes=notes)


ROOT_NEWTON = ("Newton in v_m with analytic di_m/dv_m (deriv.py) and analytic channel/resistor slope, "
               "Chandrupatla safeguard (roots.newton_chandrupatla)")
ROOT_CHANDRUPATLA = "Chandrupatla bracketed root (roots.chandrupatla)"
QUAD_TS = "tanh-sinh (quad.tanh_sinh, float64, level halving)"
INT_BDF = "scipy solve_ivp BDF (variable order), dense output; crossings by Chandrupatla on the dense output"


def map_grid():
    """Isolated-map grid of claims_section02.md 5.2: v = linspace(-1.2, 0.7, 761) with the entry closest to 0 forced
    to exactly 0; x = linspace(0, 1, 401)."""
    v = np.linspace(-1.2, 0.7, 761)
    k = int(np.argmin(np.abs(v)))
    v_before = float(v[k])
    v[k] = 0.0
    return v, np.linspace(0.0, 1.0, 401), dict(zero_index=k, value_before_forcing=v_before)
