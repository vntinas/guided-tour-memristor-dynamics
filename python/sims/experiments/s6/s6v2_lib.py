"""PRIMARY (Python) machinery for the wave-2 SINGLE-CELL V2 runs R02-V2 ... R06-V2 (fallback B).

Fallback B is in force (A06.16; readings A06.37 (b), (c)).  The Section 6 single-cell analysis runs
on V2, the pre-amendment cell (spec §3.1-V2, "COMBO, labelled", A06.5):

    V_in -- R_L -- node V -- [C || M*] -- ground,   M* = R_e + core M,  R_e = 300 Ohm,
    C dV/dt   = (V_in - V)/R_L - G(T) V/(1 + R_e G(T)),
    C_th dT/dt = G V^2/(1 + R_e G)^2 - (T - T_amb)/R_th_X(T)        (core-only Joule heat),

i.e. model_nbo2.md §5.2 verbatim.  PS-1-V2 (A06.5): V_in = 1.2 V, R_L = 1000 Ohm, R_e = 300 Ohm,
C = 1e-10 F across M*.  The gated GATE-NBO2 primary class ``nbo2.Network`` (n = 1, default
parameters, R_e = 300 Ohm) implements exactly these equations and is used UNCHANGED.

Why a subclass (declared 2026-11-28, before any V2 single-cell trajectory run): the wave-1 helpers in
``s6_lib`` (exit report, trace saving, describe) fall back to the AC reading (R_e = 0, node = core)
for a plain ``nbo2.Network``.  ``V2Net`` supplies the two hooks those helpers look for
(``describe``, ``core_v_i``), so that every core quantity (core voltage v = V/(1 + R_e G), device
current i = G v) is the V2 one.  The §5.3 current-balance residual is the closed-form split residual
``nbo2.Network.kcl_residual`` (max |I - G (V - R_e I)|), see ``run_checks_v2``.  s6_lib.py,
nbo2.py and nbo2_transients.py are not edited (wave-1 code hashes stay valid); this file only adds.

No AC value is used anywhere here.  The V2 Hopf set H_V2, the R05-V2 points and the R06-V2 pilot
list are the judged G2-V2 outputs (reports/s6/g2v2_judge.md §1, 41-digit strings); the V2 folds,
segments and Hopf-point temperatures are read from the primary's own G2-V2 output
(data/s6/G2_V2/primary, hash-checked against its SHA256SUMS).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

import s6_lib as L
from s6_lib import nb, tr

ROOT = L.ROOT
P = L.P64                      # default parameters, R_e = 300 Ohm (V2)
RE = P.Re
RL1, C1 = 1000.0, 1e-10        # PS-1-V2
G2V2_DIR = ROOT / "data" / "s6" / "G2_V2" / "primary"

CODE_FILES_V2 = ["experiments/s6/s6v2_lib.py"]

# ---------------------------------------------------------------------------------------------
# Judged G2-V2 outputs (reports/s6/g2v2_judge.md §1; exact decimal strings as printed there)
# ---------------------------------------------------------------------------------------------
H_V2 = {"H1": "1.0798221129897901698418723513962596436956",
        "H2": "1.3236599312577540372093610959783460839722",
        "H3": "1.4871382239737197729327591603378175496510",
        "H4": "1.8210099632180904788415004587016300109433"}
H_FORMS = {"H1": ("A", "B"), "H2": ("A", "B"), "H3": ("B",), "H4": ("B",)}
R05_DV = ["-1e-2", "-1e-3", "1e-3", "1e-2"]
R05_POINTS = {
    "H1": ["1.0698221129897901698418723513962596436956", "1.0788221129897901698418723513962596436956",
           "1.0808221129897901698418723513962596436956", "1.0898221129897901698418723513962596436956"],
    "H2": ["1.3136599312577540372093610959783460839722", "1.3226599312577540372093610959783460839722",
           "1.3246599312577540372093610959783460839722", "1.3336599312577540372093610959783460839722"],
    "H3": ["1.4771382239737197729327591603378175496510", "1.4861382239737197729327591603378175496510",
           "1.4881382239737197729327591603378175496510", "1.4971382239737197729327591603378175496510"],
    "H4": ["1.8110099632180904788415004587016300109433", "1.8200099632180904788415004587016300109433",
           "1.8220099632180904788415004587016300109433", "1.8310099632180904788415004587016300109433"],
}
LISTED = ["1.00", "1.05", "1.07", "1.075", "1.085", "1.09", "1.10", "1.15", "1.20", "1.25", "1.30", "1.32", "1.33",
          "1.35", "1.40", "1.45", "1.48", "1.485", "1.49", "1.50"]
ADDED_V2 = ["1.55", "1.60", "1.65", "1.70", "1.75", "1.80", "1.85", "1.90"]      # n_add = 8 (judge §1)
VIN_LIST_V2 = LISTED + ADDED_V2                                                 # 28 values
FULL_GRID_V2 = (Decimal("1.000"), Decimal("1.875"), Decimal("0.005"))          # 176 points (judge §1)


def check_judge_strings() -> dict:
    """Arithmetic self-check of the judge strings: R05 points = H +/- dV exactly (Decimal)."""
    bad = []
    with localcontext() as ctx:
        ctx.prec = 80
        for h, pts in R05_POINTS.items():
            for dv, s in zip(R05_DV, pts):
                if Decimal(H_V2[h]) + Decimal(dv) != Decimal(s):
                    bad.append((h, dv, s))
    return {"n_checked": 16, "decimal_precision": 80, "mismatches": bad, "pass": not bad}


# ---------------------------------------------------------------------------------------------
# The V2 single cell
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class V2Net(nb.Network):
    """V2 single cell: the gated nbo2.Network (n = 1, p = DEFAULT with R_e = 300 Ohm) plus the
    s6_lib hooks for V2 core quantities.  State x = [V (terminal node, across C and M*), T]."""

    def describe(self) -> dict:
        return {"cell": "V2", "form": self.form, "form_alias": nb.FORM_ALIASES[self.form], "Vin_V": self.cell.Vin,
                "RL_ohm": self.cell.RL, "Re_ohm": self.p.Re, "C_F": self.cell.C, "C_placement": "across M* = R_e + M",
                "implementation": "gated nbo2.Network (n = 1, default parameters, R_e = 300 Ohm), unchanged",
                "equations": "spec §3.1-V2 / model_nbo2.md §5.2: C dV/dt = (Vin - V)/RL - G V/(1 + Re G); "
                             "Cth dT/dt = G V^2/(1 + Re G)^2 - (T - Tamb)/Rth"}

    def core_v_i(self, X):
        """Core voltage v = V/(1 + R_e G) and device current i = G v along states X (2 x N or 2)."""
        X = np.asarray(X, float)
        v, i = nb.electrode_split(X[0], X[1], self.p)
        return np.asarray(v), np.asarray(i)


def v2_net(Vin: float, form: str, RL: float = RL1, C: float = C1) -> V2Net:
    return V2Net(nb.Cell(Vin=float(Vin), RL=float(RL), C=float(C)), form, n=1, p=P)


def self_check_core(n: int = 2000, seed: int = 20261128) -> dict:
    """Unit check before any run: V2Net.core_v_i returns v = V/(1 + Re G), i = G v; describe says V2;
    rhs equals the gated nb.cell_rhs."""
    rng = np.random.default_rng(seed)
    V = rng.uniform(0.0, 1.6, n)
    T = rng.uniform(300.5, 1990.5, n)
    net = v2_net(1.2, "B")
    v, i = net.core_v_i(np.vstack([V, T]))
    g = nb.G(T, P)
    ref_v = V / (1.0 + RE * g)
    ref_i = g * ref_v
    rel_v = float(np.max(np.abs(v - ref_v) / np.maximum(np.abs(ref_v), 1e-300)))
    rel_i = float(np.max(np.abs(i - ref_i) / np.maximum(np.abs(ref_i), 1e-300)))
    d_rhs = 0.0
    for k in range(50):
        f = net.rhs(np.array([V[k], T[k]]), (None,))
        fr = np.array(nb.cell_rhs(V[k], T[k], net.cell, "B", P), float)
        d_rhs = max(d_rhs, float(np.max(np.abs(f - fr) / np.maximum(np.abs(fr), 1e-300))))
    return {"n": n, "max_rel_core_v": rel_v, "max_rel_core_i": rel_i, "max_rel_rhs_vs_cell_rhs": d_rhs,
            "describe_cell": L.describe_net(net)["cell"],
            "pass": bool(rel_v < 1e-14 and rel_i < 1e-14 and d_rhs < 1e-13 and L.describe_net(net)["cell"] == "V2")}


def run_checks_v2(traj: tr.Trajectory) -> dict:
    """§5.3 checks for V2: current-balance residual max |I - G (V - R_e I)| < 1e-12 A at all accepted
    states (closed-form split, ``nbo2.Network.kcl_residual``); core |v| and T ranges (report only)."""
    net = traj.net
    t, x = traj.accepted()
    v, i = net.core_v_i(x)
    g_ = nb.G(x[1], P)
    kcl = float(np.max(np.abs(i - g_ * (x[0] - P.Re * i))))
    return {"max_abs_core_v_V_accepted": float(np.max(np.abs(v))), "min_T_K_accepted": float(np.min(x[1])),
            "max_T_K_accepted": float(np.max(x[1])), "min_T_ge_Tamb_minus_1e-6": bool(np.min(x[1]) >= P.Tamb - 1e-6),
            "kcl_definition": "max |I - G (V - Re I)| over accepted states (spec §5.3)", "kcl_residual_max_A": kcl,
            "kcl_pass_lt_1e-12_A": bool(kcl < 1e-12),
            "domain_report_only": "A06.14: the transport-fit domain is report-only (see exit report)"}


def regime_pipeline_v2(net: V2Net, x0, H0: float, log=print) -> dict:
    """s6_lib.regime_pipeline (the wave-1 E6.06 protocol, unchanged) on a V2Net, with the §5.3
    checks replaced by the V2 closed-form split residual."""
    out = L.regime_pipeline(net, x0, H0, log=log)
    R = out.get("_final_traj")
    if R is not None:
        out["run_checks_s6lib_reading"] = out.get("run_checks")
        out["run_checks"] = run_checks_v2(R)
    return out


# ---------------------------------------------------------------------------------------------
# G2-V2 primary outputs (hash-checked)
# ---------------------------------------------------------------------------------------------
def g2v2_inputs() -> dict:
    ok = []
    for line in open(G2V2_DIR / "SHA256SUMS"):
        h, f = line.strip().split(None, 1)
        f = f.strip().lstrip("*")
        path = ROOT / f                      # paths in SHA256SUMS are PartII_sims-relative
        ok.append((f, path.exists() and L.sha256_file(path) == h))
    res = json.load(open(G2V2_DIR / "g2v2_primary_results.json"))
    with open(G2V2_DIR / "g2v2_hopf_points.csv") as fh:
        hopf = list(csv.DictReader(fh))
    return {"sha256sums_check": ok, "all_ok": all(o for _, o in ok), "results": res, "hopf_rows": hopf,
            "sha256sums_file_sha256": L.sha256_file(G2V2_DIR / "SHA256SUMS")}


def hopf_points_by_name(g2: dict) -> dict:
    """Map H1..H4 (judge order) to the primary G2-V2 Hopf rows (match on Vin to 1e-20 V)."""
    out = {}
    for h, s in H_V2.items():
        rows = [r for r in g2["hopf_rows"] if r["is_hopf"] == "True" and abs(Decimal(r["Vin_V_mp"]) - Decimal(s)) < Decimal("1e-20")]
        out[h] = rows
    return out


def segments(g2: dict, form: str) -> list:
    return g2["results"]["focus"]["forms"][form]["segments"]


def segment_of(T: float, segs: list) -> str:
    for s in segs:
        if float(s["T_lo_K"]) < T <= float(s["T_hi_K"]):
            return s["segment"]
    return "none"


def algebraic_boundaries(g2: dict) -> dict:
    """Algebraic regime boundaries of V2 at R_L = 1 kOhm, C = 100 pF known before any trajectory run:
    the four Hopf points of H_V2, the Form A boundary-equilibrium thresholds (V_in* where the hot
    branch is born at T_C+, and the upper end of the Form A insulating piece) and the two Form B folds
    (from the primary G2-V2 segments)."""
    b = {k: float(Decimal(v)) for k, v in H_V2.items()}
    for s in segments(g2, "A"):
        if s["segment"] == "A-met-seg0":
            b["Vin*_formA_(hot branch born at TC+)"] = float(Decimal(s["Vin_lo_V"]))
        if s["segment"] == "A-ins-seg0":
            b["Vin_upper_formA_(end of insulating piece at TC-)"] = float(Decimal(s["Vin_hi_V"]))
    for f in g2["results"]["focus"]["forms"]["B"]["folds"]:
        b[f"formB_fold_T{float(f['T_fold_K_mp']):.3f}K"] = float(Decimal(f["Vin_fold_V_mp"]))
    return b
