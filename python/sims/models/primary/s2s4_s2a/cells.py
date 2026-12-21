"""Section 2 cells (isolated device, series resistor, 1T1R) at a frozen state x, and their reduced flows.

New circuit driver of unit s2a.  Device and channel laws are the gate-passed functions:
``jart.current`` (C1)-(C3) for the KCL residual, ``jart.evaluate`` for the reported point (guards asserted),
``jart.f`` (P3) for the rate, ``mosfet.channel_current_scalar`` / ``mosfet.channel_slope`` (model_mosfet.md 3.1, 3.3).
The derivative ``di_m/dv_m`` is the analytic one of ``deriv.py``.  The root is found by ``roots.newton_chandrupatla``
in the device-voltage variable ``s = v_m`` on ``[min(0,U), max(0,U)]`` (claims_section02.md 4.1, 4.2, 7.3):

    resistor:  R(s) = i_m(s, x) - (U - s)/R_s,        R'(s) = i_v + 1/R_s
    1T1R:      R(s) = i_m(s, x) - T(V_g, U - s),      R'(s) = i_v + T_d(V_g, U - s)

Both residuals are currents [A] and increasing in s, so the root is unique (R(lo) < 0 < R(hi) for U > 0).
Amendment A01: every JART call passes ``use_expm1`` and (for the rate) ``oor`` explicitly; drivers pass
``common.USE_EXPM1`` / ``common.OOR``; the literal form is accepted only as a labelled diagnostic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from . import common, deriv, roots
from partii_models import jart, mosfet

#: Hard KCL guard (the original aborts above 2e-12 A; Tier F gate 2e-11 A).
RESIDUAL_GUARD_A = 2e-12


@dataclass(frozen=True)
class Cell:
    kind: str                      # "iso", "R", "T"
    U: float = common.U_NOM
    Rs: float = common.RS_NOM
    Vg: float = common.VG_NOM
    K: float = common.K_NOM
    Vth: float = common.VTH_NOM

    def label(self) -> str:
        if self.kind == "iso":
            return f"isolated(U={self.U})"
        if self.kind == "R":
            return f"resistor(U={self.U},Rs={self.Rs})"
        return f"1T1R(U={self.U},Vg={self.Vg},K={self.K},Vth={self.Vth})"


@dataclass
class OpPoint:
    kind: str
    x: float
    N: float
    vm: float
    d: float
    i: float
    load: float
    residual_A: float
    rate: float
    region: str
    n_iter: int
    n_eval: int
    n_newton: int
    n_safeguard: int
    reason: str

    def as_dict(self):
        return asdict(self)


def _check(use_expm1, oor):
    return common.jart.arithmetic_metadata(use_expm1=use_expm1, oor=oor)  # validates both flags (raises)


def solve_vm(cell: Cell, x: float, *, use_expm1: bool, x0: float | None = None) -> roots.RootResult:
    """Device voltage v_m* of the cell at state x (Newton with analytic slope + Chandrupatla safeguard)."""
    if not isinstance(use_expm1, bool):
        raise TypeError("use_expm1 must be a bool")
    U = float(cell.U)
    N = float(jart.N_of_x(x))
    if cell.kind == "iso":
        return roots.RootResult(U, 0.0, 0, 0, 0, 0, (U, U), True, "isolated")
    if U == 0.0:
        return roots.RootResult(0.0, 0.0, 0, 0, 0, 0, (0.0, 0.0), True, "U=0")
    if cell.kind == "R":
        Rs = float(cell.Rs)

        def F(s):
            i = -jart.current(-s, N, use_expm1=use_expm1)
            iv, _ = deriv.port_slopes_scalar(s, N)
            return i - (U - s) / Rs, iv + 1.0 / Rs
    elif cell.kind == "T":
        Vg, K, Vth = float(cell.Vg), float(cell.K), float(cell.Vth)

        def F(s):
            i = -jart.current(-s, N, use_expm1=use_expm1)
            iv, _ = deriv.port_slopes_scalar(s, N)
            d = U - s
            return (i - mosfet.channel_current_scalar(Vg, d, K, Vth),
                    iv + float(mosfet.channel_slope(Vg, d, K, Vth)))
    else:
        raise ValueError(cell.kind)
    lo, hi = min(0.0, U), max(0.0, U)
    return roots.newton_chandrupatla(F, lo, hi, x0=x0, xtol=1e-16, rtol=2 * common.EPS, patience=4)


def op_point(cell: Cell, x: float, *, use_expm1: bool, oor: str, log: jart.GuardLog | None = None,
             x0: float | None = None) -> OpPoint:
    """Operating point and reduced-flow rate f(v_m*, x) at frozen state x."""
    _check(use_expm1, oor)
    x = float(x)
    N = float(jart.N_of_x(x))
    rr = solve_vm(cell, x, use_expm1=use_expm1, x0=x0)
    vm = float(rr.x)
    d = float(cell.U) - vm
    ev = jart.evaluate(-vm, N, use_expm1=use_expm1, oor=oor, log=log)        # guards asserted here
    i = -float(ev.I)
    if cell.kind == "iso":
        load, region = i, "n/a"
    elif cell.kind == "R":
        load, region = d / float(cell.Rs), "n/a"
    else:
        load = mosfet.channel_current_scalar(cell.Vg, d, cell.K, cell.Vth)
        region = str(mosfet.region(cell.Vg, d, cell.Vth))
    rate = float(jart.f(vm, x, use_expm1=use_expm1, oor=oor)) + 0.0
    resid = i - load
    if cell.kind != "iso" and not abs(resid) <= RESIDUAL_GUARD_A:
        raise RuntimeError(f"KCL residual {resid} A above guard at x={x} ({cell.label()})")
    return OpPoint(cell.kind, x, N, vm, d, i, load, resid, rate, region, rr.n_iter, rr.n_eval, rr.n_newton,
                   rr.n_safeguard, rr.reason)


def route(cell: Cell, xs, *, use_expm1: bool, oor: str, log: jart.GuardLog | None = None) -> dict:
    """Operating points on a state grid; returns arrays."""
    pts = [op_point(cell, float(x), use_expm1=use_expm1, oor=oor, log=log) for x in np.asarray(xs, dtype=float)]
    keys = ("x", "N", "vm", "d", "i", "load", "residual_A", "rate", "n_iter", "n_eval", "n_newton", "n_safeguard")
    out = {k: np.array([getattr(p, k) for p in pts]) for k in keys}
    out["region"] = np.array([p.region for p in pts])
    return out


class Flow:
    """Reduced flow x' = g(x) = f(v_m*(x), x) with bookkeeping for every right-hand-side call."""

    def __init__(self, cell: Cell, *, use_expm1: bool, oor: str):
        _check(use_expm1, oor)
        self.cell, self.use_expm1, self.oor = cell, use_expm1, oor
        self.n_calls = 0
        self.max_abs_residual_A = 0.0
        self.vm_min = math.inf
        self.vm_max = -math.inf
        self.x_min = math.inf
        self.x_max = -math.inf
        self.guard = jart.GuardLog()

    def __call__(self, x: float) -> float:
        self.n_calls += 1
        x = float(x)
        self.x_min, self.x_max = min(self.x_min, x), max(self.x_max, x)
        if self.cell.kind == "iso":
            vm = float(self.cell.U)
            ev = jart.evaluate(-vm, float(jart.N_of_x(x)), use_expm1=self.use_expm1, oor=self.oor, log=self.guard) \
                if 0.0 < jart.N_of_x(x) else None
            r = float(jart.f(vm, x, use_expm1=self.use_expm1, oor=self.oor)) + 0.0
        else:
            p = op_point(self.cell, x, use_expm1=self.use_expm1, oor=self.oor, log=self.guard)
            vm, r = p.vm, p.rate
            self.max_abs_residual_A = max(self.max_abs_residual_A, abs(p.residual_A))
        self.vm_min, self.vm_max = min(self.vm_min, vm), max(self.vm_max, vm)
        return r

    def vec(self, xs):
        return np.array([self(float(x)) for x in np.asarray(xs, dtype=float).ravel()]).reshape(np.shape(xs))

    def stats(self) -> dict:
        return dict(n_rhs_calls=self.n_calls, max_abs_kcl_residual_A=self.max_abs_residual_A,
                    vm_min_V=self.vm_min, vm_max_V=self.vm_max, x_min=self.x_min, x_max=self.x_max,
                    jart_guard=self.guard.as_dict())
