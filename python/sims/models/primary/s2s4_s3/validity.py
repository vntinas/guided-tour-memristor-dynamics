"""DEC-VALIDITY-BANDS bookkeeping of unit s3 (blind family R-G).

Fitted kinetic bands on the tutorial axis (DEC-VOLT-CONV): SET ``v_m in [0.6, 1.1] V``, RESET ``v_m in [-1.2, -0.9] V``.
For a SET segment at fixed controls the device voltage is a function of the state only, ``v_m(x) = U - d*(U, V_g, x)``,
and the state moves monotonically, so the fraction of ``|dx|`` accumulated inside a band is the Lebesgue measure of
``{x in [x_a, x_b] : v_m(x) in band}`` divided by ``x_b - x_a``.  The band edges inside the interval are located by
Ridders roots of ``v_m(x) - edge`` (bracketed on a dense scan), not by sampling.  The algebraic temperature ``T`` and
``|gamma|`` come from the gate-passed ``jart.evaluate`` at the operating points.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import ridder

from . import core
from partii_models import jart

SET_BAND = jart.SET_BAND_VM
RESET_BAND = jart.RESET_BAND_VM


def _in_band(v):
    v = np.asarray(v)
    return ((v >= SET_BAND[0]) & (v <= SET_BAND[1])) | ((v >= RESET_BAND[0]) & (v <= RESET_BAND[1]))


def operating_diagnostics(U: float, Vg: float, xs) -> dict:
    """``v_m``, raw algebraic ``T`` and ``gamma`` at the operating points of states ``xs``."""
    op = core.solve_kcl(U, Vg, np.asarray(xs, dtype=float))
    ev = jart.evaluate(-op.vm, jart.N_of_x(op.x), oor=core.OOR, use_expm1=core.USE_EXPM1)
    return dict(vm=op.vm, T=np.asarray(ev.T), gamma=np.asarray(ev.gamma), op=op)


def band_fraction_along_write(U: float, Vg: float, x_a: float, x_b: float, n_scan: int = 2001) -> dict:
    """Exact fraction of the state path ``[x_a, x_b]`` (either order) spent with ``v_m`` inside a fitted band."""
    lo, hi = (x_a, x_b) if x_a <= x_b else (x_b, x_a)
    if hi == lo:
        d = operating_diagnostics(U, Vg, np.array([lo]))
        inside = bool(_in_band(d["vm"])[0])
        return dict(U_V=U, Vg_V=Vg, x_a=x_a, x_b=x_b, vm_min_V=float(d["vm"].min()), vm_max_V=float(d["vm"].max()),
                    fraction_dx_in_set_band=float(inside), fraction_dx_in_any_band=float(inside), edges=[],
                    T_max_K=float(d["T"].max()), gamma_abs_max=float(np.abs(d["gamma"]).max()),
                    band_status=jart.band_status(float(d["vm"].min()), float(d["vm"].max())))
    xs = np.linspace(lo, hi, n_scan)
    d = operating_diagnostics(U, Vg, xs)
    vm = d["vm"]
    edges = []
    for level in (SET_BAND[0], SET_BAND[1], RESET_BAND[0], RESET_BAND[1]):
        s = vm - level
        idx = np.nonzero(np.sign(s[:-1]) * np.sign(s[1:]) < 0)[0]
        for i in idx:
            xr = ridder(lambda x: float(core.solve_kcl(U, Vg, x).vm) - level, xs[i], xs[i + 1], xtol=1e-15,
                        rtol=4 * np.finfo(float).eps)
            edges.append(dict(level_V=level, x=float(xr)))
    cuts = np.unique(np.concatenate([[lo, hi], [e["x"] for e in edges]]))
    meas_set = 0.0
    meas_any = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        vmid = float(core.solve_kcl(U, Vg, 0.5 * (a + b)).vm)
        if SET_BAND[0] <= vmid <= SET_BAND[1]:
            meas_set += b - a
        if _in_band(vmid):
            meas_any += b - a
    L = hi - lo
    return dict(U_V=U, Vg_V=Vg, x_a=x_a, x_b=x_b, vm_min_V=float(vm.min()), vm_max_V=float(vm.max()),
                fraction_dx_in_set_band=meas_set / L, fraction_dx_in_any_band=meas_any / L, edges=edges,
                T_max_K=float(d["T"].max()), T_min_K=float(d["T"].min()),
                gamma_abs_max=float(np.abs(d["gamma"]).max()),
                band_status=jart.band_status(float(vm.min()), float(vm.max())), n_scan=n_scan)


def run_entry(name: str, kind: str, vm_min: float, vm_max: float, *, T_max: float | None = None,
              gamma_abs_max: float | None = None, fraction_set: float | None = None, extra: dict | None = None) -> dict:
    """One DEC-VALIDITY-BANDS log entry."""
    st = jart.band_status(vm_min, vm_max)
    e = dict(run=name, kind=kind, vm_min_V=vm_min, vm_max_V=vm_max, inside_fitted_band=st["inside_fitted_band"],
             label=("inside fitted kinetic band" if st["inside_fitted_band"] else "model extrapolation"),
             T_max_K=T_max, gamma_abs_max=gamma_abs_max, fraction_dx_in_set_band=fraction_set)
    if extra:
        e.update(extra)
    return e
