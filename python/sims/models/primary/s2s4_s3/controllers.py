"""Write/hold/read/hold cycle and controller rules of claims_section03.md 3.1-3.3 (blind family R-E).

One cycle function serves every rule (S3-050): write (U = 0.7 V, V_g,n, 5 us), hold (0 V, 1 us), read (0.2 V, 0.6 V,
1 us), hold (0 V, 4 us), each a separate ``solve_ivp`` solve that is actually run (holds included).  The read sample is
``y_n = T(V_g,r, d*(U_r, V_g,r, x_n))`` with ``x_n`` the state at the END of the read segment, source still on (E3.9).
Read segments are integrated in the increment variable with relative error control only (``atol = 1e-30``), so the
read-induced increment (S3-023) is resolved relative to itself; writes use the declared (rtol, atol) pair.
Comparisons with the band are inclusive (``lower <= y <= upper`` is success), as declared in 3.3.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from . import core, flows

T_WRITE = 5e-6
T_HOLD1 = 1e-6
T_READ = 1e-6
T_HOLD2 = 4e-6
PERIOD = T_WRITE + T_HOLD1 + T_READ + T_HOLD2          # 11 us
BUDGET = 80

SCHEDULES: dict[str, Callable[[int], float]] = {
    "identical": core.vg_identical,
    "stepped": core.vg_stepped,
    "coarse": core.vg_coarse,
}


def classify(y: float, lower: float, upper: float) -> str:
    """Inclusive band: success if ``lower <= y <= upper``; ``undershoot`` if ``y < lower``; ``overshoot`` if ``y > upper``."""
    if lower <= y <= upper:
        return "success"
    return "undershoot" if y < lower else "overshoot"


def cycle(x_prev: float, vg_write: float, *, integ: str = "DOP853", opts: dict | None = None,
          mons: dict | None = None, with_read: bool = True, route: str = "ode") -> dict:
    """One 11-us cycle from ``x_prev``.  ``route='ode'`` (physical time, holds run) or ``'gl'`` (time of flight for the
    write and read maps, holds as identities: a cross-check route only).  Returns the per-cycle record."""
    mons = mons or {}
    rec = dict(vg_write=vg_write, x_before=x_prev)
    if route == "ode":
        w = flows.integrate_segment(core.U_WRITE, vg_write, x_prev, T_WRITE, integ=integ, opts=opts,
                                    mon=mons.get("write"))
        h1 = flows.integrate_segment(0.0, vg_write, w.x_end, T_HOLD1, integ=integ, opts=opts, mon=mons.get("hold"))
        rec.update(x_after_write=w.x_end, z_write=w.z_end, nfev_write=w.nfev, z_hold1=h1.z_end)
        x = h1.x_end
        if with_read:
            o = dict(flows.INTEGRATORS[integ] if opts is None else opts)
            r = flows.integrate_segment(core.U_READ, core.VG_READ, x, T_READ, integ=integ, opts=o,
                                        mon=mons.get("read"), atol=flows.TINY_ATOL)
            rec.update(x_before_read=x, z_read=r.z_end, nfev_read=r.nfev)
            x = r.x_end
        else:
            rec.update(x_before_read=x, z_read=0.0, nfev_read=0)
        x_n = x
        h2 = flows.integrate_segment(0.0, core.VG_READ, x_n, T_HOLD2, integ=integ, opts=opts, mon=mons.get("hold"))
        rec.update(z_hold2=h2.z_end, x_end=h2.x_end)
    elif route == "gl":
        xw = flows.endpoint_tof(core.U_WRITE, vg_write, x_prev, T_WRITE)["x_end"]
        rec.update(x_after_write=xw, z_write=xw - x_prev, nfev_write=0, z_hold1=0.0)
        if with_read:
            xr = flows.endpoint_tof(core.U_READ, core.VG_READ, xw, T_READ)["x_end"]
        else:
            xr = xw
        rec.update(x_before_read=xw, z_read=xr - xw, nfev_read=0, z_hold2=0.0, x_end=xr)
        x_n = xr
    else:
        raise ValueError(route)
    rec["x_n"] = x_n
    y, op = core.h(x_n)
    y_mid = core.solve_kcl(core.U_READ, core.VG_READ, x_n, start="mid").T      # determinacy check (S3-022)
    rec.update(y=float(y), y_cold_mid_start=float(y_mid), read_residual_A=float(op.R), d_read=float(op.d),
               vm_read_end=float(op.vm))
    return rec


def run(rule: str, x0: float, I_star: float, *, eps: float = core.EPS_BAND, n_fixed: int | None = None,
        schedule: str | None = None, budget: int = BUDGET, integ: str = "DOP853", opts: dict | None = None,
        with_read: bool = True, route: str = "ode", mons: dict | None = None) -> dict:
    """Run a controller.

    ``rule`` in {'fixed', 'verify'}; ``schedule`` in {'identical', 'stepped', 'coarse'}.  ``fixed`` runs exactly
    ``n_fixed`` cycles and classifies the last read; ``verify`` stops at the first in-band read (success) or the first read
    above the band (overshoot), else continues; ``budget`` cycles without a stop give ``budget_exhausted``.
    """
    lower, upper = (1.0 - eps) * I_star, (1.0 + eps) * I_star
    sched = SCHEDULES[schedule]
    records = []
    x = x0
    status = None
    n_max = n_fixed if rule == "fixed" else budget
    for n in range(1, n_max + 1):
        vg = sched(n)
        rec = cycle(x, vg, integ=integ, opts=opts, mons=mons, with_read=with_read, route=route)
        rec["n"] = n
        y = rec["y"]
        rec["decision"] = classify(y, lower, upper)
        rec["margin_to_nearest_edge_A"] = min(abs(y - lower), abs(y - upper))
        records.append(rec)
        x = rec["x_end"]
        if rule == "verify":
            if lower <= y <= upper:
                status = "success"
                break
            if y > upper:
                status = "overshoot"
                break
    if rule == "fixed":
        status = records[-1]["decision"]
    elif status is None:
        status = "budget_exhausted"
    y_last = records[-1]["y"]
    return dict(rule=rule, schedule=schedule, x0=x0, eps=eps, lower_A=lower, upper_A=upper, I_star_A=I_star,
                n_writes=len(records), status=status, y_final_A=y_last,
                rel_error_percent=100.0 * (y_last - I_star) / I_star, integ=integ, route=route, with_read=with_read,
                records=records)


def apply_rule(trace: list, rule: str, I_star: float, *, eps: float = core.EPS_BAND, n_fixed: int | None = None,
               budget: int = BUDGET) -> dict | None:
    """Apply a controller rule literally to a precomputed deterministic trace (records of consecutive cycles from one
    initial state with one gate schedule, as produced by :func:`cycle`).

    Because every rule calls the same cycle function with the same inputs until it stops, the records of a rule are a
    prefix of the trace (claims03 D-05).  Returns the controller result, or ``None`` if the trace is too short to decide.
    """
    lower, upper = (1.0 - eps) * I_star, (1.0 + eps) * I_star
    recs = []
    status = None
    n_max = n_fixed if rule == "fixed" else budget
    for k, r0 in enumerate(trace[:n_max]):
        r = dict(r0)
        y = r["y"]
        r["decision"] = classify(y, lower, upper)
        r["margin_to_nearest_edge_A"] = min(abs(y - lower), abs(y - upper))
        recs.append(r)
        if rule == "verify":
            if lower <= y <= upper:
                status = "success"
                break
            if y > upper:
                status = "overshoot"
                break
    if rule == "fixed":
        if len(recs) < n_fixed:
            return None
        status = recs[-1]["decision"]
    elif status is None:
        if len(recs) < budget:
            return None
        status = "budget_exhausted"
    y_last = recs[-1]["y"]
    return dict(rule=rule, x0=recs[0]["x_before"], eps=eps, lower_A=lower, upper_A=upper, I_star_A=I_star,
                n_writes=len(recs), status=status, y_final_A=y_last,
                rel_error_percent=100.0 * (y_last - I_star) / I_star, records=recs)


def records_to_arrays(res: dict) -> dict:
    """Column arrays of a controller result (for npz)."""
    keys = ["n", "vg_write", "x_before", "x_after_write", "z_write", "z_hold1", "x_before_read", "z_read", "x_n",
            "z_hold2", "x_end", "y", "y_cold_mid_start", "read_residual_A", "vm_read_end", "margin_to_nearest_edge_A"]
    out = {k: np.array([r[k] for r in res["records"]]) for k in keys}
    out["decision"] = np.array([r["decision"] for r in res["records"]])
    return out
