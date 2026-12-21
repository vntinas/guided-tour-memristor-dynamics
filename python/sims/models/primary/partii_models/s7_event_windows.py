"""S07 4.6 sampling on piecewise solver interpolants."""

import numpy as np

from . import neuron as nm
from .s7_contacts import ev_x_contact_list


WINDOW_CODES = ("EV-OUT", "EV-BIN")
OFFSETS = np.arange(-200, 201)
MODES = tuple(nm.MODE_CODE)


def dense_states(res, times):
    """Sample state and active segment on the right side of a restart."""
    times = np.asarray(times)
    segments = res["dense_segments"]
    indices = np.searchsorted([s[0] for s in segments], times, side="right") - 1
    y = np.full((3, times.size), np.nan)
    mode = np.full(times.size, -1, dtype=np.int8)
    vin = np.full(times.size, np.nan)
    vmax = np.full(times.size, np.nan)
    order = np.argsort(indices, kind="stable")
    splits = np.flatnonzero(np.diff(indices[order])) + 1
    for cols in np.split(order, splits):
        if not cols.size or indices[cols[0]] < 0:
            continue
        _, end, sol, active, drive, maximum = segments[indices[cols[0]]]
        cols = cols[times[cols] <= end]
        if not cols.size:
            continue
        states = sol(times[cols])
        if active != nm.MODE_FREE:
            F = 1.0 - states[0] if active == nm.MODE_HOLD else np.zeros(cols.size)
            states = np.vstack((F, states))
        y[:, cols], mode[cols], vin[cols], vmax[cols] = states, nm.MODE_CODE[active], drive, maximum
    # A map can coincide with the end of the last solved segment.
    end = times == res["t_final"]
    y[:, end] = np.asarray(res["y_final"])[:, None]
    mode[end] = nm.MODE_CODE[res["mode_final"]]
    return y, mode, vin, vmax


def event_window_centres(events, variant):
    """Return centre records in event-list order and their indices in the raw input."""
    contact_indices = {c["src_index"] for c in ev_x_contact_list(events, variant=variant)["contacts"]}
    return [(i, e) for i, e in enumerate(events)
            if i in contact_indices or e["code"] in WINDOW_CODES or e["code"].startswith(("EV-OUT-", "EV-BIN-"))]


def event_windows(res, events, horizon, p, variant):
    """Flatten clipped windows in event-list order; offsets index into the sample arrays."""
    windows = event_window_centres(events, variant)
    centres = np.asarray([e["t"] for _, e in windows], dtype=float)
    t = centres[:, None] + OFFSETS * 1e-6
    keep = (t >= res["steps"]["t"][0]) & (t <= horizon)
    offsets = np.r_[0, np.cumsum(keep.sum(axis=1))]
    t = t[keep]
    y, mode, vin, vmax = dense_states(res, t)
    for j, (_, e) in enumerate(windows):
        # Each record supplies its own centre state, including the incoming EV-X
        # and the outgoing at_jump observers at the same time.
        k = offsets[j] + np.count_nonzero(keep[j, :200])
        y[:, k] = [e["F"], e["R"], e["V"]]
        vin[k] = e["Vin"]
        if e["code"] in ("EV-X", "EV-FLR"):
            mode[k] = nm.MODE_CODE[nm.MODE_FREE]
    F, R, V = y
    x = F + R
    Rd, E, dF, dR, dV, H, Vds, Ids, printed = (np.full(t.size, np.nan) for _ in range(9))
    for i in np.flatnonzero(mode >= 0):
        active = MODES[mode[i]]
        dF[i], dR[i], dV[i], Rd[i] = nm.mode_rhs(vin[i], F[i], R[i], V[i], p, variant, active)
        E[i] = nm.field_E(x[i], V[i], vin[i], p, variant.field)
        if variant.contact == "K4":
            H[i] = nm.contact_H(F[i], R[i], V[i], vin[i], p, variant.field)
        if p.Vth is not None:
            Vds[i], Ids[i], _ = nm.readout_vds(V[i], p.Vth, p.K, p.Rl, p.Vdd, "halfK")
            printed[i], _, _ = nm.readout_vds(V[i], p.Vth, p.K, p.Rl, p.Vdd, "printed")
    Id = np.divide(vin - V, Rd, out=np.full(t.size, np.nan), where=Rd > 0.0)
    return dict(event_index=np.asarray([i for i, _ in windows], dtype=int), event_t=centres,
                offsets=offsets, t=t, F=F, R=R, V=V, x=x, mode=mode, Vin=vin, Vmax=vmax,
                Rd=Rd, E=E, Id=Id, Ic=V / p.Rc, dFdt=dF, dRdt=dR, dVdt=dV, H=H,
                Vds=Vds, Ids=Ids, Vds_printed=printed,
                field_gate_open=(vin > V) if variant.field == "G" else np.ones(t.size, dtype=bool),
                above_contact=(mode == nm.MODE_CODE[nm.MODE_HOLD]) if variant.contact == "K4" else x > 1,
                floor_active=mode == nm.MODE_CODE[nm.MODE_FLOOR], F_margin=F + nm.AUDIT_FR_MARGIN,
                R_margin=R + nm.AUDIT_FR_MARGIN, V_lower_margin=V + nm.AUDIT_V_MARGIN,
                V_upper_margin=vmax + nm.AUDIT_V_MARGIN - V)
