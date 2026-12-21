"""Primary S07 section 4.5 classifier using solver events and trajectory diagnostics."""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.signal import peak_prominences

from . import neuron as nm
from .s7_contacts import ev_x_contact_list


EQUILIBRIUM_LIMIT = 1e-6


def classification_windows(protocol_kind, *, pilot=False, horizon=None, full=True):
    """Return (T_tr, T_obs) in seconds. An extended full DC run keeps the default cut."""
    if pilot:
        if horizon is None:
            raise ValueError("a C3 pilot classification needs its realised horizon")
        return float(horizon) / 2, float(horizon)
    if protocol_kind == "DC":
        return 1.5, 3.0 if horizon is None else float(horizon)
    return 1.0, (3.0 if full else 1.5) if horizon is None else float(horizon)


def _state(record):
    return [record["F"], record["R"], record["V"]]


def _spikes(events, code, rearm):
    armed = True
    for event in events:
        if event["code"] == code and event["direction"] > 0 and armed:
            yield event
            armed = False
        if event["code"] == rearm and event["direction"] < 0:
            armed = True


def _convergence(states, p, scale):
    """Apply A07.18 to the last ten p-step return differences."""
    if len(states) < p + 10:
        return dict(converged=False, reason="fewer than ten return differences")
    s = np.asarray(states[-(p + 10):]) / scale
    delta = np.max(np.abs(s[p:] - s[:-p]), axis=1)
    if np.all(delta <= EQUILIBRIUM_LIMIT):
        return dict(converged=True, differences=delta.tolist(), ratio=None, limit=None)
    # For positive differences, strict decrease is equivalent to a ratio below one.
    prev, nxt = delta[:-1], delta[1:]
    if not (np.all(delta > 0) and np.all(nxt < prev)):
        return dict(converged=False, differences=delta.tolist(), reason="differences do not decrease")
    centered = prev - prev.mean()
    ratio = float(np.dot(centered, nxt - nxt.mean()) / np.dot(centered, centered))
    limit = max(0.0, float((nxt.mean() - ratio * prev.mean()) / (1.0 - ratio))) if ratio < 1 else None
    return dict(converged=0 <= ratio < 1 and limit <= EQUILIBRIUM_LIMIT,
                differences=delta.tolist(), ratio=ratio, limit=limit)


def _cv(isi):
    return float(np.std(isi) / np.mean(isi)) if len(isi) and np.mean(isi) > 0 else None


def _periods(isi):
    periods = []
    if len(isi) >= 10 and (cv := _cv(isi[-10:])) is not None and cv <= 1e-3:
        periods.append(1)
    for p in range(1, 9):
        if p not in periods and len(isi) >= 2 * p and np.all(np.abs(isi[p:] - isi[:-p]) <= 1e-4 * isi[:-p]):
            periods.append(p)
    return periods


def response_trend(values):
    """Report the first qualifying run of at least three successive response intervals."""
    values = np.asarray(values)
    for i in range(len(values) - 2):
        if values[i] <= 0:
            continue
        sign = np.sign(values[i + 1] - values[i])
        if not sign:
            continue
        j = i + 1
        while j + 1 < len(values) and np.sign(values[j + 1] - values[j]) == sign:
            j += 1
        ratio = float(values[j] / values[i])
        if j - i >= 2 and (ratio <= 0.9 or ratio >= 1.1):
            label = "sensitization" if sign < 0 else "adaptation"
            return dict(label=label, last_first=ratio, start_index=i, end_index=j)
    return dict(label="no monotone trend")


def _integration_time_trend(spikes, strobes, period):
    """Check onset-to-first-event times on consecutive pulses."""
    onsets = {s["pulse_index"]: s["t"] for s in strobes if s.get("pulse_index") is not None}
    latencies = {}
    for event in spikes:
        k = event.get("pulse_index")
        if k is None or k in latencies or event.get("phase", "on") != "on":
            continue
        latency = event["t"] - onsets.get(k, k * period)
        if 0 <= latency < period:
            latencies[k] = latency

    gaps = np.flatnonzero(np.diff(list(latencies)) != 1) + 1
    offset = 0
    for times in np.split(list(latencies.values()), gaps):
        trend = response_trend(times)
        if trend["label"] != "no monotone trend":
            trend["start_index"] += offset
            trend["end_index"] += offset
            return trend
        offset += len(times)
    return dict(label="no monotone trend")


def peak_prominence_by_time(events, steps):
    """Estimate prominence on accepted knots augmented with solver-located maxima."""
    peaks = [e for e in events if e["code"] == "EV-PK"]
    if not peaks:
        return {}
    # Zeros on a constant stretch can be reported as solver roots. They have no prominence.
    points = dict(zip(steps["t"], steps["y"][2]))
    points.update((e["t"], e["V"]) for e in peaks)
    t = np.array(sorted(points))
    V = np.array([points[x] for x in t])
    indices = np.unique(np.searchsorted(t, [e["t"] for e in peaks]))
    inside = indices[(indices > 0) & (indices < len(V) - 1)]
    maxima = inside[(V[inside] >= V[inside - 1]) & (V[inside] >= V[inside + 1])
                    & ((V[inside] > V[inside - 1]) | (V[inside] > V[inside + 1]))]
    # A plateau edge can still have zero prominence.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="some peaks have a prominence of 0")
        prominence = peak_prominences(V, maxima)[0]
    return dict(zip(t[maxima], prominence))


def terminal_equilibrium(state, p, variant, vin, mode):
    """Refine a nearby DC equilibrium using A.5 and test its active-mode stability."""
    if mode == nm.MODE_HOLD:
        R = p.beta / (p.beta + p.gamma2)
        candidate = (1.0 - R, R, vin * p.Rc / (p.Rc + p.Ron))
        if nm.contact_H(*candidate, vin, p, variant.field) <= 0:
            return []
        eig = [-p.beta - p.gamma2, -(1 / p.Ron + 1 / p.Rc) / p.Cg]
    else:
        # Use the same scalar nullcline as S7-E1. Only a nearby root matters here.
        ff = p.gamma2 / (p.beta + p.gamma2)

        def at_x(x):
            rd = nm.resistance(x, p, variant)[0]
            V = vin * p.Rc / (p.Rc + rd)
            return np.array([ff * x, (1 - ff) * x, V])

        def residual(x):
            F, _, V = at_x(x)
            return -(p.gamma1 + p.beta) * F + p.mu * nm.field_E(x, V, vin, p, variant.field)

        center = sum(state[:2])
        lo = max(0.0, center - 2 * EQUILIBRIUM_LIMIT)
        hi = center + 2 * EQUILIBRIUM_LIMIT
        if hi < lo:
            return []
        grid = np.linspace(lo, hi, 17)
        values = [residual(x) for x in grid]
        roots = [x for x, f in zip(grid, values) if f == 0.0]
        roots.extend(brentq(residual, a, b, xtol=1e-14)
                     for a, b, f, g in zip(grid, grid[1:], values, values[1:]) if f * g < 0.0)
        out = []
        for x in roots:
            rd = nm.resistance(x, p, variant)[0]
            if rd <= 0 or (variant.contact == "K4" and x >= 1) or (
                    variant.contact == "guard" and rd <= variant.R_guard):
                continue
            candidate = at_x(x)
            eig = np.linalg.eigvals(nm.jacobian_full(vin, *candidate, p, variant))
            out.append(dict(state=candidate, eigenvalues=eig))
        return out
    return [dict(state=candidate, eigenvalues=eig)]


def _locked(strobes, full, spikes, scale):
    """Find the minimal repeating pulse count pattern over the last 20 q pulses."""
    counts = {}
    for e in spikes:
        k = e.get("pulse_index")
        counts[k] = counts.get(k, 0) + 1
    for q in range(1, min(16, len(full) // 20) + 1):
        selected = full[-20 * q:]
        k = [s["pulse_index"] for s in selected]
        if k[-1] - k[0] != len(k) - 1:
            continue
        pattern = np.array([counts.get(i, 0) for i in k]).reshape(20, q)
        if pattern[0].sum() and np.all(pattern == pattern[0]):
            p = int(pattern[0].sum())
            strobe = _convergence([_state(s) for s in strobes], q, scale)
            return dict(p=p, q=q, strobe=strobe, pattern=pattern[0].tolist())
    return None


def _held_high(events, code, initial_high, off_phases, cut, end):
    crossings = [e for e in events if e["code"] == code]
    phases = [(max(a, cut), b) for a, b in off_phases if cut < b <= end]
    for a, b in phases:
        prior = [e for e in crossings if e["t"] <= a]
        high = prior[-1]["direction"] > 0 if prior else initial_high
        if not high or any(e["direction"] < 0 and a < e["t"] <= b for e in crossings):
            return False
    return bool(phases)


def classify(events, *, code, level, vin, initial_state, final_state, T_tr, T_obs,
             stop_reason="t_end", equilibria=(), rearm=None, peak_prominence=None,
             strobes=(), period=None, off_phases=(), agreement=True, near_boundary=False,
             doubled_label=None, steady_time=None, variant=None):
    """Classify one observer. Pulsed runs supply the pulse period, strobe and off-phase data."""
    records = sorted((e for e in events if 0 <= e["t"] <= T_obs), key=lambda e: e["t"])
    contacts = None
    if "EV-X" in (code, rearm):
        contacts = ev_x_contact_list(events, variant=variant)["contacts"]
        # Use x direction even when the winning raw record was an EV-FLR root.
        records = [e for e in records if e["code"] != "EV-X"]
        records.extend(dict(c["record"], code="EV-X", direction=c["direction"])
                       for c in contacts if 0 <= c["t"] <= T_obs)
        records.sort(key=lambda e: e["t"])
    spikes = list(_spikes(records, code, rearm or code))
    late = [e for e in spikes if T_tr <= e["t"]]
    isi = np.diff([e["t"] for e in late])
    scale = np.array([1.0, 1.0, abs(vin) or 1.0])
    high = final_state[2] >= level
    result = dict(T_tr=T_tr, T_obs=T_obs, n_spikes=len(spikes), n_late=len(late),
                  high_final=bool(high), mean_isi_s=float(isi.mean()) if isi.size else None,
                  isi_cv=_cv(isi))

    def finish(label, reason=None, **extra):
        if label != "C-DX" and (not agreement or (near_boundary and doubled_label != label)):
            reason = "classification disagreement" if not agreement else "horizon test pending or disagrees"
            extra["candidate_label"] = label
            label = "C-U"
        return dict(result, label=label, reason=reason, **extra)

    if stop_reason.startswith("domain_exit") or any(e["code"].startswith("EV-DOM") for e in records):
        return finish("C-DX", "domain exit")
    if stop_reason != "t_end":
        return finish("C-U", stop_reason)

    trend_spikes = [e for e in spikes if steady_time is not None and e["t"] < steady_time]
    trend_input = np.diff([e["t"] for e in trend_spikes])
    if period is not None:
        pulses = [e.get("pulse_index") for e in trend_spikes]
        trend_input = np.diff(pulses) if all(k is not None for k in pulses) else []
    result["trend"] = response_trend(trend_input)
    if period is not None:
        if len(trend_spikes) >= 4 and result["trend"]["label"] == "no monotone trend":
            strobes = tuple(strobes)
            result["trend"] = _integration_time_trend(trend_spikes, strobes, period)
        strobe = [s for s in strobes if T_tr <= s["t"] < T_obs]
        if _held_high(records, code, initial_state[2] >= level, off_phases, T_tr, T_obs):
            return finish("C-PH")
        if not late:
            conv = _convergence([_state(s) for s in strobe], 1, scale)
            return finish("C-PT" if spikes and conv["converged"] else "C-PS", strobe=conv)
        full = [s for s in strobe if s["t"] + period <= T_obs + 4 * math.ulp(T_obs)]
        lock = _locked(strobe, full, late, scale)
        if lock:
            if lock["strobe"]["converged"]:
                return finish("C-PL", locking_ratio=f"{lock['p']}:{lock['q']}", locking=lock)
            return finish("C-U", "repeating pulse pattern with unconverged strobes", locking=lock,
                          next_horizon_s=2 * T_obs)
        if len(full) < 20 * 16:
            return finish("C-U", "insufficient complete pulses to test through q=16")
        return finish("C-PI")

    distances = [
        (float(np.max(np.abs(np.asarray(final_state) - eq["state"]) / scale)), eq["state"][2] >= level)
        for eq in equilibria if len(eq["eigenvalues"]) and np.all(np.real(eq["eigenvalues"]) < 0)
    ]
    distance, eq_high = min(distances, default=(math.inf, False))
    settled = distance <= EQUILIBRIUM_LIMIT
    result["stable_equilibrium_distance"] = distance if math.isfinite(distance) else None
    n_peaks = sum(T_tr <= t <= T_obs and p >= 0.002 for t, p in (peak_prominence or {}).items())
    result["n_prominent_peaks"] = n_peaks
    if n_peaks >= 20 and len(late) < 2:
        return finish("C-SG")
    if not spikes and settled:
        return finish("C-Q")
    if spikes and settled:
        last = spikes[-1]["t"]
        last_isi = last - spikes[-2]["t"] if len(spikes) >= 2 else 0.0
        stayed_high = high and not any(e["code"] == (rearm or code) and
                                       e["direction"] < 0 and e["t"] > last for e in records)
        if len(spikes) == 1 and stayed_high and eq_high:
            return finish("C-L")
        if T_obs - last >= max(10 * last_isi, 1.0):
            return finish("C-TS-L" if high else "C-TS-Q")
        if stayed_high and eq_high:
            return finish("C-L")
    if len(late) >= 20:
        periods = _periods(isi)
        if contacts is None:
            contacts = ev_x_contact_list(events, variant=variant)["contacts"]
        section_states = {
            "EV-OUT": [_state(e) for e in records
                       if e["code"] == "EV-OUT" and e["direction"] > 0 and T_tr <= e["t"]],
            "EV-X": [_state(c["record"]) for c in contacts
                     if c["direction"] > 0 and max(0, T_tr) <= c["t"] <= T_obs],
        }
        candidates = periods or range(1, 9)
        sections = {section: {q: _convergence(states, q, scale) for q in candidates}
                    for section, states in section_states.items()}
        converged_periods = {q for d in sections.values() for q, c in d.items() if c["converged"]}
        if periods and converged_periods:
            return finish("C-SO", period_p=min(converged_periods), returns=sections)
        if not periods and not converged_periods:
            return finish("C-IR", returns=sections)
        return finish("C-U", "ISI and return convergence tests disagree", candidate_periods=periods, returns=sections)
    if late and (len(late) >= 2 or not high):
        next_horizon = next((h for h in (6.0, 12.0) if h > T_obs), None)
        return finish("C-U", "slow oscillation candidate", next_horizon_s=next_horizon)
    if high:
        return finish("C-U", "high, unresolved")
    return finish("C-U", "stable equilibrium or sustained response not established")


def classify_dc_run(res, events, steps, p, variant, observers, vin, horizon, final_state, mode, *, pilot, trend_at_cut=False):
    """Classify every configured readout, including hysteresis and threshold sensitivities."""
    if observers is None:
        return {}
    cut, end = classification_windows("DC", pilot=pilot, horizon=horizon)
    equilibria = terminal_equilibrium(final_state, p, variant, vin, mode) if res["stop_reason"] == "t_end" else []
    peaks = peak_prominence_by_time(events, steps)
    out = {}
    levels = dict(observers.levels())
    for label in levels:
        code = "EV-OUT" if label.startswith("EV-OUT-h") else label
        out[label] = classify(events, code=code, level=levels[code], vin=vin,
                              initial_state=steps["y"][:, 0], final_state=final_state,
                              T_tr=cut, T_obs=end, stop_reason=res["stop_reason"],
                              equilibria=equilibria, rearm=label, peak_prominence=peaks,
                              steady_time=cut if pilot or trend_at_cut else None, variant=variant)
    return out
