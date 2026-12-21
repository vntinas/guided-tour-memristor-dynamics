"""Section 6 neuron with the state bounded at x = 1 (boundary condition), all runs for the figures (13 Dec 2026).
Free mode (x < 1): printed equations of Zhao et al. Bound mode: x = 1 (x1 = 1 - x2), resistance Ron; the state stays on the
bound while the printed equations give dx/dt > 0 there, and leaves when that rate falls through zero. Event-based, LSODA.
Jobs: const (constant input from rest), down (started on the spiking state), fast (residue held fixed), train (pulses), map (design-map points)."""
import sys, json, time
sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp
from nmodel import P, Rd
_trap = getattr(np, "trapezoid", None) or np.trapz
RT, AT = 1e-8, [1e-11, 1e-11, 1e-10]

def rhs3(t, y, p, V):
    x1, x2, vg = y; x = x1 + x2; E = (V - vg) / (p["al"] + abs(1 - x)) if V > vg else 0.0
    return [-(p["g1"] + p["be"]) * x1 + p["mu"] * E, -p["g2"] * x2 + p["be"] * x1, ((V - vg) / Rd(x, p) - vg / p["Rc"]) / p["Cg"]]

def hout(x1, x2, vg, p, V, frozen):
    d1 = -(p["g1"] + p["be"]) * x1 + p["mu"] * max(V - vg, 0.0) / p["al"]
    return d1 if frozen else d1 - p["g2"] * x2 + p["be"] * x1

def fbound(t, y, p, V, frozen):
    x2, vg = y; return [0.0 if frozen else p["be"] * (1 - x2) - p["g2"] * x2, ((V - vg) / p["Ron"] - vg / p["Rc"]) / p["Cg"]]

def rhs3f(t, y, p, V):
    d = rhs3(t, y, p, V); d[1] = 0.0; return d

def seg(p, V, t0, t1, y, mode, frozen=False, keep=None, max_step=2e-3, cap=200000):
    """integrate from t0 to t1 at constant input V. y = [x1, x2, vg]. Returns y, mode, contact times, stats, pieces."""
    t = t0; y = np.array(y, float); tin = []; st = dict(vg_max=-np.inf, vg_min=np.inf, x_min=np.inf, x_max=-np.inf, x2i=0.0, x1i=0.0, dwell=0.0)
    ev_hit = lambda t, y, p, V: y[0] + y[1] - 1.0
    ev_hit.terminal = True; ev_hit.direction = 1
    ev_out = lambda t, y, p, V, fr: hout(1 - y[0], y[0], y[1], p, V, fr)
    ev_out.terminal = True; ev_out.direction = -1
    f3 = rhs3f if frozen else rhs3; pieces = []; n = 0
    while t < t1 and n < cap:
        n += 1
        if mode == 1 and hout(1 - y[1], y[1], y[2], p, V, frozen) <= 0:   # input changed while on the bound: the state leaves at once
            mode = 0; y[0] = 1.0 - y[1] - 1e-13
        if mode == 0:
            s = solve_ivp(f3, (t, t1), y, method="LSODA", args=(p, V), rtol=RT, atol=AT, events=ev_hit, max_step=max_step); ts = s.t; ys = s.y
        else:
            s = solve_ivp(fbound, (t, t1), [y[1], y[2]], method="LSODA", args=(p, V, frozen), rtol=RT, atol=AT[1:], events=ev_out, max_step=max_step)
            ts = s.t; ys = np.vstack([1 - s.y[0], s.y[0], s.y[1]])
        X = ys[0] + ys[1]; st["vg_max"] = max(st["vg_max"], ys[2].max()); st["vg_min"] = min(st["vg_min"], ys[2].min()); st["x_min"] = min(st["x_min"], X.min()); st["x_max"] = max(st["x_max"], X.max())
        if len(ts) > 1: st["x2i"] += _trap(ys[1], ts); st["x1i"] += _trap(ys[0], ts)
        if mode == 1: st["dwell"] += ts[-1] - ts[0]
        if keep is not None and ts[-1] >= keep[0] and ts[0] <= keep[1]: pieces.append((ts, ys))
        t = ts[-1]; y = ys[:, -1].copy()
        if s.status != 1: break
        if mode == 0:
            y[0] = 1.0 - y[1]
            if hout(y[0], y[1], y[2], p, V, frozen) > 0: mode = 1; tin.append(t)
            else: y[0] -= 1e-12
        else:
            mode = 0; y[0] = 1.0 - y[1] - 1e-13
    st["capped"] = bool(n >= cap); return y, mode, tin, st, pieces

def summary(tin, tail0, T, st):
    r = dict(vg_min=float(st["vg_min"]), vg_max=float(st["vg_max"]), x_min=float(st["x_min"]), x_max=float(st["x_max"]), x2_mean=float(st["x2i"] / (T - tail0)), x1_mean=float(st["x1i"] / (T - tail0)),
             dwell_frac=float(st["dwell"] / (T - tail0)), capped=st["capped"])
    k = np.array([a for a in tin if a >= tail0])
    if len(k) > 3: d = np.diff(k); r.update(period=float(d.mean()), period_min=float(d.min()), period_max=float(d.max()), n_tail=int(len(k)))
    return r

def run_const(key, V, T, y0=(0, 0, 0), tail=0.3, frozen=False, keep=None, p=None):
    p = p or P[key]; t0w = time.time()
    y, mode, tin1, st1, _ = seg(p, V, 0.0, T - tail, y0, 0, frozen)
    y, mode, tin2, st2, pieces = seg(p, V, T - tail, T, y, mode, frozen, keep=keep)
    r = dict(key=key, Vin=V, T=T, n_contacts=len(tin1) + len(tin2), y_end=[float(a) for a in y], mode_end=mode, wall=time.time() - t0w); r.update(summary(tin2, T - tail, T, st2))
    if tin1 or tin2: r["t_first"] = float((tin1 + tin2)[0])
    if len(tin1) > 5: r["t_spikes_head"] = [float(a) for a in tin1[:400]]
    if pieces: r["_t"] = np.concatenate([a for a, _ in pieces]); r["_y"] = np.hstack([b for _, b in pieces])
    return r

def job(a):
    kind = a[0]
    try:
        if kind in ("const", "down"):
            _, key, V, T, y0 = a; r = run_const(key, V, T, y0); r["job"] = kind
        elif kind == "fast":
            _, key, V, x2 = a; r = run_const(key, V, 0.6, (0.0, x2, 0.0), tail=0.2, frozen=True); r["job"] = "fast"; r["x2"] = x2
            r2 = run_const(key, V, 0.6, (max(1 - x2 - 1e-3, 0.0), x2, V * 0.99), tail=0.2, frozen=True); r["hi"] = {k: r2[k] for k in ("vg_min", "vg_max", "x_min", "x_max", "x1_mean", "dwell_frac") if k in r2}; r["hi"]["period"] = r2.get("period")
        elif kind == "train":
            _, key, A, Tp, n = a; p = P[key]; y = np.zeros(3); mode = 0; t0w = time.time(); rec = dict(vg_peak=[], vg_start=[], x2_start=[], nc=[], x_peak=[])
            for k in range(n):
                rec["vg_start"].append(float(y[2])); rec["x2_start"].append(float(y[1]))
                y, mode, tin, st, _ = seg(p, A, k * Tp, (k + 0.5) * Tp, y, mode, max_step=Tp / 4)
                pk = st["vg_max"]; xp = st["x_max"]; nc = len(tin)
                y, mode, tin, st, _ = seg(p, 0.0, (k + 0.5) * Tp, (k + 1) * Tp, y, mode, max_step=Tp / 4)
                rec["vg_peak"].append(float(max(pk, st["vg_max"]))); rec["x_peak"].append(float(xp)); rec["nc"].append(nc)
            r = dict(job="train", key=key, A=A, Tp=Tp, n=n, wall=time.time() - t0w, **rec)
        elif kind == "map":
            _, tag, Rc, V, y0 = a; p = dict(P["T7"], Rc=Rc); r = run_const("T7", V, 1.2, y0, tail=1.2 - 1e-9, keep=(0, 1.2), p=p)
            t_, y_ = r.pop("_t"), r.pop("_y"); i = np.unique(np.round(np.linspace(0, len(t_) - 1, 60000)).astype(int)) if len(t_) > 60000 else np.arange(len(t_))
            np.savez("hb_map_%s.npz" % tag, t=t_[i], y=y_[:, i]); r.update(job="map", tag=tag, Rc=Rc)
        elif kind == "trace":
            _, key, V, T, win = a; r = run_const(key, V, T, keep=(T - win, T), tail=win); t_, y_ = r.pop("_t"), r.pop("_y"); np.savez("hb_trace_%s_%03d.npz" % (key, round(V * 1000)), t=t_, y=y_); r["job"] = "trace"
        r["ok"] = True; return r
    except Exception as e:
        return dict(job=kind, args=[str(q) for q in a[1:]], ok=False, err=repr(e)[:300])

if __name__ == "__main__":
    from multiprocessing import Pool
    Y15 = (0.336, 0.663, 0.14)   # near the spiking state at 0.15 V (bounded state), refined by the run itself
    jobs = []
    for V in [0.1069, 0.10695, 0.107, 0.1072, 0.1075, 0.108, 0.109, 0.11, 0.112, 0.115, 0.12, 0.125, 0.13, 0.135, 0.14, 0.145, 0.15, 0.155, 0.1575, 0.16, 0.1625, 0.165, 0.17, 0.175, 0.18, 0.19, 0.2, 0.225, 0.25,
              0.275, 0.3, 0.35, 0.4, 0.45, 0.47, 0.48, 0.485, 0.49, 0.5, 0.6]:
        T = 40.0 if V < 0.1071 else 16.0 if V < 0.1085 else 8.0 if V < 0.113 else 4.0 if V < 0.13 else 3.0
        jobs.append(("const", "T7", V, T, (0, 0, 0)))
    for V in [0.211, 0.2125, 0.215, 0.22, 0.225, 0.23, 0.235, 0.24, 0.2425, 0.245, 0.26]: jobs.append(("const", "T1", V, 20.0 if V < 0.213 else 8.0, (0, 0, 0)))
    for V in np.round(np.arange(0.070, 0.1071, 0.001), 4): jobs.append(("down", "T7", float(V), 6.0, Y15))
    for V in np.round(np.arange(0.150, 0.2001, 0.0025), 4): jobs.append(("down", "T7", float(V), 4.0, Y15))        # large spikes continued upward
    for V in (0.15, 0.3):
        for x2 in np.round(np.concatenate([np.arange(0, 0.951, 0.01), np.arange(0.47, 0.53, 0.002), np.arange(0.85, 0.91, 0.002)]), 4): jobs.append(("fast", "T7", V, float(x2)))
    for A in np.round(np.arange(0.20, 1.2001, 0.01), 3): jobs.append(("train", "T7", float(A), 2e-3, 1500))
    for Tp, n in ((0.5e-3, 3000), (0.7e-3, 2500), (1e-3, 2000), (1.4e-3, 1800), (2.8e-3, 1200), (4e-3, 1000), (5.6e-3, 800), (8e-3, 600)):
        for A in np.round(np.arange(0.20, 1.2001, 0.02), 3): jobs.append(("train", "T7", float(A), Tp, n))
    for A in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2): jobs.append(("train", "T1", A, 2e-3, 600))
    jobs += [("map", "1", 1e9, 0.03, (0, 0, 0)), ("map", "2", 1e9, 0.15, (0, 0, 0)), ("map", "3", 1e9, 0.7, (0, 0, 0)), ("map", "4a", 60e6, 0.06, (0, 0, 0)), ("map", "4b", 60e6, 0.06, (0.2, 0.79, 0.98 * 0.06))]
    jobs += [("trace", "T7", 0.15, 3.0, 0.06), ("trace", "T7", 0.12, 4.0, 0.12), ("trace", "T7", 0.2, 3.0, 0.01), ("trace", "T7", 0.3, 3.0, 0.005)]
    if "trainonly" in sys.argv: jobs = [j for j in jobs if j[0] == "train"]
    jobs.sort(key=lambda a: 0 if a[0] != "train" else 1); print(len(jobs), "jobs", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 48) as pool, open("hb2_train.jsonl" if "trainonly" in sys.argv else "hb2.jsonl", "w") as f:
        for k, r in enumerate(pool.imap_unordered(job, jobs)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if k % 50 == 0: print("done", k, flush=True)
    print("done all", flush=True)
