"""Coexistence under the pulse train (14 Dec 2026): bounded-state solver of hb2, integrated neuron, 1 ms pulses every 2 ms.
sweep: the amplitude is changed in small steps while the state is carried over (up from rest, down from the conducting response);
       the state at the start of each pulse (stroboscopic map) is recorded.
basin: grid of starting states (x2, vg; x1 = 0) at 0.30 V, 1500 pulses.  trace: two starts at 0.30 V with the full gate voltage of the last pulses."""
import sys, json, time
sys.dont_write_bytecode = True
import numpy as np
from hb2 import seg, P
VTH, TP = 0.2, 2e-3; p = P["T7"]

def pulses(A, y, mode, n, keep_last=0):
    S = []; nc = []; pk = []; tr = []
    for k in range(n):
        S.append([float(y[0]), float(y[1]), float(y[2])]); kp = (0, 1e9) if k >= n - keep_last else None
        y, mode, tin, s1, p1 = seg(p, A, k * TP, (k + 0.5) * TP, y, mode, max_step=TP / 4, keep=kp)
        y, mode, tin2, s2, p2 = seg(p, 0.0, (k + 0.5) * TP, (k + 1) * TP, y, mode, max_step=TP / 4, keep=kp)
        nc.append(len(tin)); pk.append(max(s1["vg_max"], s2["vg_max"]))
        if kp: tr += p1 + p2
    S = np.array(S); nc = np.array(nc); pk = np.array(pk); ev = (pk > VTH) & (S[:, 2] < VTH)
    return y, mode, S, nc, ev, tr

def job(a):
    t0 = time.time()
    try:
        if a[0] == "sweep":
            _, d, amps, n = a; y = np.zeros(3); mode = 0; out = []
            for A in amps:
                y, mode, S, nc, ev, _ = pulses(A, y, mode, n); h = n - 300
                out.append(dict(A=A, ev_tail=float(ev[h:].mean()), contact_tail=float((nc[h:] > 0).mean()), S_tail=np.round(S[-60:], 6).tolist(), ev_total=int(ev.sum())))
                with open("hb6_sweep_%s.json" % d, "w") as f: json.dump(out, f)
            return dict(ok=True, job="sweep", d=d, wall=time.time() - t0)
        if a[0] == "basin":
            _, A, x2_0, vg_0, n = a; y, mode, S, nc, ev, _ = pulses(A, np.array([0.0, x2_0, vg_0]), 0, n); h = n - 300
            return dict(ok=True, job="basin", A=A, x2_0=x2_0, vg_0=vg_0, ev_tail=float(ev[h:].mean()), contact_tail=float((nc[h:] > 0).mean()), events=int(ev.sum()), S_end=np.round(S[-12:], 6).tolist(), wall=round(time.time() - t0, 1))
        if a[0] == "trace":
            _, tag, A, x2_0, vg_0, n = a; y, mode, S, nc, ev, tr = pulses(A, np.array([0.0, x2_0, vg_0]), 0, n, keep_last=20)
            t = np.concatenate([q[0] for q in tr]); Y = np.hstack([q[1] for q in tr]); i = np.unique(np.round(np.linspace(0, len(t) - 1, 40000)).astype(int)) if len(t) > 40000 else np.arange(len(t))
            np.savez("hb6_trace_%s.npz" % tag, t=t[i], y=Y[:, i], S=S, nc=nc, ev=ev); return dict(ok=True, job="trace", tag=tag, ev_tail=float(ev[-300:].mean()), wall=time.time() - t0)
    except Exception as e:
        return dict(ok=False, args=str(a)[:200], err=repr(e)[:300])

if __name__ == "__main__":
    from multiprocessing import Pool
    amps = [float(v) for v in np.round(np.arange(0.20, 0.3601, 0.0025), 4)]
    jobs = [("sweep", "up", amps, 1500), ("sweep", "down", amps[::-1], 1500), ("trace", "lo", 0.30, 0.40, 0.0, 1500), ("trace", "hi", 0.30, 0.90, 0.0, 1500)]
    for x2 in np.linspace(0.0, 0.96, 41):
        for vg in np.linspace(0.0, 0.30, 31): jobs.append(("basin", 0.30, float(round(x2, 4)), float(round(vg, 4)), 1500))
    with Pool(64) as pool, open("hb6.jsonl", "w") as f:
        for r in pool.imap_unordered(job, jobs): f.write(json.dumps(r) + "\n"); f.flush()
    print("done all", flush=True)
