"""Finer runs for the Section 6.5 figure (14 Dec 2026). Bounded-state solver of hb2, integrated neuron, 1 ms pulses every 2 ms.
fine : continuation between the amplitudes of the coarse sweeps of hb6 (step 0.0005 V), each segment started from the final state of the coarse run.
low  : downward sweep continued below 0.20 V (step 0.0005 V) to find where the firing ends.
basin: 81 x 61 starting states at 0.30 V, 2500 pulses."""
import sys, json, time
sys.dont_write_bytecode = True
import numpy as np
from hb6 import pulses

def one(A, y, n, tail=300, keep=120):
    y, mode, S, nc, ev, _ = pulses(A, np.array(y, float), 0, n); h = n - tail
    return y, dict(A=A, ev_tail=float(ev[h:].mean()), contact_tail=float((nc[h:] > 0).mean()), S_tail=np.round(S[-keep:], 6).tolist(), ev_total=int(ev.sum()))

def job(a):
    t0 = time.time()
    try:
        if a[0] in ("fine", "low"):
            _, d, y, amps, n = a; out = []
            for A in amps:
                y, r = one(A, y, n); r["d"] = d; out.append(r)
            return dict(ok=True, job=a[0], d=d, rows=out, wall=round(time.time() - t0, 1))
        _, A, x2_0, vg_0, n = a; y, r = one(A, [0.0, x2_0, vg_0], n, tail=600, keep=40)
        return dict(ok=True, job="basin", x2_0=x2_0, vg_0=vg_0, wall=round(time.time() - t0, 1), **r)
    except Exception as e:
        return dict(ok=False, args=str(a)[:200], err=repr(e)[:300])

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = []
    for d, sgn in (("up", 1), ("down", -1)):
        for r in json.load(open("hb6_sweep_%s.json" % d)):
            amps = [round(r["A"] + sgn * 0.0005 * k, 4) for k in (1, 2, 3, 4)]
            jobs.append(("fine", d, r["S_tail"][-1], amps, 1500))
    r0 = [r for r in json.load(open("hb6_sweep_down.json")) if abs(r["A"] - 0.20) < 1e-9][0]
    lows = [round(0.20 - 0.0005 * k, 4) for k in range(1, 101)]
    jobs.insert(0, ("low", "down", r0["S_tail"][-1], lows, 1500))
    for x2 in np.linspace(0.0, 0.96, 81):
        for vg in np.linspace(0.0, 0.30, 61): jobs.append(("basin", 0.30, float(round(x2, 4)), float(round(vg, 4)), 2500))
    print(len(jobs), flush=True)
    with Pool(72) as pool, open("hb7.jsonl", "w") as f:
        for r in pool.imap_unordered(job, jobs): f.write(json.dumps(r) + "\n"); f.flush()
    print("done all", flush=True)
