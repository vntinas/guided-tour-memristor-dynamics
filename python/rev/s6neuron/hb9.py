"""Onset of firing from rest (14 Dec 2026): integrated neuron, 1 ms pulses every 2 ms, 20000 pulses from rest at amplitudes between 0.21 V and 0.2125 V."""
import sys, json, time
sys.dont_write_bytecode = True
import numpy as np
import hb6
def job(A):
    t0 = time.time(); y, mode, S, nc, ev, _ = hb6.pulses(A, np.zeros(3), 0, 20000); c = np.flatnonzero(nc > 0)
    return dict(A=A, first=int(c[0]) + 1 if len(c) else None, contact_tail=float((nc[-2000:] > 0).mean()), ev_tail=float(ev[-2000:].mean()), x2=[float(S[k, 1]) for k in (4999, 9999, 14999, 19000, 19999)], wall=round(time.time() - t0))
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(5) as pool, open("hb9.jsonl", "w") as f:
        for r in pool.imap_unordered(job, [0.2105, 0.211, 0.2115, 0.212, 0.2125]): f.write(json.dumps(r) + "\n"); f.flush()
    print("done all", flush=True)
