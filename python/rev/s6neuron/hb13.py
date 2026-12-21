"""Conducting response followed for 10000 pulses per amplitude, 0.278 to 0.2975 V (15 Dec 2026). Every run starts from the conducting state at 0.2975 V."""
import sys, json, time
sys.dont_write_bytecode = True
import numpy as np, hb6
def job(a):
    A, y0 = a
    try:
        y, m, S, nc, ev, _ = hb6.pulses(A, np.array(y0, float), 0, 10000)
        return dict(ok=True, A=A, contact_tail=float((nc[-5000:] > 0).mean()), ev_tail=float(ev[-5000:].mean()), S_tail=np.round(S[-60:], 6).tolist())
    except Exception as e: return dict(ok=False, A=A, err=repr(e)[:200])
if __name__ == "__main__":
    from multiprocessing import Pool
    y0 = [r for r in json.load(open("hb6_sweep_down.json")) if abs(r["A"] - 0.2975) < 1e-9][0]["S_tail"][-1]
    J = [(round(0.278 + 0.0005 * k, 4), y0) for k in range(40)]
    with Pool(40) as p, open("hb13.jsonl", "w") as f:
        for r in p.imap_unordered(job, J): f.write(json.dumps(r) + "\n"); f.flush()
    print("done all", flush=True)
