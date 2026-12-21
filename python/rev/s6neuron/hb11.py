"""Basin map and two traces at 0.2975 V, in the middle of the step with one spike in every fifth pulse (14 Dec 2026). 61 x 41 starts, 2500 pulses."""
import sys, json
sys.dont_write_bytecode = True
import numpy as np
import hb6, hb7
def job(a): return hb6.job(a) if a[0] == "trace" else hb7.job(a)
if __name__ == "__main__":
    from multiprocessing import Pool
    A = 0.2975; jobs = [("trace", "lo2975", A, 0.40, 0.0, 2500), ("trace", "hi2975", A, 0.90, 0.0, 2500)]
    for x2 in np.linspace(0.0, 0.96, 61):
        for vg in np.linspace(0.0, 0.30, 41): jobs.append(("basin", A, float(round(x2, 4)), float(round(vg, 4)), 2500))
    print(len(jobs), flush=True)
    with Pool(72) as pool, open("hb11.jsonl", "w") as f:
        for r in pool.imap_unordered(job, jobs): f.write(json.dumps(r) + "\n"); f.flush()
    print("done all", flush=True)
