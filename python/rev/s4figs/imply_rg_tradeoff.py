"""IMPLY R_G trade-off sweep (Vasilis, 6 Dec 2026: R_G on x, operation time on y, one line for case 00 entering the
logical-1 region and one for case 10 leaving the logical-0 region; plus x_Q at a fixed time against R_G).

Read-only use of the primary s4imp model, as in imply_design_sweep.py. For each source pair and each R_G, inputs 00
and 10 are integrated from the nominal start and from the 9 offset starts (x_P, x_Q each -0.01, 0, +0.01).
Stored per run: x_P(t), x_Q(t) on TS, and the running maxima of device voltage and local rate (screens).
Output: s4figs/data/imply_rg_tradeoff.npz
"""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool

sys.dont_write_bytecode = True
SIMS = Path(_REPO + "/sims")
sys.path.insert(0, str(SIMS / "models" / "primary"))
OUT = Path(__file__).resolve().parent / "data"

TS = np.logspace(-10, -2, 801)
PAIRS = ((1.6, 1.5), (2.0, 1.5))
RS = np.geomspace(8e3, 60e3, 57)
OFF = (-0.01, 0.0, 0.01)
ENC = {"0": 0.1, "1": 0.8}


def task(args):
    VQ, VP, R, pq, dp, dq = args
    from s2s4_s4imp import traj as tj
    Orig = tj.ImplySystem if not hasattr(tj, "_OrigSys") else tj._OrigSys
    tj._OrigSys = Orig
    tj.ImplySystem = lambda R_, _O=Orig: _O(R_, VP, VQ)
    x0 = np.array([ENC[pq[0]] + dp, ENC[pq[1]] + dq])
    nan = np.full(TS.size, np.nan)
    try:
        res = tj.integrate(R, x0, with_events=False, t_end=TS[-1], rtol=1e-9, atol=1e-14)
        Y = tj.states_at(res, TS)
        sysm = Orig(R, VP, VQ)
        vmax, vmin, fmax = nan.copy(), nan.copy(), nan.copy()
        for k, y in enumerate(Y.T):
            _, v, f = sysm.electrical(np.asarray(y))
            vmax[k], vmin[k], fmax[k] = np.max(v), np.min(v), np.nanmax(np.abs(f))
        return Y[0], Y[1], np.maximum.accumulate(vmax), np.minimum.accumulate(vmin), np.maximum.accumulate(fmax), ""
    except Exception as e:  # noqa: BLE001
        return nan, nan, nan, nan, nan, repr(e)[:160]


def main():
    jobs = [(VQ, VP, float(R), pq, dp, dq) for VQ, VP in PAIRS for R in RS for pq in ("00", "10")
            for dp in OFF for dq in OFF]
    print(len(jobs), "runs", flush=True)
    with Pool(30) as pool:
        res = pool.map(task, jobs, chunksize=4)
    shape = (len(PAIRS), RS.size, 2, 3, 3, TS.size)
    out = {n: np.array([r[i] for r in res]).reshape(shape) for i, n in enumerate(("xP", "xQ", "vmax", "vmin", "fmax"))}
    err = [r[5] for r in res if r[5]]
    np.savez(OUT / "imply_rg_tradeoff.npz", TS=TS, RS=RS, pairs=np.array(PAIRS), **out)
    print("errors", len(err), err[:3])


if __name__ == "__main__":
    main()
