"""IMPLY design-point pilot sweep (Vasilis, 6 Dec 2026: "don't we need to show a better imply design point?").

Read-only use of the primary s4imp model (traj.ImplySystem / traj.integrate); nothing in PartII_sims is edited.
The source voltages are set per task by replacing traj.ImplySystem in this worker process with a wrapper that
passes (V_P, V_Q); integrate() itself is unchanged. Pilot accuracy: rtol 1e-9, no kink restart, nominal inputs.

For each (V_Q, V_P, R_G) and nominal inputs 00 and 10 (0 = 0.1, 1 = 0.8):
  t00   first time x_Q of input 00 reaches 0.4 (completion of the required SET)
  t10   first time x_Q of input 10 reaches 0.2 (departure of the output that must stay 0)
  window [t00, t10] when t00 < t10; margin = log10(t10 / t00)
  screens on [0, t_mid], t_mid = sqrt(t00 t10): device voltages inside V_LIMITS, local rates below RATE_LIMIT,
          condition drift |x_P - x_P0| <= DELTA_P for both inputs
Output: s4figs/data/imply_design_sweep.npz and a short ranking in imply_design_sweep.log.
"""
import os as _os
_REPO = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_REPO, 'REPO_ROOT')): _REPO = _os.path.dirname(_REPO)
_REPO = _REPO.replace('\\', '/')
import sys
import math
import itertools
from pathlib import Path
import numpy as np
from multiprocessing import Pool

sys.dont_write_bytecode = True
SIMS = Path(_REPO + "/sims")
sys.path.insert(0, str(SIMS / "models" / "primary"))
OUT = Path(__file__).resolve().parent / "data"

TS = np.logspace(-10, -3, 701)


def task(args):
    VQ, VP, R = args
    from s2s4_s4imp import traj as tj
    from s2s4_s4imp.common import V_LIMITS, RATE_LIMIT, DELTA_P
    Orig = tj.ImplySystem.__mro__[0] if not hasattr(tj, "_OrigSys") else tj._OrigSys
    tj._OrigSys = Orig
    tj.ImplySystem = lambda R_, _O=Orig: _O(R_, VP, VQ)
    out = dict(VQ=VQ, VP=VP, R=R, t00=np.nan, t10=np.nan, ok=False, vmax=np.nan, vmin=np.nan, fmax=np.nan,
               dP=np.nan, err="")
    try:
        traj = {}
        for pq, x0 in (("00", (0.1, 0.1)), ("10", (0.8, 0.1))):
            res = tj.integrate(R, np.array(x0), with_events=False, t_end=1e-3, rtol=1e-9, atol=1e-14)
            traj[pq] = tj.states_at(res, TS)
        q00, q10 = traj["00"][1], traj["10"][1]
        i00 = np.flatnonzero(q00 >= 0.4); i10 = np.flatnonzero(q10 >= 0.2)
        t00 = TS[i00[0]] if i00.size else np.inf
        t10 = TS[i10[0]] if i10.size else np.inf
        out["t00"], out["t10"] = t00, t10
        if np.isfinite(t00) and t00 < t10:
            tmid = math.sqrt(t00 * min(t10, 1e-3)) if np.isfinite(t10) else math.sqrt(t00 * 1e-3)
            m = TS <= tmid
            sysm = Orig(R, VP, VQ)
            vs, fs, dps = [], [], []
            for pq, x0p in (("00", 0.1), ("10", 0.8)):
                Y = traj[pq][:, m]
                for y in Y.T:
                    _, v, f = sysm.electrical(np.asarray(y))
                    vs.append(v); fs.append(np.abs(f))
                dps.append(np.max(np.abs(Y[0] - x0p)))
            vs = np.array(vs); fs = np.array(fs)
            out.update(vmax=float(vs.max()), vmin=float(vs.min()), fmax=float(np.nanmax(fs)), dP=float(max(dps)))
            out["ok"] = bool(vs.max() <= V_LIMITS[1] and vs.min() >= V_LIMITS[0] and np.nanmax(fs) < RATE_LIMIT
                             and max(dps) <= DELTA_P)
    except Exception as e:  # noqa: BLE001
        out["err"] = repr(e)[:200]
    return out


def main():
    VQs = [1.6, 1.8, 2.0, 2.2, 2.4]
    Rs = list(np.round(np.logspace(np.log10(5e3), np.log10(2e5), 12), -2))
    jobs = []
    for VQ in VQs:
        for VP in np.round(np.arange(0.5, VQ - 0.05, 0.1), 2):
            for R in Rs:
                jobs.append((VQ, float(VP), float(R)))
    print(len(jobs), "points", flush=True)
    with Pool(30) as pool:
        res = pool.map(task, jobs, chunksize=2)
    keys = ["VQ", "VP", "R", "t00", "t10", "vmax", "vmin", "fmax", "dP"]
    arr = {k: np.array([r[k] for r in res], float) for k in keys}
    arr["ok"] = np.array([r["ok"] for r in res]); arr["err"] = np.array([r["err"] for r in res])
    np.savez(OUT / "imply_design_sweep.npz", **arr)
    margin = np.log10(arr["t10"] / arr["t00"])
    margin[~arr["ok"]] = -np.inf
    order = np.argsort(-margin)
    with open(OUT / "imply_design_sweep.log", "w") as fh:
        fh.write(f"{len(jobs)} points, {int(arr['ok'].sum())} pass screens, errors {int((arr['err'] != '').sum())}\n")
        for i in order[:25]:
            fh.write(f"VQ {arr['VQ'][i]:.1f} VP {arr['VP'][i]:.1f} R {arr['R'][i]/1e3:7.1f}k  t00 {arr['t00'][i]:.3g}  "
                     f"t10 {arr['t10'][i]:.3g}  margin {margin[i]:.2f} dec  v [{arr['vmin'][i]:.2f},{arr['vmax'][i]:.2f}]  "
                     f"fmax {arr['fmax'][i]:.2g}  dP {arr['dP'][i]:.3f}\n")
        j = np.flatnonzero((arr["VQ"] == 2.0) & (arr["VP"] == 1.5))
        fh.write("current family VQ 2.0 VP 1.5:\n")
        for i in j:
            fh.write(f"  R {arr['R'][i]/1e3:7.1f}k t00 {arr['t00'][i]:.3g} t10 {arr['t10'][i]:.3g} ok {arr['ok'][i]} "
                     f"v [{arr['vmin'][i]:.2f},{arr['vmax'][i]:.2f}] fmax {arr['fmax'][i]:.2g} dP {arr['dP'][i]:.3f} {arr['err'][i]}\n")
    print(open(OUT / "imply_design_sweep.log").read())


if __name__ == "__main__":
    main()
