"""Dense IMPLY source-voltage sweep for a supplementary voltage-selection map (Vasilis, 6 Dec 2026: "The selection
of voltages is very significant; maybe this analysis will be visualized in the supplementary").

Same task as imply_design_sweep.py (nominal inputs 00 and 10, rtol 1e-9, horizon 1 ms, screens up to the window
middle). Grid: V_Q 1.30 to 2.40 V and V_P 1.00 V to V_Q - 0.05 V in 0.05 V steps, R_G 6 to 80 kOhm (18 values).
Output: s4figs/data/imply_voltage_map.npz
"""
import sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imply_design_sweep as S  # noqa: E402


def main():
    VQs = np.round(np.arange(1.30, 2.401, 0.05), 2)
    Rs = np.round(np.geomspace(6e3, 80e3, 18), -1)
    jobs = [(float(VQ), float(VP), float(R)) for VQ in VQs for VP in np.round(np.arange(1.0, VQ - 0.049, 0.05), 2)
            for R in Rs]
    print(len(jobs), "points", flush=True)
    with Pool(30) as pool:
        res = pool.map(S.task, jobs, chunksize=4)
    keys = ["VQ", "VP", "R", "t00", "t10", "vmax", "vmin", "fmax", "dP"]
    arr = {k: np.array([r[k] for r in res], float) for k in keys}
    arr["ok"] = np.array([r["ok"] for r in res]); arr["err"] = np.array([r["err"] for r in res])
    np.savez(HERE / "data" / "imply_voltage_map.npz", **arr)
    print("ok", int(arr["ok"].sum()), "errors", int((arr["err"] != "").sum()))


if __name__ == "__main__":
    main()
