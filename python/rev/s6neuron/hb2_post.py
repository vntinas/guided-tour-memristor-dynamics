import sys, json; sys.dont_write_bytecode = True
import numpy as np, hb2
R = [json.loads(l) for l in open("hb2_train.jsonl")]
for r in sorted([r for r in R if r["job"] == "train" and r["key"] == "T7" and abs(r["Tp"] - 2e-3) < 1e-9], key=lambda r: r["A"]):
    if r["A"] > 0.7: continue
    nc = np.array(r["nc"]); pk = np.array(r["vg_peak"]); st = np.array(r["vg_start"]); h = len(nc) // 2
    print(r["A"], "frac %.3f" % (nc[h:] > 0).mean(), "cont/pulse %.2f" % nc[h:].mean(), "readout %.3f" % ((pk[h:] > 0.2) & (st[h:] < 0.2)).mean(), "vg_start %.3f..%.3f" % (st[h:].min(), st[h:].max()))
# design-map traces in the layout of fig_design5
out = {}
for tag, mt in (("4", "1"), ("2", "2"), ("3", "3"), ("1", "4a")):
    d = np.load("hb_map_%s.npz" % mt); out["t" + tag + "a"] = d["t"]; out["v" + tag + "a"] = d["y"][2]; out["x" + tag + "a"] = d["y"][0] + d["y"][1]
d = np.load("hb_map_4b.npz"); out["t1b"] = d["t"]; out["v1b"] = d["y"][2]; out["x1b"] = d["y"][0] + d["y"][1]
np.savez("design_traces6.npz", **out)
# one pulse train at 0.3 V, 2 ms period, with the trace of 0.40 to 0.50 s
p = hb2.P["T7"]; y = np.zeros(3); mode = 0; T, Y = [], []
for k in range(250):
    for V, a, b in ((0.3, k, k + 0.5), (0.0, k + 0.5, k + 1)):
        y, mode, tin, st, pc = hb2.seg(p, V, a * 2e-3, b * 2e-3, y, mode, keep=(0.40, 0.50), max_step=5e-4)
        for t_, y_ in pc: T.append(t_); Y.append(y_)
np.savez("hb_train_T7_030.npz", t=np.concatenate(T), y=np.hstack(Y)); print("train trace", len(np.concatenate(T)))
