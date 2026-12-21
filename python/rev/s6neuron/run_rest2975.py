"""One short run for Fig. 27(a): integrated neuron, pulses of 0.2975 V from rest, 1050 pulses, last 50 kept (15 Dec 2026)."""
import sys; sys.dont_write_bytecode = True
import numpy as np, hb6
y, mode, S, nc, ev, tr = hb6.pulses(0.2975, np.zeros(3), 0, 1050, keep_last=50)
np.savez("hb_train_T7_02975_rest.npz", t=np.concatenate([q[0] for q in tr]), y=np.hstack([q[1] for q in tr]), S=S, nc=nc, ev=ev)
print("first spike at pulse", int(np.flatnonzero(nc > 0)[0]) + 1, "last 50:", "".join(str(int(v > 0)) for v in nc[-50:]), "events", int(ev[-50:].sum()))
