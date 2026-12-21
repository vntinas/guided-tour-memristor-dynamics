#!/usr/bin/env python3
"""Pre-run validation of the wave-1 primary machinery (no AC, F11 or V2 trajectory is run here).

1. Frozen test vectors: F11_rhs, F11V1_rhs (NB294-NB311) and G7AC_cell_rhs rows against the nets.
2. Analytic Jacobians against central differences (step 1e-6 relative) for the AC (substitution S),
   F11 and F11-V1, Forms A (both branches) and B (incl. the 0.1 K band).
3. monodromy_qr on planar test oscillators with a known answer, pushed through the whole
   regime pipeline (labels, C1-C6, exit report):
   T-SMOOTH-1  radial normal form x' = -w y + a x (1 - r^2), y' = w x + a y (1 - r^2) mapped to
               V = 0.9 + 0.1 x, T = TC + 100 y; smooth ('B'); analytic mu2 = exp(-2 a P), P = 2 pi/w,
               2 a P = 1 (mu2 = e^-1).
   T-SMOOTH-2  as T-SMOOTH-1 with 2 a P = 800 (mu2 = e^-800, below float64).
   T-PIECE-1   piecewise ('A'): for T > TC the y-equation gains + c w (c = 0.3), a jump in the T
               component of the field at T = TC only (as the NbO2 Form A law); 2 a P = 1.  No
               analytic mu2: QR vs gated plain eigenvalue vs planar closed form vs FD return map.
Run: OMP_NUM_THREADS=1 python3 experiments/s6/validate_s6.py
Output: data/s6/validation/primary/validation.json (+ SHA256SUMS).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_lib as L   # noqa: E402
from s6_lib import nb, tr   # noqa: E402

OUT = L.ROOT / "data" / "s6" / "validation" / "primary"


class RadialNet:
    """Planar test oscillator in (V, T) coordinates (see module docstring)."""

    def __init__(self, form, a, w=2 * math.pi / 1e-7, c=0.0, V0=0.9, Av=0.1, AT=100.0):
        self.form, self.a, self.w, self.c, self.V0, self.Av, self.AT = form, a, w, c, V0, Av, AT
        self.n, self.p = 1, L.P64

    def _loc(self, x):
        return (x[0] - self.V0) / self.Av, (x[1] - self.p.TC) / self.AT

    def _off(self, m):
        return self.c * self.w if (self.form == "A" and m[0]) else 0.0

    def rhs(self, x, m):
        X, Y = self._loc(x)
        r2 = X * X + Y * Y
        dX = -self.w * Y + self.a * X * (1 - r2)
        dY = self.w * X + self.a * Y * (1 - r2) + self._off(m)
        return np.array([self.Av * dX, self.AT * dY])

    def jac(self, x, m):
        X, Y = self._loc(x)
        r2 = X * X + Y * Y
        a, w = self.a, self.w
        Jl = np.array([[a * (1 - r2) - 2 * a * X * X, -w - 2 * a * X * Y],
                       [w - 2 * a * X * Y, a * (1 - r2) - 2 * a * Y * Y]])
        S = np.diag([self.Av, self.AT])
        return S @ Jl @ np.linalg.inv(S)

    def node_dTdt(self, x, j, mj):
        return float(self.rhs(x, (mj,))[1])

    def core_v_i(self, X):
        return np.asarray(X[0]), np.asarray(X[0]) * 0.0

    def equilibria(self):
        x = np.array([self.V0, self.p.TC])
        J = self.jac(x, (False,))
        eig = np.linalg.eigvals(J)
        return [{"T_K": self.p.TC, "V_V": self.V0, "metallic": False, "residual_W": 0.0, "J": J,
                 "trace": float(np.trace(J)), "det": float(np.linalg.det(J)), "eigenvalues": eig, "type": nb._classify(eig)}]

    def balance_identities(self, traj, t_a, t_b):
        return {"electrical_rel_residual": 0.0, "thermal_rel_residual": 0.0, "note": "test net: no balance identity"}

    def describe(self):
        return {"cell": "planar test oscillator", "form": self.form, "a_per_s": self.a, "w_rad_s": self.w, "c": self.c}


def main():
    t0 = time.perf_counter()
    res = {"script": "experiments/s6/validate_s6.py", "code_sha256": L.code_hashes(["experiments/s6/validate_s6.py"]),
           "platform": L.platform_info()}
    # 1. test vectors
    tv = L.testvec_check_cells()
    res["testvectors"] = tv
    print(f"test vectors: {tv['n_pass']}/{tv['n']} pass")
    # 2. Jacobians
    jc = []
    states = {"A": [((0.9, 300.0), False), ((0.95, 1069.5), False), ((0.8, 1500.0), True), ((0.6, 1070.5), True),
                    ((0.98, 387.0), False), ((0.57, 1325.8), True)],
              "B": [((0.9, 300.0), None), ((0.95, 1069.95), None), ((0.95, 1070.05), None), ((0.8, 1500.0), None),
                    ((0.79, 1070.29), None)]}
    for form, lst in states.items():
        for (x, met) in lst:
            for name, net in (("AC_1.2V", L.ac_net(1.2, form)), ("AC_1.8V", L.ac_net(1.8, form)),
                              ("F11", L.F11Net("F11", form)), ("F11-V1", L.F11Net("F11-V1", form))):
                c = L.jac_fd_check(net, x, (met,))
                c.update({"net": name, "form": form})
                if not c["pass_1e-6"]:
                    # Form B band: FD truncation of the 0.1 K logistic at step 1e-6 relative (~1e-3 K);
                    # refine the step to show the analytic J is the limit
                    c["refined_steps"] = {f"{st:g}": L.jac_fd_check(net, x, (met,), rel_step=st)["max_rel"] for st in (1e-7, 1e-8, 1e-9)}
                jc.append(c)
    res["jacobian_checks"] = {"rows": jc, "max_rel": max(c["max_rel"] for c in jc), "all_pass_1e-6": all(c["pass_1e-6"] for c in jc)}
    print(f"jacobian checks: {len(jc)} rows, max rel {res['jacobian_checks']['max_rel']:.2e}")
    # 3. planar oscillators
    P = 1e-7
    tests = {}
    for name, form, twoaP, c in (("T-SMOOTH-1", "B", 1.0, 0.0), ("T-SMOOTH-2", "B", 800.0, 0.0), ("T-PIECE-1", "A", 1.0, 0.3)):
        a = twoaP / (2 * P)
        net = RadialNet(form, a, c=c)
        x0 = np.array([0.9 + 0.1 * 0.5, nb.DEFAULT.TC - 100.0 * 0.3])
        r = L.run_safely(L.regime_pipeline, net, x0, 10e-6, log=print)
        out = {k: v for k, v in r.items() if not k.startswith("_")}
        if r.get("status") == "ok" and "C5" in r.get("cycle_tests", {}):
            c5 = r["cycle_tests"]["C5"]
            out["check"] = {"ln_mu2_qr": c5["ln_abs_mu2_variational_qr"], "ln_mu2_closed": c5["ln_mu2_closed_form"],
                            "mu2_gated_plain": c5["gated_plain_monodromy"].get("mu2_variational"),
                            "mu2_fd": c5["finite_difference"].get("mu2_fd")}
            if c == 0.0:
                out["check"]["ln_mu2_analytic"] = -twoaP
                out["check"]["abs_err_qr_vs_analytic"] = abs(c5["ln_abs_mu2_variational_qr"] + twoaP)
                out["check"]["abs_err_closed_vs_analytic"] = abs(c5["ln_mu2_closed_form"] + twoaP)
                out["check"]["pass_1e-8_rel_on_ln"] = bool(abs(c5["ln_abs_mu2_variational_qr"] + twoaP) <= 1e-8 * twoaP + 1e-9)
            else:
                mq = math.exp(c5["ln_abs_mu2_variational_qr"])
                out["check"]["rel_qr_vs_gated_plain"] = abs(mq / c5["gated_plain_monodromy"]["mu2_variational"] - 1)
                out["check"]["abs_qr_vs_fd"] = abs(mq - c5["finite_difference"]["mu2_fd"])
            print(name, r["label"], out["check"])
        else:
            print(name, r.get("status"), r.get("label"), r.get("exception"))
        tests[name] = out
    res["planar_tests"] = tests
    res["wall_s"] = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    L.write_json(OUT / "validation.json", res)
    L.write_sha256sums(OUT)
    print(f"done in {res['wall_s']:.1f} s")


if __name__ == "__main__":
    main()
