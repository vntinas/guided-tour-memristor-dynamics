"""CRS of two first-order Pershin-Di Ventra (PD) devices, Part I equations and parameters (tab:params_pd1;
App_python DynAMem PD system and Matlab Pershin_model_lib/dMdt.m). Scratch code, 18 Dec 2026, not yet run.

Device: M = Roff - (Roff-Ron) x, Ohmic i = v/M,
        dx/dt = f(v)/(Roff-Ron) * [H(v) H(1-x) + H(-v) H(x)],  f(v) = beta v + (alpha-beta)/2 (|v+Vt| - |v-Vt|).
Pair:   source U -> A -> B (anti-serial), i = U/(M_A+M_B), v_A = U M_A/(M_A+M_B), v_B = -U M_B/(M_A+M_B)
        (each voltage in the convention of its own device: positive drives that device toward SET)."""
import numpy as np
from scipy.integrate import solve_ivp

P = dict(Ron=2e3, Roff=1e4, alpha=1e3, beta=1e6, Vt=0.6)


def M(x, p=P):
    return p["Roff"] - (p["Roff"] - p["Ron"]) * np.asarray(x, float)


def f(v, p=P):
    v = np.asarray(v, float)
    return p["beta"] * v + 0.5 * (p["alpha"] - p["beta"]) * (np.abs(v + p["Vt"]) - np.abs(v - p["Vt"]))


def window(x, v):
    x = np.asarray(x, float); v = np.asarray(v, float)
    return (v > 0) * (x < 1) + (v < 0) * (x > 0)


def pair(xA, xB, U, p=P):
    MA, MB = M(xA, p), M(xB, p)
    i = U / (MA + MB)
    vA = i * MA; vB = -i * MB
    dA = f(vA, p) / (p["Roff"] - p["Ron"]) * window(xA, vA)
    dB = f(vB, p) / (p["Roff"] - p["Ron"]) * window(xB, vB)
    return dA, dB, i, vA, vB


def run(U, x0, T, n=2000, max_step=2e-5):
    """Constant source U for duration T from x0. Returns t, xA, xB, i, vA, vB."""
    fun = lambda t, y: np.array(pair(min(max(y[0], 0), 1), min(max(y[1], 0), 1), U)[:2], float)  # noqa: E731
    sol = solve_ivp(fun, (0.0, T), np.asarray(x0, float), method="RK45", max_step=max_step, rtol=1e-8, atol=1e-10,
                    t_eval=np.linspace(0.0, T, n))
    xA = np.clip(sol.y[0], 0, 1); xB = np.clip(sol.y[1], 0, 1)
    _, _, i, vA, vB = pair(xA, xB, U)
    return dict(ok=bool(sol.success), t=sol.t, xA=xA, xB=xB, i=i, vA=vA, vB=vB)


def thresholds(p=P):
    """Closed form from the voltage division: A sets from bit 0 above Vt(1+Ron/Roff); B resets once both conduct above 2Vt."""
    return p["Vt"] * (1 + p["Ron"] / p["Roff"]), 2 * p["Vt"]
