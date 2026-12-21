"""E6.00 ngspice lineage (third code, Form B): constants, spec RHS and netlist text.

Written from newspec_section06.md (§2.1-§2.3, §3.0 = A06.7, §3.2a, §3.3, §3.7, §3.8, §5.3/A06.14,
§8.3 with the A06.23 dated note) and model_nbo2.md (§3.2, §3.4, §3.5, §4) only. No primary or
verifier code or output was read. The legacy netlist S-CIR was not opened.

Cells (A06.5 / A06.7):
  F11    : DC current I0 into node vc; C and the bare core M from vc to ground.
           C dv/dt = I0 - G(T) v ;  Cth dT/dt = G(T) v^2 - (T - Tamb)/Rth_B(T)
  F11V1  : as F11 but C across M* = Re + M (terminal node V).
           C dV/dt = I0 - G V/(1+Re G) ;  Cth dT/dt = G V^2/(1+Re G)^2 - (T - Tamb)/Rth_B(T)
"""
from decimal import Decimal, getcontext

import numpy as np

getcontext().prec = 50

# ---- Table I and text parameters (spec §2.2; model_nbo2.md §4) ----
A_area = Decimal("5.02e-15")      # m^2
d_thick = Decimal("8e-9")         # m
Ea = Decimal("0.301")             # eV
kB = Decimal("8.62e-5")           # eV/K (Table I value, not the legacy 8.617e-5)
sigma0 = Decimal("1.55e4")        # S/m
a0 = Decimal("0.12")
c_fit = Decimal("1.008")          # transport fit constant c (not the capacitance)
g_fit = Decimal("0.986")          # exponent factor g (not the conductance function)

G0_dec = sigma0 * (2 * a0 + 1) * c_fit * A_area / (2 * d_thick)      # Eq. (23)
gamma_dec = g_fit * Ea / (2 * kB)                                    # exponent of Eq. (22)
G0 = float(G0_dec)
GAMMA = float(gamma_dec)

Cth = 1e-16       # J/K
TC = 1070.0       # K
Tamb = 300.0      # K
Rins = 1.27e6     # K/W
Rmet = 1.91e6     # K/W
Re = 300.0        # Ohm
K_SLOPE = 10.0    # 1/K, Eq. (11)

# ---- F11 / F11-V1 circuit (A06.5 PS-F11, PS-F11-V1) ----
I0 = 0.34e-3      # A
Ccap = 1e-10      # F
V_START, T_START = 0.0, 300.0

# spec §2.3 / model §3.2 derived values, for the literal check
SPEC_G0 = 6.0785172e-3
SPEC_GAMMA = 1721.4965197215777

CELLS = ("F11", "F11V1")


def lit(x):
    """Round-trip (17 significant digit) literal for the netlist."""
    return repr(float(x))


# ---- spec functions (float64, stable forms of §2.1) ----
def G(T):
    return G0 * np.exp(-GAMMA / T)


def dG(T):
    return G(T) * GAMMA / T ** 2


def sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def RthB(T):
    s = sig(K_SLOPE * (T - TC))
    return Rins + (Rmet - Rins) * s


def dRthB(T):
    s = sig(K_SLOPE * (T - TC))
    return (Rmet - Rins) * K_SLOPE * s * (1.0 - s)


def device(cell, V, T):
    """Terminal current i and core voltage v for the state variable V of the cell."""
    g = G(T)
    if cell == "F11":
        return g * V, V
    return g * V / (1.0 + Re * g), V / (1.0 + Re * g)


def rhs(cell, V, T):
    """dV/dt, dT/dt of §3.0 (Form B)."""
    i, vcore = device(cell, V, T)
    dV = (I0 - i) / Ccap
    dT = (i * vcore - (T - Tamb) / RthB(T)) / Cth
    return dV, dT


def jac_terms(cell, V, T):
    """J11 and J22 (Form B, R_th' kept). §3.0 for F11; §3.2 Jacobian with 1/RL -> 0 for F11-V1."""
    g, gp, R, Rp = G(T), dG(T), RthB(T), dRthB(T)
    cool = (R - (T - Tamb) * Rp) / R ** 2
    if cell == "F11":
        J11 = -g / Ccap
        J22 = (V ** 2 * gp - cool) / Cth
    else:
        Y = g / (1.0 + Re * g)
        Hp = gp * (1.0 - Re * g) / (1.0 + Re * g) ** 3
        J11 = -Y / Ccap
        J22 = (Hp * V ** 2 - cool) / Cth
    return J11, J22


def trJ(cell, V, T):
    J11, J22 = jac_terms(cell, V, T)
    return J11 + J22


# ---- netlist text (§8.3 with the A06.23 F11 / F11-V1 notes) ----
def options_line(reltol=1e-6, extra=""):
    return f".options method=gear reltol={reltol:g} abstol=1e-15 vntol=1e-9" + (f" {extra}" if extra else "")


# NOTE (found by static_check.py, 28 Nov): ngspice-46 keeps only about 11 significant digits of a
# long numeric literal in a B-source expression (1721.4965197215777 is read as 1721.4965197). The
# derived constants are therefore written as arithmetic on the short Table I / text literals, which
# ngspice evaluates in double precision (checked: exp(-gamma/300) then agrees with float64 to 1 ulp).
G0_EXPR = "(1.55e4*(2*0.12+1)*1.008*5.02e-15/(2*8e-9))"     # Eq. (23)
GAMMA_EXPR = "(0.986*0.301/(2*8.62e-5))"                    # g*Ea/(2*kB)


def g_expr():
    return f"({G0_EXPR}*exp(-{GAMMA_EXPR}/V(t)))"


def rth_expr():
    # Form B as Rins + (Rmet - Rins)*0.5*(1+tanh(5*(T-TC))) (= logistic with k = 10 1/K), §8.3
    return "(1.27e6+(1.91e6-1.27e6)*0.5*(1+tanh(5*(V(t)-1070))))"


def device_lines(cell, with_cth=True):
    Gx = g_expr()
    if cell == "F11":
        # A06.23 §8.3 F11: B vc 0 I = G(V(t))*V(vc); heating B 0 t I = G(V(t))*V(vc)^2
        icore = f"{Gx}*V(vc)"
        heat = f"{Gx}*V(vc)*V(vc)"
    else:
        # A06.23 §8.3 F11-V1: pre-amendment netlist, B vc 0 I = G*V/(1+Re*G); heating I*v
        icore = f"{Gx}*V(vc)/(1+{lit(Re)}*{Gx})"
        heat = f"{Gx}*V(vc)*V(vc)/((1+{lit(Re)}*{Gx})*(1+{lit(Re)}*{Gx}))"
    out = [f"Bcore vc 0 I={icore}"]
    if with_cth:
        out.append(f"Cth t 0 {lit(Cth)} IC={lit(T_START)}")
    out += [f"Bheat 0 t I={heat}",
            f"Bcool t 0 I=(V(t)-{lit(Tamb)})/{rth_expr()}"]
    return out


def transient_netlist(cell, tstop, raw_path, title, reltol=1e-6, tmax=10e-12, tstep=10e-12, extra_opts=""):
    lines = [
        f"* {title}",
        f"* cell {cell}, Form B (Messaris Eq. 11 as tanh), generated by e600_lib.py from spec equations only",
        f"Is 0 vc DC {lit(I0)}",
        f"C1 vc 0 {lit(Ccap)} IC={lit(V_START)}",
        *device_lines(cell),
        f".ic V(vc)={lit(V_START)} V(t)={lit(T_START)}",
        options_line(reltol, extra_opts),
        ".control",
        "set noaskquit",
        "save v(vc) v(t)",
        f"tran {tstep:g} {tstop:g} 0 {tmax:g} uic",
        "rusage all",
        "set filetype=binary",
        f"write {raw_path} v(vc) v(t)",
        "quit",
        ".endc",
        ".end",
    ]
    return "\n".join(lines) + "\n"


def static_netlist(cell, V, T):
    """Force vc and t with DC sources and print the B-source currents at one state."""
    lines = [
        f"* static check {cell} V={V} T={T}",
        f"Vf vc 0 DC {lit(V)}",
        f"Vth t 0 DC {lit(T)}",
        *device_lines(cell, with_cth=False),
        options_line(),
        ".control",
        "op",
        "set numdgt=17",
        "print @bcore[i] @bheat[i] @bcool[i]",
        "quit",
        ".endc",
        ".end",
    ]
    return "\n".join(lines) + "\n"


def read_raw(path):
    """Minimal reader for an ngspice binary rawfile with one real plot."""
    with open(path, "rb") as f:
        data = f.read()
    k = data.index(b"Binary:\n")
    header = data[:k].decode("latin-1").splitlines()
    nvar = npts = None
    names = []
    in_vars = False
    for line in header:
        if line.startswith("No. Variables:"):
            nvar = int(line.split(":")[1])
        elif line.startswith("No. Points:"):
            npts = int(line.split(":")[1])
        elif line.startswith("Variables:"):
            in_vars = True
        elif in_vars and line.strip():
            parts = line.split()
            names.append(parts[1])
    arr = np.frombuffer(data[k + len(b"Binary:\n"):], dtype="<f8")
    arr = arr[: nvar * npts].reshape(npts, nvar)
    return names, arr, header
