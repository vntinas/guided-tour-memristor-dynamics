"""50-digit mpmath transcription of the 1M1T1R neuron laws used to generate the TV-U3 vectors.

S07 S7-C0 item 3 requires the new vectors to come from "an mpmath (50-digit) transcription that is
separate from the integration code". This module therefore imports nothing from ``neuron.py``;
it re-transcribes the printed equations from the specs:

* M-NEU = specs/model_1m1t1r_neuron.md 3.1 (S1-S5), 3.4 (LEG/H), 4.1 (parameters);
* S07   = specs/newspec_section07.md A.2 (fields), A.3 (S4, H, FLR, JMP), A.4 (halfK V_half),
  A.5 (frozen-residue fast subsystem), S7-C3 (IV-A layer form).

Parameters are decimal strings (M-NEU 8: "decimal parameter values"). Units: s, V, ohm, F, A.
"""
from __future__ import annotations

import mpmath as mp

DPS = 50

#: Decimal core parameters (M-NEU 4.1) and readouts (M-NEU 4.2, S07 R6).
_CORE = dict(alpha="0.01", beta="20", gamma1="600", gamma2="5", lam="0.2", Ron="1e6",
             Roff="1e12", Cg="1e-11")
PROFILES = {
    "T7": dict(_CORE, mu="300", Rc="1e9"),
    "T7P": dict(_CORE, mu="300", Rc="1e9", Vth="0.22", K="3.75e-4", Rl="47e3", Vdd="1"),
    "T1": dict(_CORE, mu="150", Rc="2.5e8", Vth="0.2", K="3.75e-4", Rl="94e3", Vdd="1"),
    "T2-T5": dict(_CORE, mu="90", Rc="2.5e8", Vth="0.2", K="3.75e-4", Rl="47e3", Vdd="1"),
}


def P(name: str) -> dict:
    """Profile ``name`` as a dict of mpf values (call inside ``mp.workdps``)."""
    return {k: mp.mpf(v) for k, v in PROFILES[name].items()}


# --- laws ------------------------------------------------------------------------------------

def S4(x, p):
    """Printed SI Eq. S4 (M-NEU 3.1)."""
    return p["Ron"] * x + p["Roff"] * mp.expm1((1 - x) / p["lam"]) / mp.expm1(1 / p["lam"])


def dS4(x, p):
    """dS4/dx (M-NEU 3.1)."""
    return p["Ron"] - p["Roff"] * mp.exp((1 - x) / p["lam"]) / (p["lam"] * mp.expm1(1 / p["lam"]))


def RH(x, p):
    """Legacy H law, H(0) = 0 (M-NEU 3.4, S07 A.3)."""
    return S4(x, p) if x < 1 else p["Ron"] * x


def RFLR(x, p, rho):
    """FLR(rho) = max(S4, rho Ron) (S07 A.3)."""
    return max(S4(x, p), rho * p["Ron"])


def field(x, V, Vin, p, law):
    """Field E (S07 A.2): G gated with strict Vin > V, U ungated."""
    if law == "G" and not (Vin > V):
        return mp.mpf(0)
    return (Vin - V) / (p["alpha"] + abs(1 - x))


def core(Vin, F, R, V, p, law_field, law_res, rho=None):
    """Rd, E, dF/dt, dR/dt, dV/dt, Id, domain_ok (M-NEU 3.1 and 8 conventions)."""
    x = F + R
    Rd = {"S4": lambda: S4(x, p), "H": lambda: RH(x, p), "FLR": lambda: RFLR(x, p, rho)}[law_res]()
    E = field(x, V, Vin, p, law_field)
    dF = -(p["gamma1"] + p["beta"]) * F + p["mu"] * E
    dR = -p["gamma2"] * R + p["beta"] * F
    if Rd > 0:
        dV = (Vin - V) / (Rd * p["Cg"]) - V / (p["Rc"] * p["Cg"])
        Id = (Vin - V) / Rd
        ok = 1
    else:
        dV = Id = mp.nan
        ok = 0
    out = dict(Rd_ohm=Rd, E_V=E, dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV, Id_A=Id,
               domain_ok=ok)
    if law_res == "FLR":
        out["floor_active"] = int(S4(x, p) < rho * p["Ron"])
    return out


# --- contact constants (M-NEU 3.6, S07 A.3) ---------------------------------------------------

def s0(p):
    """x* - 1: root of S4(1 + s) = 0 near 2.95e-5."""
    return mp.findroot(lambda s: S4(1 + s, p), mp.mpf("2.9e-5"))


def xstar(p):
    return 1 + s0(p)


def A_layer(p):
    """A = Roff exp((1-x*)/lam)/expm1(1/lam), so S4(x* - s) = -Ron s + A expm1(s/lam)."""
    return p["Roff"] * mp.exp(-s0(p) / p["lam"]) / mp.expm1(1 / p["lam"])


def k_slope(p):
    """k = -S4'(x*) (M-NEU 3.6 item 3)."""
    return -dS4(xstar(p), p)


def s_rho(rho, p):
    """x* - x_rho with S4(x_rho) = rho Ron (S07 A.3)."""
    A = A_layer(p)
    g = lambda s: -p["Ron"] * s + A * mp.expm1(s / p["lam"]) - rho * p["Ron"]
    return mp.findroot(g, rho * p["Ron"] / k_slope(p))


def rd_over_s(s, p, A):
    """S4(x* - s)/s for s >= 0 (identity above)."""
    if s == 0:
        return A / p["lam"] - p["Ron"]
    return -p["Ron"] + A * mp.expm1(s / p["lam"]) / s


# --- JMP map (S07 A.3) ------------------------------------------------------------------------

def jmp(Fc, Rc_res, Vc, Vin, p):
    """JMP quantities z, Lambda, a, w, u_plus (and its two terms), V_plus, F_plus, R_plus."""
    S0 = s0(p)
    k = k_slope(p)
    u0 = Vin - Vc
    d = p["gamma1"] * Fc + p["gamma2"] * Rc_res
    c = p["mu"] / p["alpha"]
    z = c * u0 / d
    Lam = z - 1 - mp.log(z)
    a = 1 / (k * p["Cg"] * d)
    L = z - mp.log(z)
    # small root of w - ln w = L on (0, 1); solve in v = ln w: e^v - v - L = 0
    v = mp.findroot(lambda v: mp.exp(v) - v - L, -L)
    w = mp.exp(v)
    t_rc = Vin * S0 / ((1 + a) * p["Rc"] * p["Cg"] * d)
    t_w = (d / c) * w
    return dict(u0=u0, d=d, c=c, z=z, Lambda=Lam, k=k, a=a, w=w, u_plus_Rc_term=t_rc,
                u_plus_w_term=t_w, u_plus=t_rc + t_w, V_plus=Vin - (t_rc + t_w),
                F_plus=1 - Rc_res, R_plus=Rc_res, ln_sturn_over_s0_firstintegral=-k * p["Cg"] * d * Lam)


# --- IV-A layer (S07 S7-C3) in three phases ----------------------------------------------------

def iva(Fc, Rc_res, Vc, Vin, p, sigma_switch=-60, dps=30):
    """IV-A exit by a route different from the float64 code.

    Phases 1 and 3 (sigma > sigma_switch, i.e. s > e^-60): Taylor-series ODE solver
    ``mp.odefun`` on the S07 S7-C3 equations in (sigma, u) with dtau = dt/s.
    Phase 2 (s < e^-60): s = 0 to below 1e-25 relative, so Rd/s = k, c = mu/(alpha + x* - 1) and the
    Rc term vanishes; the layer is then linear and is integrated in closed form::

        u(tau) = u_a e^{-(tau - tau_a)/(Cg k)},
        sigma(tau) = sigma_a + d (tau - tau_a) - c0 Cg k u_a (1 - e^{-(tau - tau_a)/(Cg k)}).
    """
    with mp.workdps(dps):
        S0 = s0(p)
        sig0 = mp.log(S0)
        A = A_layer(p)
        k = A / p["lam"] - p["Ron"]
        d = p["gamma1"] * Fc + p["gamma2"] * Rc_res
        u0 = Vin - Vc
        sw = mp.mpf(sigma_switch)

        def rhs(tau, y):
            sig, u = y
            s = mp.exp(sig)
            c = p["mu"] / (p["alpha"] + (S0 - s))
            return [d - c * u, -u / (p["Cg"] * rd_over_s(s, p, A)) + s * (Vin - u) / (p["Rc"] * p["Cg"])]

        f1 = mp.odefun(rhs, 0, [sig0, u0])
        tau_a = mp.findroot(lambda t: f1(t)[0] - sw, (sw - sig0) / (d - p["mu"] / p["alpha"] * u0))
        sig_a, u_a = f1(tau_a)
        Kc = p["Cg"] * k
        c0 = p["mu"] / (p["alpha"] + S0)
        sig_of = lambda t: sig_a + d * (t - tau_a) - c0 * Kc * u_a * (1 - mp.exp(-(t - tau_a) / Kc))
        tau_turn = tau_a + Kc * mp.log(c0 * u_a / d)
        sig_min = sig_of(tau_turn)
        u_turn = d / c0
        tau_b = mp.findroot(lambda t: sig_of(t) - sw, tau_turn + (sw - sig_min) / d)
        u_b = u_a * mp.exp(-(tau_b - tau_a) / Kc)
        f3 = mp.odefun(rhs, tau_b, [sw, u_b])
        tau_exit = mp.findroot(lambda t: f3(t)[0] - sig0, tau_b + (sig0 - sw) / d)
        u_exit = f3(tau_exit)[1]
        c_exact0 = p["mu"] / p["alpha"]
        FI = (sig_min - sig0) - k * p["Cg"] * (c_exact0 * (u_turn - u0) - d * mp.log(u_turn / u0))
        return dict(sigma0=sig0, tau_switch_in=tau_a, tau_turn=tau_turn, sigma_min=sig_min,
                    ln_sturn_over_s0=sig_min - sig0, u_turn=u_turn, tau_switch_out=tau_b,
                    tau_exit=tau_exit, u_exit=u_exit, V_exit=Vin - u_exit,
                    first_integral_residual_at_turn=FI)


# --- readout and frozen-R Jacobian ------------------------------------------------------------

def v_half(p):
    """V_half = Vth + sqrt(Vdd/(K Rl)) (S07 A.4)."""
    return p["Vth"] + mp.sqrt(p["Vdd"] / (p["K"] * p["Rl"]))


def fast_rhs(Vin, F, R0, V, p):
    """Frozen-residue fast subsystem (S07 A.5) with the gated field and printed S4."""
    x = F + R0
    E = field(x, V, Vin, p, "G")
    return (-(p["gamma1"] + p["beta"]) * F + p["mu"] * E,
            (Vin - V) / (S4(x, p) * p["Cg"]) - V / (p["Rc"] * p["Cg"]))


def jac_frozen(Vin, F, R0, V, p):
    """Analytic 2x2 Jacobian in the order (F, V); valid where x < 1 and Vin > V."""
    x = F + R0
    D = p["alpha"] + (1 - x)
    u = Vin - V
    Rd = S4(x, p)
    J = mp.matrix(2, 2)
    J[0, 0] = -(p["gamma1"] + p["beta"]) + p["mu"] * u / D ** 2
    J[0, 1] = -p["mu"] / D
    J[1, 0] = -u * dS4(x, p) / (Rd ** 2 * p["Cg"])
    J[1, 1] = -1 / (Rd * p["Cg"]) - 1 / (p["Rc"] * p["Cg"])
    return J


def jac_frozen_numeric(Vin, F, R0, V, p):
    """Same Jacobian by mpmath numerical differentiation (independent check of the formulas)."""
    J = mp.matrix(2, 2)
    J[0, 0] = mp.diff(lambda f: fast_rhs(Vin, f, R0, V, p)[0], F)
    J[0, 1] = mp.diff(lambda vv: fast_rhs(Vin, F, R0, vv, p)[0], V)
    J[1, 0] = mp.diff(lambda f: fast_rhs(Vin, f, R0, V, p)[1], F)
    J[1, 1] = mp.diff(lambda vv: fast_rhs(Vin, F, R0, vv, p)[1], V)
    return J


# --- A07 additions (written from A07.1.3, A07.1.5, A07.4 and A07.8 text only) -----------------
#
# S7-C0 items 3(c'), 3(f), 3(g) (A07.9). Like the rest of this module, nothing is imported from
# ``neuron.py``. Call inside ``mp.workdps`` and build ``p`` with :func:`P` at that precision.

#: A.3c underflow cutoff (A07.8 closed form; the cutoff value is the frozen a3c_constants entry).
A3C_UNDERFLOW_CUTOFF = 690


def H_contact(F, R, V, Vin, p, law="G"):
    """A07.1.3: ``H = mu E(1, V, Vin) - (gamma1 F + gamma2 R)`` (``law="U"``: ``H_U``, A07.4)."""
    return p["mu"] * field(1, V, Vin, p, law) - (p["gamma1"] * F + p["gamma2"] * R)


def k4_hold_rhs(Vin, F, R, V, p):
    """A07.1.3 hold mode: ``dF = -(beta F - gamma2 R)``, ``dR = +(beta F - gamma2 R)`` if ``F > 0``
    (else both 0, Kim's guard), ``dV = (Vin - V)/(Ron Cg) - V/(Rc Cg)`` (S5 at ``Rd = Ron``)."""
    b = p["beta"] * F - p["gamma2"] * R
    if F > 0:
        dF, dR = -b, b
    else:
        dF, dR = mp.mpf(0), mp.mpf(0)
    dV = (Vin - V) / (p["Ron"] * p["Cg"]) - V / (p["Rc"] * p["Cg"])
    return dict(Rd_ohm=p["Ron"], dFdt_per_s=dF, dRdt_per_s=dR, dVdt_V_per_s=dV)


def k4_free_rhs(Vin, F, R, V, p, law="G"):
    """A07.1.3 free mode: S07 A.1 with the field ``law`` and printed S4 (the existing :func:`core`)."""
    return core(Vin, F, R, V, p, law, "S4")


def floor_f(R, V, Vin, p, law="U"):
    """A07.4: ``f(0, R, V, Vin) = mu E(R, V, Vin)``, the free F-rate at ``F = 0``."""
    return p["mu"] * field(R, V, Vin, p, law)


def floor_rhs(Vin, F, R, V, p):
    """A07.4 floor mode: ``dF = 0``, ``dR = -gamma2 R``, ``dV`` from S5 with ``Rd = Rd_S4(R)``."""
    Rd = S4(R, p)
    dV = (Vin - V) / (Rd * p["Cg"]) - V / (p["Rc"] * p["Cg"])
    return dict(Rd_ohm=Rd, dFdt_per_s=mp.mpf(0), dRdt_per_s=-p["gamma2"] * R, dVdt_V_per_s=dV)


def hold_closed_form(tau, R_c, V_c, Vin, p):
    """A07.1.3 closed form of a hold segment (DERIVED): ``R = R_h + (R_c - R_h) e^{-(beta+gamma2) tau}``,
    ``R_h = beta/(beta + gamma2)``, ``F = 1 - R``, ``V = V_h + (V_c - V_h) e^{-tau/tau_h}``,
    ``V_h = Vin Rc/(Rc + Ron)``, ``1/tau_h = (1/Ron + 1/Rc)/Cg``."""
    kR = p["beta"] + p["gamma2"]
    R_h = p["beta"] / kR
    inv_tau_h = (1 / p["Ron"] + 1 / p["Rc"]) / p["Cg"]
    V_h = Vin * p["Rc"] / (p["Rc"] + p["Ron"])
    R = R_h + (R_c - R_h) * mp.exp(-kR * tau)
    V = V_h + (V_c - V_h) * mp.exp(-tau * inv_tau_h)
    return dict(R=R, F=1 - R, V=V, R_h=R_h, V_h=V_h, tau_h=1 / inv_tau_h)


def w_closed_form(eps):
    """A07.8 / A.3c reference for ``w`` as a function of ``eps = z - 1 > 0``:
    ``Lambda = eps - log1p(eps)`` and ``w = -W_0(-exp(-(1 + Lambda)))`` on the principal branch;
    past the A.3c cutoff (``1 + Lambda > 690``) the defined outputs ``w = 0``, ``delta = 1``,
    ``ln_w = -(1 + Lambda)``. The identity ``w - ln w = 1 + Lambda`` is checked."""
    e = mp.mpf(eps)
    L = e - mp.log1p(e)
    if 1 + L > A3C_UNDERFLOW_CUTOFF:
        return dict(Lambda=L, w=mp.mpf(0), delta=mp.mpf(1), ln_w=-(1 + L), cutoff=1)
    W = mp.lambertw(-mp.exp(-(1 + L)), 0)
    if mp.im(W) != 0:
        raise ArithmeticError("lambertw returned a complex value on the principal branch")
    w = -mp.re(W)
    if not (0 < w < 1):
        raise ArithmeticError("w outside (0, 1)")
    if abs(w - mp.log(w) - 1 - L) > mp.mpf(10) ** (-(mp.mp.dps - 15)) * (1 + L):
        raise ArithmeticError("w - ln w = 1 + Lambda identity not met")
    return dict(Lambda=L, w=w, delta=1 - w, ln_w=mp.log(w), cutoff=0)


def jmp_closed_form(Fc, Rc_res, Vc, Vin, p):
    """S07 A.3 map with the A07.8 closed-form ``w`` (not the ``findroot`` of :func:`jmp`):
    ``eps = (c u0 - d)/d``, ``u_plus = Vin (x* - 1)/((1 + a) Rc Cg d) + (d/c) w``, ``V_plus = Vin - u_plus``."""
    u0 = Vin - Vc
    d = p["gamma1"] * Fc + p["gamma2"] * Rc_res
    c = p["mu"] / p["alpha"]
    eps = (c * u0 - d) / d
    ws = w_closed_form(eps)
    S0 = s0(p)
    k = k_slope(p)
    a = 1 / (k * p["Cg"] * d)
    t_rc = Vin * S0 / ((1 + a) * p["Rc"] * p["Cg"] * d)
    u_plus = t_rc + (d / c) * ws["w"]
    return dict(u0=u0, d=d, c=c, eps=eps, z=1 + eps, a=a, u_plus=u_plus, V_plus=Vin - u_plus, **ws)
