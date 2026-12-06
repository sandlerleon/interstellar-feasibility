# -*- coding: utf-8 -*-
"""Physical subsystem models (SI units throughout).

Light-sail launch      relativistic photon-momentum transfer from a focused, diffraction-limited beam (Airy encircled
                       energy), closed-form velocity-distance relation for a near-perfect reflector, launch time and
                       emitted source energy by quadrature, sail-frame thermal equilibrium, peak acceleration.
Target capture         photogravitational braking bound v_cap = kappa sqrt(R_s L / (pi c sigma r_min)), calibrated to the
                       numerical result of Heller & Hippke (2017) at alpha Cen A; stellar heating at closest approach.
Antimatter chain       source energy -> electrical -> annihilation energy -> antiproton mass; supply as a conditional
                       source-loss scenario; pre-acceleration energy balance with explicit conservation.
Icy-moon facility      steady conduction from a buried spherical cavity with k(T) = a / T (Kirchhoff transform, image
                       source), transient check, Glen-law creep closure, proton range shielding.
"""
import numpy as np
from scipy import special

C = 299_792_458.0
G = 6.674_30e-11
SB = 5.670_374e-8
L_SUN, R_SUN, M_SUN = 3.828e26, 6.957e8, 1.988_92e30
LY, YR, AU = 9.460_730_472_58e15, 3.155_76e7, 1.495_978_707e11
M_P = 1.672_621_924e-27
EPS0 = 8.854_187_8128e-12

# alpha Cen A (luminosity and radius as used by Heller & Hippke 2017; the mass is not used by the capture bound) and distance
ACEN = dict(L=1.522 * L_SUN, R=1.224 * R_SUN, M=1.1055 * M_SUN, d=4.37 * LY)
LAMBDA = 1.064e-6                       # laser wavelength (m)
HH_SIGMA, HH_VCAP, HH_RMIN = 8.6e-7, 13_800e3, 5.0   # kg m^-2, m s^-1, stellar radii (Heller & Hippke 2017)


# ---------------------------------------------------------------- beam interception (focused circular aperture)
def encircled(u):
    """fraction of a diffraction-limited (Airy) beam within angular radius u = pi D r / (lambda x): 1 - J0^2 - J1^2"""
    u = np.asarray(u, float)
    return 1.0 - special.j0(u) ** 2 - special.j1(u) ** 2


def _g_table(n=40_000):
    """G(s) = int_0^s EE(1/s') ds' (dimensionless interception integral) and its limit G_inf"""
    s = np.concatenate([np.geomspace(1e-6, 0.05, n // 4), np.linspace(0.05, 2.0, n // 4)[1:], np.geomspace(2.0, 1e7, n // 2)[1:]])
    f = encircled(1.0 / s)
    G_ = s[0] + np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(s))])
    tail = 1.0 / (4.0 * s[-1])          # for s -> inf, EE ~ u^2/4 = 1/(4 s^2): int_s^inf = 1/(4 s)
    return s, G_, G_[-1] + tail


_S, _G, G_INF = _g_table()


def range_scale(D, r):
    """the beam's natural length scale ell = pi D r / lambda (m)"""
    return np.pi * D * r / LAMBDA


def X_of_x(x, ell):
    """effective illumination distance int_0^x EE dx' (m)"""
    s = x / ell
    return ell * np.where(s < _S[0], s, np.interp(s, _S, _G))      # EE = 1 below the table


def x_of_X(X, ell):
    """inverse of X_of_x; inf if X exceeds the maximum ell * G_inf"""
    q = X / ell
    s = np.where(q < _S[0], q, np.interp(q, _G, _S))
    return np.where(X < ell * _G[-1], s * ell, np.inf)


# ---------------------------------------------------------------- relativistic launch (near-perfect reflector)
def k_of_Q(Q):
    """Doppler factor k = sqrt((1+b)/(1-b)) solving k^3 - 3k + 2 = Q (Q = 12 P X / (m c^3)), k >= 1"""
    Q = np.asarray(Q, float)
    a = (Q - 2.0) / 2.0
    k_trig = 2.0 * np.cos(np.arccos(np.clip(a, -1.0, 1.0)) / 3.0)
    k_hyp = 2.0 * np.cosh(np.arccosh(np.maximum(a, 1.0)) / 3.0)
    return np.where(a <= 1.0, k_trig, k_hyp)


def beta_of_k(k):
    return (k * k - 1.0) / (k * k + 1.0)


def k_of_beta(b):
    return np.sqrt((1.0 + b) / (1.0 - b))


def Q_of_k(k):
    return k ** 3 - 3.0 * k + 2.0


def photon_energy_ideal(m, b):
    """energy intercepted by an ideal reflector accelerated from rest to b: (m c^2 / 2) [gamma (1 + b) - 1]"""
    g = 1.0 / np.sqrt(1.0 - b * b)
    return 0.5 * m * C * C * (g * (1.0 + b) - 1.0)


def kinetic(m, b):
    return m * C * C * (1.0 / np.sqrt(1.0 - b * b) - 1.0)


def launch(m, P_eff, D, r, b_target, npts=300):
    """Launch of mass m by effective beam power P_eff (source power x transmission x reflectance factor) from a focused
    aperture D onto a sail of radius r, to b_target.  Vectorized.  Returns dict with
      X_req   effective illumination distance needed (m);  X_max  maximum available (ell G_inf)
      x_end   distance at which b_target is reached (inf if unreachable)
      t_end   launch duration (s);  E_src  source energy emitted = P (t_end - x_end / c) (J, per unit P_eff/P)
      b_max   terminal speed for unlimited illumination."""
    m, P_eff, D, r, b_target = np.broadcast_arrays(*[np.asarray(v, float) for v in (m, P_eff, D, r, b_target)])
    ell = range_scale(D, r)
    Xmax = ell * G_INF
    Xreq = m * C ** 3 * Q_of_k(k_of_beta(b_target)) / (12.0 * P_eff)
    b_max = beta_of_k(k_of_Q(12.0 * P_eff * Xmax / (m * C ** 3)))
    ok = Xreq < ell * _G[-1] * 0.999
    x_end = np.where(ok, x_of_X(np.minimum(Xreq, ell * _G[-1] * 0.999), ell), np.inf)
    # launch time by quadrature over x (log grid from 1e-9 x_end)
    xe = np.where(ok, x_end, 1.0)[..., None]
    u = np.concatenate([[0.0], np.geomspace(1e-9, 1.0, npts - 1)])
    xs = xe * u
    Xs = X_of_x(xs, ell[..., None])
    b = beta_of_k(k_of_Q(12.0 * P_eff[..., None] * Xs / (m[..., None] * C ** 3)))
    # near x = 0, b ~ sqrt(2 a x)/c: integrate dx / v with the analytic form on the first interval
    inv = 1.0 / np.maximum(b * C, 1e-300)
    a0 = 2.0 * P_eff / (m * C)
    t_first = np.sqrt(2.0 * xs[..., 1] / a0)
    t_rest = np.sum(0.5 * (inv[..., 2:] + inv[..., 1:-1]) * np.diff(xs[..., 1:], axis=-1), axis=-1)
    t_end = np.where(ok, t_first + t_rest, np.inf)
    with np.errstate(invalid="ignore"):
        E_src = np.where(ok, (t_end - np.where(ok, x_end, 0.0) / C), np.inf)   # multiply by the source power P
    return dict(X_req=Xreq, X_max=Xmax, ell=ell, x_end=x_end, t_end=t_end, t_emit=E_src, b_max=b_max, a0=a0, ok=ok)


def launch_ode(m, P, D, r, b_target, R=1.0, A=0.0, max_t=1e9):
    """independent check: integrate d(gamma m v)/dt = P EE(x) (1 - b)/c [A + 2R/(1 + b)] with an adaptive solver;
    returns (t_end, x_end, emitted energy, intercepted energy)"""
    from scipy.integrate import solve_ivp
    ell = range_scale(D, r)

    def rhs(t, y):
        x, p, Ei = y
        b = p / np.sqrt(p * p + (m * C) ** 2)
        f = float(encircled(ell / max(x, 1e-12)))
        Pin = P * f * (1.0 - b)                            # intercepted energy per unit lab time
        return [b * C, Pin / C * (A + 2.0 * R / (1.0 + b)), Pin]

    pt = b_target / np.sqrt(1 - b_target ** 2) * m * C
    ev = lambda t, y: y[1] - pt
    ev.terminal = True
    s = solve_ivp(rhs, (0.0, max_t), [0.0, 0.0, 0.0], events=ev, rtol=1e-10, atol=[1e-6, 1e-18, 1e-3], method="DOP853")
    t, x, Ei = s.t[-1], s.y[0, -1], s.y[2, -1]
    return t, x, P * (t - x / C), Ei


def sail_temperature(A, flux, eps):
    """equilibrium temperature of a two-sided emitter absorbing A x flux"""
    return (A * flux / (2.0 * eps * SB)) ** 0.25


# ---------------------------------------------------------------- photogravitational capture
def vcap_bound(sigma, rmin_R=5.0, R_s=1.0, star=ACEN):
    """radial energy bound: radiation removes R_s L / (2 pi c sigma r_min) per unit mass on approach (face-on, reflectance
    factor R_s = (A + 2R)/2 for the stellar spectrum); capture requires v_inf^2 / 2 below it"""
    rmin = rmin_R * star["R"]
    return np.sqrt(R_s * star["L"] / (np.pi * C * sigma * rmin))


KAPPA = HH_VCAP / float(vcap_bound(HH_SIGMA, HH_RMIN))     # calibration to the numerical trajectories of Heller & Hippke


def vcap(sigma, rmin_R=5.0, R_s=1.0, star=ACEN):
    return KAPPA * vcap_bound(sigma, rmin_R, R_s, star)


def stellar_flux(rmin_R=5.0, star=ACEN):
    r = rmin_R * star["R"]
    return star["L"] / (4.0 * np.pi * r * r)


# ---------------------------------------------------------------- antimatter energy chain
def antiproton_mass(E_el, eta_conv):
    """antiproton mass whose annihilation with an equal mass of matter (2 m c^2 released) yields E_el after conversion"""
    return E_el / (eta_conv * 2.0 * C * C)


def preacceleration_balance(gamma, eta_acc, eta_rec):
    """per antiproton, in units of m_p c^2: annihilation of a particle carrying kinetic energy KE with a proton at rest
    releases KE + 2 m c^2 (energy conservation).  Pre-acceleration costs KE / eta_acc and returns at most
    eta_rec (KE + 2 m c^2); the change relative to annihilating at rest is KE (eta_rec - 1 / eta_acc) < 0."""
    KE = gamma - 1.0
    return dict(KE=KE, invested=KE / eta_acc, released=KE + 2.0, recovered=eta_rec * (KE + 2.0),
                gain_vs_rest=KE * (eta_rec - 1.0 / eta_acc), ratio_KE_rest=KE / 2.0)


def brillouin_volume(N, B):
    """storage volume for N antiprotons at the Brillouin density limit n_B = eps0 B^2 / (2 m) of a non-neutral plasma"""
    return N / (EPS0 * B * B / (2.0 * M_P))


# ---------------------------------------------------------------- icy-moon infrastructure
ICE_A = 567.0          # W m^-1 (k = a / T, Klinger 1980)
RHO_ICE = 920.0
G_MIMAS = 0.064        # m s^-2


def cavity_wall_T(P, r_c, depth, T_s, a=ICE_A):
    """steady wall temperature of a spherical cavity of radius r_c whose centre is at depth d below an isothermal
    surface at T_s, dissipating P, in ice with k = a / T.  Kirchhoff transform: a ln(T/T_s) is harmonic; image source."""
    return T_s * np.exp(P * (1.0 - r_c / (2.0 * depth)) / (4.0 * np.pi * a * r_c))


def cavity_P_max(T_lim, r_c, depth, T_s, a=ICE_A):
    """largest continuous dissipation keeping the wall below T_lim"""
    return 4.0 * np.pi * a * r_c * np.log(T_lim / T_s) / (1.0 - r_c / (2.0 * depth))


def cavity_transient(P, r_c, T_s, years, n=400, R_out=None, rho=RHO_ICE):
    """1-D spherical transient conduction (finite volumes, implicit) around a cavity with prescribed heat output P, outer
    boundary fixed at T_s; k = a/T, c_p(T) = 7.49 T + 90 J/kg/K (approximation for low-temperature ice).  Returns the
    wall temperature history (yr, K)."""
    R_out = R_out or 40.0 * r_c
    r = np.geomspace(r_c, R_out, n + 1); rc = np.sqrt(r[1:] * r[:-1]); dr = np.diff(r)
    V = 4.0 / 3.0 * np.pi * (r[1:] ** 3 - r[:-1] ** 3); Af = 4.0 * np.pi * r ** 2
    T = np.full(n, T_s, float)
    ts = np.geomspace(1e-3, years, 200) * YR; tprev = 0.0; out = []
    for tt in ts:
        dt = tt - tprev; tprev = tt
        for _ in range(3):                                          # Picard iterations for k(T), c(T)
            k = ICE_A / T; cp = 7.49 * T + 90.0
            kf = np.empty(n + 1); kf[1:-1] = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1]); kf[0] = k[0]; kf[-1] = k[-1]
            Cc = rho * cp * V / dt
            lo = np.zeros(n); di = Cc.copy(); up = np.zeros(n); rhs = Cc * T
            g = kf[1:-1] * Af[1:-1] / np.diff(rc)
            di[:-1] += g; di[1:] += g; up[:-1] -= g; lo[1:] -= g
            gb = kf[-1] * Af[-1] / (r[-1] - rc[-1]); di[-1] += gb; rhs[-1] += gb * T_s
            rhs[0] += P
            from scipy.linalg import solve_banded
            Tn = solve_banded((1, 1), np.vstack([np.r_[0, up[:-1]], di, np.r_[lo[1:], 0]]), rhs)
        T = Tn
        # wall temperature: inner-cell value plus the conductive drop over the half cell (k = a/T: T_w = T_0 exp(P dr / (4 pi a r_c rc0)))
        Tw = T[0] * np.exp(P * (rc[0] - r_c) / (4 * np.pi * ICE_A * r_c * rc[0]))
        out.append((tt / YR, float(Tw)))
    return out


def creep_closure_rate(depth, T, n=3.0, A0=3.5e-25, Q=60e3, T0=263.15, rho=RHO_ICE, g=G_MIMAS):
    """Nye (1953) closure rate (1/s) of a cavity in ice under overburden p = rho g h with Glen's law
    eps_dot = A(T) (p/n)^n, A(T) = A0 exp(-Q/R (1/T - 1/T0)) (Cuffey & Paterson parameters, extrapolated)"""
    A = A0 * np.exp(-Q / 8.314 * (1.0 / T - 1.0 / T0))
    return A * (rho * g * depth / n) ** n


# CSDA ranges of protons in liquid water (g cm^-2), NIST PSTAR (read 2026-12-06), for the shielding depth of an ice facility
PSTAR_E = np.array([10, 30, 100, 300, 1000.0])                             # MeV
PSTAR_R = np.array([0.1230, 0.8853, 7.718, 51.45, 325.4])                 # g cm^-2
LAMBDA_INT_WATER = 83.3                                                    # g cm^-2, nuclear interaction length


def ice_depth_for_proton(E_MeV, rho=0.92):
    """ice thickness (m) equal to the CSDA range of a proton of energy E (MeV)"""
    R = np.exp(np.interp(np.log(E_MeV), np.log(PSTAR_E), np.log(PSTAR_R)))
    return R / rho / 100.0


def sequential_ode(m, P_st, D_st, r, b_target, N, R=1.0, A=0.0):
    """Independent check of the distributed-station approximation: N identical stations (power P_st, aperture D_st) are
    placed along the launch path at spacing L_sep; station i illuminates the sail only while x lies in [s_i, s_i+1), with
    the Airy interception of its own distance x - s_i, and the sail enters each station's range with the speed it carries
    from the previous one.  L_sep is chosen so that each station supplies 1/N of the closed-form illumination integral.
    Returns dict(beta_end, t_end, x_end, E_src) from adaptive integration; E_src sums each station's emission window
    P_st [(t_off - (x_off - s_i)/c) - (t_on - (x_on - s_i)/c)]."""
    from scipy.integrate import solve_ivp
    ell = range_scale(D_st, r)
    Xreq = m * C ** 3 * Q_of_k(k_of_beta(b_target)) / (12.0 * P_st * (R + 0.5 * A))
    L_sep = float(x_of_X(Xreq / N, ell))
    if not np.isfinite(L_sep):
        return None
    y = [0.0, 0.0]; t = 0.0; E = 0.0
    for i in range(N):
        s_i = i * L_sep
        x_on, t_on = y[0], t

        def rhs(tt, yy, s_i=s_i):
            x, p = yy
            b = p / np.sqrt(p * p + (m * C) ** 2)
            f = float(encircled(ell / max(x - s_i, 1e-12)))
            return [b * C, P_st * f * (1.0 - b) / C * (A + 2.0 * R / (1.0 + b))]

        ev = lambda tt, yy, s_i=s_i: yy[0] - (s_i + L_sep)
        ev.terminal = True
        s = solve_ivp(rhs, (t, t + 1e9), y, events=ev, rtol=1e-10, atol=[1e-6, 1e-18], method="DOP853")
        t = s.t[-1]; y = [s.y[0, -1], s.y[1, -1]]
        E += P_st * ((t - (y[0] - s_i) / C) - (t_on - (x_on - s_i) / C))
    p = y[1]
    return {"beta_end": float(p / np.sqrt(p * p + (m * C) ** 2)), "t_end": float(t), "x_end": float(y[0]), "E_src": float(E), "L_sep": L_sep}
