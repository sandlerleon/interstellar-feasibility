# -*- coding: utf-8 -*-
"""Coupled mission model: one sampled configuration = design variables + technology parameters + architecture
capacities.  Every constraint is written as requirement R_i over capacity C_i, with normalized margin
M_i = 1 - R_i / C_i (energy-like quantities enter linearly; speeds enter squared, temperatures to the fourth power, so
that every ratio is proportional to an energy, power or force).  M_mission = min_i M_i; its argmin is the limiting
subsystem.

Architectures (same payload, same arrival objective):
  A  Saturn-sourced antimatter powers a space-based laser (supply = conditional source-loss scenario)
  B  ground-based directed-energy array (Starshot-class reference; atmospheric transmission; grid energy)
  C  as B, mission objective re-scoped to capture (identical to B when the objective is capture)
  D  space-based array powered by solar/nuclear electricity through energy storage (storage mass budget)
  E  distributed optical architecture: N space stations fired in sequence along the launch path, each with 1/N of the
     total aperture area and installed power of D (equal hardware)
Objectives: 'flyby' (cruise speed free, duration limit) or 'capture' (cruise speed below the photogravitational capture
bound at alpha Cen A, stellar heating at closest approach).
"""
import numpy as np
from . import physics as P

# ------------------------------------------------------------------ sampled ranges: (low, high, 'u' uniform | 'l' log-uniform)
DESIGN = {"m_pl": (1e-4, 1e-2, "l"),      # payload mass (kg): 0.1-10 g
          "r_s": (1.0, 300.0, "l"),       # sail radius (m)
          "P": (1e9, 1e12, "l"),          # beam power at the source (W)
          "D": (1e2, 1e5, "l"),           # total aperture diameter (m)
          "beta": (0.005, 0.3, "l"),      # cruise speed (fraction of c)
          "rmin": (5.0, 10.0, "u")}       # closest approach to alpha Cen A (stellar radii)
TECH = {"sig_s": (1e-7, 1e-3, "l"),       # sail membrane areal density (kg m^-2): 1e-4 - 1 g m^-2
        "R_L": (0.99, 0.9999, "u"),       # sail reflectance at the laser wavelength
        "A_L": (1e-7, 1e-4, "l"),         # sail absorptance at the laser wavelength
        "eps": (0.01, 0.5, "l"),          # sail hemispherical emissivity
        "T_max": (600.0, 1500.0, "u"),    # sail temperature limit (K)
        "a_max": (1e4, 1e6, "l"),         # payload/structure acceleration limit (m s^-2)
        "R_vis": (0.3, 0.99, "u"),        # sail reflectance factor for the stellar spectrum ((A+2R)/2)
        "A_vis": (0.01, 0.5, "l"),        # sail absorptance for the stellar spectrum
        "eta_L": (0.3, 0.6, "u"),         # laser wall-plug efficiency
        "tau_atm": (0.7, 0.9, "u"),       # atmospheric transmission (ground arrays)
        "T_cap": (50.0, 150.0, "u")}      # acceptable launch-to-data duration (yr)
CAP = {"P_cap_g": (1e10, 1e12, "l"),      # installable power, ground (W)
       "D_cap_g": (1e3, 1e4, "l"),        # buildable aperture, ground (m)
       "P_cap_s": (1e10, 1e12, "l"),      # installable power, space (W)
       "D_cap_s": (1e3, 1e5, "l"),        # buildable aperture, space (m)
       "E_grid": (1e14, 1e16, "l"),       # energy deliverable to a ground array for one launch (J)
       "e_st": (2e5, 1e6, "l"),           # storage specific energy (J/kg), architecture D
       "M_st": (1e5, 1e7, "l"),           # storage mass budget (kg), architecture D
       "eta_conv": (0.05, 0.5, "u"),      # annihilation-to-electric conversion, architecture A
       "eta_coll": (1e-4, 1.0, "l"),      # antiproton collection efficiency, architecture A
       "T_h": (10.0, 100.0, "u"),         # harvest time (yr)
       "tau_res": (10.0, 100.0, "l"),     # residence time of trapped antiprotons (yr) -> standing inventory Q tau
       "G_r": (1.18, 1.34, "u"),          # Saturn/Earth GCR intensity ratio (Roussos et al. 2020, 2.0-3.5 %/au)
       "N_st": (2.0, 16.0, "l")}          # number of stations, architecture E
NG, UG = 1e-12, 1e-9                       # one nanogram and one microgram in kg
Q_EARTH = 2.0 * NG                         # kg/yr: fill rate of Earth's trapped antiproton belt (Bickford 2007, 2 ng/yr)
Q_RING = 250.0 * UG                        # kg/yr: theoretical ring-production estimate at Saturn (Bickford 2007, 250 ug/yr)
ALL = {**DESIGN, **TECH, **CAP}
ARCH = ("A", "B", "D", "E")                # C = B with the capture objective


def sample(n, rng, overrides=None, keys=None):
    S = {}
    for k, (lo, hi, d) in ALL.items():
        u = rng.random(n)
        S[k] = lo + (hi - lo) * u if d == "u" else lo * (hi / lo) ** u
    S["supply"] = np.where(rng.random(n) < 0.5, "earth", "ring")
    for k, v in (overrides or {}).items():
        S[k] = np.full(n, v) if np.isscalar(v) else np.asarray(v)
    return S


def map_unit(U, keys, n):
    """map a unit hypercube sample (columns = keys) onto the ranges; other inputs at their geometric/arithmetic mid"""
    S = {}
    for k, (lo, hi, d) in ALL.items():
        mid = 0.5 * (lo + hi) if d == "u" else np.sqrt(lo * hi)
        S[k] = np.full(n, mid)
    for j, k in enumerate(keys):
        lo, hi, d = ALL[k]
        S[k] = lo + (hi - lo) * U[:, j] if d == "u" else lo * (hi / lo) ** U[:, j]
    S["supply"] = np.full(n, "ring")
    return S


def evaluate(S, arch, objective):
    """all requirement/capacity pairs for one architecture and objective; returns dict of arrays"""
    m_sail = S["sig_s"] * np.pi * S["r_s"] ** 2
    m = S["m_pl"] + m_sail
    sigma = m / (np.pi * S["r_s"] ** 2)
    space = arch in ("A", "D", "E", "E2")
    trans = np.ones_like(m) if space else S["tau_atm"]
    refl = S["R_L"] + 0.5 * S["A_L"]                       # momentum factor of a near-perfect reflector
    N = np.floor(S["N_st"]) if arch in ("E", "E2") else np.ones_like(m)
    # E : equal total hardware (total installed power and total aperture area of D shared by N stations)
    # E2: equal per-station construction limit (each station has the full design aperture D, itself within the aperture cap,
    #     so the total aperture area is N times larger); total installed power still equal to D
    P_st = S["P"] / N
    D_st = S["D"] / np.sqrt(N) if arch == "E" else S["D"] * np.ones_like(m)
    P_eff = P_st * trans * refl
    L = P.launch(m, P_eff, D_st, S["r_s"], S["beta"])
    # sequential stations: each contributes its own interception integral; the velocity-distance relation depends only
    # on the product P_eff X, so N stations reach the speed if X_req <= N X_max(station)
    X_avail = N * L["X_max"]
    X_req = L["X_req"]
    reach_ok = X_req < X_avail
    # source energy.  B, D, A: the source emits P for the launch time minus the light-travel time to the end point.
    # E: the stations share the required illumination equally (each to X_req / N of its own reach); each station's
    # emitted/intercepted ratio is that of a single station run to that point, and the total intercepted energy is
    # (m c^2 / 2)(k - 1) / (transmission x reflectance factor).
    if arch in ("E", "E2"):
        k = P.k_of_beta(S["beta"])
        E_int = 0.5 * m * P.C ** 2 * (k - 1.0) / (trans * refl)
        X1 = X_req / N
        b1 = P.beta_of_k(P.k_of_Q(12.0 * P_eff * X1 / (m * P.C ** 3)))
        L1 = P.launch(m, P_eff, D_st, S["r_s"], np.maximum(b1, 1e-7))
        rho = np.where(np.isfinite(L1["t_emit"]), L1["t_emit"] * P_eff / np.maximum(0.5 * m * P.C ** 2 * (P.k_of_beta(np.maximum(b1, 1e-7)) - 1.0), 1e-300), np.inf)
        E_src = E_int * np.maximum(rho, 1.0)
        t_launch = N * L1["t_end"]
    else:
        E_src = P_st * L["t_emit"]
        t_launch = L["t_end"]
    E_src = np.where(reach_ok, E_src, np.inf)
    E_el = E_src / S["eta_L"]
    R, Cc = {}, {}
    R["speed"], Cc["speed"] = X_req, X_avail                               # beam reach (diffraction x power)
    flux = P_st * trans / (np.pi * S["r_s"] ** 2)
    R["sail_T"], Cc["sail_T"] = S["A_L"] * flux, 2.0 * S["eps"] * P.SB * S["T_max"] ** 4
    R["accel"], Cc["accel"] = 2.0 * P_eff / (m * P.C), S["a_max"]
    R["power"], Cc["power"] = P_st, (S["P_cap_s"] if space else S["P_cap_g"]) / (N if arch in ("E", "E2") else 1.0)
    R["aperture"], Cc["aperture"] = D_st, (S["D_cap_s"] if space else S["D_cap_g"])
    t_total = P.ACEN["d"] / (S["beta"] * P.C) / P.YR + P.ACEN["d"] / P.C / P.YR
    R["duration"], Cc["duration"] = t_total, S["T_cap"]
    if objective == "capture":
        kap = S["kappa"] if "kappa" in S else P.KAPPA
        vc = kap * P.vcap_bound(sigma, S["rmin"], S["R_vis"])
        R["capture"], Cc["capture"] = (S["beta"] * P.C) ** 2, vc ** 2
        R["star_T"], Cc["star_T"] = S["A_vis"] * P.stellar_flux(S["rmin"]), 2.0 * S["eps"] * P.SB * S["T_max"] ** 4
    if arch == "A":
        m_pbar = P.antiproton_mass(E_el, S["eta_conv"])
        Q = np.where(S["supply"] == "earth", Q_EARTH * S["G_r"], Q_RING)
        avail = S["eta_coll"] * Q * (S["T_h"] + S["tau_res"])
        R["supply"], Cc["supply"] = m_pbar, avail
    elif arch == "D":
        R["storage"], Cc["storage"] = E_el / S["e_st"], S["M_st"]
    elif arch == "B":
        R["energy"], Cc["energy"] = E_el, S["E_grid"]
    else:  # E, E2: each station stores its share; same storage technology and total budget as D
        R["storage"], Cc["storage"] = E_el / S["e_st"], S["M_st"]
    out = {"m": m, "sigma": sigma, "E_src": E_src, "E_el": E_el, "t_total": t_total, "t_launch": t_launch, "R": R, "C": Cc,
           "b_max": L["b_max"]}
    if arch == "A":
        out["m_pbar"] = m_pbar
    return out


def margins(ev):
    M = {k: 1.0 - ev["R"][k] / ev["C"][k] for k in ev["R"]}
    keys = list(M)
    arr = np.vstack([M[k] for k in keys])
    arr = np.where(np.isfinite(arr), arr, -np.inf)
    return M, keys, arr.min(0), np.array(keys)[arr.argmin(0)]
