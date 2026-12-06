# -*- coding: utf-8 -*-
"""Builds manuscript/SANDLER_V01.docx (JBIS layout: plain text, numbered references in square brackets, tables and
figures after the references) from results/results.json, so that every number in the text is the simulation's.
    python manuscript/src/build_manuscript.py"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..")))
import docx_engine as E                    # noqa: E402
from refs import LIB                       # noqa: E402
from isf import physics as P               # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "manuscript")
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
VERSION = "1.1.0"
GITHUB = "https://github.com/sandlerleon/interstellar-feasibility"
DOI_CODE = os.environ.get("ISF_DOI_CODE", "10.5281/zenodo.24900563")   # concept DOI (all versions)
TITLE = "Feasibility Boundaries of Antimatter-Assisted Interstellar Light-Sail Missions"


def n(x, d=0):
    s = "{:,.{d}f}".format(x, d=d)
    return s.replace("-", "−")


def sci(x, d=1):
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
    if round(m, d) >= 10:
        m /= 10; e += 1
    return ("%s×10$^{%d}$" % (n(m, d), e)) if abs(m - 1) > 1e-9 or d > 0 else "10$^{%d}$" % e


def pc(x, d=1):
    if 0 < abs(x) < 0.5 * 10 ** (-d - 2):
        return "<" + n(10 ** (-d), d) + "%"
    return n(100 * x, d) + "%"


def frac(x):
    return "0" if x == 0 else (sci(x, 1) if x < 1e-3 else n(x, 4))


V, REF, AM, IM, MC, H3, PA, SO = R["validation"], R["reference"], R["antimatter"], R["icymoon"], R["mc"]["cases"], R["h3"], R["pareto"], R["sobol"]
B = []


def add(*b):
    B.append(b)


# ------------------------------------------------------------------ numbers used in the text
ss = REF["starshot"]
vc_tab = {round(r["sigma_g_m2"], 6): r for r in REF["vcap_table"]}
req = {(r["beta"], r["eta_conv"]): r for r in AM["required"]}
gapE, gapR = MC["A_flyby"]["supply_gap_orders"]["earth"], MC["A_flyby"]["supply_gap_orders"]["ring"]
pmax = {(r["r_c"], r["T_lim"]): r["P_MW"] for r in IM["Pmax"]}
creep = {(r["depth"], r["T"]): r["rate_per_yr"] for r in IM["creep"]}
shield = {r["E_MeV"]: r["ice_m"] for r in IM["shield"]}
brill = {r["B_T"]: r["V_m3"] for r in AM["brillouin"]}
L_err = max(abs(r["E_closed"] / r["E_ode"] - 1) for r in V["launch"])
t_err = max(abs(r["t_closed"] / r["t_ode"] - 1) for r in V["launch"])
Eint_err = max(abs(r["E_int_ode"] / r["E_ideal"] - 1) for r in V["launch"])
cap_dev = V["capture"]["bound_kms"] / V["capture"]["HH_kms"] - 1
AT, KP, PS, H3b = R["A_targeted"], R["kappa"], R["pareto_stability"], R["h3_E2"]
gapPE, gapPR = MC["A_flyby"]["supply_gap_perfect"]["earth"], MC["A_flyby"]["supply_gap_perfect"]["ring"]
seq_err = max(abs(r["E_approx"] / r["E_ode"] - 1) for r in V["sequential"])
KAPS = ["0.800", "1.000", "%.3f" % P.KAPPA]
ps_all = [x for k in KAPS for x in PS["runs"][k]["sigma_ratio"]]
ps_ci = [c for k in KAPS for c in PS["runs"][k]["sigma_ratio_ci"]]
H2_ok = len(ps_all) == len(KAPS) * len(PS["seeds"]) and min(c[0] for c in ps_ci) > 1.0
ATf = AT["flyby"]


def ci_txt(ci):
    return "%s–%s" % (frac(ci[0]), frac(ci[1]))


def ratio_ci(case):
    c = MC[case]["ratio_ci"]
    return "%s–%s" % (n(c[0], 2), n(c[1], 2))


H1_cases = ["B_flyby", "B_capture", "D_flyby", "E_flyby"]
H1_ok = all(MC[c]["ratio_ci"] is not None and MC[c]["ratio_ci"][1] < 1 for c in H1_cases)
pf, pcpt = PA["flyby"], PA["capture"]
H3_ok = H3["E_feasible_D_not"] > 0
top = lambda obj: sorted(range(len(SO["keys"])), key=lambda i: -SO[obj]["ST"][i])
NICE = {"m_pl": "payload mass", "r_s": "sail radius", "P": "beam power", "D": "aperture", "beta": "cruise speed", "rmin": "closest approach",
        "sig_s": "membrane areal density", "A_L": "laser-band absorptance", "eps": "emissivity", "T_max": "sail temperature limit",
        "a_max": "acceleration limit", "R_vis": "stellar reflectance", "A_vis": "stellar absorptance", "eta_L": "laser efficiency",
        "T_cap": "duration limit", "e_st": "storage specific energy", "M_st": "storage mass budget", "P_cap_s": "installable power",
        "D_cap_s": "buildable aperture"}

# ------------------------------------------------------------------ front matter
add("title", TITLE)
add("author", "Leon Sandler")
add("small", "Independent Researcher, Northbrook, Illinois 60062, USA")
add("small", "Email: sandler.leon@gmail.com    ORCID: 0009-0007-4584-808X")
add("blank",)
ABSTRACT = (
    "Interstellar architectures that combine an exotic energy source, directed-energy launch and braking at the target star are rarely tested as one "
    "coupled system. This paper builds such a test for five architectures sharing one mission requirement: a Saturn-sourced antimatter laser, a "
    "ground-based array, a capture-constrained sail, a space-based array with energy storage and a distributed chain of optical stations. The model "
    "uses relativistic photon-momentum transfer with diffraction-limited interception, photogravitational capture at α Centauri A, conservation-consistent "
    "antimatter accounting, a conditional antiproton source-loss scenario and conduction limits for an icy-moon facility, and expresses every constraint "
    "as a normalised margin. Ideal photon energy is %s times the kinetic energy at 0.2c. Over the sampled collection efficiencies, the median antiproton "
    "supply shortfall is %s orders of magnitude under the theoretical ring-production estimate and %s under an Earth-analogue source. A Starshot-class sail is capturable only below %sc. "
    "Coupling cut feasible fractions to %s–%s of the independence prediction, capture-feasible designs need sail loadings below about 10$^{-3}$ g m$^{-2}$, "
    "and distributed stations help only where sail heating, acceleration or aperture limit." % (
        n(V["energy"][2]["ratio"], 2), n(gapR[1], 1), n(gapE[1], 1), n(ss["vcap_c"], 4),
        n(min(MC[c]["ratio_ci"][0] for c in H1_cases), 2), n(max(MC[c]["ratio_ci"][1] for c in H1_cases), 2)))
add("p0", "Abstract. " + ABSTRACT)
add("p0", "Keywords: interstellar propulsion; light sails; mission architecture; feasibility analysis; photogravitational capture")

# ------------------------------------------------------------------ 1 introduction
add("h1", "1. INTRODUCTION")
add("p", "Matter–antimatter annihilation releases about 9×10$^{16}$ J kg$^{-1}$, which has kept antimatter in view as an energy source for space "
         "propulsion for four decades [@Forward1985;@Schmidt2000;@Cassenti1993;@Frisbee2003]. Directed-energy propulsion pursues a different route to the "
         "nearest stars: a gram-scale light sail accelerated to about 0.2c by a gigawatt- to terawatt-class phased laser array [@Lubin2016;@Parkin2018;@Kulkarni2018]. "
         "Work on that route has refined relativistic sail dynamics [@Kipping2017;@Kulkarni2018], sail materials, shape and thermal control "
         "[@Atwater2018;@Campbell2022;@Brewer2022], beam-riding stability [@Manchester2017;@Ilic2019] and braking at the destination by stellar photon "
         "pressure and gravity assists [@Heller2017;@Heller2017b].")
add("p", "Concepts that join these threads, for example harvesting antiprotons in Saturn's magnetosphere, processing them in a shielded facility on an "
         "icy moon and using the energy to launch a sail that is captured at α Centauri, span magnetospheric physics, accelerator physics, photonics, "
         "glaciology and stellar dynamics. Checking each stage on its own can miss the coupling between them. The sail loading that makes capture possible "
         "changes the launch energy, the sail temperature and the acceleration; the cruise speed fixes both the mission duration and the energy that the "
         "source must store; the energy fixes the antimatter inventory and the heat that the infrastructure must reject. This paper therefore replaces "
         "stage-by-stage consistency tests with a coupled mission model and asks which combinations of energy availability, propulsion physics, spacecraft "
         "mass, sail properties and destination braking permit a physically consistent mission. The Saturn-sourced antimatter architecture remains the "
         "central case study, but it is compared with four alternatives that meet the same requirement.")
add("h2", "1.1 Contribution")
add("p", "Table 1 compares the scope of the present model with system-level studies of directed-energy launch. The new elements are the coupling of "
         "launch, capture and energy source in one model; a conservation-consistent energy account for antimatter, including the pre-acceleration of "
         "antiprotons; antiproton supply treated as a conditional source-loss scenario rather than a measured inventory; thermal and geomechanical limits "
         "of an icy-moon facility; and a dimensionless margin that identifies the limiting subsystem of every configuration.")
add("h2", "1.2 Hypotheses")
add("p", "Three hypotheses were stated before the simulations were run. H1: mission feasibility is dominated by coupled subsystem constraints rather than "
         "by isolated propulsion performance; it is falsified if the joint feasible fraction equals the product of the single-constraint pass rates, "
         "the value implied by treating the subsystems as independent. H2: a capture requirement changes the optimal architecture; it is falsified if the "
         "Pareto-optimal designs for flyby and capture have the same sail loading and cruise speed within sampling uncertainty. H3: distributed optical "
         "infrastructure improves mission-level performance under some conditions; it is falsified if no distributed configuration is feasible where the "
         "single array with the same installed power is not. Two bases of comparison are used: equal total hardware (the same total aperture area) and "
         "an equal limit on the aperture of any one station. Negative results are reported as such.")

# ------------------------------------------------------------------ 2 architectures
add("h1", "2. REFERENCE MISSION ARCHITECTURES")
add("p", "All architectures deliver a payload of 0.1–10 g to α Centauri A at a distance of 4.37 light years (Table 2). Architecture A is the original "
         "concept: antiprotons harvested at Saturn are annihilated, and the energy, converted to electricity, drives a space-based laser. Architecture B "
         "is the Starshot-class reference: a ground-based array powered from the grid, with atmospheric transmission of 0.7–0.9. Architecture C is B "
         "re-scoped from flyby to capture. Architecture D is a space-based array whose launch energy is accumulated in storage from solar or nuclear "
         "power. Architecture E divides the aperture area and installed power of D among N = 2–16 stations placed along the launch path and fired in "
         "sequence; each station has 1/N of the area and of the power. A variant, E$'$, keeps the installed power of D but gives every station the full design aperture of D, "
         "so that distribution is used to overcome a limit on the largest constructible aperture rather than to share a fixed aperture area. "
         "Interstellar relay stations, which would need their own deployment, energy and station-keeping, are outside the scope; the stations of E and "
         "E$'$ are in the Solar System. For architecture A the margins of Section 3.4 screen propulsion and resource supply only; the infrastructure "
         "that would process, store and convert the antiprotons is assessed separately (Section 4) and as diagnostics of the screening candidates "
         "(Section 6.3), not inside the margins.")
add("p", "Each architecture is evaluated for two objectives. A flyby must deliver data within a duration limit T$_{cap}$ (launch to data on Earth, "
         "50–150 years). A capture must, in addition, arrive below the speed at which stellar radiation pressure can bind the sail into orbit and survive "
         "the stellar flux at closest approach. Physical return of a probe is not considered; the duration includes the 4.37 years of light travel of "
         "the returned data.")

# ------------------------------------------------------------------ 3 coupled model
add("h1", "3. COUPLED PHYSICAL MODEL")
add("h2", "3.1 Relativistic photon-momentum launch")
add("p", "A sail with reflectance R and absorptance A moving away from the source at speed βc intercepts the energy of a beam of power P (measured at "
         "the source) at the rate P(1−β), because it recedes from the photons, and each reflected photon transfers 2/(1+β) of its momentum. The force is")
add("eq", r"F = \frac{P f(x)}{c}\left(1-\beta\right)\left(A+\frac{2R}{1+\beta}\right) ,", "1")
add("p0", "where f(x) is the fraction of the beam intercepted at distance x. For a near-perfect reflector, with the Doppler factor k = [(1+β)/(1−β)]$^{1/2}$, "
          "the work–energy relation d(γmc$^{2}$)/dx = F integrates in closed form,")
add("eq", r"k^{3}-3k+2=\frac{12P_{eff}X}{mc^{3}},\qquad X=\int_{0}^{x}f\,dx' ,", "2")
add("p0", "with P$_{eff}$ = P(R + A/2) multiplied by the atmospheric transmission for a ground array. The energy that a perfect reflector intercepts to "
          "reach β is")
add("eq", r"E_{\gamma}=\frac{mc^{2}}{2}\left[\gamma\left(1+\beta\right)-1\right] ,", "3")
add("p0", "which exceeds the kinetic energy (γ−1)mc$^{2}$ by a factor of %s at 0.2c, %s at 0.1c and %s at 0.046c (Table 3). The beam is "
          "focused by a filled circular aperture of diameter D at wavelength λ = 1.064 μm; the fraction of an Airy pattern within the sail radius r is "
          "f = 1 − J$_{0}^{2}$(u) − J$_{1}^{2}$(u), u = πDr/(λx), so the illumination integral X saturates at %s πDr/λ. A target speed is reachable only if "
          "the X required by Eq. (2) is below this limit. The launch time follows by quadrature of dx/(βc) along the closed-form β(x), and the energy "
          "emitted by the source is P(t$_{end}$ − x$_{end}$/c), which includes the beam spilled past the sail. The sail-frame heating at the start of the "
          "launch is A·P/(πr$^{2}$), balanced by two-sided emission 2εσT$^{4}$, and the initial acceleration is 2P$_{eff}$/(mc). The spacecraft mass is "
          "m = m$_{pl}$ + σ$_{s}$πr$^{2}$ for a membrane of areal density σ$_{s}$, and the total sail loading is σ = m/(πr$^{2}$)." % (
              n(V["energy"][2]["ratio"], 2), n(V["energy"][1]["ratio"], 1), n(V["energy"][0]["ratio"], 1), n(R["constants"]["G_INF"], 3)))
add("h2", "3.2 Destination capture")
add("p", "A sail that approaches the star face-on loses, per unit mass, the work R$_{s}$L/(2πcσr$_{min}$) done by radiation pressure between infinity and "
         "the closest approach r$_{min}$ (R$_{s}$ = (A + 2R)/2 for the stellar spectrum). If it turns edge-on after periastron, capture requires")
add("eq", r"v_{\infty}\le v_{cap}=\kappa\sqrt{\frac{R_{s}L_{\star}}{\pi c\,\sigma\,r_{min}}} .", "4")
add("p0", "For α Centauri A (L = 1.522 L$_{⊙}$, R = 1.224 R$_{⊙}$ [@Heller2017]) with σ = 8.6×10$^{-4}$ g m$^{-2}$ and r$_{min}$ = 5 stellar radii, the bound "
          "(κ = 1) gives %s km s$^{-1}$, %s below the %s km s$^{-1}$ found by numerical trajectory integration [@Heller2017]; κ = %s calibrates Eq. (4) "
          "to that result. The scaling v$_{cap}$ ∝ σ$^{-1/2}$ follows from the energy balance. The sail must also survive the stellar flux at closest "
          "approach, %s MW m$^{-2}$ at 5 stellar radii, with absorptance A$_{vis}$ and emissivity ε." % (
              n(V["capture"]["bound_kms"]), pc(-cap_dev, 1), n(V["capture"]["HH_kms"]), n(V["capture"]["kappa"], 3), n(REF["star_flux_5R"] / 1e6, 2)))
add("h2", "3.3 Antimatter energy chain and relativistic energy conservation")
add("p", "The electrical energy of the laser is the source energy divided by the wall-plug efficiency η$_{L}$ (0.3–0.6). Annihilation of an antiproton "
         "with a proton releases 2m$_{p}$c$^{2}$, of which a fraction η$_{conv}$ (0.05–0.5) is converted to electricity, so the antiproton mass required is "
         "E$_{el}$/(2η$_{conv}$c$^{2}$). The original study framed pre-acceleration of the stored antiprotons to a Lorentz factor of about 7,000 as a "
         "possible energy multiplier and compared the kinetic energy invested with the rest-mass energy released. Energy conservation settles the question "
         "directly. An antiproton carrying kinetic energy KE that annihilates with a proton at rest releases KE + 2m$_{p}$c$^{2}$: the kinetic energy is "
         "not lost but appears in the products. Pre-acceleration costs KE/η$_{acc}$ and returns at most η$_{rec}$(KE + 2m$_{p}$c$^{2}$), so relative to "
         "annihilation at rest the net change is")
add("eq", r"\Delta E = KE\left(\eta_{rec}-\frac{1}{\eta_{acc}}\right)\le0 ,", "5")
add("p0", "with equality only for a lossless accelerator and complete recovery. Pre-acceleration can store energy, at a loss, but cannot create it. "
          "At γ = 7,000 the kinetic energy is %s times the rest-mass energy 2m$_{p}$c$^{2}$; the earlier ratio of about 1:3,500 is this comparison and not "
          "an energy-return ratio. The relativistic beam's momentum offers no advantage over photons either: its momentum per unit energy is β/c ≈ 1/c." % n(AM["preacc"]["ratio_KE_rest"]))
add("p", "Antiproton supply is modelled as a source-loss balance dN/dt = Q − N/τ − H, where Q is the production rate in the trapping region, τ the "
         "residence time and H the harvest rate; over a harvest time T$_{h}$ at most η$_{coll}$Q(T$_{h}$ + τ) can be collected. Two conditional scenarios "
         "set Q. The Earth-analogue scenario scales the 2 ng yr$^{-1}$ fill rate estimated for Earth's trapped antiproton belt [@Bickford2007], whose "
         "existence PAMELA confirmed [@Adriani2011], by the measured galactic cosmic-ray intensity ratio between 9.5 and 1 au, 1.18–1.34 "
         "[@Roussos2020]. The ring-production scenario uses the theoretical estimate of about 250 μg yr$^{-1}$ injected by cosmic-ray interactions with "
         "Saturn's rings [@Bickford2007;@Cooper2018]. Neither population has been observed at Saturn, whose belts are confirmed proton belts "
         "[@Kotova2019;@Roussos2018]; both scenarios are conditional, and the incident cosmic-ray intensity alone does not determine a trapped population, "
         "which also depends on magnetic topology, target material, trapping and ring and moon absorption. Storage is bounded by the Brillouin density "
         "n$_{B}$ = ε$_{0}$B$^{2}$/(2m$_{p}$) of a non-neutral plasma [@Brillouin1945;@Davidson2001].")
add("h2", "3.4 Feasibility margins")
add("p", "Every constraint i is written as a requirement R$_{i}$ and a capacity C$_{i}$ with the same dimension (energies and forces linearly, speeds "
         "squared and temperatures to the fourth power, so that each ratio is proportional to an energy, power or force). The normalised margin and the "
         "mission margin are")
add("eq", r"M_{i}=1-\frac{R_{i}}{C_{i}},\qquad M_{mission}=\min_{i}M_{i} .", "6")
add("p0", "M$_{mission}$ > 0 means that all modelled constraints are met; the index of the minimum identifies the limiting subsystem. The constraints are "
          "beam reach, sail heating during launch, acceleration, installed power, aperture, duration, capture speed and sail heating at the star (capture "
          "only), and the energy source: grid energy (B), storage mass (D, E) or antiproton supply (A). The minimum-margin construction is not new; the "
          "contribution is its application to coupled interstellar architectures and the map of where the limiting subsystem changes.")

# ------------------------------------------------------------------ 4 icy moon
add("h1", "4. THERMAL AND GEOMECHANICAL CONSTRAINTS OF ICY-MOON INFRASTRUCTURE")
add("p", "The original architecture placed the antiproton processing facility several kilometres below the surface of Mimas, by analogy with "
         "underground laboratories. Shielding, heat rejection and creep set the depth and power of such a facility.")
add("p", "Shielding. The facility needs protection from Saturn's trapped protons, not the muon-free environment of a neutrino laboratory. The continuous-"
         "slowing-down range of a 1 GeV proton in water is 325 g cm$^{-2}$ [@PSTAR], or %s m of ice, and ten nuclear interaction lengths are %s m. Metres to "
         "tens of metres of ice, not kilometres, are therefore the relevant scale for the belt protons. Stopping range alone does not establish "
         "adequate protection against the complete radiation environment, including secondary particles from hadronic showers and the cosmic-ray "
         "background; a transport calculation would be needed to set a design depth." % (n(shield[1000.0], 1), n(IM["interaction_lengths_10_m"], 0)))
add("p", "Heat rejection. Ice conducts heat with k ≈ a/T, a = 567 W m$^{-1}$ [@Klinger1980]. For a spherical cavity of radius r$_{c}$ whose centre lies at "
         "depth d below a surface at T$_{s}$ (about 70 K on Mimas [@Howett2011]), the Kirchhoff variable a ln(T/T$_{s}$) is harmonic, and the steady wall "
         "temperature for a dissipated power P$_{w}$ follows from an image source,")
add("eq", r"T_{wall}=T_{s}\exp\left[\frac{P_{w}\left(1-r_{c}/2d\right)}{4\pi a r_{c}}\right] .", "7")
add("p0", "A transient finite-volume solution of the same problem with temperature-dependent conductivity and heat capacity converges to Eq. (7) to "
          "within %s (Table 4). Keeping the wall below 200 K limits continuous dissipation to %s MW for a 10 m cavity, %s MW for 50 m and %s MW for 200 m. "
          "Any facility whose continuous waste heat exceeds about a megawatt must reject it at the surface; at 300 K a radiator needs %s m$^{2}$ per "
          "100 MW. Pulsed loads are different: the %s J of waste heat from one 10-minute, 100 GW launch at 45%% laser efficiency can be absorbed by warming "
          "and melting %s m$^{3}$ of ice." % (
              pc(abs(V["cavity"]["T_transient_end"] / V["cavity"]["T_steady_closed"] - 1), 4), n(pmax[(10.0, 200.0)], 2), n(pmax[(50.0, 200.0)], 2),
              n(pmax[(200.0, 200.0)], 1), sci(IM["radiator_m2_100MW_300K"], 1), sci(IM["pulse"]["Q_J"], 1), sci(IM["pulse"]["ice_m3"], 1)))
add("p", "Creep. Mimas's surface gravity is 0.064 m s$^{-2}$, so the overburden at 1 km depth is only %s MPa. With Glen's flow law and Nye's closure "
         "relation [@Nye1953;@Cuffey2010;@Goldsby2001], the closure rate of a cavity at 1 km is %s yr$^{-1}$ at a wall temperature of 200 K and %s "
         "yr$^{-1}$ at 250 K: creep does not limit a shallow facility unless its walls approach the melting point. Mimas is now thought to contain an "
         "ocean 20–30 km below its surface [@Lainey2024], which bounds the depth of any facility and makes its thermal footprint relevant to the stability "
         "of the shell. These estimates are a feasibility check, not a design; the underground facility remains an engineering assumption whose heat "
         "must, at industrial power, be rejected at the surface." % (
             n(P.RHO_ICE * P.G_MIMAS * 1000 / 1e6, 3), sci(creep[(1000.0, 200.0)], 1), sci(creep[(1000.0, 250.0)], 1)))

# ------------------------------------------------------------------ 5 method
add("h1", "5. COMPUTATIONAL METHOD AND VALIDATION")
add("p", "Each configuration combines design variables (payload mass, sail radius, beam power, aperture, cruise speed, closest approach), technology "
         "parameters (membrane areal density, reflectance, absorptance and emissivity, sail temperature limit, acceleration limit, laser efficiency, "
         "atmospheric transmission, duration limit) and architecture capacities (installable power and aperture, grid energy, storage specific energy and "
         "mass budget, conversion and collection efficiencies, harvest and residence times). The ranges are listed in Table 5; they are deliberately wide, "
         "and positive quantities spanning more than a factor of three are sampled log-uniformly. Because the ranges have no empirical probabilistic "
         "basis, the share of feasible samples is reported as the feasible fraction of the investigated space, not as a probability of mission success.")
add("p", "Four studies were run on %s configurations: (i) a coupled Monte Carlo evaluation of all architectures and objectives on common samples; "
         "(ii) a Pareto analysis of launch-to-data duration against source energy per kilogram of payload, with the technology at the optimistic end of "
         "every range so that the result reflects the physics of each objective; (iii) variance-based global sensitivity of the logarithm of the limiting "
         "requirement-to-capacity ratio (Sobol indices with Saltelli and Jansen estimators [@Sobol2001;@Saltelli2010] on %s scrambled Sobol points, "
         "%s model evaluations, bootstrap intervals); and (iv) two-dimensional feasibility maps. Rare outcomes are reported with their sample counts and exact "
         "(Clopper–Pearson) 95%% intervals; architecture A, whose feasible configurations are rare, was resampled with %s configurations. Because the "
         "capture bound is calibrated to a single published trajectory study, the capture results were repeated with κ = 0.8 (an assumed "
         "conservative value), 1.0 (the uncalibrated bound) and %s (the calibration), and the Pareto analysis was repeated on %d independent samples of "
         "%s designs for each value. The feasible fraction of architecture B converged from %s at 10,000 samples to %s at 200,000; this does not "
         "establish convergence for the rarer outcomes, for which the intervals are given." % (
             n(R["mc"]["n"]), n(SO["N"]), n(SO["evaluations"]), n(ATf["n"]), n(P.KAPPA, 3), len(PS["seeds"]), n(PS["n"]),
             frac(R["convergence"]["10000"]), frac(R["convergence"]["200000"])))
add("p", "Validation (Table 4). The closed-form launch was compared with an adaptive eighth-order integration of the equation of motion with the Airy "
         "interception: launch time, distance and emitted energy agree within %s, %s and %s. The intercepted energy of the integration equals Eq. (3) "
         "within %s. With R = 0.999 and A = 10$^{-4}$ the effective-power approximation differs from the integration by %s in emitted energy. For "
         "the distributed stations, the mission-model estimate (each station run to an equal share of the illumination integral) was compared with an "
         "integration of N sequential stations in which the sail enters each station's range with the speed it carries: the target speed is reached "
         "exactly, because the illumination integrals of Eq. (2) add, and the emitted energy agrees within %s over twelve random cases. The capture bound "
         "reproduces the published numerical capture speed within %s before calibration; this checks the bound at one point and does not validate it "
         "at other loadings or approaches. The cavity solution is checked against the transient model. Fourteen automated tests cover these checks, "
         "the unit conversions of the supply scenarios and the sign convention of the margins." % (
             pc(t_err, 3), pc(max(abs(r["x_closed"] / r["x_ode"] - 1) for r in V["launch"]), 3), pc(L_err, 3), pc(Eint_err, 5),
             pc(abs(V["partial"]["E_approx"] / V["partial"]["E_ode"] - 1), 3), pc(seq_err, 1), pc(abs(cap_dev), 1)))

# ------------------------------------------------------------------ 6 results
add("h1", "6. FEASIBILITY AND OPTIMISATION RESULTS")
add("h2", "6.1 Launch energy and the Starshot-class reference")
add("p", "For a 1 g payload on a 1 g sail of 2 m radius (σ = %s g m$^{-2}$) driven by 100 GW, 0.2c is out of reach with a 1 km aperture (terminal speed "
         "%sc) and is reached in %s s over %s km with a 10 km aperture, for an emitted source energy of %s TJ against a kinetic energy of %s TJ. The "
         "intensity on the sail, %s GW m$^{-2}$, requires an absorptance near 10$^{-5}$ or below to keep the sail below about 1,500 K with an emissivity of "
         "0.1, consistent with the extreme reflectivity requirements reported for Starshot sails [@Atwater2018;@Brewer2022]." % (
             n(ss["sigma_g_m2"], 3), n(ss["D1000"]["bmax"], 3), n(ss["D10000"]["t"]), n(ss["D10000"]["x"] / 1e3), n(ss["D10000"]["E_TJ"], 1),
             n(ss["KE_TJ"], 2), n(ss["D10000"]["flux_GW_m2"], 1)))
add("h2", "6.2 Capture changes the mission")
add("p", "The same reference sail could be captured only below %sc (Eq. 4), a transit of about %s years. Capture at 0.2c would require a total sail "
         "loading of %s g m$^{-2}$, about 1/%s of the graphene-class value assumed by Heller and Hippke. Table 6 lists the capture speed and transit time "
         "against loading: a captured mission within a century needs σ below about 10$^{-3}$ g m$^{-2}$, and the cruise speed falls from 0.2c (transit 21.9 "
         "years) to 0.046c (95 years) at the graphene-class loading. A loading this low also makes a 1 g payload require a sail of about 20 m radius "
         "or more, which in turn lowers the launch energy per kilogram but exposes the full sail to the stellar flux at closest approach: %s MW m$^{-2}$ at "
         "five stellar radii, where an absorptance of 0.01 and an emissivity of 0.1 give %s K." % (
             n(ss["vcap_c"], 4), n(vc_tab[0.16]["transit_yr"], -2) if False else n(round(vc_tab[0.16]["transit_yr"], -2)), sci(REF["sigma_for_0p2c"] * 1e-0, 1),
             n(round(8.6e-4 / REF["sigma_for_0p2c"])), n(REF["star_flux_5R"] / 1e6, 2), n(REF["T_star_5R_A0.01_eps0.1"])))
add("p", "The capture results depend on the calibration of Eq. (4). Over the full sampled ranges, capture by the ground array is feasible in %s "
         "configurations (%s) with κ = %s, %s (%s) with κ = 1.0 and %s (%s) with κ = 0.8; for the space-based arrays it is feasible in at most %s sampled configuration. "
         "The capture boundary therefore moves with the calibration, and the specific numbers that depend on it, such as the shortest capture "
         "duration, are reported for all three values in Section 6.6." % (
             n(KP[KAPS[2]]["B"]["n_feasible"]), ci_txt(KP[KAPS[2]]["B"]["ci"]), n(P.KAPPA, 3), n(KP["1.000"]["B"]["n_feasible"]), ci_txt(KP["1.000"]["B"]["ci"]),
             n(KP["0.800"]["B"]["n_feasible"]), ci_txt(KP["0.800"]["B"]["ci"]), n(max(KP[k][a]["n_feasible"] for k in KAPS for a in ("D", "E")))))
add("h2", "6.3 Antimatter supply")
add("p", "Fig. 6 shows the antiproton mass needed by the reference mission. At 0.2c with η$_{conv}$ = 0.2 it is %s g (%s–%s g for conversion "
         "efficiencies of 0.5–0.05); at 0.046c it is %s g. Over the sampled configurations of architecture A the median requirement is %s g. Against "
         "this, the Earth-analogue source scaled to Saturn delivers %s–%s ng yr$^{-1}$ and the theoretical ring-production estimate about 250 μg yr$^{-1}$. "
         "Over the sampled collection efficiencies (10$^{-4}$ to 1), the supply gap log$_{10}$(required/available) has a median of %s orders of "
         "magnitude (5th–95th percentile %s–%s) in the Earth-analogue scenario and %s (%s–%s) in the ring-production scenario. With perfect collection "
         "the medians are %s and %s orders. A gap of a few orders of magnitude under the most favourable published estimate is a different conclusion "
         "from the 14–19 orders reported in the original study, which rested on an Earth-analogue extrapolation alone; the conditional scenarios replace it." % (
             n(req[(0.2, 0.2)]["m_pbar_g"], 2), n(req[(0.2, 0.5)]["m_pbar_g"], 2), n(req[(0.2, 0.05)]["m_pbar_g"], 1), n(req[(0.046, 0.2)]["m_pbar_g"], 2),
             n(MC["A_flyby"]["m_pbar_g"][1], 2), n(2.0 * 1.18, 2), n(2.0 * 1.34, 2), n(gapE[1], 1), n(gapE[0], 1), n(gapE[2], 1), n(gapR[1], 1),
             n(gapR[0], 1), n(gapR[2], 1), n(gapPE[1], 1), n(gapPR[1], 1)))
atS = ATf["samples"]
if atS:
    sup_set = sorted({r_["supply"] for r_ in atS})
    add("p", "Rare screening candidates exist. Of %s resampled configurations of architecture A, %s pass every screening margin for a flyby "
             "(feasible fraction %s, 95%% interval %s) and %s for capture. All flyby candidates use the %s scenario, collection efficiencies of %s–%s, "
             "payloads of %s–%s g and cruise speeds of %s–%sc, and need %s–%s mg of antiprotons. They are candidates of the propulsion-and-resource screen, "
             "not feasible missions. Their launch waste heat from conversion and the laser, %s–%s TJ, could be buffered by warming and melting %s–%s m$^{3}$ "
             "of ice (Section 4), but each must store its antiprotons, at the Brillouin limit in %s–%s m$^{3}$ of 10 T field, and annihilate them and "
             "convert the energy to electricity at launch power within minutes; neither step has a demonstrated technology basis at this scale." % (
                 n(ATf["n"]), n(ATf["n_feasible"]), frac(ATf["feasible"]), ci_txt(ATf["ci"]), n(AT["capture"]["n_feasible"]),
                 " and ".join({"ring": "ring-production", "earth": "Earth-analogue"}[x] for x in sup_set),
                 n(min(r_["eta_coll"] for r_ in atS), 2), n(max(r_["eta_coll"] for r_ in atS), 2), n(min(r_["m_pl_g"] for r_ in atS), 2), n(max(r_["m_pl_g"] for r_ in atS), 2),
                 n(min(r_["beta"] for r_ in atS), 3), n(max(r_["beta"] for r_ in atS), 3), n(min(r_["m_pbar_mg"] for r_ in atS), 2), n(max(r_["m_pbar_mg"] for r_ in atS), 1),
                 n(min(r_["waste_TJ"] for r_ in atS), 1), n(max(r_["waste_TJ"] for r_ in atS), 0), sci(min(r_["ice_m3"] for r_ in atS), 1), sci(max(r_["ice_m3"] for r_ in atS), 1),
                 sci(min(r_["V_brillouin_10T_m3"] for r_ in atS), 1), sci(max(r_["V_brillouin_10T_m3"] for r_ in atS), 1)))
else:
    add("p", "In %s resampled configurations of architecture A no flyby configuration passes every screening margin (95%% upper bound %s)." % (
        n(ATf["n"]), frac(ATf["ci"][1])))
add("p", "Storage adds a further constraint: half a gram of antiprotons at the Brillouin limit occupies %s m$^{3}$ of 10 T field (%s m$^{3}$ at 20 T)." % (
    sci(brill[10.0], 1), sci(brill[20.0], 1)))
add("h2", "6.4 Coupled feasibility across architectures (H1)")
cases_txt = "; ".join("%s %s" % (lab, frac(MC[c]["feasible"])) for c, lab in (("A_flyby", "A flyby"), ("B_flyby", "B flyby"), ("B_capture", "C (capture)"),
                                                                             ("D_flyby", "D flyby"), ("E_flyby", "E flyby")))
add("p", "Fig. 5 shows, for every architecture and objective, the share of sampled configurations that violate each constraint, and Table 8 the "
         "feasible counts with exact intervals (feasible fractions: %s). The limiting subsystem of A is the antiproton supply in %s of flyby configurations; that of D and E is energy storage (%s and %s); "
         "B is limited by grid energy (%s), aperture (%s) and duration (%s), and its capture variant C by the capture speed (%s) and sail heating at the "
         "star (%s). Every subsystem limits some part of the space, and the joint feasible fraction is far below the product of the single-constraint pass "
         "rates: the ratio of the two is %s for B flyby, %s for C, %s for D flyby and %s for E flyby (95%% bootstrap intervals). The constraints are "
         "negatively coupled through the shared spacecraft mass, sail size and cruise speed: the sail that is light enough to capture or to reach high "
         "speed is the one that heats, accelerates and spills the beam the most. H1 is %s." % (
             cases_txt, pc(MC["A_flyby"]["limiting"]["supply"], 0), pc(MC["D_flyby"]["limiting"]["storage"], 0), pc(MC["E_flyby"]["limiting"]["storage"], 0),
             pc(MC["B_flyby"]["limiting"].get("energy", 0), 0), pc(MC["B_flyby"]["limiting"].get("aperture", 0), 0), pc(MC["B_flyby"]["limiting"].get("duration", 0), 0),
             pc(MC["B_capture"]["limiting"].get("capture", 0), 0), pc(MC["B_capture"]["limiting"].get("star_T", 0), 0),
             ratio_ci("B_flyby"), ratio_ci("B_capture"), ratio_ci("D_flyby"), ratio_ci("E_flyby"), "supported" if H1_ok else "not supported"))
add("h2", "6.5 Feasibility boundaries")
add("p", "Figs. 1 and 2 map the ground architecture B for a 1 g payload, 100 GW and a 5 km aperture, with the technology at the optimistic end of "
         "its range; the colour shows the constraint with the smallest margin, inside and outside the feasible region. For a 2 m sail the flyby region "
         "extends from about 0.03c, where the 150-year duration limit binds, up to the beam-reach and grid-energy limits at 0.14–0.3c, with the aperture "
         "the tightest constraint inside it and the acceleration limit at the lowest loadings. The same sail cannot be captured at any speed that "
         "satisfies the duration limit: the capture speed limits the whole panel. A 30 m sail extends the beam reach, because the interception range grows "
         "with the sail radius, and admits capture in a narrow wedge, loadings below about 2×10$^{-3}$ g m$^{-2}$ and cruise speeds of 0.03–0.065c, between "
         "the duration limit and the capture bound of Eq. (4). The source energy per kilogram of payload (Fig. 2) grows with both loading and speed; "
         "along the capture bound it stays near 10$^{15}$–10$^{16}$ J kg$^{-1}$, because the low loading that permits capture also makes the launch cheap per "
         "kilogram of payload.")
add("h2", "6.6 Flyby and capture optimisation (H2)")
rk = {k: PS["runs"][k] for k in KAPS}
add("p", "With optimistic technology, %s of %s sampled designs are feasible for a flyby and %s for capture (Fig. 3). The shortest launch-to-data "
         "duration is %s years for a flyby and %s years for capture. Because Pareto-selected designs depend on the rest of the sample, they are not "
         "independent observations, and the comparison is reported as an effect size with its stability rather than as a significance test. Across %d "
         "independent samples of %s designs, the median total sail loading of the flyby front exceeds that of the capture front by a factor of %s–%s "
         "with the calibrated capture bound, %s–%s with κ = 1.0 and %s–%s with κ = 0.8; every within-run bootstrap interval of the ratio lies above %s. "
         "The capture fronts also cruise more slowly (median flyby/capture speed ratio %s–%s). The shortest capture duration is %s–%s years with "
         "κ = %s, %s–%s with 1.0 and %s–%s with 0.8, against %s–%s for a flyby. H2 is %s across seeds and calibrations: the capture requirement moves "
         "the optimum to large, ultra-light sails at a few per cent of the speed of light." % (
             n(pf["n_feasible"]), n(600000), n(pcpt["n_feasible"]), n(pf["min_duration"], 1), n(pcpt["min_duration"], 1), len(PS["seeds"]), n(PS["n"]),
             n(min(rk[KAPS[2]]["sigma_ratio"])), n(max(rk[KAPS[2]]["sigma_ratio"])), n(min(rk["1.000"]["sigma_ratio"])), n(max(rk["1.000"]["sigma_ratio"])),
             n(min(rk["0.800"]["sigma_ratio"])), n(max(rk["0.800"]["sigma_ratio"])), n(min(c[0] for c in ps_ci)),
             n(min(min(rk[k]["beta_ratio"]) for k in KAPS), 2), n(max(max(rk[k]["beta_ratio"]) for k in KAPS), 2),
             n(min(rk[KAPS[2]]["min_t_capture"]), 1), n(max(rk[KAPS[2]]["min_t_capture"]), 1), n(P.KAPPA, 3),
             n(min(rk["1.000"]["min_t_capture"]), 1), n(max(rk["1.000"]["min_t_capture"]), 1), n(min(rk["0.800"]["min_t_capture"]), 1), n(max(rk["0.800"]["min_t_capture"]), 1),
             n(min(PS["min_t_flyby"]), 1), n(max(PS["min_t_flyby"]), 1), "supported" if H2_ok else "not supported in every run"))
add("h2", "6.7 Distributed optical stations (H3)")
add("p", "On the common samples, the distributed architecture E (equal total hardware) is feasible in %s of configurations and the single "
         "space array D in %s; E is feasible where D is not in %s and the reverse in %s. The advantage is conditional. Where D is limited by sail heating, "
         "acceleration or aperture, E has the larger margin in %s, %s and %s of configurations, because each station delivers a fraction of the power "
         "over its own interception range. Where D is limited by energy storage, which is most of the space, E never helps: for the same installed "
         "hardware the product of power and interception range, which sets the reachable speed (Eq. 2), falls by √N. When distribution is instead used "
         "to overcome a limit on the largest single aperture (E$'$), it is feasible in %s of configurations and where D is not in %s. For capture, "
         "the variants are feasible where D is not in %s and %s of configurations, at most one sampled configuration. H3 is supported for thermally, mechanically or aperture-limited flyby "
         "launches, on the basis of an idealised model whose sequential-station approximation was checked against direct integration (Section 5); "
         "pointing, timing and station-keeping of real stations are not modelled, so the result is provisional." % (
             frac(H3["E_feasible"]), frac(H3["D_feasible"]), frac(H3["E_feasible_D_not"]), frac(H3["D_feasible_E_not"]),
             pc(H3["by_D_limit_sail_T"]["E_better"], 0), pc(H3["by_D_limit_accel"]["E_better"], 0), pc(H3["by_D_limit_aperture"]["E_better"], 0),
             frac(H3b["E_feasible"]), frac(H3b["E_feasible_D_not"]), frac(H3["capture"]["E_feasible_D_not"]), frac(H3b["capture"]["E_feasible_D_not"])))
add("h2", "6.8 Global sensitivity")
tf, tc = top("flyby"), top("capture")
add("p", "Fig. 4 shows the Sobol indices of the limiting requirement-to-capacity ratio for architecture D. The cruise speed (total index %s for flyby, %s "
         "for capture), the membrane areal density (%s, %s) and the sail radius (%s, %s) dominate, followed by beam power and aperture; their total "
         "indices exceed the first-order indices severalfold, so interactions carry much of the variance. Technology parameters such as the absorptance, "
         "emissivity and temperature limit matter little over their ranges once the design adapts, and the storage mass budget is the leading capacity." % (
             n(SO["flyby"]["ST"][SO["keys"].index("beta")], 2), n(SO["capture"]["ST"][SO["keys"].index("beta")], 2),
             n(SO["flyby"]["ST"][SO["keys"].index("sig_s")], 2), n(SO["capture"]["ST"][SO["keys"].index("sig_s")], 2),
             n(SO["flyby"]["ST"][SO["keys"].index("r_s")], 2), n(SO["capture"]["ST"][SO["keys"].index("r_s")], 2)))

# ------------------------------------------------------------------ 7 discussion
add("h1", "7. DISCUSSION AND TECHNOLOGY ROADMAP")
add("p", "The coupled model changes the conclusions of the stage-by-stage analysis in three ways. First, the launch subsystem is not internally "
         "consistent at the level previously claimed: the ideal photon energy is 5.4 times the kinetic energy at 0.2c, and beam spill adds more, so launch "
         "energy and acceleration time follow from photon momentum, not from kinetic energy divided by power. Second, the antimatter question is a supply "
         "question with conditional scenarios: under the most favourable published estimate the gap is a few orders of magnitude, not tens; only rare "
         "combinations of that scenario with high collection efficiency and small, slow payloads close it in the screening, and those candidates rest on "
         "undemonstrated antiproton storage and conversion at launch power. Third, capture and launch cannot be designed "
         "separately: the loading that permits capture sets the sail size, the launch energy and the stellar heating at once.")
add("p", "Read as a roadmap, the margins identify thresholds. Architecture A becomes feasible only if the antiproton supply rises to the gram level "
         "within a century, tens of times above the ring-production estimate even with perfect collection, and if annihilation energy can be converted "
         "to electricity at tens of per cent. A captured mission within about a century needs a total loading below 10$^{-3}$ g m$^{-2}$ together with "
         "broadband stellar reflectance, a stellar absorptance of order 10$^{-2}$ or below and high emissivity, so that the sail survives megawatts per "
         "square metre at closest approach; for gram-scale payloads this means sails of tens of metres radius. Alternative braking schemes that do not "
         "rely on stellar photons, such as a staged laser sail decelerated by the launch beam [@Forward1984] or magnetic braking, would change the capture "
         "boundary and are natural extensions. Distributed optical stations are, in the idealised model, a remedy for thermal, acceleration and aperture limits, not for energy. For the "
         "space-based architectures energy storage is the dominant constraint, which shifts attention from the laser to the power system.")
add("p", "Two research directions follow directly. The first is a Saturn-specific source-loss model of trapped antiprotons, including production in "
         "the atmosphere and rings, trapping, ring and moon absorption and residence times, which would turn the conditional scenarios into an estimate "
         "with uncertainty. The second is a capture-constrained sail design that combines broadband reflectance, low absorptance and high emissivity at "
         "a loading below 10$^{-3}$ g m$^{-2}$.")

# ------------------------------------------------------------------ 8 limitations
add("h1", "8. LIMITATIONS AND FALSIFIABILITY")
add("p", "The ranges are assumptions, chosen to be wide; feasible fractions describe the investigated space and are not probabilities. The beam is a "
         "focused filled aperture with an Airy profile; phased arrays have side lobes and pointing errors that reduce interception. Sail heating is "
         "evaluated at the start of the launch, and sail stress, beam-riding stability and structural dynamics are represented only by the acceleration "
         "limit [@Campbell2022;@Manchester2017;@Ilic2019]. The capture bound is a radial energy estimate calibrated to one published trajectory study; agreement at "
         "that point does not validate it at other loadings or closest approaches, which is why the capture results are reported for three "
         "calibrations, and it assumes that the sail can turn edge-on after periastron. The infrastructure of architecture A is not part of its "
         "screening margins. Antiproton production rates are conditional scenarios. The icy-moon analysis is a "
         "steady and transient conduction estimate with extrapolated creep parameters. Each hypothesis is falsifiable as stated in Section 1.2, and the "
         "code reproduces every number from the recorded seeds.")

# ------------------------------------------------------------------ 9 conclusions
add("h1", "9. CONCLUSIONS")
add("p", "A coupled model of five interstellar light-sail architectures shows where the feasibility boundaries lie and which subsystem sets them. The "
         "corrected launch physics requires %s times the kinetic energy at 0.2c before losses. Pre-acceleration of antiprotons cannot create energy, "
         "and under the conditional ring-production scenario and the investigated collection-efficiency range the median antiproton "
         "supply shortfall is %s orders of magnitude (%s with perfect collection); the rare candidates that close it in the screening rest on "
         "undemonstrated antiproton storage and conversion at launch power. Capture at α Centauri requires sail loadings near 10$^{-3}$ g m$^{-2}$ and cruise speeds of a few per cent of c, and coupling "
         "reduces the feasible space to %s–%s of what independent subsystem checks would suggest. An icy-moon facility needs only metres to tens of "
         "metres of ice for shielding but can reject only about a megawatt by conduction. In an idealised model, distributed optical stations relieve thermal, acceleration and aperture "
         "limits but not energy limits. The Saturn–Mimas concept is best read as a case study whose limiting subsystems are now quantified, with the "
         "antiproton source-loss problem and capture-constrained sails as the two most informative next steps." % (
             n(V["energy"][2]["ratio"], 2), n(gapR[1], 1), n(gapPR[1], 1), n(min(MC[c]["ratio_ci"][0] for c in H1_cases), 2), n(max(MC[c]["ratio_ci"][1] for c in H1_cases), 2)))

add("h1", "ACKNOWLEDGEMENTS")
add("p", "A generative AI tool (Claude, Anthropic) assisted with writing and testing the simulation code, producing the figures and editing the text. "
         "The author specified the study, checked the results and the references and takes full responsibility for the content. No external funding was "
         "received, and the author declares no conflict of interest. The work has not been presented at a conference.")
add("h1", "DATA AVAILABILITY")
add("p", "The code, the results of every figure and table and the tests are available at %s (release v%s, MIT licence) and archived on Zenodo "
         "(all versions: https://doi.org/%s)." % (GITHUB, VERSION, DOI_CODE))
add("refs",)

# ------------------------------------------------------------------ tables
add("pagebreak",)
add("table", "Table 1. Scope of the present model compared with system-level studies of directed-energy launch.",
    ["Element", "Starshot system model [@Parkin2018]", "Directed-energy roadmap [@Lubin2016;@Kulkarni2018]", "Capture studies [@Heller2017;@Heller2017b]", "This study"],
    [["Relativistic photon momentum", "yes", "yes", "–", "yes, closed form + spill"],
     ["Launch–capture coupling", "–", "–", "capture only", "yes"],
     ["Energy source and storage", "cost model", "–", "–", "antimatter, grid, storage"],
     ["Antimatter energy conservation", "–", "–", "–", "yes"],
     ["Infrastructure heat (icy moon)", "–", "–", "–", "yes"],
     ["Feasibility margins, limiting subsystem", "–", "–", "–", "yes"]], [1.6, 1.0, 1.0, 1.0, 1.2], 17)
add("table", "Table 2. Reference architectures (same payload and destination).",
    ["", "Energy source", "Launch site", "Objective", "Architecture-specific constraint"],
    [["A", "Saturn antiprotons", "space", "flyby / capture", "antiproton supply (conditional)"],
     ["B", "grid", "ground", "flyby", "grid energy, transmission"],
     ["C", "grid", "ground", "capture", "as B + capture"],
     ["D", "solar/nuclear + storage", "space", "flyby / capture", "storage mass"],
     ["E", "as D, N stations", "space", "flyby / capture", "storage mass; 1/N area and power per station"]], [0.3, 1.2, 0.7, 0.9, 1.9], 17)
add("table", "Table 3. Ideal photon energy (Eq. 3) and kinetic energy for 1 g (perfect reflection, no losses).",
    ["Cruise speed", "Kinetic energy (TJ)", "Photon energy (TJ)", "Ratio", "Transit to α Cen (yr)"],
    [["%gc" % r["beta"], n(r["KE_TJ"], 3), n(r["photon_TJ"], 2), n(r["ratio"], 2), n(4.37 / r["beta"], 1)] for r in V["energy"]], [1, 1, 1, 1, 1], 18)
add("table", "Table 4. Validation of the model components.",
    ["Check", "Reference", "Result"],
    [["Launch time, distance, emitted energy (D = 3–10$^{6}$ m)", "adaptive DOP853 integration", "≤%s, ≤%s, ≤%s" % (pc(t_err, 3), pc(max(abs(r["x_closed"] / r["x_ode"] - 1) for r in V["launch"]), 3), pc(L_err, 3))],
     ["Intercepted energy", "Eq. (3)", "≤%s" % pc(Eint_err, 5)],
     ["Partial absorption (R = 0.999, A = 10$^{-4}$)", "integration with Eq. (1)", "%s" % pc(abs(V["partial"]["E_approx"] / V["partial"]["E_ode"] - 1), 3)],
     ["Capture speed, σ = 8.6×10$^{-4}$ g m$^{-2}$", "13,800 km s$^{-1}$ [@Heller2017]", "%s km s$^{-1}$ (bound, %s)" % (n(V["capture"]["bound_kms"]), pc(cap_dev, 1))],
     ["Cavity wall temperature, P = 50 kW, r$_{c}$ = 20 m", "transient finite volumes", "%s K vs %s K" % (n(V["cavity"]["T_steady_closed"], 3), n(V["cavity"]["T_transient_end"], 3))],
     ["Sequential stations, emitted energy (12 cases)", "integration with carried-over speed", "≤%s; speed exact" % pc(seq_err, 1)],
     ["Monte Carlo feasible fraction (B flyby)", "10$^{4}$ to 2×10$^{5}$ samples", "%s → %s" % (frac(R["convergence"]["10000"]), frac(R["convergence"]["200000"]))]], [2.2, 1.6, 1.6], 17)
rng_rows = []
for k, lab, unit, scale in (("m_pl", "payload mass", "g", 1e3), ("r_s", "sail radius", "m", 1), ("P", "beam power", "GW", 1e-9), ("D", "aperture", "km", 1e-3),
                            ("beta", "cruise speed", "c", 1), ("rmin", "closest approach", "R$_{*}$", 1), ("sig_s", "membrane areal density", "g m$^{-2}$", 1e3),
                            ("A_L", "absorptance, laser", "–", 1), ("eps", "emissivity", "–", 1), ("T_max", "sail temperature limit", "K", 1),
                            ("a_max", "acceleration limit", "m s$^{-2}$", 1), ("R_vis", "stellar reflectance factor", "–", 1), ("A_vis", "stellar absorptance", "–", 1),
                            ("eta_L", "laser efficiency", "–", 1), ("T_cap", "duration limit", "yr", 1), ("P_cap_s", "installable power (space)", "GW", 1e-9),
                            ("D_cap_s", "buildable aperture (space)", "km", 1e-3), ("D_cap_g", "buildable aperture (ground)", "km", 1e-3), ("E_grid", "grid energy per launch", "J", 1),
                            ("e_st", "storage specific energy", "MJ kg$^{-1}$", 1e-6), ("M_st", "storage mass budget", "kg", 1), ("eta_conv", "annihilation-to-electric", "–", 1),
                            ("eta_coll", "collection efficiency", "–", 1), ("T_h", "harvest time", "yr", 1), ("tau_res", "residence time", "yr", 1)):
    lo, hi, d = R["ranges"][k]
    f = (lambda v: sci(v * scale, 0) if (v * scale >= 1e4 or v * scale < 1e-2) else n(v * scale, 3 if v * scale < 0.1 else (2 if v * scale < 10 else 0)))
    rng_rows.append([lab, unit, "%s–%s" % (f(lo), f(hi)), "log" if d == "l" else "uniform"])
add("table", "Table 5. Sampled ranges.", ["Quantity", "Unit", "Range", "Sampling"], rng_rows, [2.0, 0.8, 1.4, 0.8], 17)
add("table", "Table 6. Capture speed at α Centauri A (r$_{min}$ = 5 R$_{*}$, R$_{s}$ = 1, Eq. 4) and transit time.",
    ["Total sail loading (g m$^{-2}$)", "v$_{cap}$/c", "Transit (yr)"],
    [[(sci(r["sigma_g_m2"], 1) if r["sigma_g_m2"] < 1e-2 else n(r["sigma_g_m2"], 2)), n(r["vcap_c"], 4), n(r["transit_yr"], 0)] for r in REF["vcap_table"]], [1.4, 1, 1], 18)
add("table", "Table 7. Icy-moon facility: continuous dissipation that keeps the cavity wall below T$_{lim}$ (depth 2 km, surface 70 K).",
    ["Cavity radius (m)", "T$_{lim}$ = 150 K (MW)", "200 K (MW)", "250 K (MW)"],
    [[n(rc), n(pmax[(rc, 150.0)], 3), n(pmax[(rc, 200.0)], 3), n(pmax[(rc, 250.0)], 3)] for rc in (10.0, 50.0, 200.0)], [1, 1, 1, 1], 18)

cnt_rows = []
for c, lab in (("A_flyby", "A, flyby"), ("A_capture", "A, capture"), ("B_flyby", "B, flyby"), ("B_capture", "C (B, capture)"), ("D_flyby", "D, flyby"),
               ("D_capture", "D, capture"), ("E_flyby", "E, flyby"), ("E_capture", "E, capture"), ("E2_flyby", "E$'$, flyby"), ("E2_capture", "E$'$, capture")):
    cnt_rows.append([lab, n(MC[c]["n_feasible"]), n(R["mc"]["n"]), frac(MC[c]["feasible"]), ci_txt(MC[c]["feasible_ci"])])
cnt_rows.append(["A, flyby (resampled)", n(ATf["n_feasible"]), n(ATf["n"]), frac(ATf["feasible"]), ci_txt(ATf["ci"])])
add("table", "Table 8. Feasible configurations: counts, feasible fraction of the investigated space and exact (Clopper–Pearson) 95% intervals.",
    ["Architecture, objective", "Feasible", "Sampled", "Fraction", "95% interval"], cnt_rows, [1.6, 0.8, 0.9, 0.9, 1.4], 17)

# ------------------------------------------------------------------ figures
add("pagebreak",)
add("fig", "Fig1.png", "Fig. 1 Feasibility maps of the ground architecture B (1 g payload, 100 GW, 5 km aperture, optimistic technology). Colour: "
                       "constraint with the smallest margin; black line and hatching: feasible region (M$_{mission}$ ≥ 0); dashed: capture bound at α Cen A (Eq. 4).", 6.3)
add("fig", "Fig2.png", "Fig. 2 Source energy per kilogram of payload over sail loading and cruise speed (30 m sail, as Fig. 1), with capture bounds for "
                       "two closest approaches and stellar reflectance factors.", 5.2)
add("fig", "Fig3.png", "Fig. 3 Launch-to-data duration against source energy per kilogram of payload for feasible designs of architecture D "
                       "(optimistic technology): flyby and capture Pareto fronts.", 5.2)
add("fig", "Fig4.png", "Fig. 4 Sobol indices of the limiting requirement-to-capacity ratio (architecture D); bars: total and first-order indices, "
                       "whiskers: 95% bootstrap intervals.", 6.3)
add("fig", "Fig5.png", "Fig. 5 Share of sampled configurations violating each constraint, by architecture and objective; feasible fraction in "
                       "brackets.", 6.3)
add("fig", "Fig6.png", "Fig. 6 Antiproton mass required by a 2 g spacecraft (100 GW, 10 km aperture) against cruise speed for three conversion "
                       "efficiencies, and the 100-year supply of the two conditional scenarios with perfect collection.", 5.2)


# ------------------------------------------------------------------ build
def build(path):
    cit = E.Citations(LIB)
    for b in B:
        for x in b[1:]:
            if isinstance(x, str):
                cit.scan(x)
            elif isinstance(x, list):
                for row in x:
                    for c in (row if isinstance(row, list) else [row]):
                        if isinstance(c, str):
                            cit.scan(c)
    doc = E.Doc(cit, journal=True, line_numbers=False, footer=False)
    for b in B:
        k = b[0]
        if k == "title":
            doc.title(b[1])
        elif k == "author":
            doc.centered(b[1], 24)
        elif k == "small":
            doc.centered(b[1], 20)
        elif k == "blank":
            doc.blank()
        elif k == "h1":
            doc.h1(b[1])
        elif k == "h2":
            doc.h2(b[1])
        elif k == "p":
            doc.p(b[1])
        elif k == "p0":
            doc.p(b[1], indent=False)
        elif k == "eq":
            doc.eq(b[1], b[2])
        elif k == "fig":
            doc.fig(os.path.join(FIG, b[1]), b[2], b[3] if len(b) > 3 else 6.0)
        elif k == "table":
            doc.table(b[1], b[2], b[3], b[4] if len(b) > 4 else None, size=b[5] if len(b) > 5 else 17)
        elif k == "pagebreak":
            from docx.enum.text import WD_BREAK
            doc.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif k == "refs":
            doc.h1("REFERENCES")
            for i, text in cit.entries():
                par = doc.d.add_paragraph()
                E._spacing(par, 0, 60)
                doc._ds(par)
                par.paragraph_format.left_indent = E.Emu(400 * 635)
                par.paragraph_format.first_line_indent = E.Emu(-400 * 635)
                E.add_runs(par, "%d. %s" % (i, text), 24)
    for sec in doc.d.sections:                 # JBIS: no headers or footers
        for hf in (sec.footer, sec.header):
            for par in hf.paragraphs:
                for r in list(par.runs):
                    r._r.getparent().remove(r._r)
                for fld in list(par._p):
                    if fld.tag.endswith("fldSimple") or fld.tag.endswith("}r"):
                        par._p.remove(fld)
    doc.save(path, title=TITLE)
    words = sum(len(b[1].split()) for b in B if b[0] in ("p", "p0"))
    print("saved %s; abstract %d words; text ~%d words; %d references" % (os.path.basename(path), len(ABSTRACT.split()), words, len(cit.order)))
    assert len(ABSTRACT.split()) <= 200, "abstract too long"


if __name__ == "__main__":
    build(os.path.join(OUT, "SANDLER_V01.docx"))
