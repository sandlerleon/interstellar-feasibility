# -*- coding: utf-8 -*-
"""All numerical studies of the paper; python -m isf.studies -> results/results.json"""
import json
import os
import time

import numpy as np
from scipy.stats import qmc

from . import physics as P
from . import mission as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261206
CASES = [("A", "flyby"), ("A", "capture"), ("B", "flyby"), ("B", "capture"), ("D", "flyby"), ("D", "capture"), ("E", "flyby"), ("E", "capture"),
         ("E2", "flyby"), ("E2", "capture")]


def cp_interval(k, n, a=0.05):
    from scipy.stats import beta as Bd
    lo = 0.0 if k == 0 else float(Bd.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(Bd.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def chunked(S, arch, obj, chunk=20000):
    n = len(S["m_pl"]); outM, outR, extra = [], [], {"sigma": [], "E_src": [], "t_total": [], "m": []}
    keys = None
    for lo in range(0, n, chunk):
        s = {k: v[lo:lo + chunk] for k, v in S.items()}
        ev = M.evaluate(s, arch, obj)
        Mi, keys, Mm, lim = M.margins(ev)
        outM.append(np.vstack([np.where(np.isfinite(Mi[k]), Mi[k], -np.inf) for k in keys]))
        for k in extra:
            extra[k].append(ev[k])
    Mi = np.hstack(outM)
    return keys, Mi, {k: np.concatenate(v) for k, v in extra.items()}


# ------------------------------------------------------------------ validation
def study_validation():
    out = {"energy": [], "launch": []}
    for b in (0.046, 0.1, 0.2):
        out["energy"].append({"beta": b, "KE_TJ": float(P.kinetic(1e-3, b) / 1e12), "photon_TJ": float(P.photon_energy_ideal(1e-3, b) / 1e12),
                              "ratio": float(P.photon_energy_ideal(1e-3, b) / P.kinetic(1e-3, b))})
    m, Pw, r, b = 2e-3, 1e11, 2.0, 0.2
    for D in (1e6, 1e4, 3e3):
        L = P.launch(m, Pw, D, r, b); t, x, E, Ei = P.launch_ode(m, Pw, D, r, b)
        out["launch"].append({"D": D, "t_closed": float(L["t_end"]), "t_ode": t, "x_closed": float(L["x_end"]), "x_ode": x,
                              "E_closed": float(L["t_emit"] * Pw), "E_ode": E, "E_int_ode": Ei, "E_ideal": float(P.photon_energy_ideal(m, b))})
    # partial absorption: R = 0.999, A = 1e-4 against the effective-power approximation
    t, x, E, Ei = P.launch_ode(m, Pw, 1e6, r, b, R=0.999, A=1e-4)
    L = P.launch(m, Pw * (0.999 + 0.5e-4), 1e6, r, b)
    out["partial"] = {"t_ode": t, "t_approx": float(L["t_end"]), "E_ode": E, "E_approx": float(L["t_emit"] * Pw)}
    out["capture"] = {"bound_kms": float(P.vcap_bound(P.HH_SIGMA, 5.0) / 1e3), "HH_kms": P.HH_VCAP / 1e3, "kappa": P.KAPPA}
    # distributed stations: mission-model approximation (architecture E) against sequential integration with the carried-over speed
    seq = []
    rng = np.random.default_rng(SEED + 9)
    for _ in range(12):
        m = 10 ** rng.uniform(-3.3, -1.5); r = 10 ** rng.uniform(0.2, 1.3); b = 10 ** rng.uniform(-1.5, -0.65); N = int(rng.choice([2, 4, 8, 16]))
        Ptot = 10 ** rng.uniform(10.5, 11.7); Dtot = 10 ** rng.uniform(3.7, 4.6)
        S1 = {k: np.array([v]) for k, v in dict(m_pl=m / 2, sig_s=(m / 2) / (np.pi * r * r), r_s=r, P=Ptot, D=Dtot, beta=b, N_st=N, R_L=1.0, A_L=0.0,
                                               eps=0.5, T_max=1500.0, a_max=1e9, eta_L=0.5, T_cap=1e4, P_cap_s=1e14, D_cap_s=1e7, e_st=1e6, M_st=1e12).items()}
        ev = M.evaluate(S1, "E", "flyby")
        o = P.sequential_ode(m, Ptot / N, Dtot / np.sqrt(N), r, b, N)
        if o is None or not np.isfinite(ev["E_src"][0]):
            continue
        seq.append({"m": m, "r": r, "beta": b, "N": N, "E_approx": float(ev["E_src"][0]), "E_ode": o["E_src"], "beta_ode": o["beta_end"]})
    out["sequential"] = seq
    # cavity: steady closed form vs long transient
    # same geometry as the closed form with a fixed outer temperature at R_out = 20 r_c: a ln(T/T_s) = P/(4 pi) (1/r_c - 1/R_out)
    Pc, rc, Ro = 5e4, 20.0, 400.0
    tr = P.cavity_transient(Pc, rc, 70.0, 20000.0, R_out=Ro)
    out["cavity"] = {"P": Pc, "r_c": rc, "T_s": 70.0, "R_out": Ro,
                     "T_steady_closed": float(70.0 * np.exp(Pc * (1 / rc - 1 / Ro) / (4 * np.pi * P.ICE_A))),
                     "T_transient_end": tr[-1][1], "history": tr[::20]}
    return out


# ------------------------------------------------------------------ fixed reference missions (the original "independent tests")
def study_reference():
    """Starshot-class reference (1 g payload, 1 g sail, r = 2 m, 100 GW, 0.2c) and the capture-consistent variant."""
    ref = {}
    m = 2e-3; r = 2.0
    sig = m / (np.pi * r * r)
    ref["starshot"] = {"sigma_g_m2": sig * 1e3, "vcap_c": float(P.vcap(sig, 5.0, 1.0) / P.C), "KE_TJ": float(P.kinetic(m, 0.2) / 1e12),
                       "Egam_TJ": float(P.photon_energy_ideal(m, 0.2) / 1e12)}
    for D in (1e3, 3e3, 1e4):
        L = P.launch(m, 1e11, D, r, 0.2)
        ref["starshot"]["D%d" % D] = {"bmax": float(L["b_max"]), "t": float(L["t_end"]), "x": float(L["x_end"]), "E_TJ": float(L["t_emit"] * 1e11 / 1e12),
                                       "flux_GW_m2": 1e11 / (np.pi * r * r) / 1e9}
    # capture-consistent: sail loading needed for 0.2c and the cruise speed allowed for a given loading
    ref["sigma_for_0p2c"] = float(P.HH_SIGMA * (P.HH_VCAP / (0.2 * P.C)) ** 2 * 1e3)       # g/m^2 (R_s = 1, r_min = 5 R*)
    ref["vcap_table"] = [{"sigma_g_m2": s, "vcap_c": float(P.vcap(s * 1e-3, 5.0, 1.0) / P.C),
                          "transit_yr": float(P.ACEN["d"] / (P.vcap(s * 1e-3, 5.0, 1.0)) / P.YR)} for s in (1e-4, 3e-4, 8.6e-4, 3e-3, 1e-2, 0.1, 0.16)]
    ref["star_flux_5R"] = float(P.stellar_flux(5.0)); ref["star_flux_10R"] = float(P.stellar_flux(10.0))
    ref["T_star_5R_A0.01_eps0.1"] = float(P.sail_temperature(0.01, P.stellar_flux(5.0), 0.1))
    ref["durations"] = [{"beta": b, "transit": P.ACEN["d"] / (b * P.C) / P.YR, "total": P.ACEN["d"] / (b * P.C) / P.YR + 4.37} for b in (0.2, 0.15, 0.1, 0.075, 0.046)]
    return ref


# ------------------------------------------------------------------ antimatter chain (architecture A)
def study_antimatter():
    out = {}
    pa = P.preacceleration_balance(7000.0, 0.1, 0.5)
    out["preacc"] = {k: float(v) for k, v in pa.items()}
    out["preacc_table"] = [{"eta_acc": ea, "eta_rec": er, "gain": float(P.preacceleration_balance(7000.0, ea, er)["gain_vs_rest"])} for ea in (0.05, 0.3, 1.0) for er in (0.3, 0.7, 1.0)]
    # required antiproton mass for the Starshot-class reference at several speeds, nominal efficiencies
    rows = []
    for b in (0.046, 0.1, 0.2):
        L = P.launch(2e-3, 1e11, 1e4, 2.0, b); E_src = float(L["t_emit"] * 1e11)
        for ec in (0.05, 0.2, 0.5):
            E_el = E_src / 0.45
            rows.append({"beta": b, "eta_conv": ec, "E_src_TJ": E_src / 1e12, "m_pbar_g": float(P.antiproton_mass(E_el, ec) * 1e3)})
    out["required"] = rows
    out["supply"] = {"earth_fill_ng_yr": 2.0, "earth_inventory_ng": 160.0, "ring_ug_yr": 250.0,
                     "earth_scaled_ng_yr": [2.0 * 1.18, 2.0 * 1.34], "ring_100yr_mg": 25.0}
    N = 0.5e-3 / P.M_P
    out["brillouin"] = [{"B_T": B, "V_m3": float(P.brillouin_volume(N, B))} for B in (5.0, 10.0, 20.0)]
    out["N_half_gram"] = N
    return out


# ------------------------------------------------------------------ icy-moon facility
def study_icymoon():
    out = {"Pmax": [], "creep": [], "shield": []}
    for rc in (10.0, 50.0, 200.0):
        for Tlim in (150.0, 200.0, 250.0):
            out["Pmax"].append({"r_c": rc, "T_lim": Tlim, "P_MW": float(P.cavity_P_max(Tlim, rc, 2000.0, 70.0) / 1e6)})
    for d in (100.0, 1000.0, 5000.0, 20000.0):
        for T in (100.0, 150.0, 200.0, 250.0):
            out["creep"].append({"depth": d, "T": T, "rate_per_yr": float(P.creep_closure_rate(d, T) * P.YR)})
    for E in (100.0, 300.0, 1000.0):
        out["shield"].append({"E_MeV": E, "ice_m": float(P.ice_depth_for_proton(E))})
    out["interaction_lengths_10_m"] = 10 * P.LAMBDA_INT_WATER / 0.92 / 100.0
    # pulsed heat sink: waste heat of one launch (100 GW, 10 minutes, laser efficiency 0.45) absorbed by ice warming
    # from 70 K to the melting point and melting: c_p integral (7.49 T + 90) from 70 to 273 K + latent heat 334 kJ/kg
    cp_int = 7.49 / 2 * (273.15 ** 2 - 70 ** 2) + 90 * (273.15 - 70)
    Q = 1e11 * 600 * (1 / 0.45 - 1)
    out["pulse"] = {"Q_J": Q, "J_per_kg": cp_int + 334e3, "ice_kg": Q / (cp_int + 334e3), "ice_m3": Q / (cp_int + 334e3) / P.RHO_ICE}
    # continuous facility: radiator area at 300 K for 100 MW
    out["radiator_m2_100MW_300K"] = 1e8 / (0.9 * P.SB * 300.0 ** 4)
    out["ocean_depth_km"] = [20, 30]
    return out


# ------------------------------------------------------------------ coupled Monte Carlo, H1, limiting subsystems
def study_mc(n=200_000, nboot=400):
    rng = np.random.default_rng(SEED)
    S = M.sample(n, rng)
    res = {"n": n, "cases": {}}
    brng = np.random.default_rng(SEED + 1)
    for arch, obj in CASES:
        t0 = time.time()
        keys, Mi, ex = chunked(S, arch, obj)
        Mm = Mi.min(0); feas = Mm >= 0
        lim = np.array(keys)[Mi.argmin(0)]
        pass_i = Mi >= 0
        marg = pass_i.mean(1)
        prod = float(np.prod(marg))
        # H1: joint feasible fraction vs product of marginal pass rates (independence), bootstrap
        bj, bp = [], []
        for _ in range(nboot):
            ix = brng.integers(0, n, n)
            pj = pass_i[:, ix]
            bj.append(pj.all(0).mean()); bp.append(np.prod(pj.mean(1)))
        bj, bp = np.array(bj), np.array(bp)
        ratio = np.where(bp > 0, bj / np.maximum(bp, 1e-300), np.nan)
        u, c = np.unique(lim, return_counts=True)
        res["cases"][arch + "_" + obj] = {
            "keys": keys, "feasible": float(feas.mean()), "n_feasible": int(feas.sum()), "feasible_ci": cp_interval(int(feas.sum()), n),
            "marginal_pass": dict(zip(keys, marg.tolist())),
            "product_marginals": prod, "joint_ci": [float(np.percentile(bj, 2.5)), float(np.percentile(bj, 97.5))],
            "product_ci": [float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))],
            "ratio_ci": [float(np.nanpercentile(ratio, 2.5)), float(np.nanpercentile(ratio, 97.5))] if np.isfinite(ratio).any() else None,
            "limiting": {str(k): float(v / n) for k, v in zip(u, c)},
            "median_margin": {k: float(np.median(np.clip(Mi[j], -1e6, None))) for j, k in enumerate(keys)},
            "seconds": time.time() - t0}
        if arch == "A":
            ev = M.evaluate({k: v[:20000] for k, v in S.items()}, "A", obj)
            sh = np.log10(ev["R"]["supply"] / ev["C"]["supply"])
            sup = S["supply"][:20000]
            res["cases"][arch + "_" + obj]["supply_gap_orders"] = {s_: [float(np.percentile(sh[(sup == s_) & np.isfinite(sh)], q)) for q in (5, 50, 95)] for s_ in ("earth", "ring")}
            res["cases"][arch + "_" + obj]["m_pbar_g"] = [float(np.percentile(ev["m_pbar"][np.isfinite(ev["m_pbar"])] * 1e3, q)) for q in (5, 50, 95)]
            # perfect collection (eta_coll = 1), reported separately
            Qs = np.where(sup == "earth", M.Q_EARTH * S["G_r"][:20000], M.Q_RING)
            gp = np.log10(ev["m_pbar"] / (Qs * (S["T_h"][:20000] + S["tau_res"][:20000])))
            res["cases"][arch + "_" + obj]["supply_gap_perfect"] = {s_: [float(np.percentile(gp[(sup == s_) & np.isfinite(gp)], q)) for q in (5, 50, 95)] for s_ in ("earth", "ring")}
        print(arch, obj, "%.5f" % feas.mean(), "%.0fs" % (time.time() - t0), flush=True)
    return res, S


# ------------------------------------------------------------------ H3: distributed vs single space array, paired
def study_h3(S, n=200_000, arch_e="E"):
    keysD, MD, _ = chunked(S, "D", "flyby"); keysE, ME, _ = chunked(S, arch_e, "flyby")
    mD, mE = MD.min(0), ME.min(0)
    out = {"D_feasible": float((mD >= 0).mean()), "E_feasible": float((mE >= 0).mean()),
           "E_feasible_D_not": float(((mE >= 0) & (mD < 0)).mean()), "D_feasible_E_not": float(((mD >= 0) & (mE < 0)).mean()),
           "E_better_margin": float((mE > mD).mean())}
    limD = np.array(keysD)[MD.argmin(0)]
    for k in ("sail_T", "accel", "speed", "storage", "aperture", "power", "duration"):
        sel = limD == k
        if sel.any():
            out["by_D_limit_" + k] = {"share": float(sel.mean()), "E_better": float((mE[sel] > mD[sel]).mean()),
                                      "E_rescues": float(((mE[sel] >= 0) & (mD[sel] < 0)).mean())}
    for obj in ("capture",):
        _, MD2, _ = chunked(S, "D", obj); _, ME2, _ = chunked(S, arch_e, obj)
        out[obj] = {"D_feasible": float((MD2.min(0) >= 0).mean()), "E_feasible": float((ME2.min(0) >= 0).mean()),
                    "E_feasible_D_not": float(((ME2.min(0) >= 0) & (MD2.min(0) < 0)).mean())}
    return out


# ------------------------------------------------------------------ H2: Pareto sets for flyby vs capture
def study_kappa(S):
    """capture feasibility under three capture-model calibrations: conservative 0.8 (assumed), uncalibrated bound 1.0,
    benchmark calibration 1.062"""
    out = {}
    for kap in (0.8, 1.0, P.KAPPA):
        S2 = dict(S); S2["kappa"] = np.full(len(S["m_pl"]), kap)
        out["%.3f" % kap] = {}
        for arch in ("B", "D", "E"):
            keys, Mi, ex = chunked(S2, arch, "capture")
            k = int((Mi.min(0) >= 0).sum())
            out["%.3f" % kap][arch] = {"n_feasible": k, "feasible": k / len(S["m_pl"]), "ci": cp_interval(k, len(S["m_pl"]))}
    return out


def study_A_targeted(n=2_000_000, chunk=200_000):
    """architecture A with ten times the sample: feasible counts, the properties of the feasible samples and their
    infrastructure diagnostics (not part of the screening margins): launch waste heat to be buffered (laser and
    conversion losses), Brillouin storage volume at 10 T"""
    rng = np.random.default_rng(SEED + 20)
    res = {}
    for obj in ("flyby", "capture"):
        k = 0; rows = []
        for lo in range(0, n, chunk):
            S = M.sample(chunk, rng)
            keys, Mi, ex = chunked(S, "A", obj)
            f = Mi.min(0) >= 0
            k += int(f.sum())
            if f.any():
                ev = M.evaluate({kk: v[f] for kk, v in S.items()}, "A", obj)
                E_ann = ev["m_pbar"] * 2.0 * P.C ** 2
                waste = (E_ann - ev["E_el"]) + (ev["E_el"] - ev["E_src"])
                cp_int = 7.49 / 2 * (273.15 ** 2 - 70 ** 2) + 90 * (273.15 - 70) + 334e3
                for j in range(int(f.sum())):
                    rows.append({"supply": str(S["supply"][f][j]), "eta_coll": float(S["eta_coll"][f][j]), "m_pl_g": float(S["m_pl"][f][j] * 1e3),
                                 "beta": float(S["beta"][f][j]), "m_pbar_mg": float(ev["m_pbar"][j] * 1e6), "E_src_TJ": float(ev["E_src"][j] / 1e12),
                                 "waste_TJ": float(waste[j] / 1e12), "ice_m3": float(waste[j] / cp_int / P.RHO_ICE),
                                 "V_brillouin_10T_m3": float(P.brillouin_volume(ev["m_pbar"][j] / P.M_P, 10.0)), "t_total": float(ev["t_total"][j])})
        res[obj] = {"n": n, "n_feasible": k, "feasible": k / n, "ci": cp_interval(k, n), "samples": rows}
        print("A targeted", obj, k, flush=True)
    return res


def _pareto_run(args):
    seed, n, kappas = args
    rng = np.random.default_rng(SEED + 100 + seed)
    S = M.sample(n, rng, overrides=OPTIMISTIC)
    out = {}
    keys, Mi, ex = chunked(S, "D", "flyby")
    feas = Mi.min(0) >= 0
    f1, f2 = ex["t_total"][feas], (ex["E_src"] / S["m_pl"])[feas]; pm = pareto_mask(f1, f2); idx = np.where(feas)[0][pm]
    out["flyby"] = {"n_feasible": int(feas.sum()), "sigma": ex["sigma"][idx].tolist(), "beta": S["beta"][idx].tolist(), "min_t": float(f1.min())}
    for kap in kappas:
        S2 = dict(S); S2["kappa"] = np.full(n, kap)
        keys, Mi, ex = chunked(S2, "D", "capture")
        feas = Mi.min(0) >= 0
        if not feas.any():
            out["cap_%.3f" % kap] = {"n_feasible": 0}; continue
        f1, f2 = ex["t_total"][feas], (ex["E_src"] / S["m_pl"])[feas]; pm = pareto_mask(f1, f2); idx = np.where(feas)[0][pm]
        out["cap_%.3f" % kap] = {"n_feasible": int(feas.sum()), "sigma": ex["sigma"][idx].tolist(), "beta": S["beta"][idx].tolist(), "min_t": float(f1.min())}
    return seed, out


def study_pareto_stability(seeds=(1, 2, 3, 4, 5), n=300_000, workers=3):
    """Pareto fronts re-derived from independent samples (seeds) and for three capture calibrations; effect size = ratio of
    the median total sail loading of the flyby front to that of the capture front, with a bootstrap interval within each
    run and the spread across runs (Pareto-selected designs are not independent observations, so no significance test)"""
    from multiprocessing import Pool
    kappas = (0.8, 1.0, P.KAPPA)
    with Pool(workers) as pool:
        runs = dict(pool.map(_pareto_run, [(s_, n, kappas) for s_ in seeds]))
    rng = np.random.default_rng(SEED + 7)
    out = {"seeds": list(seeds), "n": n, "kappas": list(kappas), "runs": {}}
    for kap in kappas:
        ratios, bci, tmin, bratio = [], [], [], []
        for s_ in seeds:
            fl, cp = runs[s_]["flyby"], runs[s_]["cap_%.3f" % kap]
            if cp["n_feasible"] == 0 or len(cp["sigma"]) < 2:
                continue
            a, b = np.array(fl["sigma"]), np.array(cp["sigma"])
            r = np.median(a) / np.median(b); ratios.append(float(r))
            bs = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(2000)]
            bci.append([float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
            tmin.append(cp["min_t"]); bratio.append(float(np.median(fl["beta"]) / np.median(cp["beta"])))
        out["runs"]["%.3f" % kap] = {"sigma_ratio": ratios, "sigma_ratio_ci": bci, "min_t_capture": tmin, "beta_ratio": bratio,
                                    "n_feasible_capture": [runs[s_]["cap_%.3f" % kap]["n_feasible"] for s_ in seeds]}
    out["min_t_flyby"] = [runs[s_]["flyby"]["min_t"] for s_ in seeds]
    return out


def pareto_mask(f1, f2):
    o = np.lexsort((f2, f1)); best = np.inf; keep = np.zeros(len(f1), bool)
    for i in o:
        if f2[i] < best:
            keep[i] = True; best = f2[i]
    return keep


# optimistic end of every technology range and the largest capacities: the Pareto and map studies ask what the physics of
# each objective allows, not what present technology allows (the coupled Monte Carlo samples the full ranges)
OPTIMISTIC = {"R_L": 0.9999, "A_L": 1e-7, "eps": 0.5, "T_max": 1500.0, "a_max": 1e6, "R_vis": 0.99, "A_vis": 0.01, "eta_L": 0.6, "tau_atm": 0.9,
              "T_cap": 150.0, "P_cap_g": 1e12, "D_cap_g": 1e4, "P_cap_s": 1e12, "D_cap_s": 1e5, "E_grid": 1e16, "e_st": 1e6, "M_st": 1e7,
              "eta_conv": 0.5, "eta_coll": 1.0, "T_h": 100.0, "tau_res": 100.0, "G_r": 1.34, "N_st": 16.0}


def study_pareto(n=600_000, arch="D"):
    """designs (payload, sail radius, membrane areal density, power, aperture, speed, closest approach) sampled with the
    technology at the optimistic end of its range; objectives: launch-to-data duration and source energy per kg of payload"""
    rng = np.random.default_rng(SEED + 2)
    S = M.sample(n, rng, overrides=OPTIMISTIC)
    out = {}
    for obj in ("flyby", "capture"):
        keys, Mi, ex = chunked(S, arch, obj)
        feas = Mi.min(0) >= 0
        f1 = ex["t_total"][feas]; f2 = (ex["E_src"] / S["m_pl"])[feas]
        pm = pareto_mask(f1, f2)
        idx = np.where(feas)[0][pm]
        d = {"n_feasible": int(feas.sum()), "front_t": f1[pm].tolist(), "front_E": f2[pm].tolist(),
             "front_sigma": ex["sigma"][idx].tolist(), "front_beta": S["beta"][idx].tolist(), "front_r": S["r_s"][idx].tolist(),
             "front_P": S["P"][idx].tolist(), "front_D": S["D"][idx].tolist(), "front_mpl": S["m_pl"][idx].tolist(),
             "feas_sigma_q": np.percentile(ex["sigma"][feas], [5, 50, 95]).tolist() if feas.any() else None,
             "feas_beta_q": np.percentile(S["beta"][feas], [5, 50, 95]).tolist() if feas.any() else None,
             "min_duration": float(f1.min()) if feas.any() else None}
        # sample of feasible points for plotting
        sel = np.where(feas)[0]
        if len(sel) > 4000:
            sel = np.random.default_rng(1).choice(sel, 4000, replace=False)
        d["cloud_t"] = ex["t_total"][sel].tolist(); d["cloud_E"] = (ex["E_src"] / S["m_pl"])[sel].tolist()
        out[obj] = d
    # H2 test: compare the sail loading and cruise speed of the two Pareto sets (Mann-Whitney)
    from scipy.stats import mannwhitneyu
    a, b = np.array(out["flyby"]["front_sigma"]), np.array(out["capture"]["front_sigma"])
    if len(a) > 2 and len(b) > 2:
        out["H2_sigma_p"] = float(mannwhitneyu(a, b).pvalue)
        out["H2_beta_p"] = float(mannwhitneyu(np.array(out["flyby"]["front_beta"]), np.array(out["capture"]["front_beta"])).pvalue)
        out["H2_sigma_ratio_median"] = float(np.median(a) / np.median(b))
    return out


# ------------------------------------------------------------------ feasibility maps (2-D slices at nominal technology)
def study_maps(arch="B"):
    nominal = {k: (0.5 * (lo + hi) if d == "u" else np.sqrt(lo * hi)) for k, (lo, hi, d) in {**M.ALL}.items()}
    nominal.update(OPTIMISTIC)
    nominal.update({"m_pl": 1e-3, "P": 1e11, "D": 5e3, "rmin": 5.0})
    out = {}
    # (sigma_tot via sail radius at fixed membrane density) x cruise speed
    sig_s = np.geomspace(1e-7, 1e-3, 90); beta = np.geomspace(0.005, 0.3, 90)
    SS, BB = np.meshgrid(sig_s, beta, indexing="ij")
    n = SS.size
    S = {k: np.full(n, v) for k, v in nominal.items()}
    S["supply"] = np.full(n, "ring")
    S["sig_s"] = SS.ravel(); S["beta"] = BB.ravel()
    for rr, tag in ((2.0, "r2"), (30.0, "r30")):
        S["r_s"] = np.full(n, rr)
        for obj in ("flyby", "capture"):
            keys, Mi, ex = chunked(S, arch, obj)
            out["%s_%s" % (tag, obj)] = {"sig_s": sig_s.tolist(), "beta": beta.tolist(), "keys": keys,
                                          "Mmin": Mi.min(0).reshape(SS.shape).clip(-50, 1).tolist(),
                                          "lim": np.array([keys.index(k) for k in np.array(keys)[Mi.argmin(0)]]).reshape(SS.shape).tolist(),
                                          "sigma_tot": ex["sigma"].reshape(SS.shape).tolist(),
                                          "logE": np.log10(np.where(np.isfinite(ex["E_src"]), ex["E_src"], np.nan)).reshape(SS.shape).tolist()}
    return out


# ------------------------------------------------------------------ Sobol indices
SOBOL_KEYS = ["m_pl", "r_s", "P", "D", "beta", "rmin", "sig_s", "A_L", "eps", "T_max", "a_max", "R_vis", "A_vis", "eta_L", "T_cap", "e_st", "M_st", "P_cap_s", "D_cap_s"]


def _sobol_indices(f, N):
    fA, fB = f[0][:N], f[1][:N]; k = f.shape[0] - 2
    var = np.var(np.concatenate([fA, fB]), ddof=1)
    S1 = np.array([np.mean(fB * (f[2 + i][:N] - fA)) / var for i in range(k)])
    ST = np.array([0.5 * np.mean((fA - f[2 + i][:N]) ** 2) / var for i in range(k)])
    return S1, ST


def study_sobol(N=4096, arch="D", nboot=200):
    """variance-based sensitivity of the limiting requirement-to-capacity ratio log10(max_i R_i/C_i) (clipped to [-3, 6])"""
    k = len(SOBOL_KEYS)
    X = qmc.Sobol(d=2 * k, scramble=True, seed=SEED + 3).random(N)
    A, B = X[:, :k], X[:, k:]
    mats = [A, B] + [np.where(np.arange(k)[None, :] == i, B, A) for i in range(k)]
    U = np.vstack(mats)
    out = {"N": N, "keys": SOBOL_KEYS, "evaluations": int(U.shape[0])}
    rng = np.random.default_rng(SEED + 4)
    for obj in ("flyby", "capture"):
        S = M.map_unit(U, SOBOL_KEYS, U.shape[0])
        keys, Mi, ex = chunked(S, arch, obj)
        y = np.log10(np.clip(1.0 - Mi.min(0), 1e-3, 1e6))
        f = y.reshape(len(mats), N)
        S1, ST = _sobol_indices(f, N)
        b1, bt = [], []
        for _ in range(nboot):
            ix = rng.integers(0, N, N); s1, st = _sobol_indices(f[:, ix], N); b1.append(s1); bt.append(st)
        conv = {str(nn): _sobol_indices(f, nn)[1].tolist() for nn in (512, 1024, 2048, 4096) if nn <= N}
        out[obj] = {"S1": S1.tolist(), "ST": ST.tolist(), "S1_ci": np.percentile(b1, [2.5, 97.5], axis=0).tolist(),
                    "ST_ci": np.percentile(bt, [2.5, 97.5], axis=0).tolist(), "convergence_ST": conv}
    return out


def study_convergence(S):
    """feasible fraction against sample size (architecture B, flyby)"""
    keys, Mi, ex = chunked(S, "B", "flyby")
    feas = Mi.min(0) >= 0
    return {str(n): float(feas[:n].mean()) for n in (10_000, 25_000, 50_000, 100_000, 200_000) if n <= len(feas)}


if __name__ == "__main__":
    t0 = time.time()
    R = {}
    R["validation"] = study_validation(); print("validation", flush=True)
    R["reference"] = study_reference()
    R["antimatter"] = study_antimatter()
    R["icymoon"] = study_icymoon(); print("analytic studies", flush=True)
    R["mc"], S = study_mc()
    R["convergence"] = study_convergence(S)
    R["h3"] = study_h3(S); R["h3_E2"] = study_h3(S, arch_e="E2"); print("h3", flush=True)
    R["kappa"] = study_kappa(S); print("kappa", flush=True)
    R["A_targeted"] = study_A_targeted(); print("A targeted", flush=True)
    R["pareto_stability"] = study_pareto_stability(); print("pareto stability", flush=True)
    R["pareto"] = study_pareto(); print("pareto", flush=True)
    R["maps"] = study_maps(); print("maps", flush=True)
    R["sobol"] = study_sobol(); print("sobol", flush=True)
    R["ranges"] = {k: list(v) for k, v in M.ALL.items()}
    R["constants"] = {"KAPPA": P.KAPPA, "G_INF": P.G_INF, "Q_EARTH": M.Q_EARTH, "Q_RING": M.Q_RING}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(R, open(os.path.join(ROOT, "results", "results.json"), "w"), default=float)
    print("done %.0fs" % (time.time() - t0))
