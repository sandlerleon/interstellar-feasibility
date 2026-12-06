# -*- coding: utf-8 -*-
"""Figures from results/results.json; python -m isf.figures -> figures/Fig*.png (300 dpi) and .pdf"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from . import physics as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "font.family": "DejaVu Sans"})
NAMES = {"speed": "beam reach", "sail_T": "sail heating (launch)", "accel": "acceleration", "power": "installed power", "aperture": "aperture",
         "duration": "duration", "capture": "capture speed", "star_T": "sail heating (star)", "supply": "antiproton supply",
         "storage": "energy storage", "energy": "grid energy"}
ORDER = ["speed", "sail_T", "accel", "power", "aperture", "duration", "capture", "star_T", "storage", "supply", "energy"]
COL = {"speed": "#4477aa", "sail_T": "#ee6677", "accel": "#228833", "power": "#ccbb44", "aperture": "#66ccee", "duration": "#aa3377",
       "capture": "#000000", "star_T": "#ee7733", "storage": "#bbbbbb", "supply": "#994455", "energy": "#777777"}


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def fig1_maps():
    mp = R["maps"]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), sharey=True)
    used = set()
    for ax, tag, title in ((axs[0, 0], "r2_flyby", "sail radius 2 m, flyby"), (axs[0, 1], "r2_capture", "sail radius 2 m, capture"),
                           (axs[1, 0], "r30_flyby", "sail radius 30 m, flyby"), (axs[1, 1], "r30_capture", "sail radius 30 m, capture")):
        d = mp[tag]
        sig = np.array(d["sigma_tot"]) * 1e3; beta = np.array(d["beta"]); keys = d["keys"]
        lim = np.array(d["lim"]); Mm = np.array(d["Mmin"])
        codes = np.vectorize(lambda i: ORDER.index(keys[i]))(lim)
        cmap = ListedColormap([COL[k] for k in ORDER]); norm = BoundaryNorm(np.arange(len(ORDER) + 1) - 0.5, len(ORDER))
        X = sig; Y = np.broadcast_to(beta[None, :], X.shape)
        ax.pcolormesh(X, Y, codes, cmap=cmap, norm=norm, shading="nearest", alpha=0.55, rasterized=True)
        ax.contour(X, Y, Mm, levels=[0.0], colors="k", linewidths=1.4)
        if np.any(Mm >= 0):
            ax.contourf(X, Y, Mm, levels=[0.0, 2.0], colors="none", hatches=["////"])
        s = np.geomspace(1e-5, 1e3, 200)
        ax.plot(s, P.vcap(s * 1e-3, 5.0, 1.0) / P.C, "--", color="#d62728", lw=1.2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(X.min(), X.max()); ax.set_ylim(beta.min(), beta.max())
        ax.set_title(title); used |= set(keys[i] for i in np.unique(lim))
    for ax in axs[1]:
        ax.set_xlabel(r"total sail loading $\sigma$ (g m$^{-2}$)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"cruise speed $v/c$")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k], alpha=0.55) for k in ORDER if k in used]
    labels = ["limiting: " + NAMES[k] for k in ORDER if k in used]
    handles += [plt.Line2D([], [], color="k", lw=1.4), plt.Line2D([], [], color="#d62728", ls="--", lw=1.2)]
    labels += ["feasibility boundary (hatched: feasible)", "capture bound at α Cen A (5 R*)"]
    leg = fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    for t in leg.get_texts():
        t.set_color("k")
    fig.tight_layout(); save(fig, "Fig1")


def fig2_heatmap():
    d = R["maps"]["r30_flyby"]
    sig = np.array(d["sigma_tot"]) * 1e3; beta = np.array(d["beta"]); E = np.array(d["logE"]) - np.log10(1e-3)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    X = sig; Y = np.broadcast_to(beta[None, :], X.shape)
    pc = ax.pcolormesh(X, Y, E, cmap="viridis", shading="nearest", rasterized=True)
    cs = ax.contour(X, Y, E, levels=[13, 14, 15, 16, 17, 18], colors="w", linewidths=0.6)
    ax.clabel(cs, fmt=lambda v: "10$^{%d}$" % v, fontsize=6)
    s = np.geomspace(1e-5, 1e3, 200)
    ax.plot(s, P.vcap(s * 1e-3, 5.0, 1.0) / P.C, "r--", lw=1.2, label="capture bound (5 R*)")
    ax.plot(s, P.vcap(s * 1e-3, 10.0, 0.6) / P.C, "r:", lw=1.2, label="capture bound (10 R*, R$_s$ = 0.6)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(X.min(), X.max()); ax.set_ylim(beta.min(), beta.max())
    ax.set_xlabel(r"total sail loading $\sigma$ (g m$^{-2}$)"); ax.set_ylabel(r"cruise speed $v/c$")
    cb = fig.colorbar(pc, ax=ax); cb.set_label("log$_{10}$ source energy per kg of payload (J kg$^{-1}$)")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); save(fig, "Fig2")


def fig3_pareto():
    p = R["pareto"]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for obj, col, name in (("flyby", "#4477aa", "flyby"), ("capture", "#ee6677", "capture")):
        d = p[obj]
        if d["n_feasible"] == 0:
            continue
        ax.scatter(d["cloud_t"], np.array(d["cloud_E"]), s=2, color=col, alpha=0.15, rasterized=True)
        o = np.argsort(d["front_t"])
        ax.plot(np.array(d["front_t"])[o], np.array(d["front_E"])[o], "o-", color=col, ms=2.5, lw=1.2, label="%s: Pareto front" % name)
    ax.set_yscale("log"); ax.set_xlabel("launch-to-data duration (yr)"); ax.set_ylabel("source energy per kg of payload (J kg$^{-1}$)")
    ax.legend(frameon=False); ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); save(fig, "Fig3")


def fig4_sobol():
    s = R["sobol"]; keys = s["keys"]
    nice = {"m_pl": "payload mass", "r_s": "sail radius", "P": "beam power", "D": "aperture", "beta": "cruise speed", "rmin": "closest approach",
            "sig_s": "membrane areal density", "A_L": "absorptance (laser)", "eps": "emissivity", "T_max": "sail temperature limit",
            "a_max": "acceleration limit", "R_vis": "reflectance (stellar)", "A_vis": "absorptance (stellar)", "eta_L": "laser efficiency",
            "T_cap": "duration limit", "e_st": "storage specific energy", "M_st": "storage mass budget", "P_cap_s": "installable power",
            "D_cap_s": "buildable aperture"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
    order = np.argsort(-np.array(s["capture"]["ST"]))
    y = np.arange(len(keys))
    for ax, obj in zip(axs, ("flyby", "capture")):
        ST = np.array(s[obj]["ST"])[order]; S1 = np.array(s[obj]["S1"])[order]; ci = np.array(s[obj]["ST_ci"])[:, order]
        ax.barh(y + 0.2, ST, 0.4, color="#4477aa", label="total-order $S_T$", xerr=[ST - ci[0], ci[1] - ST], error_kw=dict(lw=0.6))
        ax.barh(y - 0.2, np.clip(S1, 0, None), 0.4, color="#ccbb44", label="first-order $S_1$")
        ax.set_title(obj); ax.set_xlabel("Sobol index"); ax.grid(alpha=0.25, axis="x")
    axs[0].set_yticks(y); axs[0].set_yticklabels([nice[keys[i]] for i in order]); axs[0].invert_yaxis()
    axs[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(); save(fig, "Fig4")


def fig5_matrix():
    cases = R["mc"]["cases"]
    rows = [("A_flyby", "A antimatter, flyby"), ("A_capture", "A antimatter, capture"), ("B_flyby", "B ground array, flyby"),
            ("B_capture", "C ground array, capture"), ("D_flyby", "D space array, flyby"), ("D_capture", "D space array, capture"),
            ("E_flyby", "E distributed, flyby"), ("E_capture", "E distributed, capture"),
            ("E2_flyby", "E' distributed (per-station cap), flyby"), ("E2_capture", "E' distributed (per-station cap), capture")]
    cols = [k for k in ORDER if any(k in cases[r]["keys"] for r, _ in rows)]
    Z = np.full((len(rows), len(cols)), np.nan)
    for i, (r, _) in enumerate(rows):
        for j, k in enumerate(cols):
            if k in cases[r]["marginal_pass"]:
                Z[i, j] = 1.0 - cases[r]["marginal_pass"][k]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    im = ax.imshow(Z, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(Z[i, j]):
                ax.text(j, i, "%.2f" % Z[i, j], ha="center", va="center", fontsize=6, color="w" if Z[i, j] > 0.6 else "k")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([NAMES[k] for k in cols], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["%s  [%s]" % (n, fmt_frac(cases[r]["feasible"])) for r, n in rows])
    cb = fig.colorbar(im, ax=ax); cb.set_label("share of sampled configurations violating the constraint")
    fig.tight_layout(); save(fig, "Fig5")


def fmt_frac(x):
    return "0" if x == 0 else ("%.1e" % x if x < 1e-3 else "%.4f" % x)


def fig6_antimatter():
    b = np.linspace(0.02, 0.25, 60)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for ec, ls in ((0.05, ":"), (0.2, "-"), (0.5, "--")):
        mp = []
        for bb in b:
            L = P.launch(2e-3, 1e11, 1e4, 2.0, bb); E_el = float(L["t_emit"] * 1e11) / 0.45
            mp.append(P.antiproton_mass(E_el, ec) * 1e3)
        ax.plot(b, mp, "k" + ls, lw=1.2, label="required, η$_{conv}$ = %.2f" % ec)
    ax.axhline(250e-6 * 100, color="#ee6677", lw=1.5)
    ax.text(0.03, 250e-6 * 100 * 1.6, "ring-production estimate, 100 yr, perfect collection", fontsize=6, color="#ee6677")
    ax.axhline(2.5e-9 * 100, color="#4477aa", lw=1.5)
    ax.text(0.03, 2.5e-9 * 100 * 1.6, "Earth-analogue source scaled to Saturn, 100 yr, perfect collection", fontsize=6, color="#4477aa")
    ax.set_yscale("log"); ax.set_xlabel("cruise speed $v/c$ (2 g spacecraft, 100 GW, 10 km aperture)"); ax.set_ylabel("antiproton mass (g)")
    ax.set_ylim(1e-8, 1e2); ax.legend(frameon=False, loc="center right"); ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); save(fig, "Fig6")


if __name__ == "__main__":
    fig1_maps(); fig2_heatmap(); fig3_pareto(); fig4_sobol(); fig5_matrix(); fig6_antimatter()
    print("figures done")
