import numpy as np
import pytest

from isf import physics as P, mission as M


def test_photon_energy_closed_form():
    # 1 g to 0.2c: ideal intercepted photon energy 10.10 TJ, kinetic 1.85 TJ (ratio 5.45)
    assert P.photon_energy_ideal(1e-3, 0.2) / 1e12 == pytest.approx(10.0995, rel=1e-4)
    assert P.kinetic(1e-3, 0.2) / 1e12 == pytest.approx(1.8533, rel=1e-4)


def test_doppler_cubic_roundtrip():
    k = np.array([1.0, 1.1, 1.5, 2.0, 5.0])
    assert np.allclose(P.k_of_Q(P.Q_of_k(k)), k, rtol=1e-10)


def test_launch_matches_ode_and_energy_identity():
    m, Pw, r, b = 2e-3, 1e11, 2.0, 0.2
    L = P.launch(m, Pw, 1e4, r, b)
    t, x, E, Ei = P.launch_ode(m, Pw, 1e4, r, b)
    assert float(L["t_end"]) == pytest.approx(t, rel=1e-3)
    assert float(L["x_end"]) == pytest.approx(x, rel=1e-3)
    assert float(L["t_emit"]) * Pw == pytest.approx(E, rel=1e-3)
    assert Ei == pytest.approx(P.photon_energy_ideal(m, b), rel=1e-6)     # intercepted energy = closed form


def test_unreachable_speed_flagged():
    L = P.launch(2e-3, 1e11, 1e3, 2.0, 0.2)
    assert not bool(L["ok"]) and float(L["b_max"]) < 0.2


def test_encircled_energy_limits():
    assert float(P.encircled(1e3)) == pytest.approx(1.0, abs=1e-3)
    assert float(P.encircled(1e-3)) == pytest.approx(0.25e-6, rel=1e-2)          # EE ~ u^2/4


def test_capture_calibration():
    assert float(P.vcap(P.HH_SIGMA, 5.0, 1.0)) == pytest.approx(P.HH_VCAP, rel=1e-12)
    assert 0.9 < P.KAPPA < 1.2                       # the analytic bound is within 10% of the numerical result
    # v_cap scales as sigma^-1/2
    assert float(P.vcap(4 * P.HH_SIGMA) / P.vcap(P.HH_SIGMA)) == pytest.approx(0.5)


def test_preacceleration_never_gains():
    for ea in (0.05, 0.5, 1.0):
        for er in (0.1, 0.9, 1.0):
            assert P.preacceleration_balance(7000.0, ea, er)["gain_vs_rest"] <= 1e-9


def test_cavity_closed_form_vs_transient():
    Pc, rc, Ro = 5e4, 20.0, 400.0
    tr = P.cavity_transient(Pc, rc, 70.0, 20000.0, R_out=Ro, n=200)
    Tss = 70.0 * np.exp(Pc * (1 / rc - 1 / Ro) / (4 * np.pi * P.ICE_A))
    assert tr[-1][1] == pytest.approx(Tss, rel=1e-3)


def test_margins_sign_convention():
    rng = np.random.default_rng(0)
    S = M.sample(2000, rng)
    ev = M.evaluate(S, "B", "flyby")
    Mi, keys, Mm, lim = M.margins(ev)
    for k in keys:
        r = ev["R"][k] / ev["C"][k]
        assert np.allclose(Mi[k][np.isfinite(r)], 1 - r[np.isfinite(r)])


def test_supply_units():
    # 2 ng/yr and 250 ug/yr expressed in kg/yr
    assert M.Q_EARTH == pytest.approx(2e-12)
    assert M.Q_RING == pytest.approx(2.5e-7)
    assert M.NG * 1e3 == pytest.approx(1e-9)            # 1 ng = 1e-9 g


def test_capture_coefficient_override():
    rng = np.random.default_rng(2)
    S = M.sample(500, rng)
    v1 = M.evaluate(S, "B", "capture")["C"]["capture"]
    S["kappa"] = np.full(500, 0.8)
    v2 = M.evaluate(S, "B", "capture")["C"]["capture"]
    assert np.allclose(v2 / v1, (0.8 / P.KAPPA) ** 2)


def test_distributed_variants_aperture():
    rng = np.random.default_rng(3)
    S = M.sample(200, rng)
    N = np.floor(S["N_st"])
    assert np.allclose(M.evaluate(S, "E", "flyby")["R"]["aperture"], S["D"] / np.sqrt(N))
    assert np.allclose(M.evaluate(S, "E2", "flyby")["R"]["aperture"], S["D"])


def test_sequential_stations_match_approximation():
    m, Ptot, Dtot, r, b, N = 2e-3, 1e11, 1e4, 2.0, 0.1, 4
    S = {k: np.array([v]) for k, v in dict(m_pl=m / 2, sig_s=(m / 2) / (np.pi * r * r), r_s=r, P=Ptot, D=Dtot, beta=b, N_st=N, R_L=1.0, A_L=0.0,
                                         eps=0.5, T_max=1500.0, a_max=1e9, eta_L=0.5, T_cap=1e4, P_cap_s=1e14, D_cap_s=1e7, e_st=1e6, M_st=1e12).items()}
    ev = M.evaluate(S, "E", "flyby")
    o = P.sequential_ode(m, Ptot / N, Dtot / np.sqrt(N), r, b, N)
    assert o["beta_end"] == pytest.approx(b, rel=1e-6)          # speed is exact: the illumination integrals add
    assert ev["E_src"][0] == pytest.approx(o["E_src"], rel=0.03)


def test_clopper_pearson():
    from isf.studies import cp_interval
    lo, hi = cp_interval(2, 200000)
    assert lo < 1e-5 < hi and hi < 5e-5
