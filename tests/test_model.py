import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from h3n2_rsv import model


def toy_theta():
    theta = {"beta_f0": 2.0, "beta_r0": 1.5, "season_f_sin": 0.1, "season_f_cos": 0.1,
             "season_r_sin": 0.1, "season_r_cos": -0.1, "omega_f0": 1/90, "omega_r0": 1/60,
             "a_f": 0.1, "a_r": 0.1, "phi_rf": 0.3, "phi_fr": 0.2,
             "theta_seq": 0.2, "theta_e": 0.1, "q_f": 30., "q_r": 40.,
             "k_f": 30., "k_r": 25., "i0_f": 0.001, "i0_r": 0.001,
             "r0_f": 0.35, "r0_r": 0.4}
    return theta


def toy_cov(n=80):
    t = np.arange(n)
    return {"climate": np.sin(2*np.pi*t/52.18), "season_sin": np.sin(2*np.pi*t/52.18),
            "season_cos": np.cos(2*np.pi*t/52.18), "ep": np.sin(2*np.pi*t/85), "esm": np.cos(2*np.pi*t/73)}


def test_initial_state_sums_to_one():
    y = model.initial_state(0.001, 0.35, 0.001, 0.40)
    assert np.isclose(y[:25].sum(), 1.0)


def test_simulation_conserves_population_and_has_nonnegative_incidence():
    n = 80; theta = toy_theta()
    incidence, states = model.simulate(theta, toy_cov(n), n, substeps=12)
    assert np.allclose(states.sum(axis=1), 1.0, atol=2e-6)
    assert np.isfinite(incidence).all()
    assert (incidence >= 0).all()


def test_beta_binomial_logpmf_is_finite_and_normalised():
    n = np.array([10.0]); p = np.array([0.2]); k = 15.0
    vals = []
    for y in range(11):
        vals.append(float(model.beta_binomial_logpmf(np.array([y]), n, p, k)[0]))
    assert np.isclose(np.exp(vals).sum(), 1.0, atol=1e-10)


def test_loglik_uses_bounded_counts():
    n = 80; theta = toy_theta(); cov = toy_cov(n)
    incidence, _ = model.simulate(theta, cov, n)
    pf = 1-np.exp(-theta["q_f"]*incidence[:,0]); pr=1-np.exp(-theta["q_r"]*incidence[:,1])
    tests=np.full(n,100.0)
    data={"tests_f":tests,"pos_f":np.round(tests*pf),"tests_r":tests,"pos_r":np.round(tests*pr)}
    ll=model.loglik(theta,cov,data,substeps=8)
    assert np.isfinite(ll)
    data["pos_f"][0]=101
    assert model.loglik(theta,cov,data) < -1e10
