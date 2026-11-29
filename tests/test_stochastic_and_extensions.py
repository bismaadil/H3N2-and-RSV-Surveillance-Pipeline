from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def tiny_theta():
    return {
        "beta_f0": 0.5, "beta_r0": 0.4,
        "season_f_sin": 0.0, "season_f_cos": 0.0,
        "season_r_sin": 0.0, "season_r_cos": 0.0,
        "omega_f0": 0.02, "omega_r0": 0.03,
        "a_f": 0.0, "a_r": 0.0, "phi_rf": 0.1, "phi_fr": 0.1,
        "theta_seq": 0.0, "theta_e": 0.0,
        "q_f": 30.0, "q_r": 30.0, "k_f": 20.0, "k_r": 20.0,
        "i0_f": 0.001, "i0_r": 0.001, "r0_f": 0.2, "r0_r": 0.2,
    }


def test_stochastic_tau_leap_reproducible_and_mass_conserving():
    from h3n2_rsv.stochastic import simulate_tau_leap
    cov = {"climate": np.zeros(6), "season_sin": np.zeros(6),
           "season_cos": np.ones(6), "ep": np.zeros(6), "esm": np.zeros(6)}
    a = simulate_tau_leap(tiny_theta(), cov, 6, population_size=5000, substeps=8, seed=11)
    b = simulate_tau_leap(tiny_theta(), cov, 6, population_size=5000, substeps=8, seed=11)
    assert np.array_equal(a["incidence_counts"], b["incidence_counts"])
    assert np.all(a["state_counts"].sum(axis=1) == 5000)
    assert np.issubdtype(a["state_counts"].dtype, np.integer)


def test_vaccination_scenario_effect_is_monotone_under_simple_m1_setup():
    module = load_script("32_vaccination_scenarios.py")
    theta = tiny_theta()
    cov = {"climate": np.zeros(8), "season_sin": np.zeros(8),
           "season_cos": np.ones(8), "ep": np.zeros(8), "esm": np.zeros(8)}
    data = {"tests_f": np.full(8, 1000.0), "pos_f": np.full(8, 10.0),
            "tests_r": np.full(8, 1000.0), "pos_r": np.full(8, 10.0)}
    result = module.run_scenarios(theta, cov, data, None, 8,
                                  coverages=(0.5, 0.8), efficacies=(0.5,))
    reduced = result.loc[result.scenario != "no_vaccine_reference", "expected_flu_detections"].to_numpy()
    assert np.all(np.diff(reduced) <= 1e-10)
    assert (result["relative_reduction_vs_no_vaccine"].dropna() >= -1e-10).all()


def test_bayesian_transform_and_prior_bounds():
    module = load_script("30_bayesian_conditional_m1.py")
    beta, omega, r0 = module.to_theta(np.array([np.log(2.0), np.log(0.04), 0.0]))
    assert np.isclose(beta, 2.0)
    assert np.isclose(omega, 0.04)
    assert np.isclose(r0, 0.5)
    assert module.OMEGA_BOUNDS[0] < omega < module.OMEGA_BOUNDS[1]
    assert np.isfinite(module.log_jacobian(beta, omega, r0))
