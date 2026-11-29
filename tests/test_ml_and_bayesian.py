from __future__ import annotations


import importlib.util


import json


from pathlib import Path


import pandas as pd


import numpy as np


import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_module(relpath: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_ml_features_use_only_past_observations():
    module = load_module("scripts/12_ml_baseline.py", "ml_baseline")
    frame = pd.DataFrame({
        "week_start": pd.date_range("2024-01-01", periods=8, freq="7D"),
        "pos_f": [1, 2, 3, 4, 5, 6, 7, 8],
        "tests_f": [10] * 8,
        "pos_r": [2, 3, 4, 5, 6, 7, 8, 9],
        "tests_r": [10] * 8,
        "temp_raw": list(range(8)),
        "specific_humidity_raw": list(range(10, 18)),
        "season_sin": [0.1] * 8,
        "season_cos": [0.9] * 8,
    })
    features = module.build_features(frame)
    assert pd.isna(features.loc[0, "flu_lag1"])
    assert features.loc[1, "flu_lag1"] == pytest.approx(0.1)
    assert features.loc[4, "flu_lag4"] == pytest.approx(0.1)
    assert features.loc[4, "temp_lag1"] == 3


def test_ml_baseline_runs_time_ordered_holdout(tmp_path):
    module = load_module("scripts/12_ml_baseline.py", "ml_baseline_run")
    n = 140
    rng = np.random.default_rng(18)
    weeks = pd.date_range("2023-01-02", periods=n, freq="7D")
    flu = (0.10 + 0.07 * np.sin(np.arange(n) * 2 * np.pi / 52)
           + rng.normal(0, 0.01, n)).clip(0.01, 0.5)
    rsv = (0.15 + 0.08 * np.cos(np.arange(n) * 2 * np.pi / 52)
           + rng.normal(0, 0.01, n)).clip(0.01, 0.5)
    flu[::7] = float("nan")
    df = pd.DataFrame({
        "week_start": weeks,
        "pos_f": flu * 100,
        "tests_f": [100] * n,
        "pos_r": rsv * 100,
        "tests_r": [100] * n,
        "temp_raw": 10 + 8 * np.sin(np.arange(n) * 2 * np.pi / 52),
        "specific_humidity_raw": 5 + 2 * np.cos(np.arange(n) * 2 * np.pi / 52),
        "season_sin": np.sin(np.arange(n) * 2 * np.pi / 52),
        "season_cos": np.cos(np.arange(n) * 2 * np.pi / 52),
    })
    source = tmp_path / "master.csv"
    df.to_csv(source, index=False)
    output = tmp_path / "ml"
    summary = module.run_baseline(source, output, train_fraction=0.7)
    assert (output / "ml_baseline_predictions.csv").is_file()
    assert (output / "ml_baseline_summary.json").is_file()
    assert summary["random_train_test_split"] is False
    assert summary["uses_only_lagged_outcomes_and_lagged_climate"] is True
    assert all(item["status"] == "completed" for item in summary["targets"])


def test_conditional_bayes_sampler_reports_multichain_diagnostics_and_no_fake_ci():
    module = load_module("scripts/30_bayesian_conditional_m1.py", "conditional_bayes")

    def simple_loglik(theta):
        return (
            -0.5 * ((theta["beta_r0"] - 3.0) / 0.3) ** 2
            - 0.5 * ((theta["omega_r0"] - 0.04) / 0.01) ** 2
            - 0.5 * ((theta["r0_r"] - 0.5) / 0.08) ** 2
        )

    mle = {"beta_r0": 3.0, "omega_r0": 0.04, "r0_r": 0.5}
    samples, diagnostics = module.sample_conditional_posterior(
        simple_loglik, mle, draws=100, burnin=100, seed=7, chains=4
    )
    assert samples["chain"].nunique() == 4
    assert len(samples) == 400
    assert set(diagnostics["split_rhat"]) == {
        "beta_r0", "omega_r0_per_week", "r0_r"
    }
    assert "convergence_gate_passed" in diagnostics
