"""Checks train-only climate scaling used by the optional covariate comparison."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("climate_compare", ROOT / "scripts" / "10_compare_climate_covariates.py")
climate_compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(climate_compare)


def test_training_standardisation_uses_training_statistics_only():
    values = np.array([1.0, 2.0, 3.0, 100.0])
    z, metadata = climate_compare.training_standardise(values, 3)
    assert np.isclose(metadata["training_mean"], 2.0)
    assert np.isclose(metadata["training_sd"], np.std([1.0, 2.0, 3.0]))
    assert z[-1] > 10.0  # held-out extreme does not alter training mean or SD


def test_training_standardisation_rejects_missing_values():
    with pytest.raises(ValueError):
        climate_compare.training_standardise(np.array([1.0, np.nan, 3.0]), 2)


def test_training_standardisation_rejects_zero_variance():
    with pytest.raises(ValueError):
        climate_compare.training_standardise(np.array([2.0, 2.0, 2.0]), 2)
