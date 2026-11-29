"""Profile likelihood must default to a model with parameters worth profiling."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("profile_stage", ROOT / "scripts" / "07_profiles_and_placebo.py")
profile_stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile_stage)


def test_default_profile_model_excludes_seasonal_only_candidates():
    fits = {
        "M0_seasonal": {"loglik": -100.0, "n_parameters": 16},
        "M1_climate": {"loglik": -99.0, "n_parameters": 18},
        "M2_interference": {"loglik": -105.0, "n_parameters": 20},
    }
    assert profile_stage.select_default_profile_model(fits) == "M2_interference"


def test_default_profile_model_selects_best_eligible_sequence_model():
    fits = {
        "M2_interference": {"loglik": -100.0, "n_parameters": 20},
        "M3_sequence_novelty": {"loglik": -95.0, "n_parameters": 21},
    }
    assert profile_stage.select_default_profile_model(fits) == "M3_sequence_novelty"
