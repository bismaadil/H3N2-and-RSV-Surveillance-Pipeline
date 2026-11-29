import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fit_models", ROOT / "scripts" / "06_fit_models.py")
fit_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fit_models)


def test_antigenic_models_require_minimum_coverage_and_complete_feature():
    stats = {
        "pairwise_dominant_site_divergence": {"complete": True, "coverage": 0.75, "missing": 15},
        "esm_embedding_novelty": {"complete": True, "coverage": 0.55, "missing": 27},
    }
    models = fit_models.valid_models(stats, allow_impute=True, minimum_coverage=0.60)
    assert "M3_sequence_novelty" in models
    assert "M3_esm2" not in models
    assert "M4_combined" not in models


def test_missing_antigenic_values_need_explicit_imputation_permission():
    stats = {
        "pairwise_dominant_site_divergence": {"complete": True, "coverage": 0.80, "missing": 12},
        "esm_embedding_novelty": {"complete": True, "coverage": 0.80, "missing": 12},
    }
    assert "M3_sequence_novelty" not in fit_models.valid_models(stats, False, 0.60)
    assert "M3_sequence_novelty" in fit_models.valid_models(stats, True, 0.60)


def test_unverified_reference_blocks_sequence_feature_model_even_with_full_coverage():
    stats = {
        "pairwise_dominant_site_divergence": {"complete": False, "coverage": 1.0, "missing": 0,
            "reason": "HA1 reference numbering not verified"},
        "esm_embedding_novelty": {"complete": False, "coverage": 0.0, "missing": 222},
    }
    models = fit_models.valid_models(stats, allow_impute=False, minimum_coverage=0.60)
    assert models == ["M0_seasonal", "M1_climate", "M2_interference"]


def test_unverified_reference_does_not_trim_common_window_to_antigenic_feature():
    import pandas as pd
    n = 100
    frame = pd.DataFrame({
        "week_start": pd.date_range("2024-01-01", periods=n, freq="W-MON"),
        "pairwise_dominant_site_divergence": [0.2] * n,
        "esm_embedding_novelty": [float("nan")] * n,
    })
    selected, audit = fit_models.choose_common_window(frame, 0.60, 60,
        include_sequence_feature=False, include_esm_feature=False)
    assert len(selected) == n
    assert audit["used_antigenic_features"] == []
    assert audit["feature_audit"]["pairwise_dominant_site_divergence"]["eligible_for_feature_model"] is False
    assert audit["fit_start"] == "2024-01-01"
    assert audit["fit_end"] == str(frame.week_start.iloc[-1].date())


def test_sequence_model_window_does_not_require_esm_embeddings():
    import numpy as np
    import pandas as pd

    n = 100
    frame = pd.DataFrame({
        "week_start": pd.date_range("2024-01-01", periods=n, freq="W-MON"),
        "pairwise_dominant_site_divergence": np.linspace(0.1, 0.3, n),
        "esm_embedding_novelty": [float("nan")] * n,
    })

    selected, audit = fit_models.choose_common_window(
        frame,
        minimum_coverage=0.60,
        minimum_weeks=60,
        include_sequence_feature=True,
        include_esm_feature=False,
    )

    assert len(selected) == n
    assert audit["used_antigenic_features"] == [
        "pairwise_dominant_site_divergence"
    ]
    assert audit["feature_audit"]["pairwise_dominant_site_divergence"][
        "eligible_for_feature_model"
    ] is True
    assert audit["feature_audit"]["esm_embedding_novelty"][
        "eligible_for_feature_model"
    ] is False
