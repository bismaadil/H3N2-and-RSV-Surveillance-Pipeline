import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plot_stage", ROOT / "scripts" / "09_generate_all_plots.py")
plot_stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot_stage)


def test_lag_correlation_positive_lag_means_rsv_follows_h3():
    h3 = np.arange(6, dtype=float)
    rsv = np.array([np.nan, 0, 1, 2, 3, 4], dtype=float)
    rows = plot_stage.lagged_correlations(h3, rsv, max_lag=2)
    one_week = next(row for row in rows if row["lag_weeks_rsv_after_h3"] == 1)
    assert np.isclose(one_week["correlation"], 1.0)


def test_figure_script_has_no_synthetic_random_data_or_png_deletion():
    source = (ROOT / "scripts" / "09_generate_all_plots.py").read_text(encoding="utf-8")
    assert "np.random" not in source
    assert "os.remove" not in source
    assert "glob.glob" not in source
    assert "aics = [" not in source
    assert '"synthetic_data_used": False' in source
    assert '"fixed_result_arrays_used": False' in source
    assert '"Fig3_Sensitivity_Heatmap.png"' in source
    assert '"Fig4_Phase_Space.png"' in source
    assert '"Fig6_Antigenic_Features.png"' in source
    assert '"Fig7_Model_Fit.png"' in source
    assert '"Fig8_Profile_Likelihood.png"' in source
    assert 'delta_AIC_vs_fitted_main_baseline' in source
    assert 'Sensitivity table lacks delta_AIC_vs_fitted_main_baseline' in source
    assert "expected_positive_probability" in source
    assert "betabinom.ppf" in source
    assert "np.random" not in source
    assert '"--data-root"' in source
    assert '"--output-root"' in source


def test_nextflow_workflow_uses_explicit_data_and_analysis_subworkflows():
    main = (ROOT / "main.nf").read_text(encoding="utf-8")
    data_wf = (ROOT / "subworkflows" / "data_preparation.nf").read_text(encoding="utf-8")
    analysis_wf = (ROOT / "subworkflows" / "model_analysis.nf").read_text(encoding="utf-8")
    assert "DATA_PREPARATION" in main and "MODEL_ANALYSIS" in main
    for process in ("PREPARE_EPIDEMIOLOGY", "PREPARE_CLIMATE", "PREPARE_SEQUENCES",
                    "PREPARE_ANTIGENIC_FEATURES", "PREPARE_MASTER_DATASET"):
        assert process in data_wf
    for process in ("FIT_MECHANISTIC_MODELS", "PROFILE_AND_PLACEBO_DIAGNOSTICS",
                    "FIXED_RATE_SENSITIVITY", "CLIMATE_COVARIATE_COMPARISON",
                    "M1_MULTISTART_STABILITY", "MACHINE_LEARNING_BASELINE", "GENERATE_FINAL_REPORT"):
        assert process in analysis_wf
    assert "path project_dir" not in data_wf + analysis_wf
