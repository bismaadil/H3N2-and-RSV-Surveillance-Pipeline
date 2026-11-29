"""Shared data preparation helper for diagnostics/sensitivity, reusing saved fit scaling."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path
from h3n2_rsv.model import DEFAULT_FIXED

def prepare_for_diagnostics(df: pd.DataFrame, cfg: dict):
    root = Path(cfg["_root"])
    metadata_path = root / "results/tables/fit_run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Run scripts/06_fit_models.py before diagnostics.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    stats = metadata["covariate_standardisation"]
    # Diagnostics must use exactly the same common observation window as the saved AIC fit.
    window = metadata.get("common_observation_window", {})
    if window.get("fit_start") and window.get("fit_end"):
        df = df[(df["week_start"] >= pd.Timestamp(window["fit_start"])) &
                (df["week_start"] <= pd.Timestamp(window["fit_end"]))].copy().reset_index(drop=True)
        if len(df) != int(window.get("fit_rows", len(df))):
            raise ValueError("Diagnostic data window does not match the fitted model metadata.")
    stats = metadata["covariate_standardisation"]
    climate_col = "specific_humidity_raw" if metadata["climate_variable"] in {"specific_humidity", "humidity"} else "temp_raw"
    def apply(series, key):
        item = stats[key]
        if item.get("mean") is None or item.get("sd") in [None, 0]:
            raise ValueError(f"No valid fitted scaling for {key}.")
        values = (series.to_numpy(float)-float(item["mean"]))/float(item["sd"])
        if np.isnan(values).any():
            if not item.get("mean_imputation", False):
                raise ValueError(f"Missing {key} values were not imputed in the original fit; diagnostics must use same data policy.")
            values[np.isnan(values)] = 0.0
        return values
    climate = apply(df[climate_col], "climate")
    ep = apply(df["pairwise_dominant_site_divergence"], "pairwise_dominant_site_divergence") if stats["pairwise_dominant_site_divergence"].get("complete", False) else np.zeros(len(df))
    esm = apply(df["esm_embedding_novelty"], "esm_embedding_novelty") if stats["esm_embedding_novelty"].get("complete", False) else np.zeros(len(df))
    cov = {"climate": climate, "season_sin": df.season_sin.to_numpy(float),
           "season_cos": df.season_cos.to_numpy(float), "ep": ep, "esm": esm}
    data = {k: df[k].to_numpy(float) for k in ["tests_f", "pos_f", "tests_r", "pos_r"]}
    fixed = {**DEFAULT_FIXED, **cfg["model"]["fixed_transition_rates_per_week"]}
    return cov, data, stats, fixed, int(cfg["model"]["integration_substeps_per_week"])
