#!/usr/bin/env python3
"""Time-ordered predictive baselines for weekly respiratory-virus detection proxies.

The models are predictive comparators, not causal models and not replacements for
the mechanistic SEITR likelihood. Features use lagged outcomes and lagged climate.
Evaluation includes expanding-window time-series CV on the training block and a
single later chronological holdout. Test-period lags are observed prior weeks, so
this is rolling one-week-ahead conditional evaluation, not a fixed-origin forecast.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
TARGETS = {
    "influenza_A_H3_detection_share_proxy": ("pos_f", "tests_f"),
    "RSV_detection_share": ("pos_r", "tests_r"),
}
FEATURES = [
    "flu_lag1", "flu_lag2", "flu_lag4",
    "rsv_lag1", "rsv_lag2", "rsv_lag4",
    "temp_lag1", "humidity_lag1", "season_sin", "season_cos",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {"week_start", "pos_f", "tests_f", "pos_r", "tests_r",
                "temp_raw", "specific_humidity_raw", "season_sin", "season_cos"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Master dataset is missing required columns: {sorted(missing)}")
    frame = df.copy()
    frame["week_start"] = pd.to_datetime(frame["week_start"], errors="raise")
    frame = frame.sort_values("week_start").reset_index(drop=True)
    if frame["week_start"].duplicated().any():
        raise ValueError("Master dataset contains duplicate week_start values.")
    if not frame["week_start"].is_monotonic_increasing:
        raise ValueError("Master dataset must be chronological.")
    for label, numerator, denominator in (
        ("influenza A(H3)", "pos_f", "tests_f"), ("RSV", "pos_r", "tests_r")
    ):
        num = pd.to_numeric(frame[numerator], errors="coerce")
        den = pd.to_numeric(frame[denominator], errors="coerce")
        if (num.dropna() < 0).any() or (den.dropna() <= 0).any():
            raise ValueError(f"{label} counts/denominators must be non-negative/positive.")
        if (num.notna() & den.notna() & (num > den)).any():
            raise ValueError(f"{label} detections cannot exceed tests.")
    frame["flu_rate"] = pd.to_numeric(frame["pos_f"], errors="coerce") / pd.to_numeric(frame["tests_f"], errors="coerce").replace(0, np.nan)
    frame["rsv_rate"] = pd.to_numeric(frame["pos_r"], errors="coerce") / pd.to_numeric(frame["tests_r"], errors="coerce").replace(0, np.nan)
    for lag in (1, 2, 4):
        frame[f"flu_lag{lag}"] = frame["flu_rate"].shift(lag)
        frame[f"rsv_lag{lag}"] = frame["rsv_rate"].shift(lag)
    frame["temp_lag1"] = pd.to_numeric(frame["temp_raw"], errors="coerce").shift(1)
    frame["humidity_lag1"] = pd.to_numeric(frame["specific_humidity_raw"], errors="coerce").shift(1)
    frame["target_h3"] = frame["flu_rate"]
    frame["target_rsv"] = frame["rsv_rate"]
    return frame


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred)))}


def _models(seed: int):
    return {
        "mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=3, min_samples_leaf=5,
            max_features=0.8, random_state=seed, n_jobs=1,
        ),
    }


def run_baseline(master_path: str | Path, output_dir: str | Path,
                 train_fraction: float = 0.70, seed: int = 17,
                 rolling_folds: int = 4) -> dict:
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.5 and 0.9.")
    raw = pd.read_csv(master_path)
    frame = build_features(raw)
    split_index = int(np.floor(len(frame) * train_fraction))
    if split_index < 40 or len(frame) - split_index < 10:
        raise ValueError("Not enough chronological rows for train/test and rolling validation.")
    summaries, predictions = [], []

    for target_name in TARGETS:
        target = frame["target_h3" if target_name.startswith("influenza") else "target_rsv"]
        valid = frame[FEATURES].notna().all(axis=1) & target.notna()
        train_rows = frame.index[(frame.index < split_index) & valid]
        test_rows = frame.index[(frame.index >= split_index) & valid]
        if len(train_rows) < 35 or len(test_rows) < 5:
            summaries.append({"target": target_name, "status": "insufficient_complete_rows",
                              "n_train": int(len(train_rows)), "n_test": int(len(test_rows))})
            continue
        x_all = frame[FEATURES].to_numpy(dtype=float)
        y_all = target.to_numpy(dtype=float)
        fold_scores = {name: [] for name in _models(seed)}
        splitter = TimeSeriesSplit(n_splits=min(rolling_folds, max(2, len(train_rows)//15)))
        for fold, (tr_pos, va_pos) in enumerate(splitter.split(train_rows), start=1):
            tr_idx, va_idx = train_rows[tr_pos], train_rows[va_pos]
            for name, estimator in _models(seed + fold).items():
                estimator.fit(x_all[tr_idx], y_all[tr_idx])
                pred = np.clip(estimator.predict(x_all[va_idx]), 0.0, 1.0)
                fold_scores[name].append(_metrics(y_all[va_idx], pred))
        cv_summary = {
            name: {
                "folds": len(scores),
                "mae_mean": float(np.mean([m["mae"] for m in scores])),
                "mae_sd": float(np.std([m["mae"] for m in scores], ddof=1)) if len(scores)>1 else 0.0,
                "rmse_mean": float(np.mean([m["rmse"] for m in scores])),
            } for name, scores in fold_scores.items()
        }
        for name, estimator in _models(seed).items():
            estimator.fit(x_all[train_rows], y_all[train_rows])
            pred = np.clip(estimator.predict(x_all[test_rows]), 0.0, 1.0)
            predictions.append(pd.DataFrame({
                "week_start": frame.loc[test_rows, "week_start"].dt.strftime("%Y-%m-%d").to_numpy(),
                "target": target_name, "model": name,
                "observed": y_all[test_rows], "prediction": pred,
                "split": "chronological_holdout_rolling_one_step_ahead",
            }))
            if name == "mean":
                final_metrics = {"mean_baseline": _metrics(y_all[test_rows], pred)}
            else:
                final_metrics[name] = _metrics(y_all[test_rows], pred)
        summaries.append({
            "target": target_name, "status": "completed",
            "n_train": int(len(train_rows)), "n_test": int(len(test_rows)),
            "train_start": str(frame.loc[train_rows, "week_start"].min().date()),
            "train_end": str(frame.loc[train_rows, "week_start"].max().date()),
            "test_start": str(frame.loc[test_rows, "week_start"].min().date()),
            "test_end": str(frame.loc[test_rows, "week_start"].max().date()),
            "rolling_origin_training_cv": cv_summary,
            "chronological_holdout": final_metrics,
            "features": FEATURES,
        })
    if not predictions:
        raise RuntimeError("No target had enough data for the ML benchmark.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_csv(output / "ml_baseline_predictions.csv", index=False)
    summary = {
        "analysis": "rolling_origin_training_cv_plus_chronological_rolling_one_week_holdout",
        "train_fraction_of_calendar_rows": train_fraction,
        "rolling_folds": rolling_folds,
        "models": ["mean", "ridge_alpha_10", "random_forest_200_depth3_leaf5"],
        "features": FEATURES,
        "uses_only_lagged_outcomes_and_lagged_climate": True,
        "random_train_test_split": False,
        "causal_interpretation": False,
        "prospective_fixed_origin_forecast_claim": False,
        "targets": summaries,
        "limitations": [
            "Influenza is the ECDC primary-care sentinel A(H3) detection-share proxy, not confirmed H3N2 incidence.",
            "RSV is a sentinel detection share, not population incidence.",
            "Rolling test-period lags use observed outcomes from prior test weeks; this is one-step rolling evaluation, not a fixed-origin multi-week forecast.",
            "Only one final chronological holdout is reported; independent external validation is unavailable.",
            "Predictive performance does not establish causal climate effects or biological pathogen interference.",
        ],
    }
    (output / "ml_baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", default=str(ROOT / "data/processed/master_weekly.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/ml_baseline"))
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--rolling-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    summary = run_baseline(args.master, args.output_dir, args.train_fraction,
                           args.seed, args.rolling_folds)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
