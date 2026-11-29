# Machine-Learning Baseline

## Evaluation Design

The baseline compares a reference predictor, Ridge Regression and
Random Forest models using chronological training and holdout periods.

Each holdout prediction uses observed previous weeks in a rolling
one-week-ahead setting. This is not a fixed-origin multi-week forecast.

## Holdout Results

| Outcome | Training weeks | Holdout weeks | Baseline MAE | Ridge MAE | Random Forest MAE |
|---|---:|---:|---:|---:|---:|
| Influenza A(H3) proxy | 49 | 20 | 0.1543 | 0.07535 | 0.06038 |
| RSV proxy | 54 | 21 | 0.05788 | 0.03803 | 0.04684 |

Reported RMSE:

| Outcome | Ridge RMSE | Random Forest RMSE |
|---|---:|---:|
| Influenza A(H3) | Not reported in curated summary | 0.07374 |
| RSV | 0.04312 | 0.05470 |

## Output Files

- results/final_analysis/ml_baseline/ml_baseline_summary.json
- results/final_analysis/ml_baseline/ml_baseline_predictions.csv
- results/final_analysis/tables/holdout_scores.csv

## Limitations

These are sentinel detection-share proxies, not population-incidence
outcomes. There is one final chronological holdout and no independent
external validation dataset.

Results are exploratory and do not establish causal effects or
operational forecasting performance.
