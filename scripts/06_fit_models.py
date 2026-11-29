"""Fit and compare epidemiological model hypotheses using the compiled CPU likelihood.

All competing candidates in a run are fitted to the same contiguous observation window.
The full-data and temporal holdout fits are both retained; no model is replaced by a
fixed-parameter smoke run.
"""
from __future__ import annotations
import os
import sys, argparse, json, hashlib, math, time
from pathlib import Path
import numpy as np
import pandas as pd
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv import model
from h3n2_rsv.inference import fit_all
from h3n2_rsv.utils import ensure_dirs, write_json


def z_transform(values: pd.Series, train_mask: np.ndarray, label: str, allow_impute: bool):
    """Standardise from training observations and always report honest coverage."""
    x = pd.to_numeric(values, errors="coerce").to_numpy(float)
    finite = np.isfinite(x)
    train_vals = x[train_mask & finite]
    n_valid = int(finite.sum())
    coverage = float(n_valid / max(len(x), 1))
    missing_count = int((~finite).sum())
    if len(train_vals) < 5:
        return np.full(len(x), np.nan), {
            "mean": None, "sd": None, "missing": missing_count, "n_valid": n_valid,
            "coverage": coverage, "complete": False, "reason": "fewer than five valid training values"}
    mean, sd = float(train_vals.mean()), float(train_vals.std(ddof=0))
    if sd <= 0 or not np.isfinite(sd):
        return np.full(len(x), np.nan), {
            "mean": mean, "sd": sd, "missing": missing_count, "n_valid": n_valid,
            "coverage": coverage, "complete": False, "reason": "zero or invalid standard deviation"}
    z = (x - mean) / sd
    if missing_count and not allow_impute:
        return z, {"mean": mean, "sd": sd, "missing": missing_count, "n_valid": n_valid,
                "coverage": coverage, "complete": False,
                "reason": "missing values remain; use a complete common observation window or explicitly justified imputation"}
    if missing_count:
        z[~finite] = 0.0  # training-mean imputation; enabled only via explicit option/config
    return z, {"mean": mean, "sd": sd, "missing": missing_count, "n_valid": n_valid,
               "coverage": coverage, "complete": True,
               "mean_imputation": bool(missing_count)}


def _longest_true_run(mask: np.ndarray) -> tuple[int, int, int]:
    mask = np.asarray(mask, dtype=bool)
    best_start = best_end = -1
    best_len = 0
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        if start is not None and (not value or i == len(mask) - 1):
            end = i if value and i == len(mask) - 1 else i - 1
            length = end - start + 1
            if length > best_len:
                best_start, best_end, best_len = start, end, length
            start = None
    return best_start, best_end, best_len


def choose_common_window(df: pd.DataFrame, minimum_coverage: float, minimum_weeks: int = 60,
                          include_sequence_feature: bool = True, include_esm_feature: bool = True):
    """Find a contiguous common interval for any antigenic features with usable coverage.

    Leading/trailing missing feature periods are not imputed. All model candidates are
    compared on the exact same selected weeks, so AICs remain comparable.
    """
    n = len(df)
    min_len = max(int(minimum_weeks), int(math.ceil(n * minimum_coverage)))
    feature_masks = {}
    feature_audit = {}
    enabled_columns = []
    if include_sequence_feature:
        enabled_columns.append("pairwise_dominant_site_divergence")
    if include_esm_feature:
        enabled_columns.append("esm_embedding_novelty")
    for col in ("pairwise_dominant_site_divergence", "esm_embedding_novelty"):
        if col not in enabled_columns:
            if col == "pairwise_dominant_site_divergence":
                reason = "Sequence feature excluded because HA1 reference numbering has not been verified."
            else:
                reason = "ESM-2 embeddings have not been computed or were excluded from this fitting run."
            feature_audit[col] = {
                "valid_weeks": int(pd.to_numeric(df[col], errors="coerce").notna().sum()),
                "total_weeks": int(n),
                "coverage": float(pd.to_numeric(df[col], errors="coerce").notna().mean()) if n else 0.0,
                "longest_contiguous_run_weeks": 0,
                "eligible_for_feature_model": False,
                "reason": reason,
            }
            continue
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        valid = np.isfinite(x)
        coverage = float(valid.mean()) if n else 0.0
        s, e, run_len = _longest_true_run(valid)
        eligible = coverage >= minimum_coverage and run_len >= min_len
        feature_audit[col] = {"valid_weeks": int(valid.sum()), "total_weeks": int(n),
                              "coverage": coverage, "longest_contiguous_run_weeks": int(run_len),
                              "eligible_for_feature_model": bool(eligible),
                              "first_valid_week": str(df.week_start.iloc[s].date()) if s >= 0 else None,
                              "last_valid_week": str(df.week_start.iloc[e].date()) if e >= 0 else None}
        if eligible:
            feature_masks[col] = valid

    if not feature_masks:
        return df.copy().reset_index(drop=True), {"used_antigenic_features": [], "source_rows": n,
             "fit_rows": n, "trimmed_before": 0, "trimmed_after": 0,
             "fit_start": str(df.week_start.iloc[0].date()) if n else None,
             "fit_end": str(df.week_start.iloc[-1].date()) if n else None,
             "reason": "No antigenic feature met coverage and contiguous-window requirements.",
             "feature_audit": feature_audit}

    common = np.logical_and.reduce(list(feature_masks.values()))
    s, e, run_len = _longest_true_run(common)
    if run_len < min_len:
        # Do not silently use disjoint or imputed feature weeks. Fall back to non-antigenic models.
        return df.copy().reset_index(drop=True), {"used_antigenic_features": [], "source_rows": n,
             "fit_rows": n, "trimmed_before": 0, "trimmed_after": 0,
             "fit_start": str(df.week_start.iloc[0].date()) if n else None,
             "fit_end": str(df.week_start.iloc[-1].date()) if n else None,
             "reason": "Eligible feature series did not share a sufficiently long contiguous interval.",
             "feature_audit": feature_audit}

    selected_features = list(feature_masks)
    out = df.iloc[s:e+1].copy().reset_index(drop=True)
    return out, {"used_antigenic_features": selected_features, "source_rows": n,
                 "fit_rows": len(out), "trimmed_before": int(s),
                 "trimmed_after": int(n-e-1),
                 "fit_start": str(out.week_start.iloc[0].date()),
                 "fit_end": str(out.week_start.iloc[-1].date()),
                 "reason": "All candidates use the longest contiguous common antigenic-feature window.",
                 "feature_audit": feature_audit}


def make_inputs(df: pd.DataFrame, climate_variable: str, train_mask: np.ndarray, allow_impute: bool):
    climate_col = "specific_humidity_raw" if climate_variable in {"specific_humidity", "humidity"} else "temp_raw"
    if df[climate_col].isna().any():
        raise ValueError(f"Missing values remain in {climate_col}. Resolve climate data gaps before model fitting.")
    climate_z, climate_stats = z_transform(df[climate_col], train_mask, climate_variable, False)
    ep_z, ep_stats = z_transform(df["pairwise_dominant_site_divergence"], train_mask, "pairwise_dominant_site_divergence", allow_impute)
    esm_z, esm_stats = z_transform(df["esm_embedding_novelty"], train_mask, "ESM embedding novelty", allow_impute)
    cov = {
        "climate": climate_z,
        "season_sin": df["season_sin"].to_numpy(float),
        "season_cos": df["season_cos"].to_numpy(float),
        "ep": np.nan_to_num(ep_z, nan=0.0),
        "esm": np.nan_to_num(esm_z, nan=0.0),
    }
    data = {k: df[k].to_numpy(float) for k in ["tests_f", "pos_f", "tests_r", "pos_r"]}
    stats = {"climate": climate_stats, "pairwise_dominant_site_divergence": ep_stats, "esm_embedding_novelty": esm_stats}
    return cov, data, stats


def valid_models(stats: dict, allow_impute: bool, minimum_coverage: float):
    names = ["M0_seasonal", "M1_climate", "M2_interference"]
    def eligible(key: str) -> bool:
        item = stats[key]
        return (item.get("complete", False)
                and float(item.get("coverage", 0.0)) >= float(minimum_coverage)
                and (allow_impute or int(item.get("missing", 0)) == 0))
    if eligible("pairwise_dominant_site_divergence"):
        names.append("M3_sequence_novelty")
    if eligible("esm_embedding_novelty"):
        names.append("M3_esm2")
    if "M3_sequence_novelty" in names and "M3_esm2" in names:
        names.append("M4_combined")
    return names


def score_model(result: dict, cov: dict, data: dict, mask: np.ndarray, fixed_rates: dict, substeps: int):
    return model.loglik(result["theta"], cov, data, fixed=fixed_rates, substeps=substeps, mask=mask)


FIT_ENGINE_VERSION = "numba-compiled-rk4-betabinomial-v2"

def _signature(master_path: Path, config_path: Path, climate_var: str, models_to_fit: list,
               seeds: int, popsize: int, maxiter: int, substeps: int, window: dict,
               fit_options: dict | None = None) -> str:
    h = hashlib.sha256()
    h.update(master_path.read_bytes())
    h.update(config_path.read_bytes())
    h.update(json.dumps({"climate": climate_var, "models": models_to_fit, "seeds": seeds,
                         "popsize": popsize, "maxiter": maxiter, "substeps": substeps,
                         "window": window, "fit_options": fit_options or {},
                         "engine_version": FIT_ENGINE_VERSION}, sort_keys=True).encode())
    # A checkpoint is valid only for the exact mathematical model and inference implementation.
    for source in (CODE_ROOT / "src/h3n2_rsv/model.py", CODE_ROOT / "src/h3n2_rsv/numba_backend.py",
                   CODE_ROOT / "src/h3n2_rsv/inference.py", CODE_ROOT / "scripts/06_fit_models.py"):
        h.update(source.name.encode())
        h.update(source.read_bytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run one fixed-parameter numerical smoke evaluation only; no fitting.")
    parser.add_argument("--allow-mean-imputation", action="store_true", help="Impute missing antigenic covariates to training mean; report as a limitation.")
    parser.add_argument("--climate-variable", choices=["specific_humidity", "temperature"], default=None)
    parser.add_argument("--no-holdout", action="store_true", help="Skip the independent temporal holdout fit (not recommended for final analysis).")
    parser.add_argument("--fresh", action="store_true", help="Ignore and remove previous compatible optimizer checkpoints before starting from scratch.")
    args = parser.parse_args()
    cfg = load_config(); ensure_dirs(ROOT)
    master_path = ROOT / "data/processed/master_weekly.csv"
    config_path = ROOT / "config.yaml"
    df_source = pd.read_csv(master_path, parse_dates=["week_start"])
    if len(df_source) < 60:
        raise ValueError("At least 60 weekly rows are required for a stable seasonal model.")
    climate_var = args.climate_variable or cfg["model"]["climate_variable"]
    min_coverage = float(cfg["quality_control"].get("minimum_antigenic_coverage_for_antigenic_models", 0.60))
    min_window_weeks = int(cfg["quality_control"].get("minimum_antigenic_contiguous_weeks", 60))
    antigenic_audit_path = ROOT / "data/processed/antigenic_coverage_audit.json"
    if not antigenic_audit_path.exists():
        raise FileNotFoundError("Run Script 04 first to create the antigenic/reference audit.")
    antigenic_audit = json.loads(antigenic_audit_path.read_text(encoding="utf-8"))
    ref_cfg = cfg["antigenic"]
    reference_verified = bool(ref_cfg.get("reference_numbering_verified", False)
                              and str(ref_cfg.get("reference_numbering_verification_evidence", "")).strip()
                              and antigenic_audit.get("reference_numbering_verified", False))
    esm_feature_enabled = reference_verified and bool(antigenic_audit.get('esm_computed', False))
    df, window_audit = choose_common_window(df_source, min_coverage, min_window_weeks,
        include_sequence_feature=reference_verified,
        include_esm_feature=esm_feature_enabled)
    n = len(df)
    if n < 60:
        raise ValueError(f"Selected common observation window has only {n} weeks; at least 60 are required.")
    split = int(n * float(cfg["model"]["train_fraction"]))
    full_mask = np.ones(n, dtype=bool)
    train_mask = np.arange(n) < split
    allow_imputation = bool(args.allow_mean_imputation or cfg["quality_control"].get("allow_mean_imputation_for_antigenic_covariates", False))
    climate_col = "specific_humidity_raw" if climate_var in {"specific_humidity", "humidity"} else "temp_raw"
    cov, data, stats = make_inputs(df, climate_var, train_mask if not args.no_holdout else full_mask, allow_imputation)
    if not reference_verified:
        for feature_key in ("pairwise_dominant_site_divergence", "esm_embedding_novelty"):
            stats[feature_key]["complete"] = False
            stats[feature_key]["reason"] = "Feature models blocked until HA1 reference H3-numbering is manually verified and documented in config.yaml."
    models_to_fit = valid_models(stats, allow_imputation, min_coverage)
    fixed = cfg["model"]["fixed_transition_rates_per_week"]
    substeps = int(cfg["model"]["integration_substeps_per_week"])

    print("\n=== SCRIPT 06: LIKELIHOOD FITTING ===", flush=True)
    print(f"Input rows: {len(df_source)}; common fitting window: {n} weeks ({df.week_start.iloc[0].date()} to {df.week_start.iloc[-1].date()})", flush=True)
    print(f"CPU backend: Numba-compiled RK4 + Beta-Binomial likelihood; Python fallback is not used for optimisation.", flush=True)
    print(f"Climate: {climate_var}; candidate models: {models_to_fit}", flush=True)
    if not reference_verified:
        print("Sequence-derived models are blocked until reference numbering is verified.", flush=True)
    elif not esm_feature_enabled:
        print("ESM-2 remains disabled because embeddings have not been computed.", flush=True)
    for feature in ["pairwise_dominant_site_divergence", "esm_embedding_novelty"]:
        item = stats[feature]
        print(f"  {feature}: valid={item.get('n_valid', 0)}/{n}; coverage={item.get('coverage', 0.0):.1%}; complete={item.get('complete', False)}", flush=True)
    print(f"  common-window audit: {json.dumps(window_audit, sort_keys=True)}", flush=True)

    if args.quick:
        smoke_theta = {
            "beta_f0": 2.0, "beta_r0": 1.5, "season_f_sin": 0.0, "season_f_cos": 0.0,
            "season_r_sin": 0.0, "season_r_cos": 0.0, "omega_f0": 1/90, "omega_r0": 1/60,
            "a_f": 0.0, "a_r": 0.0, "phi_rf": 0.0, "phi_fr": 0.0,
            "theta_seq": 0.0, "theta_e": 0.0, "q_f": 50.0, "q_r": 50.0,
            "k_f": 30.0, "k_r": 30.0, "i0_f": 1e-3, "i0_r": 1e-3,
            "r0_f": 0.35, "r0_r": 0.40,
        }
        pf, pr, incidence, states = model.expected_positive_probability(smoke_theta, cov, n, fixed, substeps)
        ll = model.loglik(smoke_theta, cov, data, fixed=fixed, substeps=substeps, mask=full_mask)
        mass_error = float(np.max(np.abs(states.sum(axis=1) - 1.0)))
        if (not np.isfinite(ll) or ll <= -1e11 or not np.isfinite(incidence).all()
                or not np.isfinite(pf).all() or not np.isfinite(pr).all() or mass_error > 1e-4):
            raise RuntimeError("Numerical smoke evaluation failed; inspect data/model numerical stability.")
        report = {"status": "passed", "test_type": "fixed_parameter_numerical_smoke_evaluation",
                  "parameter_optimisation_performed": False, "n_weeks": int(n),
                  "finite_log_likelihood": float(ll), "maximum_population_mass_error": mass_error,
                  "note": "This is not a fitted research result."}
        write_json(report, ROOT / "results/logs/quick_smoke_report.json")
        print(json.dumps(report, indent=2))
        return

    seeds = int(cfg["model"]["fit_seeds"])
    popsize = int(cfg["model"]["differential_evolution_popsize"])
    maxiter = int(cfg["model"]["differential_evolution_maxiter"])
    fit_options = {
        "no_holdout": bool(args.no_holdout),
        "allow_mean_imputation": bool(allow_imputation),
        "covariate_standardisation": stats,
        "sequence_reference_numbering_verified": bool(reference_verified),
    }
    signature = _signature(master_path, config_path, climate_var, models_to_fit, seeds, popsize, maxiter,
                           substeps, window_audit, fit_options=fit_options)
    checkpoint_dir = ROOT / "results/checkpoints"
    if args.fresh and checkpoint_dir.exists():
        import shutil
        shutil.rmtree(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(f"\nFULL-DATA FIT: {seeds} global starts/model; DE popsize={popsize}; max generations={maxiter}.", flush=True)
    full_results = fit_all(cov, data, fixed_rates=fixed, fit_mask=full_mask, seeds=seeds,
                           popsize=popsize, maxiter=maxiter, substeps=substeps,
                           models_to_fit=models_to_fit, progress_prefix="full",
                           checkpoint_dir=checkpoint_dir, run_signature=signature)

    rows = []
    for name, r in full_results.items():
        rows.append({"model": name, "n_parameters": r["n_parameters"], "logLik": r["loglik"],
                     "AIC": model.aic(r["loglik"], r["n_parameters"]), "optimizer": r["optimizer"],
                     "optimizer_success": r["optimizer_success"], "elapsed_seconds": r.get("elapsed_seconds")})
    aic = pd.DataFrame(rows).sort_values("AIC")
    aic["delta_AIC"] = aic.AIC - aic.AIC.min()
    aic.to_csv(ROOT / "results/tables/aic_table.csv", index=False)
    serial = {name: {**r, "theta": r["theta"]} for name, r in full_results.items()}
    write_json(serial, ROOT / "results/tables/fit_results.json")
    bound_rows = []
    for model_name, fit_result in full_results.items():
        for parameter, value in fit_result["theta"].items():
            if parameter not in model.PARAMS:
                continue
            lo, hi, scale = model.PARAMS[parameter]
            width = hi - lo
            tolerance = max(1e-8, width * 0.005)
            lower = float(value) <= lo + tolerance
            upper = float(value) >= hi - tolerance
            bound_rows.append({"model": model_name, "parameter": parameter, "estimate": float(value),
                "lower_bound": float(lo), "upper_bound": float(hi), "near_lower_bound": bool(lower),
                "near_upper_bound": bool(upper), "boundary_flag": bool(lower or upper),
                "optimizer_success": bool(fit_result.get("optimizer_success", False)),
                "interpretation": "Boundary estimate: do not interpret as a well-identified interior biological estimate." if (lower or upper) else "Not within 0.5% of a parameter bound."})
    bound_df = pd.DataFrame(bound_rows)
    bound_df.to_csv(ROOT / "results/tables/parameter_boundary_audit.csv", index=False)
    write_json({"tolerance_fraction_of_parameter_range": 0.005,
                "boundary_estimates": bound_df.loc[bound_df.boundary_flag].to_dict(orient="records"),
                "note": "A boundary estimate is not automatically invalid, but it signals possible weak identifiability or a parameter range that needs scientific justification."},
               ROOT / "results/tables/parameter_boundary_audit.json")
    write_json({"quick_smoke_fit": False, "climate_variable": climate_var,
                "climate_variable_definition": ("NASA POWER QV2M specific humidity at 2 m; not relative humidity" if climate_var == "specific_humidity" else "NASA POWER T2M air temperature at 2 m"),
                "covariate_standardisation": stats, "candidate_models": models_to_fit,
                "parameter_boundary_audit": "results/tables/parameter_boundary_audit.csv",
                "minimum_antigenic_coverage": min_coverage,
                "sequence_reference_numbering_verified": bool(reference_verified),
                "sequence_feature_models_blocked_reason": (None if reference_verified else
                    "HA1 reference H3-numbering has not been manually verified and documented; sequence/ESM models are excluded."),
                "mean_imputation_enabled": allow_imputation,
                "train_fraction": (1.0 if args.no_holdout else float(cfg["model"]["train_fraction"])),
                "temporal_holdout_performed": bool(not args.no_holdout),
                "source_weeks": len(df_source), "fitting_weeks": n,
                "common_observation_window": window_audit,
                "numba_compiled_likelihood": True, "run_signature": signature,
                "validation_type": "retrospective_temporal_holdout_with_as_of_week_sequence_features; not a prospective forecast",
                "future_sequence_information_used_in_covariates": False,
                "prospective_forecast_claim_permitted": False,
                "sequence_feature_definition": "project-specific pairwise dominant-site divergence; exploratory global human H3N2 background feature, not classical p-epitope and not validated immune escape",
                "outcome_definition": "ECDC German primary-care sentinel influenza A(H3) detections and RSV detections; H3 is not N2-confirmed H3N2",
                "note": "All candidates in this AIC table are fitted to the same common observation window. Temporal holdout is retrospective conditional validation, not a prospective forecast."},
               ROOT / "results/tables/fit_run_metadata.json")

    if not args.no_holdout:
        print("\nTEMPORAL HOLDOUT FIT: fitting only the first training block.", flush=True)
        train_results = fit_all(cov, data, fixed_rates=fixed, fit_mask=train_mask, seeds=seeds,
                                popsize=popsize, maxiter=maxiter, substeps=substeps,
                                models_to_fit=models_to_fit, progress_prefix="train",
                                checkpoint_dir=checkpoint_dir, run_signature=signature)
        holdout_mask = ~train_mask
        holdout_rows = []
        for name, r in train_results.items():
            holdout_rows.append({"model": name, "train_logLik": r["loglik"],
                                 "holdout_logLik": score_model(r, cov, data, holdout_mask, fixed, substeps),
                                 "train_n_parameters": r["n_parameters"]})
        pd.DataFrame(holdout_rows).to_csv(ROOT / "results/tables/holdout_scores.csv", index=False)

    best_name = str(aic.iloc[0].model)
    best = full_results[best_name]
    pf, pr, _, _ = model.expected_positive_probability(best["theta"], cov, n, fixed, substeps)

    residuals = []
    for suffix, p in [("f", pf), ("r", pr)]:
        nobs = data[f"tests_{suffix}"]; yobs = data[f"pos_{suffix}"]
        mu = nobs * p
        for i in range(n):
            if np.isfinite(nobs[i]) and nobs[i] > 0 and np.isfinite(yobs[i]):
                concentration = best["theta"][f"k_{suffix}"]
                variance = nobs[i]*p[i]*(1-p[i])*(nobs[i]+concentration)/(1+concentration)
                resid = (yobs[i]-mu[i])/np.sqrt(max(variance, 1e-9))
                residuals.append({"week_start": df.week_start.iloc[i], "pathogen": suffix, "pearson_residual": resid})
    pd.DataFrame(residuals).to_csv(ROOT / "results/tables/pearson_residuals.csv", index=False)
    elapsed = time.perf_counter() - started
    print(f"\nScript 06 finished in {elapsed/60:.1f} minutes.", flush=True)
    print(f"Best full-data AIC model: {best_name}; outputs saved under results/.", flush=True)

if __name__ == "__main__":
    main()
