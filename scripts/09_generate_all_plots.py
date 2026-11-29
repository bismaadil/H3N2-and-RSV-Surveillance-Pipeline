"""Create publication-style figures from the current run's observed data/results only."""
from __future__ import annotations
import os

import argparse
import json
import sys
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import betabinom, chi2

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))

from h3n2_rsv import model
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.utils import write_json


def lagged_correlations(x: np.ndarray, y: np.ndarray, max_lag: int = 12) -> list[dict]:
    """Pairwise-complete descriptive correlation; positive lag means y follows x."""
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            xa, ya = x[-lag:], y[:lag]
        elif lag > 0:
            xa, ya = x[:-lag], y[lag:]
        else:
            xa, ya = x, y
        valid = np.isfinite(xa) & np.isfinite(ya)
        if valid.sum() < 3 or np.std(xa[valid]) == 0 or np.std(ya[valid]) == 0:
            corr = np.nan
        else:
            corr = float(np.corrcoef(xa[valid], ya[valid])[0, 1])
        rows.append({"lag_weeks_rsv_after_h3": lag, "correlation": corr,
                     "n_weeks": int(valid.sum())})
    return rows


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required output is missing: {path}. Run upstream stages first.")
    return path


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d9dee7", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def beta_binomial_interval(tests: np.ndarray, probability: np.ndarray, concentration: float,
                           level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic predictive-count quantiles; uses no random/simulated observations."""
    tests = np.asarray(tests, dtype=float)
    probability = np.asarray(probability, dtype=float)
    lower = np.full(tests.shape, np.nan)
    upper = np.full(tests.shape, np.nan)
    valid = np.isfinite(tests) & (tests >= 0) & np.isfinite(probability)
    if not np.any(valid):
        return lower, upper
    n = tests[valid].astype(int)
    p = np.clip(probability[valid], 1e-10, 1 - 1e-10)
    alpha = p * float(concentration)
    beta = (1 - p) * float(concentration)
    tail = (1 - level) / 2
    lower[valid] = betabinom.ppf(tail, n, alpha, beta)
    upper[valid] = betabinom.ppf(1 - tail, n, alpha, beta)
    return lower, upper


def generate(data_root: Path, output_root: Path | None = None) -> list[str]:
    """Read actual data/results at data_root and write figures under output_root."""
    data_root = data_root.resolve()
    output_root = (output_root or data_root).resolve()
    cfg = load_config(data_root / "config.yaml")
    cfg["_root"] = str(data_root)
    master_path = require_file(data_root / "data/processed/master_weekly.csv")
    antigenic_path = require_file(data_root / "data/processed/antigenic_weekly.csv")
    aic_path = require_file(data_root / "results/tables/aic_table.csv")
    fit_path = require_file(data_root / "results/tables/fit_results.json")
    fit_meta_path = require_file(data_root / "results/tables/fit_run_metadata.json")
    sensitivity_path = require_file(data_root / "results/tables/fixed_rate_sensitivity.csv")
    profile_path = require_file(data_root / "results/tables/profile_likelihoods.csv")
    m1_multistart_path = require_file(data_root / "results/tables/m1_additional_multistart.csv")
    m1_multistart_meta_path = require_file(data_root / "results/tables/m1_additional_multistart.json")

    master = pd.read_csv(master_path, parse_dates=["week_start"])
    aic = pd.read_csv(aic_path).dropna(subset=["model", "AIC"]).sort_values("AIC").reset_index(drop=True)
    sensitivity = pd.read_csv(sensitivity_path).dropna(subset=["variant", "AIC"]).copy()
    fits = json.loads(fit_path.read_text(encoding="utf-8"))
    fit_meta = json.loads(fit_meta_path.read_text(encoding="utf-8"))
    if aic.empty or not fits or sensitivity.empty:
        raise ValueError("Saved AIC, fit, or sensitivity results are empty; empirical figures cannot be made.")

    # Hard provenance gate: reject outputs from mixed or stale analysis runs.
    aic_models = set(aic["model"].astype(str))
    fit_models = set(map(str, fits))
    meta_models = set(map(str, fit_meta.get("candidate_models", [])))
    if aic_models != fit_models:
        raise ValueError(f"AIC/fit model mismatch: AIC={sorted(aic_models)}, fits={sorted(fit_models)}")
    if meta_models and meta_models != fit_models:
        raise ValueError(f"Run metadata/fit model mismatch: metadata={sorted(meta_models)}, fits={sorted(fit_models)}")
    if not fit_meta.get("run_signature"):
        raise ValueError("Fit metadata has no run_signature; stale/untraceable outputs cannot be plotted.")
    m1_multistart = pd.read_csv(m1_multistart_path)
    m1_multistart_meta = json.loads(m1_multistart_meta_path.read_text(encoding="utf-8"))
    if m1_multistart_meta.get("fit_run_signature") != fit_meta.get("run_signature"):
        raise ValueError("Supplemental M1 starts do not match the saved full-fit run signature.")
    if len(m1_multistart) != 3 or not m1_multistart.optimizer_success.astype(bool).all():
        raise ValueError("The three supplemental M1 starts must all be present and converged before Figure 10 is generated.")
    if bool(m1_multistart_meta.get("best_additional_beats_primary", False)):
        raise ValueError("A supplemental M1 start beat the primary solution; rerun Script 06 and all dependent analyses before plotting.")
    for row in aic.itertuples(index=False):
        fit = fits[str(row.model)]
        expected_aic = float(model.aic(float(fit["loglik"]), int(fit["n_parameters"])))
        if abs(float(row.AIC) - expected_aic) > 1e-5 or abs(float(row.logLik) - float(fit["loglik"])) > 1e-6:
            raise ValueError(f"AIC table does not match saved fit result for {row.model}.")
        if int(fit["n_parameters"]) != len(model.MODELS[str(row.model)]):
            raise ValueError(f"Parameter-count mismatch for model {row.model}.")

    audit_path = data_root / "data/processed/antigenic_coverage_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError("Antigenic coverage audit is required for plot provenance.")
    antigenic_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    esm_computed = bool(antigenic_audit.get("esm_computed", False))
    reference_numbering_verified = bool(antigenic_audit.get("reference_numbering_verified", False))
    if not reference_numbering_verified and fit_models.intersection({"M3_sequence_novelty", "M3_esm2", "M4_combined"}):
        raise ValueError("Sequence/ESM model was fitted although HA1 reference numbering is not manually verified.")
    if bool(fit_meta.get("sequence_reference_numbering_verified", False)) != reference_numbering_verified:
        raise ValueError("Fit metadata and antigenic reference-numbering audit disagree.")
    if not esm_computed:
        forbidden = {"M3_esm2", "M4_combined"}.intersection(fit_models)
        if forbidden:
            raise ValueError(f"ESM was not computed but ESM-dependent models are present: {sorted(forbidden)}")
        antigenic_frame = pd.read_csv(antigenic_path)
        if "esm_embedding_novelty" in antigenic_frame.columns:
            if pd.to_numeric(antigenic_frame["esm_embedding_novelty"], errors="coerce").notna().any():
                raise ValueError("ESM audit says not computed, but ESM feature column contains values.")

    sensitivity_meta_path = data_root / "results/tables/sensitivity_validation.json"
    sensitivity_meta = json.loads(require_file(sensitivity_meta_path).read_text(encoding="utf-8"))
    if sensitivity_meta.get("fit_run_signature") != fit_meta.get("run_signature"):
        raise ValueError("Sensitivity analysis run_signature does not match the saved full fit.")
    if (not sensitivity_meta.get("baseline_reproduced", False)
            or sensitivity_meta.get("quick_smoke", False)
            or not sensitivity_meta.get("all_scenarios_converged", False)):
        raise ValueError("Sensitivity output is not inferential, does not reproduce the fitted baseline, or contains unconverged scenarios.")
    if sensitivity_meta.get("model") not in fit_models:
        raise ValueError("Sensitivity model does not match a fitted candidate model.")
    sensitivity_model = str(sensitivity_meta["model"])
    expected_sensitivity_aic = float(model.aic(fits[sensitivity_model]["loglik"], fits[sensitivity_model]["n_parameters"]))
    if abs(float(sensitivity_meta.get("main_fit_aic", float("inf"))) - expected_sensitivity_aic) > 0.05:
        raise ValueError("Sensitivity validation baseline does not match the saved main-fit model AIC.")

    best_name = str(aic.iloc[0]["model"])
    if best_name not in fits:
        raise ValueError(f"Best AIC model {best_name!r} is not present in fit_results.json.")

    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    fit_window = fit_meta["common_observation_window"]
    expected_rows = int(fit_window["fit_rows"])
    if "fit_start" in fit_window and "fit_end" in fit_window:
        fit_df = master[(master.week_start >= pd.Timestamp(fit_window["fit_start"])) &
                        (master.week_start <= pd.Timestamp(fit_window["fit_end"]))].copy().reset_index(drop=True)
    elif expected_rows == len(master):
        # When no antigenic covariate is eligible, Script 06 intentionally fits
        # the complete source period; the current release stores row counts only.
        fit_df = master.copy().reset_index(drop=True)
    else:
        raise ValueError("The saved fitting window is trimmed but has no explicit date bounds.")
    if len(fit_df) != expected_rows or len(fit_df) != len(data["tests_f"]):
        raise ValueError("Plot data window does not match the saved fit window.")
    predictions = model.expected_positive_probability(fits[best_name]["theta"], cov, len(fit_df), fixed, substeps)
    p_f, p_r = np.asarray(predictions[0]), np.asarray(predictions[1])
    profile = pd.read_csv(profile_path).dropna(subset=["parameter", "value", "delta_logLik"])
    if profile.empty:
        raise ValueError("Saved profile-likelihood table is empty; Figure 8 cannot be generated.")
    if "optimizer_success" not in profile.columns or not profile.optimizer_success.astype(bool).all():
        raise ValueError("Some profile-likelihood nuisance fits did not converge. Resolve them before producing inferential profile figures.")
    profile_validation_path = data_root / "results/tables/profile_validation.json"
    profile_validation = json.loads(require_file(profile_validation_path).read_text(encoding="utf-8"))
    if profile_validation.get("fit_run_signature") != fit_meta.get("run_signature"):
        raise ValueError("Profile-likelihood diagnostics run_signature does not match the saved full fit.")
    if profile_validation.get("profile_exceeds_saved_full_fit", False):
        raise ValueError("A profile point exceeds the saved joint-fit likelihood. Refit the main model before drawing confidence conclusions.")
    if profile_validation.get("model") not in fit_models:
        raise ValueError("Profile-likelihood model does not match the saved model candidates.")

    fig_dir = output_root / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold",
                         "axes.labelcolor": "#263445", "text.color": "#263445",
                         "figure.facecolor": "white", "axes.facecolor": "white"})

    # Figure 1: actual weekly detections and model fitted means.
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, suffix, probability, label, color in [
        (axes[0], "f", p_f, "Influenza A(H3) detections (total influenza-test denominator)", "#c84630"),
        (axes[1], "r", p_r, "RSV detections (RSV-test denominator)", "#31688e"),
    ]:
        tests, observed = data[f"tests_{suffix}"], data[f"pos_{suffix}"]
        ax.plot(fit_df.week_start, tests * probability, color=color, lw=2.0,
                label=f"Fitted mean — {best_name}")
        ax.scatter(fit_df.week_start, observed, s=17, color="#202c39", alpha=0.62,
                   label="Observed detections", zorder=3)
        ax.set_ylabel(label)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        style_axes(ax)
    axes[-1].set_xlabel("Week starting")
    fig.suptitle("German primary-care sentinel detections (A(H3), not N2-confirmed H3N2)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig1_Epidemic_Fit.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 7: actual observed data/fitted means with deterministic predictive quantiles.
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, suffix, probability, label in [
        (axes[0], "f", p_f, "Influenza A(H3) detections (total influenza-test denominator)"),
        (axes[1], "r", p_r, "RSV detections (RSV-test denominator)"),
    ]:
        tests, observed = data[f"tests_{suffix}"], data[f"pos_{suffix}"]
        lower, upper = beta_binomial_interval(tests, probability, fits[best_name]["theta"][f"k_{suffix}"])
        ax.fill_between(fit_df.week_start, lower, upper, alpha=0.2, color="#e07a5f",
                        label="95% model-based predictive interval")
        ax.plot(fit_df.week_start, tests * probability, color="#c84630", lw=1.8,
                label=f"Fitted mean — {best_name}")
        ax.scatter(fit_df.week_start, observed, s=15, color="#202c39", alpha=0.65,
                   label="Observed detections", zorder=3)
        ax.set_ylabel(label)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        style_axes(ax)
    axes[-1].set_xlabel("Week starting")
    fig.suptitle("Model fit: sentinel detections with analytical predictive intervals\nA(H3) is not N2-confirmed; influenza denominator is total influenza tests", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig7_Model_Fit.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: legacy-like two-panel comparison, but all AIC/weights derive from saved fits.
    aic["delta_AIC_recalculated"] = aic["AIC"] - aic["AIC"].min()
    relative_likelihood = np.exp(-0.5 * aic["delta_AIC_recalculated"].to_numpy(float))
    aic["akaike_weight"] = relative_likelihood / relative_likelihood.sum()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(aic))
    colors = ["#2a9d8f" if name == best_name else "#8193a8" for name in aic.model]
    axes[0].barh(y, aic.AIC, color=colors, edgecolor="white", linewidth=0.7)
    axes[0].set_yticks(y, aic.model)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("AIC from fitted model table")
    axes[0].set_title("Akaike information criterion")
    axes[0].set_xlim(right=float(aic.AIC.max()) * 1.08)
    for yi, val in zip(y, aic.AIC):
        axes[0].text(val, yi, f"  {val:.1f}", va="center", fontsize=8)
    style_axes(axes[0])
    axes[1].barh(y, aic.akaike_weight, color=colors, edgecolor="white", linewidth=0.7)
    axes[1].set_yticks(y, aic.model)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Akaike weight (calculated from saved AIC)")
    axes[1].set_title("Relative model support")
    axes[1].set_xlim(right=max(float(aic.akaike_weight.max()) * 1.12, 0.01))
    for yi, val in zip(y, aic.akaike_weight):
        axes[1].text(val, yi, f"  {val:.3f}", va="center", fontsize=8)
    style_axes(axes[1])
    fig.suptitle("Model selection — fitted project results", fontsize=15, y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig2_Model_Selection.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: a true heatmap of observed sensitivity outcomes: one measured ΔAIC per scenario.
    if "delta_AIC_vs_fitted_main_baseline" not in sensitivity.columns:
        raise ValueError("Sensitivity table lacks delta_AIC_vs_fitted_main_baseline. Re-run corrected scripts/08_sensitivity_analysis.py.")
    sensitivity["delta_AIC_recalculated"] = pd.to_numeric(sensitivity["delta_AIC_vs_fitted_main_baseline"], errors="coerce")
    sensitivity = sensitivity.sort_values("delta_AIC_recalculated").reset_index(drop=True)
    matrix = sensitivity["delta_AIC_recalculated"].to_numpy(float)[:, None]
    fig_height = max(4.2, 0.55 * len(sensitivity) + 1.7)
    fig, ax = plt.subplots(figsize=(7.5, fig_height))
    finite_delta = matrix[np.isfinite(matrix)]
    extent = max(abs(float(finite_delta.min())), abs(float(finite_delta.max()))) if finite_delta.size else 1.0
    extent = extent if extent > 0 else 1.0
    from matplotlib.colors import TwoSlopeNorm
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r",
                      norm=TwoSlopeNorm(vmin=-extent, vcenter=0.0, vmax=extent))
    ax.set_yticks(np.arange(len(sensitivity)), sensitivity.variant)
    ax.set_xticks([0], ["ΔAIC vs fitted main-model baseline"])
    ax.set_title("Fixed-rate sensitivity — refitted scenarios")
    ax.tick_params(axis="y", length=0)
    for i, value in enumerate(matrix[:, 0]):
        ax.text(0, i, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > extent * 0.58 else "#263445", fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.08, pad=0.08)
    colorbar.set_label("ΔAIC vs baseline (negative = improved fit; positive = worse fit)")
    ax.text(0.0, -0.12,
            "One saved AIC outcome is available per scenario; no unmeasured response cells are filled.",
            transform=ax.transAxes, fontsize=8, color="#536273", va="top")
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig3_Sensitivity_Heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: phase-space trajectory from the best model's fitted probabilities.
    valid = np.isfinite(p_f) & np.isfinite(p_r)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    points = ax.scatter(p_f[valid], p_r[valid], c=np.arange(len(p_f))[valid], cmap="viridis",
                        s=34, edgecolor="white", linewidth=0.35, zorder=3)
    ax.plot(p_f[valid], p_r[valid], color="#667085", alpha=0.58, lw=1.1, zorder=2)
    indices = np.flatnonzero(valid)
    if len(indices) > 1:
        step = max(1, len(indices) // 12)
        for i in indices[::step][:-1]:
            ax.annotate("", xy=(p_f[i + 1], p_r[i + 1]), xytext=(p_f[i], p_r[i]),
                        arrowprops={"arrowstyle": "->", "color": "#667085", "lw": 0.8, "alpha": 0.7})
    ax.set_xlabel("Fitted H3 positivity probability")
    ax.set_ylabel("Fitted RSV positivity probability")
    ax.set_title(f"H3–RSV phase-space trajectory — {best_name}\nModel-fitted weekly values; descriptive view")
    cbar = fig.colorbar(points, ax=ax)
    cbar.set_label("Week index in fit window")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#d9dee7", linewidth=0.7, alpha=0.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig4_Phase_Space.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: observed weekly positivity; descriptive association only.
    pos_f, tests_f = master.pos_f.to_numpy(float), master.tests_f.to_numpy(float)
    pos_r, tests_r = master.pos_r.to_numpy(float), master.tests_r.to_numpy(float)
    # This is a detection-share proxy among all influenza tests, not H3-specific positivity.
    flu = np.divide(pos_f, tests_f, out=np.full(len(master), np.nan), where=np.isfinite(tests_f) & (tests_f > 0))
    rsv = np.divide(pos_r, tests_r, out=np.full(len(master), np.nan), where=np.isfinite(tests_r) & (tests_r > 0))
    lag_table = pd.DataFrame(lagged_correlations(flu, rsv, max_lag=12))
    (output_root / "results/tables").mkdir(parents=True, exist_ok=True)
    lag_table.to_csv(output_root / "results/tables/descriptive_cross_correlation.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(lag_table.lag_weeks_rsv_after_h3, lag_table.correlation, marker="o",
            color="#6a4c93", lw=2, markersize=5)
    ax.axhline(0, color="#263445", lw=0.8)
    ax.axvline(0, color="#263445", lw=0.8, alpha=0.45)
    ax.set_xlabel("Lag in weeks (positive = RSV follows H3)")
    ax.set_ylabel("Pearson correlation of detection-share proxies")
    ax.set_title("Descriptive cross-correlation\nA(H3) / all influenza tests vs RSV positivity; unadjusted, not causal")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig5_Descriptive_Cross_Correlation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: preserve the actual antigenic feature time series as a separate figure.
    antigenic = pd.read_csv(antigenic_path, parse_dates=["week_start"])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(antigenic.week_start, antigenic.pairwise_dominant_site_divergence, label="Pairwise dominant-site divergence", color="#2a9d8f", lw=1.8)
    esm_source = antigenic.get("esm_embedding_novelty", pd.Series(np.nan, index=antigenic.index))
    esm = pd.to_numeric(esm_source, errors="coerce")
    if esm.notna().any():
        ax.plot(antigenic.week_start, esm, label="ESM-2 representation novelty (exploratory)", color="#7b2cbf", lw=1.7)
    else:
        ax.text(0.02, 0.95, "ESM-2 not computed in this run", transform=ax.transAxes,
                va="top", color="#7b2cbf")
    ax.set_ylabel("Project-specific sequence feature (unitless mismatch / distance)")
    verification_note = ("Reference numbering verified" if reference_numbering_verified
                         else "PROVISIONAL: HA1 reference numbering not yet signed off; not used in fitted models")
    ax.set_title("Exploratory human H3N2 HA1 sequence-derived feature\nNot classical p-epitope, antibody escape or an HI-assay measurement")
    ax.text(0.02, 0.03, verification_note, transform=ax.transAxes, fontsize=8,
            color="#9b2226" if not reference_numbering_verified else "#2a9d8f", va="bottom")
    ax.set_xlabel("Week starting")
    ax.legend(loc="best", frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig6_Antigenic_Features.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 8: profile curves from actual saved profile-likelihood refits.
    groups = list(profile.groupby("parameter", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.2), squeeze=False)
    cutoff = -0.5 * float(chi2.ppf(0.95, df=1))
    for ax, (parameter, rows) in zip(axes[0], groups):
        rows = rows.sort_values("value")
        ax.plot(rows.value, rows.delta_logLik, marker="o", color="#31688e", lw=1.8, ms=4)
        ax.axhline(cutoff, color="#c84630", linestyle="--", lw=1.1,
                   label="95% likelihood-ratio cutoff")
        ax.set_title(str(parameter))
        ax.set_xlabel("Parameter value refitted")
        ax.set_ylabel("Profile log-likelihood difference")
        ax.legend(frameon=False, fontsize=7)
        style_axes(ax)
    fig.suptitle("Profile likelihood from saved parameter refits", fontsize=14, y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig8_Profile_Likelihood.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    outputs = ["Fig1_Epidemic_Fit.png", "Fig2_Model_Selection.png", "Fig3_Sensitivity_Heatmap.png",
               "Fig4_Phase_Space.png", "Fig5_Descriptive_Cross_Correlation.png", "Fig6_Antigenic_Features.png",
               "Fig7_Model_Fit.png", "Fig8_Profile_Likelihood.png"]

    # Optional Figure 9: independent climate-covariate sensitivity, when completed.
    climate_comparison_path = data_root / "results/tables/climate_covariate_comparison.csv"
    if climate_comparison_path.is_file():
        climate_comparison = pd.read_csv(climate_comparison_path).sort_values("AIC").reset_index(drop=True)
        if not climate_comparison.empty and climate_comparison.optimizer_success.astype(bool).all():
            climate_comparison["delta_AIC_recalculated"] = climate_comparison.AIC - climate_comparison.AIC.min()
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            yy = np.arange(len(climate_comparison))
            ax.barh(yy, climate_comparison.delta_AIC_recalculated, color="#52796f", edgecolor="white")
            ax.set_yticks(yy, climate_comparison.variable)
            ax.invert_yaxis()
            ax.set_xlabel("ΔAIC within the M1 climate-covariate comparison")
            ax.set_title("Climate covariate sensitivity — independent M1 refits")
            for y0, val in zip(yy, climate_comparison.delta_AIC_recalculated):
                ax.text(val, y0, f"  {val:.2f}", va="center", fontsize=9)
            ax.text(0.0, -0.18, "Exploratory comparison only; does not establish a causal climate effect.",
                    transform=ax.transAxes, fontsize=8, color="#536273", va="top")
            style_axes(ax)
            fig.tight_layout()
            fig.savefig(fig_dir / "Fig9_Climate_Covariate_Sensitivity.png", dpi=220, bbox_inches="tight")
            plt.close(fig)
            outputs.append("Fig9_Climate_Covariate_Sensitivity.png")
    # Figure 10: show all six independent M1 global starts (three primary + three supplemental).
    # The fourth entry in fit_results.seed_logliks, when present, is a nested warm start,
    # so only the first three independent DE seeds are used here.
    primary_m1 = fits["M1_climate"]
    primary_seed_values = list(primary_m1.get("seed_logliks", []))[:3]
    if len(primary_seed_values) != 3:
        raise ValueError("Primary M1 fit must contain exactly three independent global-start likelihoods.")
    primary_seed_ids = [100, 101, 102]
    seed_ids = primary_seed_ids + m1_multistart["seed"].astype(int).tolist()
    seed_ll = [float(x) for x in primary_seed_values] + m1_multistart["logLik"].astype(float).tolist()
    is_selected = np.isclose(seed_ll, float(primary_m1["loglik"]), rtol=0.0, atol=1e-5)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    bar_floor = -875.0
    heights = np.asarray(seed_ll, dtype=float) - bar_floor
    bars = ax.bar([str(x) for x in seed_ids], heights, bottom=bar_floor,
                  color=["#2a9d8f" if selected else "#8193a8" for selected in is_selected],
                  edgecolor="white", linewidth=0.8)
    ax.axhline(float(primary_m1["loglik"]), color="#c84630", linestyle="--", lw=1.2,
               label=f"Selected primary solution ({float(primary_m1['loglik']):.2f})")
    for bar, value in zip(bars, seed_ll):
        ax.text(bar.get_x() + bar.get_width()/2, value + 2.2, f"{value:.2f}",
                ha="center", va="bottom", fontsize=8, rotation=0)
    ax.set_ylim(-882, -735)
    ax.set_xlabel("Independent global differential-evolution seed")
    ax.set_ylabel("Locally refined log-likelihood (higher is better)")
    ax.set_title("M1 optimisation stability: six independent global starts")
    ax.text(0.015, 0.98,
            "One of six starts reached the selected high-likelihood mode; five converged to a lower mode.\n"
            "The best observed solution is not proof of a global optimum.",
            transform=ax.transAxes, fontsize=8, color="#536273", va="top",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d9dee7", "alpha": 0.95})
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "Fig10_M1_Multistart_Stability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    outputs.append("Fig10_M1_Multistart_Stability.png")

    # Figure 11: optional chronological ML baseline. This remains separate from mechanistic AIC.
    ml_summary_path = data_root / "results/ml_baseline/ml_baseline_summary.json"
    ml_predictions_path = data_root / "results/ml_baseline/ml_baseline_predictions.csv"
    ml_summary = None
    if ml_summary_path.is_file() and ml_predictions_path.is_file():
        ml_summary = json.loads(ml_summary_path.read_text(encoding="utf-8"))
        ml_predictions = pd.read_csv(ml_predictions_path, parse_dates=["week_start"])
        required_ml = {"week_start", "target", "model", "observed", "prediction", "split"}
        if not required_ml.issubset(ml_predictions.columns):
            raise ValueError(f"ML prediction file is missing columns: {sorted(required_ml - set(ml_predictions.columns))}")
        if not ml_summary.get("random_train_test_split") is False:
            raise ValueError("ML summary does not document chronological evaluation.")
        if ml_summary.get("causal_interpretation") is not False:
            raise ValueError("ML summary must explicitly disclaim causal interpretation.")
        targets = list(ml_predictions["target"].dropna().unique())
        if targets:
            fig, axes = plt.subplots(len(targets), 1, figsize=(10.0, 3.4 * len(targets)), squeeze=False)
            for ax, target_name in zip(axes[:, 0], targets):
                part = ml_predictions[ml_predictions.target == target_name].sort_values("week_start")
                observed = part[part.model == "mean"].drop_duplicates("week_start")
                ax.plot(observed.week_start, observed.observed, label="Observed", linewidth=2.0)
                for model_name in ["mean", "ridge", "random_forest"]:
                    model_part = part[part.model == model_name].sort_values("week_start")
                    if not model_part.empty:
                        ax.plot(model_part.week_start, model_part.prediction,
                                label=model_name.replace("_", " "), linewidth=1.3, alpha=0.9)
                ax.set_title(str(target_name).replace("_", " "))
                ax.set_ylabel("Detection-share proxy")
                ax.legend(frameon=False, ncol=4, fontsize=8)
                style_axes(ax)
            axes[-1, 0].set_xlabel("Chronological holdout week")
            fig.suptitle("Exploratory ML baseline: rolling one-week-ahead holdout", fontsize=13)
            fig.tight_layout()
            fig.savefig(fig_dir / "Fig11_ML_Baseline.png", dpi=220, bbox_inches="tight")
            plt.close(fig)
            outputs.append("Fig11_ML_Baseline.png")

    climate_comparison_summary = None
    if climate_comparison_path.is_file():
        climate_comparison_summary = [
            {"variable": str(row.variable), "source_parameter": str(row.source_parameter),
             "AIC": float(row.AIC), "delta_AIC_vs_best_climate": float(row.delta_AIC_vs_best_climate),
             "optimizer_success": bool(row.optimizer_success),
             "n_converged_starts": (int(row.n_converged_starts) if pd.notna(row.n_converged_starts) else None),
             "n_starts": (int(row.n_starts) if pd.notna(row.n_starts) else None)}
            for row in pd.read_csv(climate_comparison_path).itertuples(index=False)
        ]
    write_json({
        "plot_source": "observed project inputs and saved model/sensitivity outputs only",
        "synthetic_data_used": False,
        "fixed_result_arrays_used": False,
        "figure_files": outputs,
        "selected_model": best_name,
        "fit_run_signature": fit_meta.get("run_signature"),
        "fit_weeks": len(fit_df),
        "aic_source": str(aic_path),
        "sensitivity_source": str(sensitivity_path),
        "sensitivity_heatmap_note": "One measured ΔAIC outcome per saved scenario; no unmeasured values imputed.",
        "model_fit_interval_method": "Deterministic Beta-Binomial predictive quantiles; no random draws.",
        "profile_likelihood_source": str(profile_path),
        "esm_computed": bool(esm_computed),
        "reference_numbering_verified": bool(reference_numbering_verified),
        "sequence_feature_definition": "country-pair-stratified pairwise dominant-site mismatch between trailing and prior human H3N2 HA1 pools; not classical p-epitope and not antibody escape",
        "outcome_definition": "German ECDC primary-care sentinel influenza A(H3) detections (not N2-confirmed H3N2) and RSV detections",
        "future_sequence_information_used_in_sequence_feature": False,
        "holdout_interpretation": "retrospective conditional temporal holdout; not a prospective forecast",
        "cross_correlation_interpretation": "descriptive only; unadjusted for seasonality; A(H3) denominator is total influenza tests; not causal",
        "sensitivity_validation": sensitivity_meta,
        "profile_validation": profile_validation,
        "climate_covariate_comparison": climate_comparison_summary,
        "ml_baseline": ml_summary,
        "ml_baseline_interpretation": "Exploratory chronological rolling one-step-ahead benchmark; kept separate from mechanistic AIC and not causal.",
        "m1_multistart_stability": {"independent_global_starts": 6,
                                     "primary_seed_logliks": primary_seed_values,
                                     "supplemental_seed_logliks": seed_ll[3:],
                                     "best_mode_found_by_one_of_six": int(np.sum(is_selected)) == 1,
                                     "fit_run_signature": m1_multistart_meta.get("fit_run_signature")},
        "source_sha256": {
            str(path.relative_to(data_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [master_path, antigenic_path, aic_path, fit_path, fit_meta_path,
                         sensitivity_path, sensitivity_meta_path, profile_path, profile_validation_path, audit_path,
                         m1_multistart_path, m1_multistart_meta_path]
            + ([climate_comparison_path] if climate_comparison_path.is_file() else [])
            + ([ml_summary_path, ml_predictions_path] if ml_summary_path.is_file() and ml_predictions_path.is_file() else [])
        },
        "consistency_checks": {"aic_matches_fit_results": True, "fit_models_match_metadata": True,
                               "esm_model_claim_matches_actual_audit": True, "sensitivity_baseline_reproduced": True,
                               "profile_fit_does_not_exceed_joint_fit": True,
                               "ml_baseline_is_separate_exploratory_analysis": ml_summary is not None},
    }, output_root / "results/tables/plot_provenance.json")
    # Remove only the two obsolete filenames emitted by the previous empirical plotter.
    # The canonical legacy-style replacements are Fig3_Sensitivity_Heatmap and Fig4_Phase_Space;
    # the antigenic time series now has the non-conflicting Fig6 name.
    for obsolete_name in ("Fig3_Fixed_Rate_Sensitivity.png", "Fig4_Antigenic_Features.png",
                          "Fig5_Interference_Lag_Dynamics.png", "Fig_model_fit.png", "Fig_profile_likelihood.png"):
        obsolete = fig_dir / obsolete_name
        if obsolete.is_file():
            obsolete.unlink()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT,
                        help="Project or published output-bundle directory containing data/ and results/ (default: project root).")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Project directory where results/figures and plot provenance are written (default: --data-root).")
    args = parser.parse_args()
    outputs = generate(args.data_root, args.output_root)
    final_root = (args.output_root or args.data_root).resolve()
    print(f"Generated {len(outputs)} data-derived figures under {final_root / 'results/figures'}.")


if __name__ == "__main__":
    main()
