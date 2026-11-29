
"""Profile M2 interference parameters from the improved joint refinement."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path.cwd()
sys.path.insert(0, str(CODE_ROOT / "src"))

from h3n2_rsv import model
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.inference import fit_model

MODEL_NAME = "M2_interference"
PARAMETERS = ["phi_rf", "phi_fr"]
GRID_POINTS = 21
MAXITER = 3000
LR_CUTOFF = -1.920729410347062

REFINED_FIT_PATH = ROOT / "results/tables/m2_joint_refinement_from_profile.json"
METADATA_PATH = ROOT / "results/tables/fit_run_metadata.json"
OUTPUT_DIR = ROOT / "results/tables"
CHECKPOINT_DIR = ROOT / "results/checkpoints/profiles_refined"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=float),
        encoding="utf-8",
    )
    temporary.replace(path)


def fit_profile_point(cov, data, fixed_rates, substeps, start,
                      parameter, value, label):
    fixed_values = {parameter: float(value)}
    fit = fit_model(
        MODEL_NAME, cov, data,
        fixed_rates=fixed_rates, x0=start, fixed_vals=fixed_values,
        popsize=4, maxiter=MAXITER, substeps=substeps,
        use_global=False, progress_label=label,
    )

    if not fit.get("optimizer_success", False):
        retry = fit_model(
            MODEL_NAME, cov, data,
            fixed_rates=fixed_rates, x0=fit["theta"],
            fixed_vals=fixed_values, popsize=4,
            maxiter=MAXITER * 2, substeps=substeps,
            use_global=False, progress_label=label + "/retry",
        )
        if retry["loglik"] >= fit["loglik"]:
            retry["retry_attempted"] = True
            retry["first_attempt_loglik"] = float(fit["loglik"])
            fit = retry
        else:
            fit["retry_attempted"] = True
            fit["retry_loglik"] = float(retry["loglik"])
            fit["retry_success"] = bool(
                retry.get("optimizer_success", False)
            )
    return fit


def profile_interval(group, profile_valid):
    if not profile_valid:
        return {
            "lower": None, "upper": None,
            "status": "invalid_profile_requires_investigation",
            "cutoff_delta_logLik": LR_CUTOFF,
            "grid_points": int(len(group)),
        }

    group = group.sort_values("value")
    x = group["value"].to_numpy(float)
    y = group["delta_logLik"].to_numpy(float)
    inside = y >= LR_CUTOFF

    if not inside.any():
        return {
            "lower": None, "upper": None,
            "status": "profile_never_enters_95pct_region",
            "cutoff_delta_logLik": LR_CUTOFF,
            "grid_points": int(len(group)),
        }

    indices = np.flatnonzero(inside)
    low_index, high_index = int(indices[0]), int(indices[-1])
    lower, upper = float(x[low_index]), float(x[high_index])
    lower_truncated = low_index == 0 and inside[0]
    upper_truncated = high_index == len(x) - 1 and inside[-1]

    if low_index > 0 and y[low_index - 1] < LR_CUTOFF < y[low_index]:
        lower = float(
            x[low_index - 1]
            + (LR_CUTOFF - y[low_index - 1])
            * (x[low_index] - x[low_index - 1])
            / (y[low_index] - y[low_index - 1])
        )

    if high_index < len(x) - 1 and y[high_index] >= LR_CUTOFF > y[high_index + 1]:
        upper = float(
            x[high_index]
            + (LR_CUTOFF - y[high_index])
            * (x[high_index + 1] - x[high_index])
            / (y[high_index + 1] - y[high_index])
        )

    status = "grid_interpolated_95pct_profile_interval"
    if lower_truncated or upper_truncated:
        status = "one_or_both_limits_truncated_at_parameter_bound"

    return {
        "lower": lower, "upper": upper, "status": status,
        "lower_truncated": bool(lower_truncated),
        "upper_truncated": bool(upper_truncated),
        "cutoff_delta_logLik": LR_CUTOFF,
        "grid_points": int(len(group)),
    }


def main():
    if not REFINED_FIT_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("The refined fit and original metadata are required.")

    refined_payload = json.loads(REFINED_FIT_PATH.read_text())
    metadata = json.loads(METADATA_PATH.read_text())
    fit = refined_payload["fit"]
    theta_hat = fit["theta"]
    baseline_loglik = float(fit["loglik"])

    if not fit.get("optimizer_success", False):
        raise ValueError("Improved joint fit is not marked successful.")
    if refined_payload["fit_run_signature"] != metadata["run_signature"]:
        raise ValueError("Fit and metadata signatures differ.")
    if MODEL_NAME not in model.MODELS:
        raise ValueError(f"{MODEL_NAME} is not defined.")
    if any(p not in model.MODELS[MODEL_NAME] for p in PARAMETERS):
        raise ValueError("A requested profile parameter is not free in M2.")

    cfg = load_config()
    df = pd.read_csv(
        ROOT / "data/processed/master_weekly.csv",
        parse_dates=["week_start"],
    )
    cov, data, stats, fixed_rates, substeps = prepare_for_diagnostics(df, cfg)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fit_hash = hashlib.sha256(REFINED_FIT_PATH.read_bytes()).hexdigest()
    signature_payload = {
        "model": MODEL_NAME, "parameters": PARAMETERS,
        "grid_points": GRID_POINTS, "maxiter": MAXITER,
        "baseline_loglik": baseline_loglik,
        "refined_fit_hash": fit_hash,
        "fit_run_signature": refined_payload["fit_run_signature"],
        "script_hash": script_hash,
    }
    profile_signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode()
    ).hexdigest()

    print("Model:", MODEL_NAME)
    print("Joint baseline logLik:", baseline_loglik)
    print("Starting phi_rf:", theta_hat["phi_rf"])
    print("Starting phi_fr:", theta_hat["phi_fr"])
    print("Grid points per parameter:", GRID_POINTS)
    print("Maximum iterations per point:", MAXITER)

    all_rows = []

    for parameter in PARAMETERS:
        lower_bound, upper_bound, _ = model.PARAMS[parameter]
        center = float(theta_hat[parameter])

        if not lower_bound <= center <= upper_bound:
            raise ValueError(f"{parameter} joint estimate is outside its bounds.")

        grid = np.unique(np.round(np.concatenate([
            np.linspace(lower_bound, upper_bound, GRID_POINTS), [center]
        ]), 12))

        if not (
            np.isclose(grid[0], lower_bound)
            and np.isclose(grid[-1], upper_bound)
            and np.any(np.isclose(grid, center, atol=1e-10))
        ):
            raise ValueError(f"{parameter} grid does not include required values.")

        center_index = int(np.argmin(np.abs(grid - center)))
        order = (
            [center_index]
            + list(range(center_index - 1, -1, -1))
            + list(range(center_index + 1, len(grid)))
        )
        warm = dict(theta_hat)
        parameter_fits = {}
        print(f"\nStarting profile for {parameter}")

        for ordinal, index in enumerate(order, start=1):
            value = float(grid[index])
            checkpoint_path = CHECKPOINT_DIR / (
                f"{MODEL_NAME}_{parameter}_{index:03d}.json"
            )
            cached = None

            if checkpoint_path.exists():
                try:
                    payload = json.loads(checkpoint_path.read_text())
                    if (
                        payload.get("profile_signature") == profile_signature
                        and payload.get("fit_run_signature")
                        == refined_payload["fit_run_signature"]
                        and payload.get("fit", {}).get("optimizer_success", False)
                    ):
                        cached = payload["fit"]
                except (OSError, ValueError, KeyError):
                    pass

            if cached is not None:
                fitted = cached
                print(f"Reusing checkpoint {parameter}={value:.5f}")
            else:
                fitted = fit_profile_point(
                    cov, data, fixed_rates, substeps, warm,
                    parameter, value, f"refined-profile/{parameter}/{ordinal}",
                )
                atomic_json(checkpoint_path, {
                    "profile_signature": profile_signature,
                    "fit_run_signature": refined_payload["fit_run_signature"],
                    "model": MODEL_NAME, "parameter": parameter,
                    "value": value, "fit": fitted,
                })

            if fitted.get("optimizer_success", False):
                warm = dict(fitted["theta"])
            parameter_fits[index] = fitted

            print(
                f"{parameter}: {ordinal}/{len(order)} "
                f"value={value:.5f}; logLik={fitted['loglik']:.6f}; "
                f"converged={fitted.get('optimizer_success', False)}",
                flush=True,
            )

        for index in sorted(parameter_fits):
            value = float(grid[index])
            fitted = parameter_fits[index]
            all_rows.append({
                "model": MODEL_NAME, "parameter": parameter,
                "value": value, "logLik": float(fitted["loglik"]),
                "delta_logLik": float(fitted["loglik"]) - baseline_loglik,
                "optimizer_success": bool(fitted.get("optimizer_success", False)),
                "optimizer_message": str(fitted.get("optimizer_message", "")),
                "optimizer_nfev": int(fitted.get("optimizer_nfev", 0)),
                "retry_attempted": bool(fitted.get("retry_attempted", False)),
            })

    profile_frame = pd.DataFrame(all_rows)
    all_converged = bool(profile_frame["optimizer_success"].all())
    profile_max = (
        float(profile_frame.loc[profile_frame["optimizer_success"], "logLik"].max())
        if all_converged else None
    )
    exceeds = (
        bool(profile_max > baseline_loglik + 1e-4)
        if profile_max is not None else None
    )
    profile_valid = bool(all_converged and not exceeds)

    likelihood_path = OUTPUT_DIR / "m2_refined_profile_likelihoods.csv"
    interval_path = OUTPUT_DIR / "m2_refined_profile_intervals.csv"
    validation_path = OUTPUT_DIR / "m2_refined_profile_validation.json"
    profile_frame.to_csv(likelihood_path, index=False)

    interval_rows = []
    for parameter, group in profile_frame.groupby("parameter", sort=False):
        interval_rows.append({
            "model": MODEL_NAME, "parameter": parameter,
            "joint_mle_estimate": float(theta_hat[parameter]),
            "joint_baseline_logLik": baseline_loglik,
            **profile_interval(group, profile_valid),
        })
    interval_frame = pd.DataFrame(interval_rows)
    interval_frame.to_csv(interval_path, index=False)

    validation = {
        "model": MODEL_NAME,
        "fit_run_signature": refined_payload["fit_run_signature"],
        "profile_signature": profile_signature,
        "baseline_source": str(REFINED_FIT_PATH),
        "joint_baseline_logLik": baseline_loglik,
        "profile_max_logLik": profile_max,
        "profile_exceeds_joint_baseline": exceeds,
        "all_profile_points_converged": all_converged,
        "profile_valid_for_interval_reporting": profile_valid,
        "n_profile_points": int(len(profile_frame)),
        "grid_points_per_parameter_requested": GRID_POINTS,
        "parameters": PARAMETERS,
        "interval_method": "Grid-based linear interpolation at the chi-square(1) 95% LR cutoff.",
        "likelihood_file": str(likelihood_path),
        "intervals_file": str(interval_path),
        "interpretation": (
            "Intervals are approximate and conditional on the specified model. "
            "Do not report them as valid if any profile point fails convergence "
            "or exceeds the joint baseline. Boundary estimates are truncated."
        ),
    }
    atomic_json(validation_path, validation)

    print("\nPROFILE RUN SUMMARY")
    print("Joint baseline logLik:", baseline_loglik)
    print("Maximum converged profile logLik:", profile_max)
    print("Profile exceeds joint baseline:", exceeds)
    print("All profile points converged:", all_converged)
    print("Valid for interval reporting:", profile_valid)
    print("\nIntervals:")
    print(interval_frame.to_string(index=False))
    print("\nSaved:")
    print(likelihood_path)
    print(interval_path)
    print(validation_path)


if __name__ == "__main__":
    main()
