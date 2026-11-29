"""Fine-grid profile likelihood refinement for M2 phi_rf.

Uses the improved joint M2 fit as the baseline.
Does not overwrite any existing scripts, profile outputs, or checkpoints.
"""

from __future__ import annotations

import copy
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
PARAMETER = "phi_rf"

# 25 fine points from 0.680 to 0.740, plus two anchor points.
FINE_GRID = np.linspace(0.680, 0.740, 25)
ANCHOR_VALUES = [0.665, 0.950]

MAXITER = 3000
LR_CUTOFF = -1.920729410347062
BASELINE_TOLERANCE = 1e-4

REFINED_FIT_PATH = (
    ROOT / "results/tables/m2_joint_refinement_from_profile.json"
)
METADATA_PATH = ROOT / "results/tables/fit_run_metadata.json"
MASTER_PATH = ROOT / "data/processed/master_weekly.csv"
CONFIG_PATH = ROOT / "config.yaml"

OUTPUT_DIR = ROOT / "results/tables"
CHECKPOINT_DIR = ROOT / "results/checkpoints/profiles_phi_rf_fine"

LIKELIHOOD_PATH = OUTPUT_DIR / "m2_phi_rf_fine_profile_likelihoods.csv"
INTERVAL_PATH = OUTPUT_DIR / "m2_phi_rf_fine_profile_intervals.csv"
VALIDATION_PATH = OUTPUT_DIR / "m2_phi_rf_fine_profile_validation.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, default=float),
        encoding="utf-8",
    )
    temporary.replace(path)


def fit_profile_point(
    cov,
    data,
    fixed_rates,
    substeps,
    start,
    value,
    label,
):
    fixed_values = {PARAMETER: float(value)}

    fitted = fit_model(
        MODEL_NAME,
        cov,
        data,
        fixed_rates=fixed_rates,
        x0=start,
        fixed_vals=fixed_values,
        popsize=4,
        maxiter=MAXITER,
        substeps=substeps,
        use_global=False,
        progress_label=label,
    )

    if not fitted.get("optimizer_success", False):
        print(f"Retrying {PARAMETER}={value:.5f}", flush=True)

        retry = fit_model(
            MODEL_NAME,
            cov,
            data,
            fixed_rates=fixed_rates,
            x0=fitted["theta"],
            fixed_vals=fixed_values,
            popsize=4,
            maxiter=MAXITER * 2,
            substeps=substeps,
            use_global=False,
            progress_label=label + "/retry",
        )

        if retry["loglik"] >= fitted["loglik"]:
            retry["retry_attempted"] = True
            retry["first_attempt_loglik"] = float(fitted["loglik"])
            fitted = retry
        else:
            fitted["retry_attempted"] = True
            fitted["retry_loglik"] = float(retry["loglik"])
            fitted["retry_success"] = bool(
                retry.get("optimizer_success", False)
            )

    return fitted


def calculate_interval(group, profile_valid):
    """Calculate the grid-interpolated LR interval for the local grid."""

    if not profile_valid:
        return {
            "lower": None,
            "upper": None,
            "status": "invalid_profile_requires_investigation",
            "lower_truncated": None,
            "upper_truncated": None,
            "cutoff_delta_logLik": LR_CUTOFF,
            "grid_points": int(len(group)),
        }

    group = group.sort_values("value")
    x = group["value"].to_numpy(dtype=float)
    y = group["delta_logLik"].to_numpy(dtype=float)

    inside = y >= LR_CUTOFF

    if not inside.any():
        return {
            "lower": None,
            "upper": None,
            "status": "profile_never_enters_likelihood_region",
            "lower_truncated": False,
            "upper_truncated": False,
            "cutoff_delta_logLik": LR_CUTOFF,
            "grid_points": int(len(group)),
        }

    indices = np.flatnonzero(inside)
    low_index = int(indices[0])
    high_index = int(indices[-1])

    # Check that the likelihood region is one continuous interval.
    expected_indices = np.arange(low_index, high_index + 1)
    contiguous = np.array_equal(indices, expected_indices)

    if not contiguous:
        return {
            "lower": None,
            "upper": None,
            "status": "non_contiguous_likelihood_region",
            "lower_truncated": None,
            "upper_truncated": None,
            "cutoff_delta_logLik": LR_CUTOFF,
            "grid_points": int(len(group)),
        }

    lower = float(x[low_index])
    upper = float(x[high_index])

    lower_truncated = low_index == 0 and inside[0]
    upper_truncated = high_index == len(x) - 1 and inside[-1]

    # Interpolate the lower LR crossing.
    if low_index > 0 and y[low_index - 1] < LR_CUTOFF:
        x0, x1 = x[low_index - 1], x[low_index]
        y0, y1 = y[low_index - 1], y[low_index]

        lower = float(
            x0 + (LR_CUTOFF - y0) * (x1 - x0) / (y1 - y0)
        )

    # Interpolate the upper LR crossing if one is present.
    if high_index < len(x) - 1 and y[high_index + 1] < LR_CUTOFF:
        x0, x1 = x[high_index], x[high_index + 1]
        y0, y1 = y[high_index], y[high_index + 1]

        upper = float(
            x0 + (LR_CUTOFF - y0) * (x1 - x0) / (y1 - y0)
        )

    status = "grid_interpolated_approximate_LR_interval"

    if lower_truncated or upper_truncated:
        status = "one_or_both_limits_truncated_at_grid_or_parameter_bound"

    return {
        "lower": lower,
        "upper": upper,
        "status": status,
        "lower_truncated": bool(lower_truncated),
        "upper_truncated": bool(upper_truncated),
        "cutoff_delta_logLik": LR_CUTOFF,
        "grid_points": int(len(group)),
    }


def main():
    required_files = [
        REFINED_FIT_PATH,
        METADATA_PATH,
        MASTER_PATH,
        CONFIG_PATH,
    ]

    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required input files are missing:\n" + "\n".join(missing)
        )

    refined_payload = json.loads(REFINED_FIT_PATH.read_text())
    metadata = json.loads(METADATA_PATH.read_text())

    fit = refined_payload["fit"]
    theta_hat = fit["theta"]
    baseline_loglik = float(fit["loglik"])
    fit_run_signature = refined_payload["fit_run_signature"]

    if not fit.get("optimizer_success", False):
        raise ValueError("The improved joint fit is not marked successful.")

    if fit_run_signature != metadata["run_signature"]:
        raise ValueError("The refined fit and metadata signatures differ.")

    if MODEL_NAME not in model.MODELS:
        raise ValueError(f"Unknown model: {MODEL_NAME}")

    if PARAMETER not in model.MODELS[MODEL_NAME]:
        raise ValueError(f"{PARAMETER} is not free in {MODEL_NAME}.")

    lower_bound, upper_bound, _ = model.PARAMS[PARAMETER]

    if not np.isclose(theta_hat[PARAMETER], upper_bound, atol=1e-8):
        raise ValueError(
            "Expected the joint phi_rf estimate to be at its upper bound. "
            f"Found {theta_hat[PARAMETER]} instead."
        )

    cfg = load_config()

    df = pd.read_csv(
        MASTER_PATH,
        parse_dates=["week_start"],
    )

    cov, data, stats, fixed_rates, substeps = prepare_for_diagnostics(
        df, cfg
    )

    # Include both anchors and all fine-grid points.
    grid = np.unique(
        np.round(
            np.concatenate([FINE_GRID, ANCHOR_VALUES]),
            decimals=10,
        )
    )

    if not (
        np.isclose(grid[0], 0.665)
        and np.isclose(grid[-1], upper_bound)
        and np.any(np.isclose(grid, 0.7125))
    ):
        raise ValueError("The fine grid is missing a required anchor.")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    script_hash = sha256_file(Path(__file__))
    fit_hash = sha256_file(REFINED_FIT_PATH)
    master_hash = sha256_file(MASTER_PATH)
    config_hash = sha256_file(CONFIG_PATH)

    signature_payload = {
        "model": MODEL_NAME,
        "parameter": PARAMETER,
        "grid": grid.tolist(),
        "maxiter": MAXITER,
        "lr_cutoff": LR_CUTOFF,
        "baseline_loglik": baseline_loglik,
        "fit_run_signature": fit_run_signature,
        "fit_hash": fit_hash,
        "master_hash": master_hash,
        "config_hash": config_hash,
        "script_hash": script_hash,
    }

    profile_signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode()
    ).hexdigest()

    print("\nFINE phi_rf PROFILE")
    print("Model:", MODEL_NAME)
    print("Joint baseline logLik:", baseline_loglik)
    print("Joint phi_rf estimate:", theta_hat[PARAMETER])
    print("Grid points:", len(grid))
    print("Grid range:", float(grid[0]), "to", float(grid[-1]))
    print("Fine-grid spacing:", float(FINE_GRID[1] - FINE_GRID[0]))
    print("Maximum iterations per point:", MAXITER)
    print("Checkpoint directory:", CHECKPOINT_DIR)

    # Start at the joint estimate and move downwards.
    order = list(range(len(grid) - 1, -1, -1))
    warm = dict(theta_hat)
    fitted_points = {}

    for ordinal, index in enumerate(order, start=1):
        value = float(grid[index])

        checkpoint_path = CHECKPOINT_DIR / (
            f"{MODEL_NAME}_{PARAMETER}_{index:03d}.json"
        )

        cached = None

        if checkpoint_path.exists():
            try:
                payload = json.loads(checkpoint_path.read_text())
                candidate = payload.get("fit", {})

                if (
                    payload.get("profile_signature") == profile_signature
                    and payload.get("fit_run_signature") == fit_run_signature
                    and candidate.get("optimizer_success", False)
                    and np.isclose(
                        candidate.get("theta", {}).get(PARAMETER, np.nan),
                        value,
                        atol=1e-7,
                    )
                ):
                    cached = candidate

            except (OSError, ValueError, KeyError, TypeError):
                cached = None

        if cached is not None:
            fitted = cached
            print(f"Reusing checkpoint for {PARAMETER}={value:.5f}")

        elif np.isclose(value, theta_hat[PARAMETER], atol=1e-10):
            # The joint fit itself is the profile point at its own estimate.
            fitted = copy.deepcopy(fit)
            fitted["optimizer_success"] = True
            fitted["optimizer_message"] = (
                "Joint refined fit reused at its own parameter estimate."
            )
            fitted["retry_attempted"] = False

            atomic_json(checkpoint_path, {
                "profile_signature": profile_signature,
                "fit_run_signature": fit_run_signature,
                "model": MODEL_NAME,
                "parameter": PARAMETER,
                "value": value,
                "fit": fitted,
            })

        else:
            fitted = fit_profile_point(
                cov,
                data,
                fixed_rates,
                substeps,
                warm,
                value,
                f"fine-profile/{PARAMETER}/{ordinal}",
            )

            atomic_json(checkpoint_path, {
                "profile_signature": profile_signature,
                "fit_run_signature": fit_run_signature,
                "model": MODEL_NAME,
                "parameter": PARAMETER,
                "value": value,
                "fit": fitted,
            })

        if fitted.get("optimizer_success", False):
            warm = dict(fitted["theta"])

        fitted_points[index] = fitted

        print(
            f"{PARAMETER}: {ordinal}/{len(order)} "
            f"value={value:.5f}; "
            f"logLik={float(fitted['loglik']):.6f}; "
            f"converged={fitted.get('optimizer_success', False)}",
            flush=True,
        )

    rows = []

    for index in sorted(fitted_points):
        value = float(grid[index])
        fitted = fitted_points[index]

        rows.append({
            "model": MODEL_NAME,
            "parameter": PARAMETER,
            "value": value,
            "logLik": float(fitted["loglik"]),
            "delta_logLik": float(fitted["loglik"]) - baseline_loglik,
            "optimizer_success": bool(
                fitted.get("optimizer_success", False)
            ),
            "optimizer_message": str(
                fitted.get("optimizer_message", "")
            ),
            "optimizer_nfev": int(fitted.get("optimizer_nfev", 0)),
            "retry_attempted": bool(
                fitted.get("retry_attempted", False)
            ),
        })

    profile_frame = pd.DataFrame(rows).sort_values("value")

    all_converged = bool(profile_frame["optimizer_success"].all())

    profile_max = (
        float(profile_frame["logLik"].max())
        if all_converged
        else None
    )

    exceeds_baseline = (
        bool(profile_max > baseline_loglik + BASELINE_TOLERANCE)
        if profile_max is not None
        else None
    )

    profile_valid = bool(
        all_converged and not exceeds_baseline
    )

    profile_frame.to_csv(LIKELIHOOD_PATH, index=False)

    interval = calculate_interval(profile_frame, profile_valid)

    interval_frame = pd.DataFrame([{
        "model": MODEL_NAME,
        "parameter": PARAMETER,
        "joint_mle_estimate": float(theta_hat[PARAMETER]),
        "joint_baseline_logLik": baseline_loglik,
        **interval,
    }])

    interval_frame.to_csv(INTERVAL_PATH, index=False)

    validation = {
        "model": MODEL_NAME,
        "parameter": PARAMETER,
        "fit_run_signature": fit_run_signature,
        "profile_signature": profile_signature,
        "baseline_source": str(REFINED_FIT_PATH),
        "joint_baseline_logLik": baseline_loglik,
        "profile_max_logLik": profile_max,
        "profile_exceeds_joint_baseline": exceeds_baseline,
        "baseline_tolerance": BASELINE_TOLERANCE,
        "all_profile_points_converged": all_converged,
        "profile_valid_for_interval_reporting": profile_valid,
        "n_profile_points": int(len(profile_frame)),
        "fine_grid_min": float(grid.min()),
        "fine_grid_max": float(grid.max()),
        "fine_grid_spacing": float(FINE_GRID[1] - FINE_GRID[0]),
        "anchor_values": ANCHOR_VALUES,
        "lr_cutoff_delta_logLik": LR_CUTOFF,
        "interval_method": (
            "Local fine-grid linear interpolation using the "
            "chi-square(1) 95% likelihood-ratio cutoff."
        ),
        "likelihood_file": str(LIKELIHOOD_PATH),
        "interval_file": str(INTERVAL_PATH),
        "checkpoint_directory": str(CHECKPOINT_DIR),
        "interpretation": (
            "This is an approximate, model-conditional profile interval. "
            "The upper endpoint may be truncated at the parameter bound. "
            "The standard chi-square(1) cutoff may not have nominal "
            "coverage when parameters are on boundaries. This analysis "
            "does not establish a causal or biological mechanism."
        ),
    }

    atomic_json(VALIDATION_PATH, validation)

    print("\nFINE PROFILE SUMMARY")
    print("Joint baseline logLik:", baseline_loglik)
    print("Maximum profile logLik:", profile_max)
    print("Profile exceeds baseline:", exceeds_baseline)
    print("All points converged:", all_converged)
    print("Valid for interval reporting:", profile_valid)

    print("\nEstimated interval:")
    print(interval_frame.to_string(index=False))

    print("\nSaved files:")
    print(LIKELIHOOD_PATH)
    print(INTERVAL_PATH)
    print(VALIDATION_PATH)
    print(CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
