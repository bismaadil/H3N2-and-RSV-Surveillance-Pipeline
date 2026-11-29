#!/usr/bin/env python3
"""Refit M1 under published RSV immunity-waning sensitivity scenarios.

Lang (2022), J Math Biol 84:26, DOI 10.1007/s00285-021-01706-y, summarises
heterogeneous literature-specified model assumptions: 1.0/year (359 days),
1.8--2.0/year (203--183 days), and 5.8/year (63 days). These are not a
universal biological interval, direct estimates for this population, or a hard
prior. The original unconstrained M1 result is preserved and never overwritten.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.inference import fit_model, _to_unit, _from_unit
from h3n2_rsv import model
from h3n2_rsv.utils import write_json

# Literature review summaries: 1.0/year (359 d), 1.8--2.0/year (203--183 d),
# and 5.8/year (63 d). Duration labels use exact day values from that review.
SCENARIOS = [
    ("longer_359d", 359.0),
    ("central_203d", 203.0),
    ("central_183d", 183.0),
    ("shorter_63d", 63.0),
]


def is_valid_converged_fit(fit: dict) -> bool:
    """Exclude optimizer 'success' at the likelihood's invalid-state penalty."""
    loglik = float(fit.get("loglik", float("nan")))
    return bool(fit.get("optimizer_success", False)) and np.isfinite(loglik) and loglik > -1e11


def build_start_points(base_theta: dict, fixed_name: str, starts: int, seed: int) -> list[dict]:
    """Create deterministic local starts in the model's unit-scaled parameter space.

    Start 0 is the saved MLE. Additional starts jitter each free parameter in
    normalized coordinates; they are local robustness starts, not a global search.
    """
    free = [name for name in model.MODELS["M1_climate"] if name != fixed_name]
    center = np.asarray([_to_unit(name, float(base_theta[name])) for name in free], dtype=float)
    rng = np.random.default_rng(seed)
    points = [dict(base_theta)]
    for _ in range(1, max(1, starts)):
        unit = np.clip(center + rng.normal(0.0, 0.12, size=len(free)), 0.01, 0.99)
        point = dict(base_theta)
        for name, value in zip(free, unit):
            point[name] = _from_unit(name, float(value))
        points.append(point)
    return points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maxiter", type=int, default=250)
    ap.add_argument("--starts", type=int, default=3, help="Independent local initialisations per fixed-rate scenario.")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--scenario", choices=["all", "longer_359d", "central_203d", "central_183d", "shorter_63d"],
                    default="all", help="Run one rate scenario or all scenarios.")
    ap.add_argument("--quick", action="store_true", help="One short software smoke start; not inferential output.")
    args = ap.parse_args()
    if args.starts < 1:
        raise SystemExit("--starts must be at least 1")
    cfg = load_config()
    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    fits = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    meta = json.loads((ROOT / "results/tables/fit_run_metadata.json").read_text())
    if meta.get("quick_smoke_fit") or "M1_climate" not in fits:
        raise RuntimeError("A completed M1 fit is required; a numerical smoke run is not sufficient.")
    base = dict(fits["M1_climate"]["theta"])
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    fit_mask = np.ones(len(data["tests_f"]), dtype=bool)
    baseline_row = {
        "scenario": "original_fitted_M1", "assumed_mean_immunity_days": 7.0 / base["omega_r0"],
        "omega_r0_per_week": base["omega_r0"], "logLik": float(fits["M1_climate"]["loglik"]),
        "AIC": float(model.aic(fits["M1_climate"]["loglik"], fits["M1_climate"]["n_parameters"])),
        "optimizer_success": bool(fits["M1_climate"].get("optimizer_success", False)),
        "n_free_parameters": len(model.MODELS["M1_climate"]), "is_refit": False,
        "status": "saved_baseline_not_refitted",
    }
    selected_scenarios = SCENARIOS if args.scenario == "all" else [row for row in SCENARIOS if row[0] == args.scenario]
    out = ROOT / "results/tables/m1_rsv_waning_sensitivity.csv"
    json_out = ROOT / "results/tables/m1_rsv_waning_sensitivity.json"
    # Preserve an existing run when adding a single scenario; every completed scenario is
    # checkpointed immediately so a later expensive/non-convergent scenario cannot erase it.
    existing_rows = []
    if out.exists() and json_out.exists():
        try:
            prior_json = json.loads(json_out.read_text(encoding="utf-8"))
            previous = prior_json.get("rows", [])
            if not previous:
                previous = pd.read_csv(out).to_dict(orient="records")
            existing_rows = [r for r in previous if r.get("scenario") != "original_fitted_M1"]
        except Exception:
            try:
                previous = pd.read_csv(out).to_dict(orient="records")
                existing_rows = [r for r in previous if r.get("scenario") != "original_fitted_M1"]
            except Exception:
                existing_rows = []
    rows_by_name = {str(r.get("scenario")): r for r in existing_rows}
    rows_by_name["original_fitted_M1"] = baseline_row
    for name, days in SCENARIOS:
        rows_by_name.setdefault(name, {
            "scenario": name, "assumed_mean_immunity_days": days,
            "omega_r0_per_week": 7.0 / days, "logLik": np.nan, "AIC": np.nan,
            "optimizer_success": False, "n_free_parameters": len(model.MODELS["M1_climate"]) - 1,
            "is_refit": False, "status": "not_run", "optimizer_message": "",
            "start_count": 0,
            "optimization_scope": "No fit attempted; sensitivity scenario retained as an explicit pending row.",
        })

    def save_partial(status: str) -> None:
        ordered = [baseline_row] + [rows_by_name[name] for name, _ in SCENARIOS]
        csv_rows = [{k: v for k, v in row.items() if k != "theta"} for row in ordered]
        pd.DataFrame(csv_rows).to_csv(out, index=False)
        write_json({
            "analysis": "M1 conditional refits with fixed RSV recovered-to-susceptible waning rate",
            "source_baseline_run_signature": meta.get("run_signature"),
            "literature_scenarios": SCENARIOS,
            "literature_reference": "Lang JC (2022), J Math Biol 84:26, DOI:10.1007/s00285-021-01706-y",
            "rate_conversion": "omega_r0_per_week = 7 / assumed_mean_immunity_days",
            "status": status,
            "aic_note": "The fixed-waning scenarios estimate one fewer parameter than the unconstrained saved baseline. Compare the fixed-waning scenarios with each other; do not interpret their AIC differences from the baseline as a pure likelihood-only contrast.",
            "interpretation": "Sensitivity analysis only. The cited review summarises heterogeneous literature-specified model assumptions; they do not define a universal biological range, directly estimate immunity duration in the current population, or prove a parameter value.",
            "quick_smoke": bool(args.quick),
            "rows": ordered,
        }, json_out)

    save_partial("running_or_partial")
    for label, days in selected_scenarios:
        omega = 7.0 / days  # rate per week; mean waiting time = 1/rate weeks
        maxiter = 3 if args.quick else int(args.maxiter)
        n_starts = 1 if args.quick else int(args.starts)
        start_points = build_start_points(base, "omega_r0", n_starts, args.seed + int(days))
        start_runs = []
        valid_converged_fits = []
        valid_finite_fits = []
        for start_id, start_theta in enumerate(start_points, start=1):
            fit = fit_model(
                "M1_climate", cov, data, fixed_rates=fixed, fit_mask=fit_mask,
                seed=args.seed + start_id, popsize=4, maxiter=maxiter, x0=start_theta,
                fixed_vals={"omega_r0": omega}, substeps=substeps,
                use_global=False,
                progress_label=f"M1_waning_{label}_start{start_id}",
                progress_file=ROOT / f"results/logs/m1_waning_{label}_start{start_id}.jsonl",
            )
            loglik = float(fit["loglik"])
            valid_finite = bool(np.isfinite(loglik) and loglik > -1e11)
            valid_converged = is_valid_converged_fit(fit)
            start_record = {
                "start": start_id,
                "optimizer_success": bool(fit.get("optimizer_success", False)),
                "valid_finite_objective": valid_finite,
                "valid_converged_fit": valid_converged,
                "logLik": loglik,
                "optimizer": fit.get("optimizer", "L-BFGS-B"),
                "optimizer_message": fit.get("optimizer_message", fit.get("message", "")),
                "optimizer_nfev": int(fit.get("optimizer_nfev", 0)),
                "theta": fit["theta"],
            }
            start_runs.append(start_record)
            if valid_finite:
                valid_finite_fits.append(fit)
            if valid_converged:
                valid_converged_fits.append(fit)

            # Checkpoint each start immediately. A later timeout or failed start
            # cannot erase already completed scenario evidence.
            partial_candidates = valid_finite_fits
            if partial_candidates:
                partial_best = max(partial_candidates, key=lambda f: float(f["loglik"]))
                partial_loglik = float(partial_best["loglik"])
                partial_aic = float(model.aic(partial_loglik, len(model.MODELS["M1_climate"]) - 1))
                partial_theta = partial_best["theta"]
                partial_best_converged = is_valid_converged_fit(partial_best)
            else:
                partial_loglik, partial_aic, partial_theta, partial_best_converged = np.nan, np.nan, {}, False
            rows_by_name[label] = {
                "scenario": label, "assumed_mean_immunity_days": days,
                "omega_r0_per_week": omega, "logLik": partial_loglik, "AIC": partial_aic,
                "optimizer_success": False, "best_candidate_converged": partial_best_converged,
                "n_free_parameters": len(model.MODELS["M1_climate"]) - 1, "is_refit": True,
                "status": "running_or_partial", "optimizer_message": "Scenario is in progress; inspect per-start records.",
                "start_count": n_starts, "completed_start_count": len(start_runs),
                "successful_start_count": len(valid_converged_fits),
                "valid_finite_start_count": len(valid_finite_fits),
                "optimization_scope": f"{n_starts} deterministic local L-BFGS-B starts; not a global optimum certificate.",
                "start_runs": start_runs, "theta": partial_theta,
            }
            save_partial("running_or_partial")

        # Prefer the best finite objective seen, but explicitly distinguish a
        # converged best fit from a better non-converged candidate.
        best_candidates = valid_finite_fits
        if best_candidates:
            best_fit = max(best_candidates, key=lambda f: float(f["loglik"]))
            best_fit_converged = is_valid_converged_fit(best_fit)
            best_loglik = float(best_fit["loglik"])
            best_aic = float(model.aic(best_loglik, len(model.MODELS["M1_climate"]) - 1))
            best_theta = best_fit["theta"]
        else:
            best_fit_converged, best_loglik, best_aic, best_theta = False, np.nan, np.nan, {}
        all_success = len(valid_converged_fits) == n_starts
        row = {
            "scenario": label, "assumed_mean_immunity_days": days,
            "omega_r0_per_week": omega, "logLik": best_loglik, "AIC": best_aic,
            "optimizer_success": bool(all_success),
            "best_candidate_converged": bool(best_fit_converged),
            "optimizer_message": "All starts converged to valid finite objectives." if all_success else "Not all starts converged to valid finite objectives; inspect start_runs.",
            "n_free_parameters": len(model.MODELS["M1_climate"]) - 1, "is_refit": True,
            "start_count": n_starts,
            "completed_start_count": len(start_runs),
            "successful_start_count": len(valid_converged_fits),
            "valid_finite_start_count": len(valid_finite_fits),
            "optimization_scope": f"{n_starts} deterministic local L-BFGS-B starts (saved-MLE start plus normalized-coordinate jitters); this is not a global optimum certificate.",
            "status": "quick_smoke_not_inferential" if args.quick else ("all_local_starts_converged" if all_success else "some_local_starts_failed"),
            "start_runs": start_runs,
            "theta": best_theta,
        }
        rows_by_name[label] = row
        save_partial("quick_smoke_only" if args.quick else "partial_or_completed")
        if not all_success and not args.quick:
            print(f"WARNING: one or more starts for {label} did not converge to a valid finite objective; inspect start_runs.", flush=True)
    ordered = [baseline_row] + [rows_by_name[name] for name, _ in SCENARIOS]
    complete = all(bool(rows_by_name[name].get("optimizer_success", False)) for name, _ in SCENARIOS)
    save_partial("all_scenarios_converged" if complete and not args.quick else "incomplete_or_nonconverged")
    print(pd.DataFrame([{k:v for k,v in row.items() if k != "theta"} for row in ordered]).to_string(index=False))


if __name__ == "__main__":
    main()
