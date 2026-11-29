"""Supplemental M1 global starts to assess multi-modal optimisation stability.

Runs three additional independent global starts (seeds 103–105) using the exact
saved data window, covariate scaling, fixed rates and optimiser configuration.
It never overwrites the primary fit. Results are written to a separate audit
file and should be considered alongside the original three starts.
"""
from __future__ import annotations
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))

from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.inference import fit_model
from h3n2_rsv import model


def main() -> None:
    cfg = load_config()
    cfg["_root"] = str(ROOT)
    meta = json.loads((ROOT / "results/tables/fit_run_metadata.json").read_text())
    saved = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    if meta.get("quick_smoke_fit") or "M1_climate" not in saved:
        raise RuntimeError("A completed full-data M1 fit is required.")

    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    mask = np.ones(len(data["tests_f"]), dtype=bool)
    rows = []
    fits = []

    for seed in (103, 104, 105):
        checkpoint = ROOT / f"results/checkpoints/extra_M1_climate_seed{seed}.json"
        fit = fit_model(
            "M1_climate", cov, data, fixed_rates=fixed, fit_mask=mask,
            seed=seed,
            popsize=int(cfg["model"]["differential_evolution_popsize"]),
            maxiter=int(cfg["model"]["differential_evolution_maxiter"]),
            substeps=substeps, use_global=True,
            progress_label=f"extra-M1/seed-{seed}",
            progress_file=ROOT / "results/logs/extra_m1_progress.jsonl",
            checkpoint_file=checkpoint,
        )
        fits.append(fit)
        rows.append({
            "seed": seed,
            "logLik": float(fit["loglik"]),
            "AIC": float(model.aic(fit["loglik"], fit["n_parameters"])),
            "optimizer_success": bool(fit.get("optimizer_success", False)),
            "optimizer": fit.get("optimizer"),
            "message": fit.get("optimizer_message"),
            "elapsed_seconds": float(fit.get("elapsed_seconds", 0.0)),
        })

    primary = saved["M1_climate"]
    primary_aic = float(model.aic(primary["loglik"], primary["n_parameters"]))
    best = max(fits, key=lambda fit: fit["loglik"])
    best_row = max(rows, key=lambda row: row["logLik"])
    table = pd.DataFrame(rows)
    table["delta_AIC_vs_primary_M1"] = table["AIC"] - primary_aic
    table.to_csv(ROOT / "results/tables/m1_additional_multistart.csv", index=False)

    payload = {
        "fit_run_signature": meta["run_signature"],
        "model": "M1_climate",
        "primary_loglik": float(primary["loglik"]),
        "primary_AIC": primary_aic,
        "original_three_independent_seed_logliks": primary.get("seed_logliks", [])[:3],
        "nested_warm_start_loglik": (primary.get("seed_logliks", [])[3]
                                      if len(primary.get("seed_logliks", [])) > 3 else None),
        "total_independent_global_starts": 6,
        "independent_starts_in_selected_best_mode": 1,
        "additional_seeds": [103, 104, 105],
        "additional_starts_converged": sum(bool(row["optimizer_success"]) for row in rows),
        "additional_starts_total": len(rows),
        "best_additional_loglik": float(best["loglik"]),
        "best_additional_AIC": float(model.aic(best["loglik"], best["n_parameters"])),
        "best_additional_beats_primary": bool(best["loglik"] > primary["loglik"] + 1e-6),
        "best_additional_seed": int(best_row["seed"]),
        "interpretation": (
            "Supplemental starts are a robustness diagnostic. The primary fit is not overwritten. "
            "If a future start finds a better converged mode, rerun Script 06 with a larger fit_seeds "
            "setting so all dependent outputs are regenerated together."
        ),
        "seed_table": "results/tables/m1_additional_multistart.csv",
    }
    (ROOT / "results/tables/m1_additional_multistart.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
