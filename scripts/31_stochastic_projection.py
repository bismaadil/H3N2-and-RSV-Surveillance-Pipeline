#!/usr/bin/env python3
"""Generate stochastic tau-leap replicates conditional on a saved M1 fit."""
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
from h3n2_rsv.stochastic import simulate_tau_leap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["M1_climate", "M2_interference"], default="M1_climate")
    ap.add_argument("--replicates", type=int, default=100)
    ap.add_argument("--population", type=int, default=100000)
    ap.add_argument("--substeps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="5 replicate software smoke run only")
    args = ap.parse_args()
    if args.replicates < 1:
        ap.error("--replicates must be positive")
    cfg = load_config()
    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    fits = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    meta = json.loads((ROOT / "results/tables/fit_run_metadata.json").read_text())
    if meta.get("quick_smoke_fit") or args.model not in fits:
        raise RuntimeError("A completed fitted model is required")
    cov, data, _, fixed, _ = prepare_for_diagnostics(master, cfg)
    reps = 5 if args.quick else args.replicates
    runs = [simulate_tau_leap(fits[args.model]["theta"], cov, len(data["tests_f"]),
                              population_size=args.population, fixed=fixed,
                              substeps=args.substeps, seed=args.seed + i)
            for i in range(reps)]
    stack = np.stack([r["incidence_counts"] for r in runs], axis=0)
    dates = master["week_start"].iloc[-stack.shape[1]:].dt.strftime("%Y-%m-%d").to_numpy()
    rows = []
    for week, date in enumerate(dates):
        for pathogen, j in [("influenza_A_H3_model_component", 0), ("RSV", 1)]:
            vals = stack[:, week, j] / args.population
            rows.append({"week_start": date, "pathogen_component": pathogen,
                         "mean_incidence_fraction": float(np.mean(vals)),
                         "median_incidence_fraction": float(np.median(vals)),
                         "q025": float(np.quantile(vals, 0.025)),
                         "q975": float(np.quantile(vals, 0.975))})
    out = ROOT / "results/stochastic"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "stochastic_incidence_summary.csv", index=False)
    report = {
        "model": args.model, "replicates": reps, "population_size": args.population,
        "substeps_per_week": args.substeps, "seed_base": args.seed,
        "method": runs[0]["method"], "quick_smoke": bool(args.quick),
        "population_mass_conserved": all(bool(np.all(r["state_counts"].sum(axis=1) == args.population)) for r in runs),
        "limitations": [
            "Binomial tau-leap with operator splitting is an approximation, not an exact CTMC.",
            "Parameters are conditioned on a deterministic MLE; parameter uncertainty is not propagated.",
            "Reported infections are model state transitions, not observed population incidence.",
            "Substep refinement is required to assess discretisation sensitivity.",
        ],
    }
    (out / "stochastic_run_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
