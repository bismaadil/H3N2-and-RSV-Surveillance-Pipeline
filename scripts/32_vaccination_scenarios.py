#!/usr/bin/env python3
"""Illustrative leaky-vaccine counterfactuals conditional on an existing M1 fit.

This is a scenario analysis, not an empirical estimate of vaccine effectiveness.
Coverage and VE are user-specified assumptions. Vaccine action is represented by
scaling influenza transmission by (1 - coverage * VE); there is no explicit
vaccinated compartment, waning vaccine immunity, age structure or refitting.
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
from h3n2_rsv import model


def run_scenarios(theta: dict, cov: dict, data: dict, fixed: dict, substeps: int,
                  coverages=(0.25, 0.50, 0.75), efficacies=(0.30, 0.50, 0.70)) -> pd.DataFrame:
    n = len(data["tests_f"])
    baseline_pf, _, baseline_inc, _ = model.expected_positive_probability(theta, cov, n, fixed, substeps)
    baseline_expected = float(np.nansum(np.asarray(data["tests_f"]) * baseline_pf))
    rows = [{"coverage": 0.0, "assumed_susceptibility_efficacy": 0.0,
             "expected_flu_detections": baseline_expected,
             "relative_reduction_vs_no_vaccine": 0.0,
             "cum_influenza_incidence_fraction": float(np.sum(baseline_inc[:, 0])),
             "scenario": "no_vaccine_reference"}]
    for coverage in coverages:
        for ve in efficacies:
            if not (0.0 <= coverage <= 1.0 and 0.0 <= ve <= 1.0):
                raise ValueError("Coverage and efficacy assumptions must be between 0 and 1")
            modified = dict(theta)
            modified["beta_f0"] = float(theta["beta_f0"] * (1.0 - coverage * ve))
            pf, _, incidence, _ = model.expected_positive_probability(modified, cov, n, fixed, substeps)
            expected = float(np.nansum(np.asarray(data["tests_f"]) * pf))
            rows.append({"coverage": float(coverage), "assumed_susceptibility_efficacy": float(ve),
                         "expected_flu_detections": expected,
                         "relative_reduction_vs_no_vaccine": (baseline_expected - expected) / baseline_expected if baseline_expected > 0 else np.nan,
                         "cum_influenza_incidence_fraction": float(np.sum(incidence[:, 0])),
                         "scenario": "illustrative_leaky_vaccine_assumption"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["M1_climate"], default="M1_climate")
    ap.add_argument("--coverages", type=float, nargs="+", default=[0.25, 0.50, 0.75])
    ap.add_argument("--efficacies", type=float, nargs="+", default=[0.30, 0.50, 0.70])
    args = ap.parse_args()
    cfg = load_config()
    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    fits = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    meta = json.loads((ROOT / "results/tables/fit_run_metadata.json").read_text())
    if meta.get("quick_smoke_fit") or args.model not in fits:
        raise RuntimeError("A completed M1 fit is required")
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    frame = run_scenarios(fits[args.model]["theta"], cov, data, fixed, substeps,
                          args.coverages, args.efficacies)
    out = ROOT / "results/vaccination_scenarios"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "illustrative_vaccine_scenarios.csv", index=False)
    report = {
        "model": args.model, "source_run_signature": meta.get("run_signature"),
        "scenario_assumptions": "Homogeneous leaky vaccine; susceptibility effect represented by beta_f0*(1-coverage*VE).",
        "not_an_empirical_vaccine_effectiveness_estimate": True,
        "limitations": [
            "No vaccination data are fitted; coverage and efficacy are hypothetical inputs.",
            "No explicit vaccinated compartment, age structure, dose schedule, waning, or breakthrough-infection severity is represented.",
            "Expected detections are conditional on the existing fitted sentinel observation model and are not population incidence.",
            "Do not use this output as evidence of the real-world impact of a vaccination programme.",
        ],
    }
    (out / "vaccine_scenario_metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
