#!/usr/bin/env python3
"""Identifiability checks for the constrained M1 model (parameter recovery + RSV-waning profile).

Why this exists
---------------
A reviewer's first question about a mechanistic model is: "Can your data actually pin down the
parameters you interpret?"  Two standard answers are implemented here.

recovery : simulate synthetic surveillance data from KNOWN parameters (the saved constrained M1
           fit), using the real test counts and the real missing-data pattern, add Beta-Binomial
           noise, re-fit from random starts, and compare estimates with the truth.  Parameters whose
           estimates scatter widely or are biased are NOT identifiable from data of this size and
           must not be interpreted biologically.
profile  : profile likelihood of the RSV waning rate omega_r0 on the real data.  A flat profile
           means the data cannot distinguish short from long RSV immunity.

Outputs go to results/identifiability/.  Nothing here claims biological truth; it tells the reader
which parameters may be interpreted and which may not.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))

from h3n2_rsv import model  # noqa: E402
from h3n2_rsv.config import load_config  # noqa: E402
from h3n2_rsv.diagnostics import prepare_for_diagnostics  # noqa: E402
from h3n2_rsv.inference import _from_unit, fit_model  # noqa: E402
from h3n2_rsv.numba_backend import prepare_fast_likelihood  # noqa: E402

MODEL = "M1_climate"
# Parameters an epidemiologist would be tempted to interpret biologically.
INTERPRETABLE = ["beta_f0", "beta_r0", "omega_f0", "omega_r0", "a_f", "a_r", "r0_f", "r0_r", "q_f", "q_r"]


def load_inputs():
    cfg = load_config()
    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    fits = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    return cfg, cov, data, fixed, substeps, fits[MODEL]["theta"]


def simulate_dataset(theta, cov, data, fixed, substeps, rng):
    """Beta-Binomial synthetic counts at the real sample sizes; real missing weeks stay missing."""
    n_weeks = len(data["tests_f"])
    p_f, p_r, _, _ = model.expected_positive_probability(theta, cov, n_weeks, fixed, substeps)
    out = {"tests_f": data["tests_f"].copy(), "tests_r": data["tests_r"].copy()}
    for s, p, k in (("f", p_f, theta["k_f"]), ("r", p_r, theta["k_r"])):
        n = data[f"tests_{s}"]
        observed = np.isfinite(data[f"pos_{s}"]) & np.isfinite(n) & (n > 0)
        y = np.full(n_weeks, np.nan)
        pi = rng.beta(p * k, (1 - p) * k)
        y[observed] = rng.binomial(n[observed].astype(int), pi[observed])
        out[f"pos_{s}"] = y
    return out


def random_start(rng, free):
    return {name: _from_unit(name, rng.uniform(0.02, 0.98)) for name in free}


def run_recovery(args):
    cfg, cov, data, fixed, substeps, truth = load_inputs()
    free = model.MODELS[MODEL]
    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.perf_counter()
    for rep in range(args.replicates):
        syn = simulate_dataset(truth, cov, data, fixed, substeps, rng)
        ll_truth = prepare_fast_likelihood(cov, syn, fixed=fixed, substeps=substeps)(truth)
        best = None
        for s in range(args.starts):
            start = random_start(rng, free) if s > 0 else {k: truth[k] * rng.uniform(0.7, 1.3) if k in free and model.PARAMS[k][2] == "log" else truth[k] for k in free}
            for k in start:  # keep jittered start inside bounds
                lo, hi, _ = model.PARAMS[k]
                start[k] = float(np.clip(start[k], lo, hi))
            fit = fit_model(MODEL, cov, syn, fixed_rates=fixed, x0=start, use_global=False,
                            maxiter=args.maxiter, substeps=substeps, seed=1000 + rep * 10 + s,
                            progress_label=f"recovery/{rep}/{s}")
            if best is None or fit["loglik"] > best["loglik"]:
                best = fit
        row = {"replicate": rep, "loglik_fit": best["loglik"], "loglik_at_truth": ll_truth,
               "search_failed_to_reach_truth": bool(best["loglik"] < ll_truth - 0.05)}
        row.update({f"est_{k}": best["theta"][k] for k in free})
        rows.append(row)
        print(f"replicate {rep + 1}/{args.replicates} done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    outdir = ROOT / "results/identifiability"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "recovery_replicates.csv", index=False)

    summary = []
    for k in free:
        est = df[f"est_{k}"].to_numpy(float)
        tv = float(truth[k])
        lo, hi, scale = model.PARAMS[k]
        med = float(np.median(est))
        q25, q75 = np.percentile(est, [25, 75])
        scale_ref = abs(tv) if abs(tv) > 1e-9 else 1.0
        rel_bias = (med - tv) / scale_ref
        rel_iqr = float((q75 - q25) / scale_ref)
        at_bound = float(np.mean((est <= lo * 1.001 + 1e-12) | (est >= hi * 0.999 - 1e-12)))
        recovered = bool(abs(rel_bias) <= 0.25 and rel_iqr <= 0.5)
        summary.append({"parameter": k, "truth": tv, "median_estimate": med, "q25": float(q25),
                        "q75": float(q75), "relative_bias": rel_bias, "relative_iqr": rel_iqr,
                        "fraction_at_bound": at_bound, "recovered_within_25pct": recovered,
                        "interpretable_candidate": k in INTERPRETABLE})
    sdf = pd.DataFrame(summary)
    sdf.to_csv(outdir / "recovery_summary.csv", index=False)
    meta = {
        "analysis": "parameter_recovery_simulation", "model": MODEL, "replicates": args.replicates,
        "starts_per_replicate": args.starts, "optimizer_maxiter": args.maxiter, "seed": args.seed,
        "truth_source": "results/tables/fit_results.json (constrained M1 fit)",
        "n_search_failures": int(df["search_failed_to_reach_truth"].sum()),
        "parameters_recovered": sdf.loc[sdf.recovered_within_25pct, "parameter"].tolist(),
        "parameters_not_recovered": sdf.loc[~sdf.recovered_within_25pct, "parameter"].tolist(),
        "interpretation": ("Parameters listed as not recovered cannot be interpreted biologically "
                           "from data of this size, even when the model is correctly specified."),
        "runtime_minutes": round((time.perf_counter() - t0) / 60, 2),
    }
    (outdir / "recovery_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def run_profile(args):
    cfg, cov, data, fixed, substeps, mle = load_inputs()
    lo, hi, _ = model.PARAMS["omega_r0"]
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), args.points))
    full_ll = prepare_fast_likelihood(cov, data, fixed=fixed, substeps=substeps)(mle)
    rows = []
    for g in grid:
        best = None
        for jitter in (1.0, 0.6, 1.6):
            x0 = dict(mle)
            x0["omega_r0"] = float(g)
            x0["beta_r0"] = float(np.clip(mle["beta_r0"] * jitter, *model.PARAMS["beta_r0"][:2]))
            fit = fit_model(MODEL, cov, data, fixed_rates=fixed, x0=x0, fixed_vals={"omega_r0": float(g)},
                            use_global=False, maxiter=args.maxiter, substeps=substeps, seed=7,
                            progress_label=f"profile/omega_r0={g:.4f}")
            if best is None or fit["loglik"] > best["loglik"]:
                best = fit
        rows.append({"omega_r0_per_week": float(g), "mean_immunity_years": float(1 / g / 52.1775),
                     "profile_loglik": best["loglik"], "delta_vs_saved_mle": best["loglik"] - full_ll,
                     "optimizer_success": best["optimizer_success"]})
    df = pd.DataFrame(rows)
    top = df["profile_loglik"].max()
    df["delta_vs_profile_max"] = df["profile_loglik"] - top
    df["inside_95pct_profile_set"] = df["delta_vs_profile_max"] >= -1.92
    outdir = ROOT / "results/identifiability"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "omega_r0_profile.csv", index=False)
    inside = df[df.inside_95pct_profile_set]
    meta = {"analysis": "profile_likelihood_omega_r0", "model": MODEL, "grid_points": int(args.points),
            "saved_mle_loglik": float(full_ll),
            "n_grid_points_inside_95pct_set": int(len(inside)),
            "profile_set_mean_immunity_years": [float(inside.mean_immunity_years.min()),
                                                float(inside.mean_immunity_years.max())],
            "profile_spans_entire_tested_range": bool(len(inside) == len(df)),
            "note": "Cutoff 1.92 log-lik units is the chi-square(1) 95% threshold; it assumes standard "
                    "regularity, which the audit shows is doubtful for this model."}
    (outdir / "omega_r0_profile_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recovery")
    r.add_argument("--replicates", type=int, default=12)
    r.add_argument("--starts", type=int, default=3)
    r.add_argument("--maxiter", type=int, default=600)
    r.add_argument("--seed", type=int, default=2026)
    q = sub.add_parser("profile")
    q.add_argument("--points", type=int, default=9)
    q.add_argument("--maxiter", type=int, default=500)
    a = p.parse_args()
    {"recovery": run_recovery, "profile": run_profile}[a.cmd](a)


if __name__ == "__main__":
    main()
