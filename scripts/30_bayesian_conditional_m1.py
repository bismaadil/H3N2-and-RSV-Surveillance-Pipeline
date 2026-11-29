#!/usr/bin/env python3
"""Conditional Bayesian sensitivity for three correlated M1 RSV parameters.

This deliberately samples only beta_r0, omega_r0 and r0_r while holding all other
M1 parameters at the saved MLE. It is a conditional posterior diagnostic, NOT a
full Bayesian fit of the 18-parameter mechanistic model. Prior bounds are declared
in the output and should be varied in a formal sensitivity analysis.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.numba_backend import prepare_fast_likelihood


BETA_BOUNDS = (0.2, 8.0)       # broad original model bounds, per week
OMEGA_BOUNDS = (7.0/359.0, 7.0/63.0)  # 1.0--5.8 / year literature sensitivity range
R0_BOUNDS = (0.05, 0.90)       # original model bounds


def to_theta(z: np.ndarray) -> tuple[float, float, float]:
    return float(np.exp(z[0])), float(np.exp(z[1])), float(expit(z[2]))


def log_jacobian(beta: float, omega: float, r0: float) -> float:
    return float(np.log(beta) + np.log(omega) + np.log(r0) + np.log1p(-r0))


def _split_rhat(chains: np.ndarray) -> np.ndarray:
    """Basic split-Rhat per parameter for an array shaped (chains, draws, parameters)."""
    m, n, p = chains.shape
    half = n // 2
    if m < 2 or half < 2:
        return np.full(p, np.inf)
    split = np.concatenate([chains[:, :half, :], chains[:, -half:, :]], axis=0)
    m2, n2, _ = split.shape
    chain_means = split.mean(axis=1)
    chain_vars = split.var(axis=1, ddof=1)
    W = chain_vars.mean(axis=0)
    B = n2 * chain_means.var(axis=0, ddof=1)
    var_hat = ((n2 - 1) / n2) * W + B / n2
    return np.sqrt(np.divide(var_hat, W, out=np.full_like(var_hat, np.inf), where=W > 0))


def _ess_initial_positive(chains: np.ndarray) -> np.ndarray:
    """Conservative initial-positive-sequence ESS estimate for each parameter."""
    m, n, p = chains.shape
    result = np.full(p, np.nan)
    for j in range(p):
        x = chains[:, :, j]
        x = x - x.mean(axis=1, keepdims=True)
        variances = np.mean(np.sum(x * x, axis=1) / max(n - 1, 1))
        if not np.isfinite(variances) or variances <= 0:
            result[j] = 0.0
            continue
        rho_sum = 0.0
        # Average autocorrelation across chains; stop at the first non-positive lag.
        for lag in range(1, min(n // 2, 500)):
            cov = np.mean([
                np.dot(row[:-lag], row[lag:]) / max(n - lag, 1)
                for row in x
            ])
            rho = cov / variances
            if not np.isfinite(rho) or rho <= 0:
                break
            rho_sum += rho
        tau = max(1.0, 1.0 + 2.0 * rho_sum)
        result[j] = min(float(m * n), float(m * n / tau))
    return result


def sample_conditional_posterior(loglik, theta_mle: dict, draws: int = 2000,
                                 burnin: int = 1000, seed: int = 2026,
                                 chains: int = 4,
                                 proposal: tuple[float, float, float] = (0.025, 0.025, 0.025)) -> tuple[pd.DataFrame, dict]:
    """Run independent adaptive random-walk Metropolis chains in transformed space.

    The sampler remains conditional on all M1 nuisance parameters fixed at the
    saved MLE. Multi-chain diagnostics are reported; quantiles are not promoted as
    inferential intervals unless convergence checks pass.
    """
    if draws < 20 or burnin < 20 or chains < 2:
        raise ValueError("Use >=20 draws, >=20 burn-in iterations and >=2 chains")
    rng = np.random.default_rng(seed)
    lo_b, hi_b = BETA_BOUNDS
    lo_o, hi_o = OMEGA_BOUNDS
    lo_r, hi_r = R0_BOUNDS
    beta0 = float(np.clip(theta_mle["beta_r0"], lo_b * 1.000001, hi_b * 0.999999))
    # Start inside the explicitly declared prior. The saved MLE can lie outside it.
    omega0 = float(np.sqrt(lo_o * hi_o))
    r00 = float(np.clip(theta_mle["r0_r"], lo_r * 1.000001, hi_r * 0.999999))
    center = np.array([np.log(beta0), np.log(omega0), logit(r00)], dtype=float)
    base_steps = np.asarray(proposal, dtype=float)
    names = ["beta_r0", "omega_r0_per_week", "r0_r"]

    def target(zv):
        beta, omega, r0 = to_theta(zv)
        if not (lo_b < beta < hi_b and lo_o < omega < hi_o and lo_r < r0 < hi_r):
            return -np.inf
        theta = dict(theta_mle)
        theta.update(beta_r0=beta, omega_r0=omega, r0_r=r0)
        ll = float(loglik(theta))
        if not np.isfinite(ll) or ll <= -1e11:
            return -np.inf
        # Uniform priors in original parameters; include transformation Jacobian.
        return ll + log_jacobian(beta, omega, r0)

    chain_values = np.empty((chains, draws, 3), dtype=float)
    accept_rates = []
    final_scales = []
    for chain_id in range(chains):
        z = center + rng.normal(0.0, [0.025, 0.08, 0.025], size=3)
        current = target(z)
        if not np.isfinite(current):
            z = center.copy()
            current = target(z)
        if not np.isfinite(current):
            raise RuntimeError("Could not initialise conditional posterior chain inside prior bounds")
        log_scale = 0.0
        accepted_total = 0
        accepted_window = 0
        total = burnin + draws
        for iteration in range(total):
            candidate = z + rng.normal(0.0, base_steps * np.exp(log_scale), size=3)
            proposed = target(candidate)
            if np.log(rng.uniform()) < proposed - current:
                z, current = candidate, proposed
                accepted_total += 1
                accepted_window += 1
            # Adapt proposal scale during burn-in only; freeze it before saved draws.
            if iteration < burnin and (iteration + 1) % 50 == 0:
                window_rate = accepted_window / 50.0
                adapt_rate = min(0.5, 1.0 / np.sqrt((iteration + 1) / 50.0))
                log_scale = float(np.clip(log_scale + adapt_rate * (window_rate - 0.234), -3.0, 2.0))
                accepted_window = 0
            if iteration >= burnin:
                chain_values[chain_id, iteration - burnin, :] = to_theta(z)
        accept_rates.append(accepted_total / total)
        final_scales.append(float(np.exp(log_scale)))

    flat = chain_values.reshape(chains * draws, 3)
    samples = pd.DataFrame(flat, columns=names)
    samples.insert(0, "draw", np.tile(np.arange(1, draws + 1), chains))
    samples.insert(0, "chain", np.repeat(np.arange(1, chains + 1), draws))
    samples["mean_rsv_immunity_days"] = 7.0 / samples["omega_r0_per_week"]

    rhat = _split_rhat(chain_values)
    ess = _ess_initial_positive(chain_values)
    mle_outside = not (lo_o <= float(theta_mle["omega_r0"]) <= hi_o)
    acceptance_ok = all(0.10 <= rate <= 0.60 for rate in accept_rates)
    converged = bool(np.all(rhat < 1.10) and np.all(ess >= 100) and acceptance_ok and not mle_outside)
    diagnostics = {
        "chains": chains, "draws_per_chain": draws, "burnin_per_chain": burnin, "seed": seed,
        "acceptance_rate_by_chain": accept_rates,
        "final_proposal_scale_by_chain": final_scales,
        "proposal_sd_transformed_initial": proposal,
        "split_rhat": {name: float(value) for name, value in zip(names, rhat)},
        "ess_initial_positive": {name: float(value) for name, value in zip(names, ess)},
        "acceptance_rates_in_expected_range": acceptance_ok,
        "saved_mle_omega_outside_prior": mle_outside,
        "convergence_gate_passed": converged,
        "prior": {
            "beta_r0": {"distribution": "Uniform", "lower": lo_b, "upper": hi_b},
            "omega_r0_per_week": {"distribution": "Uniform", "lower": lo_o, "upper": hi_o,
                                     "source_interpretation": "literature-informed scenario range, not a universal biological interval"},
            "r0_r": {"distribution": "Uniform", "lower": lo_r, "upper": hi_r},
        },
        "conditional_parameters": names,
        "fixed_at_saved_MLE": "All other M1 parameters; nuisance-parameter uncertainty is omitted.",
    }
    return samples, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--burnin", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="100-draw software smoke run, not inferential output.")
    args = parser.parse_args()
    cfg = load_config()
    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    fits = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    meta = json.loads((ROOT / "results/tables/fit_run_metadata.json").read_text())
    if meta.get("quick_smoke_fit") or "M1_climate" not in fits:
        raise RuntimeError("A completed full-data M1 fit is required")
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    fast_ll = prepare_fast_likelihood(cov, data, fixed=fixed, substeps=substeps,
                                      mask=np.ones(len(data["tests_f"]), dtype=bool))
    baseline = fits["M1_climate"]["theta"]
    draws = 100 if args.quick else args.draws
    burnin = 100 if args.quick else args.burnin
    samples, diagnostics = sample_conditional_posterior(
        fast_ll, baseline, draws=draws, burnin=burnin, seed=args.seed, chains=4 if args.quick else args.chains)
    out_dir = ROOT / "results/bayesian_conditional"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples.to_csv(out_dir / "m1_conditional_posterior_samples.csv", index=False)
    exploratory_summaries = {}
    for col in ["beta_r0", "omega_r0_per_week", "mean_rsv_immunity_days", "r0_r"]:
        exploratory_summaries[col] = {"median": float(samples[col].median()),
                                      "q025": float(samples[col].quantile(0.025)),
                                      "q975": float(samples[col].quantile(0.975))}
    summaries = exploratory_summaries if diagnostics["convergence_gate_passed"] and not args.quick else None
    payload = {
        "analysis": "conditional_M1_three_parameter_random_walk_Metropolis",
        "source_run_signature": meta.get("run_signature"),
        "quick_smoke": bool(args.quick),
        "not_a_full_bayesian_fit": True,
        "limitations": [
            "Only beta_r0, omega_r0 and r0_r are sampled; all other parameters are fixed at the saved MLE.",
            "Posterior intervals are conditional and omit nuisance-parameter uncertainty.",
            "The omega_r0 prior range is a literature-informed sensitivity choice, not a universal biological truth.",
            "All chains condition on the other M1 parameters fixed at the saved MLE; this is not full-model Bayesian inference.",
            "Quantiles are reported as inferential conditional intervals only if the multi-chain convergence gate passes; otherwise only exploratory quantiles are retained.",
        ],
        "diagnostics": diagnostics, "posterior_intervals_reportable": bool(summaries is not None),
        "conditional_quantiles": summaries,
        "exploratory_quantiles_not_for_inference": exploratory_summaries,
        "saved_mle": {k: float(baseline[k]) for k in ["beta_r0", "omega_r0", "r0_r"]},
        "saved_mle_omega_outside_prior": bool(not (OMEGA_BOUNDS[0] <= baseline["omega_r0"] <= OMEGA_BOUNDS[1])),
    }
    (out_dir / "m1_conditional_posterior_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
