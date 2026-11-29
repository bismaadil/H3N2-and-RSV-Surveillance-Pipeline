#!/usr/bin/env python3
"""Conditional posterior for (beta_r0, omega_r0, r0_r) with an adaptive-covariance sampler.

Why a second sampler: the beta_r0 / r0_r pair lies on a narrow correlated ridge (a larger
transmission coefficient compensates for a smaller susceptible pool).  Isotropic random-walk
Metropolis (scripts/30) cannot move along that ridge, so its R-hat stays far above 1.  This script

  * starts chains from DISPERSED points drawn from the prior (not from one common point),
  * learns the posterior covariance during burn-in (Haario-style adaptive Metropolis) and freezes it,
  * runs under TWO priors on RSV waning so the dependence on the prior is visible:
      "literature"  : reinfection 1.0-5.8 per year  (immunity 0.17-1.0 years)  [scripts/30 prior]
      "model_bounds": the model's own bounds           (immunity 0.2-4.0 years)
  * applies a strict gate (R-hat < 1.05, ESS >= 400, no pile-up at a prior edge).

It is still CONDITIONAL on the other 15 M1 parameters held at the saved constrained MLE.  A pass
means "the sampler converged for this conditional target", not "full Bayesian inference".
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))

from h3n2_rsv.config import load_config  # noqa: E402
from h3n2_rsv.diagnostics import prepare_for_diagnostics  # noqa: E402
from h3n2_rsv.numba_backend import prepare_fast_likelihood  # noqa: E402


def _load30():
    spec = importlib.util.spec_from_file_location("bayes30", CODE_ROOT / "scripts/30_bayesian_conditional_m1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load30()
PRIORS = {
    "literature": {"omega": B.OMEGA_BOUNDS},
    "model_bounds": {"omega": (1 / 208, 1 / 10)},
}
NAMES = ["beta_r0", "omega_r0_per_week", "r0_r"]


def run_chains(loglik, theta_mle, omega_bounds, chains, burnin, draws, seed, start="dispersed"):
    rng = np.random.default_rng(seed)
    lo_b, hi_b = B.BETA_BOUNDS
    lo_o, hi_o = omega_bounds
    lo_r, hi_r = B.R0_BOUNDS

    def target(z):
        beta, omega, r0 = B.to_theta(z)
        if not (lo_b < beta < hi_b and lo_o < omega < hi_o and lo_r < r0 < hi_r):
            return -np.inf
        th = dict(theta_mle)
        th.update(beta_r0=beta, omega_r0=omega, r0_r=r0)
        ll = float(loglik(th))
        if not np.isfinite(ll) or ll <= -1e11:
            return -np.inf
        return ll + B.log_jacobian(beta, omega, r0)

    def dispersed_start():
        for _ in range(500):
            if start == "near_mle":  # explore the dominant mode only; documented in the report
                z = np.array([np.log(theta_mle["beta_r0"]) + rng.normal(0, 0.25),
                              np.log(np.clip(theta_mle["omega_r0"], lo_o * 1.2, hi_o * 0.8)) + rng.normal(0, 0.25),
                              logit(np.clip(theta_mle["r0_r"], lo_r * 1.1, hi_r * 0.99)) + rng.normal(0, 0.25)])
            else:
                z = np.array([np.log(rng.uniform(lo_b, hi_b)), np.log(rng.uniform(lo_o, hi_o)),
                              logit(rng.uniform(lo_r, hi_r))])
            t = target(z)
            if np.isfinite(t):
                return z, t
        raise RuntimeError("no finite start found inside the prior")

    out = np.empty((chains, draws, 3))
    acc = []
    d = 3
    for c in range(chains):
        z, cur = dispersed_start()
        cov = np.diag([0.05, 0.05, 0.05]) ** 2
        hist = [z.copy()]
        accepted = 0
        total = burnin + draws
        for it in range(total):
            cand = rng.multivariate_normal(z, (2.38 ** 2 / d) * cov + 1e-8 * np.eye(d))
            prop = target(cand)
            if np.log(rng.uniform()) < prop - cur:
                z, cur = cand, prop
                accepted += 1
            if it < burnin:
                hist.append(z.copy())
                if (it + 1) % 100 == 0 and len(hist) > 200:
                    h = np.asarray(hist[len(hist) // 2:])
                    cov = np.cov(h.T) + 1e-10 * np.eye(d)
            else:
                out[c, it - burnin] = B.to_theta(z)
        acc.append(accepted / total)
    return out, acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--burnin", type=int, default=6000)
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--start", choices=["dispersed", "near_mle"], default="dispersed",
                    help="near_mle explores only the dominant mode; dispersed exposes multimodality")
    ap.add_argument("--tag", default="")
    ap.add_argument("--priors", nargs="+", default=list(PRIORS), choices=list(PRIORS))
    a = ap.parse_args()

    cfg = load_config()
    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    fits = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    ll = prepare_fast_likelihood(cov, data, fixed=fixed, substeps=substeps)
    mle = fits["M1_climate"]["theta"]

    outdir = ROOT / "results/bayesian_conditional/adaptive"
    outdir.mkdir(parents=True, exist_ok=True)
    report = {"analysis": "conditional_M1_adaptive_covariance_Metropolis", "conditional_on": "other 15 M1 parameters fixed at saved constrained MLE",
              "not_a_full_bayesian_fit": True, "seed": a.seed, "start": a.start, "gate": {"rhat_max": 1.05, "ess_min": 400, "edge_pileup_max": 0.20},
              "priors": {}}
    for name in a.priors:
        lo_o, hi_o = PRIORS[name]["omega"]
        chains, acc = run_chains(ll, mle, (lo_o, hi_o), a.chains, a.burnin, a.draws, a.seed, a.start)
        rhat = B._split_rhat(chains)
        ess = B._ess_initial_positive(chains)
        flat = chains.reshape(-1, 3)
        om = flat[:, 1]
        width = np.log(hi_o / lo_o)
        edge = float(np.mean((np.log(om / lo_o) < 0.03 * width) | (np.log(hi_o / om) < 0.03 * width)))
        passed = bool(np.all(rhat < 1.05) and np.all(ess >= 400) and edge <= 0.20)
        df = pd.DataFrame(flat, columns=NAMES)
        df.insert(0, "chain", np.repeat(np.arange(1, a.chains + 1), a.draws))
        df["mean_rsv_immunity_years"] = 1.0 / df["omega_r0_per_week"] / 52.1775
        df.to_csv(outdir / f"samples_{name}{a.tag}.csv", index=False)
        q = {c: [float(df[c].quantile(x)) for x in (0.025, 0.5, 0.975)] for c in NAMES + ["mean_rsv_immunity_years"]}
        report["priors"][name] = {
            "omega_prior_per_week": [lo_o, hi_o], "acceptance_by_chain": acc,
            "split_rhat": dict(zip(NAMES, map(float, rhat))), "ess": dict(zip(NAMES, map(float, ess))),
            "fraction_of_omega_draws_within_3pct_of_a_prior_edge": edge,
            "gate_passed": passed,
            "quantiles_2.5_50_97.5": q if passed else None,
            "exploratory_quantiles_not_for_inference": None if passed else q,
        }
        print(f"{name}: gate_passed={passed} rhat={np.round(rhat, 3)} ess={np.round(ess, 0)} edge={edge:.2f}", flush=True)
    (outdir / f"adaptive_summary{a.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
