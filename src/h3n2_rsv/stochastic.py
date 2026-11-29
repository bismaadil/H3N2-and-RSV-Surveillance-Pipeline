"""Stochastic tau-leap companion to the deterministic 25-state SEITR model.

This is an operator-split, binomial tau-leap approximation, not an exact CTMC.
F and RSV transitions are applied sequentially within each substep; convergence
should be checked by repeating at finer substeps. All counts are integer and
population mass is conserved exactly.
"""
from __future__ import annotations

import numpy as np

from . import model


def _transition_axis(
    counts: np.ndarray,
    *,
    axis: int,
    rates: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Apply one set of competing one-step transitions along an axis."""
    moved = np.zeros_like(counts)
    incidence = 0
    for i in range(5):
        for j in range(5):
            n = int(counts[i, j])
            if n <= 0:
                continue
            rate = float(rates[i, j])
            if rate <= 0:
                moved[i, j] += n
                continue
            probability = float(-np.expm1(-rate * dt))
            probability = float(np.clip(probability, 0.0, 1.0))
            transitioned = int(rng.binomial(n, probability))
            retained = n - transitioned
            moved[i, j] += retained
            if transitioned:
                if axis == 0:
                    moved[(i + 1) % 5, j] += transitioned
                    if i == 0:
                        incidence += transitioned
                else:
                    moved[i, (j + 1) % 5] += transitioned
                    if j == 0:
                        incidence += transitioned
    return moved, incidence


def simulate_tau_leap(
    theta: dict,
    cov: dict[str, np.ndarray],
    n_weeks: int,
    *,
    population_size: int = 100_000,
    fixed: dict | None = None,
    substeps: int = 16,
    seed: int = 1,
) -> dict:
    """Simulate integer joint compartments with a binomial tau-leap scheme.

    Returns weekly incident counts and integer joint state counts. The initial
    state is sampled from the same independent marginal distributions used by
    the deterministic model. Simulation is conditional on fixed theta/covariates.
    """
    if population_size < 100:
        raise ValueError("population_size must be at least 100 for this demonstration")
    if n_weeks < 1 or substeps < 1:
        raise ValueError("n_weeks and substeps must be positive")
    fixed_rates = {**model.DEFAULT_FIXED, **(fixed or {})}
    rng = np.random.default_rng(seed)

    pf = np.array([
        1.0 - theta["r0_f"] - 2.0 * theta["i0_f"],
        theta["i0_f"], theta["i0_f"], 0.0, theta["r0_f"],
    ])
    pr = np.array([
        1.0 - theta["r0_r"] - 2.0 * theta["i0_r"],
        theta["i0_r"], theta["i0_r"], 0.0, theta["r0_r"],
    ])
    if (pf < 0).any() or (pr < 0).any():
        raise ValueError("Initial susceptible fractions are negative; check i0/r0 parameters")
    initial_prob = np.outer(pf, pr).ravel()
    initial_prob = initial_prob / initial_prob.sum()
    counts = rng.multinomial(population_size, initial_prob).reshape(5, 5)

    dt = 1.0 / substeps
    incidence = np.zeros((n_weeks, 2), dtype=np.int64)
    state_history = np.zeros((n_weeks + 1, 25), dtype=np.int64)
    state_history[0] = counts.ravel()

    for week in range(n_weeks):
        for step in range(substeps):
            t = week + step * dt
            climate = model._interpolate(np.asarray(cov["climate"], float), t)
            season_sin = model._interpolate(np.asarray(cov["season_sin"], float), t)
            season_cos = model._interpolate(np.asarray(cov["season_cos"], float), t)
            ep = model._interpolate(np.asarray(cov.get("ep", np.zeros(n_weeks)), float), t)
            esm = model._interpolate(np.asarray(cov.get("esm", np.zeros(n_weeks)), float), t)

            beta_f = np.exp(np.clip(
                np.log(theta["beta_f0"]) - theta.get("a_f", 0.0) * climate
                + theta["season_f_sin"] * season_sin + theta["season_f_cos"] * season_cos,
                -20, 20,
            ))
            beta_r = np.exp(np.clip(
                np.log(theta["beta_r0"]) - theta.get("a_r", 0.0) * climate
                + theta["season_r_sin"] * season_sin + theta["season_r_cos"] * season_cos,
                -20, 20,
            ))
            omega_f = theta["omega_f0"] * np.exp(np.clip(
                theta.get("theta_seq", 0.0) * ep + theta.get("theta_e", 0.0) * esm, -10, 10
            ))
            omega_r = theta["omega_r0"]

            infectious_f = float(counts[2, :].sum() / population_size)
            lambda_f = beta_f * infectious_f
            rates_f = np.zeros((5, 5), dtype=float)
            for a in range(5):
                for b in range(5):
                    if a == 0:
                        modifier = 1.0 - theta.get("phi_rf", 0.0) if b in (2, 3) else 1.0
                        rates_f[a, b] = lambda_f * modifier
                    elif a == 1:
                        rates_f[a, b] = fixed_rates["kappa_f"]
                    elif a == 2:
                        rates_f[a, b] = fixed_rates["gamma_f"]
                    elif a == 3:
                        rates_f[a, b] = fixed_rates["tau_f"]
                    else:
                        rates_f[a, b] = omega_f
            counts, inc_f = _transition_axis(counts, axis=0, rates=rates_f, dt=dt, rng=rng)

            infectious_r = float(counts[:, 2].sum() / population_size)
            lambda_r = beta_r * infectious_r
            rates_r = np.zeros((5, 5), dtype=float)
            for a in range(5):
                for b in range(5):
                    if b == 0:
                        modifier = 1.0 - theta.get("phi_fr", 0.0) if a in (2, 3) else 1.0
                        rates_r[a, b] = lambda_r * modifier
                    elif b == 1:
                        rates_r[a, b] = fixed_rates["kappa_r"]
                    elif b == 2:
                        rates_r[a, b] = fixed_rates["gamma_r"]
                    elif b == 3:
                        rates_r[a, b] = fixed_rates["tau_r"]
                    else:
                        rates_r[a, b] = omega_r
            counts, inc_r = _transition_axis(counts, axis=1, rates=rates_r, dt=dt, rng=rng)
            incidence[week, 0] += inc_f
            incidence[week, 1] += inc_r
            if int(counts.sum()) != population_size:
                raise RuntimeError("Stochastic transition step failed population-mass conservation")

        state_history[week + 1] = counts.ravel()

    return {
        "incidence_counts": incidence,
        "state_counts": state_history,
        "population_size": int(population_size),
        "substeps_per_week": int(substeps),
        "seed": int(seed),
        "method": "binomial_tau_leap_operator_split_F_then_RSV",
        "note": "Approximate stochastic simulation conditional on fitted parameters; not an exact CTMC or a separately fitted stochastic likelihood.",
    }
