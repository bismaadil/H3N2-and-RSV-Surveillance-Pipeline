"""Two-pathogen SEITR x SEITR mechanistic model (25 joint compartments + 2 incidence accumulators).

State codes for each pathogen: S=0, E=1, I=2, T=3, R=4.
T is a temporary post-infection state that temporarily reduces susceptibility to the other pathogen.
All rates are per week. The inverse of a transition rate is the corresponding mean waiting time.
"""
from __future__ import annotations
import numpy as np
from scipy.special import gammaln, betaln

PARAMS = {
    "beta_f0": (0.5, 8.0, "log"), "beta_r0": (0.2, 8.0, "log"),
    "season_f_sin": (-2.0, 2.0, "lin"), "season_f_cos": (-2.0, 2.0, "lin"),
    "season_r_sin": (-2.0, 2.0, "lin"), "season_r_cos": (-2.0, 2.0, "lin"),
    "a_f": (-2.0, 2.0, "lin"), "a_r": (-2.0, 2.0, "lin"),
    "omega_f0": (1/520, 1/20, "log"), "omega_r0": (1/208, 1/10, "log"),
    "phi_rf": (0.0, 0.95, "lin"), "phi_fr": (0.0, 0.95, "lin"),
    "theta_seq": (-2.0, 2.0, "lin"), "theta_e": (-2.0, 2.0, "lin"),
    "q_f": (1.0, 1000.0, "log"), "q_r": (1.0, 1000.0, "log"),
    "k_f": (0.2, 1000.0, "log"), "k_r": (0.2, 1000.0, "log"),
    "i0_f": (1e-6, 1e-2, "log"), "i0_r": (1e-6, 1e-2, "log"),
    "r0_f": (0.05, 0.90, "lin"), "r0_r": (0.05, 0.90, "lin"),
}

BASE = ["beta_f0", "beta_r0", "season_f_sin", "season_f_cos", "season_r_sin", "season_r_cos",
        "omega_f0", "omega_r0", "q_f", "q_r", "k_f", "k_r", "i0_f", "i0_r", "r0_f", "r0_r"]
MODELS = {
    "M0_seasonal": BASE,
    "M1_climate": BASE + ["a_f", "a_r"],
    "M2_interference": BASE + ["a_f", "a_r", "phi_rf", "phi_fr"],
    "M3_sequence_novelty": BASE + ["a_f", "a_r", "phi_rf", "phi_fr", "theta_seq"],
    "M3_esm2": BASE + ["a_f", "a_r", "phi_rf", "phi_fr", "theta_e"],
    "M4_combined": BASE + ["a_f", "a_r", "phi_rf", "phi_fr", "theta_seq", "theta_e"],
}
NULL_VALUES = {"a_f": 0.0, "a_r": 0.0, "phi_rf": 0.0, "phi_fr": 0.0, "theta_seq": 0.0, "theta_e": 0.0}
NESTED_IN = {
    "M0_seasonal": [],
    "M1_climate": ["M0_seasonal"],
    "M2_interference": ["M1_climate"],
    "M3_sequence_novelty": ["M2_interference"],
    "M3_esm2": ["M2_interference"],
    "M4_combined": ["M3_sequence_novelty", "M3_esm2"],
}
DEFAULT_FIXED = {"kappa_f": 3.5, "gamma_f": 1.75, "kappa_r": 1.5, "gamma_r": 0.9, "tau_f": 1/3, "tau_r": 1/3}


def initial_state(i0_f: float, r0_f: float, i0_r: float, r0_r: float) -> np.ndarray:
    """Independent initial marginal distributions; returns 27-vector with joint 5x5 state."""
    if min(i0_f, i0_r) <= 0 or min(r0_f, r0_r) < 0:
        raise ValueError("Initial infected and recovered fractions must be non-negative, with infection > 0.")
    if (1 - r0_f - 2*i0_f) < 0 or (1 - r0_r - 2*i0_r) < 0:
        raise ValueError("Initial susceptible fraction became negative; reduce initial infection/recovered fractions.")
    pf = np.array([1-r0_f-2*i0_f, i0_f, i0_f, 0.0, r0_f], dtype=float)
    pr = np.array([1-r0_r-2*i0_r, i0_r, i0_r, 0.0, r0_r], dtype=float)
    y = np.zeros(27, dtype=float)
    y[:25] = np.outer(pf, pr).ravel()
    if not np.isclose(y[:25].sum(), 1.0, atol=1e-10):
        raise AssertionError("Initial joint population fractions do not sum to one.")
    return y


def _interpolate(arr: np.ndarray, t: float) -> float:
    if t <= 0: return float(arr[0])
    if t >= len(arr)-1: return float(arr[-1])
    i = int(t); frac = t-i
    return float(arr[i]*(1-frac) + arr[i+1]*frac)


def _rhs(y: np.ndarray, t: float, cov: dict[str, np.ndarray], theta: dict, fixed: dict) -> np.ndarray:
    Y = y[:25].reshape(5, 5)
    dY = np.zeros((5, 5), dtype=float)
    climate = _interpolate(cov["climate"], t)
    season_sin = _interpolate(cov["season_sin"], t)
    season_cos = _interpolate(cov["season_cos"], t)
    ep = _interpolate(cov["ep"], t)
    esm = _interpolate(cov["esm"], t)

    log_beta_f = np.log(theta["beta_f0"]) - theta.get("a_f", 0.0)*climate + theta["season_f_sin"]*season_sin + theta["season_f_cos"]*season_cos
    log_beta_r = np.log(theta["beta_r0"]) - theta.get("a_r", 0.0)*climate + theta["season_r_sin"]*season_sin + theta["season_r_cos"]*season_cos
    beta_f = np.exp(np.clip(log_beta_f, -20, 20))
    beta_r = np.exp(np.clip(log_beta_r, -20, 20))
    omega_f = theta["omega_f0"] * np.exp(np.clip(theta.get("theta_seq", 0.0)*ep + theta.get("theta_e", 0.0)*esm, -10, 10))
    omega_r = theta["omega_r0"]

    infectious_f = float(Y[2, :].sum())
    infectious_r = float(Y[:, 2].sum())
    lambda_f = beta_f * infectious_f
    lambda_r = beta_r * infectious_r
    incidence_f = 0.0
    incidence_r = 0.0

    for a in range(5):
        for b in range(5):
            value = Y[a, b]
            # Influenza transitions; RSV I/T temporarily reduce influenza susceptibility.
            if a == 0:
                modifier = 1.0 - theta.get("phi_rf", 0.0) if b in (2, 3) else 1.0
                flow = lambda_f * modifier * value
                dY[a, b] -= flow; dY[1, b] += flow; incidence_f += flow
            elif a == 1:
                flow = fixed["kappa_f"] * value; dY[a, b] -= flow; dY[2, b] += flow
            elif a == 2:
                flow = fixed["gamma_f"] * value; dY[a, b] -= flow; dY[3, b] += flow
            elif a == 3:
                flow = fixed["tau_f"] * value; dY[a, b] -= flow; dY[4, b] += flow
            else:
                flow = omega_f * value; dY[a, b] -= flow; dY[0, b] += flow

            # RSV transitions; influenza I/T temporarily reduce RSV susceptibility.
            if b == 0:
                modifier = 1.0 - theta.get("phi_fr", 0.0) if a in (2, 3) else 1.0
                flow = lambda_r * modifier * value
                dY[a, b] -= flow; dY[a, 1] += flow; incidence_r += flow
            elif b == 1:
                flow = fixed["kappa_r"] * value; dY[a, b] -= flow; dY[a, 2] += flow
            elif b == 2:
                flow = fixed["gamma_r"] * value; dY[a, b] -= flow; dY[a, 3] += flow
            elif b == 3:
                flow = fixed["tau_r"] * value; dY[a, b] -= flow; dY[a, 4] += flow
            else:
                flow = omega_r * value; dY[a, b] -= flow; dY[a, 0] += flow
    out = np.zeros(27, dtype=float)
    out[:25] = dY.ravel()
    out[25] = incidence_f
    out[26] = incidence_r
    return out


def simulate(theta: dict, cov: dict[str, np.ndarray], n_weeks: int, fixed: dict | None = None, substeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    fixed = {**DEFAULT_FIXED, **(fixed or {})}
    y = initial_state(theta["i0_f"], theta["r0_f"], theta["i0_r"], theta["r0_r"])
    dt = 1.0 / substeps
    incidence = np.zeros((n_weeks, 2), dtype=float)
    states = np.zeros((n_weeks + 1, 25), dtype=float)
    states[0] = y[:25]
    for w in range(n_weeks):
        cum_f0, cum_r0 = y[25], y[26]
        for s in range(substeps):
            t = w + s*dt
            k1 = _rhs(y, t, cov, theta, fixed)
            k2 = _rhs(y + 0.5*dt*k1, t + 0.5*dt, cov, theta, fixed)
            k3 = _rhs(y + 0.5*dt*k2, t + 0.5*dt, cov, theta, fixed)
            k4 = _rhs(y + dt*k3, t + dt, cov, theta, fixed)
            y = y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        incidence[w, 0] = y[25] - cum_f0
        incidence[w, 1] = y[26] - cum_r0
        states[w+1] = y[:25]
    if not np.isfinite(states).all() or states.min() < -1e-5:
        raise FloatingPointError("ODE produced non-finite or materially negative compartment values.")
    return np.maximum(incidence, 0.0), states


def beta_binomial_logpmf(y: np.ndarray, n: np.ndarray, p: np.ndarray, concentration: float) -> np.ndarray:
    """Beta-Binomial log PMF; p is the marginal mean probability and concentration is alpha+beta."""
    y = np.asarray(y, dtype=float); n = np.asarray(n, dtype=float); p = np.clip(np.asarray(p, dtype=float), 1e-10, 1-1e-10)
    if concentration <= 0:
        raise ValueError("Beta-Binomial concentration must be positive.")
    alpha = p * concentration
    beta = (1.0-p) * concentration
    return (gammaln(n+1)-gammaln(y+1)-gammaln(n-y+1)
            + betaln(y+alpha, n-y+beta)-betaln(alpha, beta))


def expected_positive_probability(theta: dict, cov: dict, n_weeks: int, fixed: dict | None = None, substeps: int = 8):
    incidence, states = simulate(theta, cov, n_weeks, fixed=fixed, substeps=substeps)
    p_f = 1.0 - np.exp(-theta["q_f"] * incidence[:, 0])
    p_r = 1.0 - np.exp(-theta["q_r"] * incidence[:, 1])
    return np.clip(p_f, 1e-10, 1-1e-10), np.clip(p_r, 1e-10, 1-1e-10), incidence, states


def loglik(theta: dict, cov: dict, data: dict, fixed: dict | None = None, substeps: int = 8,
           mask: np.ndarray | None = None) -> float:
    n_weeks = len(data["tests_f"])
    try:
        p_f, p_r, _, _ = expected_positive_probability(theta, cov, n_weeks, fixed, substeps)
    except (FloatingPointError, ValueError, OverflowError):
        return -1e12
    if mask is None: mask = np.ones(n_weeks, dtype=bool)
    total = 0.0
    for suffix, p, k in [("f", p_f, theta["k_f"]), ("r", p_r, theta["k_r"])] :
        n = np.asarray(data[f"tests_{suffix}"], dtype=float)
        y = np.asarray(data[f"pos_{suffix}"], dtype=float)
        valid = mask & np.isfinite(n) & np.isfinite(y) & (n > 0)
        if valid.any():
            if np.any(y[valid] > n[valid]) or np.any(y[valid] < 0) or np.any(n[valid] < 0):
                return -1e12
            total += float(beta_binomial_logpmf(y[valid], n[valid], p[valid], k).sum())
    return total if np.isfinite(total) else -1e12


def aic(log_likelihood: float, n_parameters: int) -> float:
    return 2*n_parameters - 2*log_likelihood
