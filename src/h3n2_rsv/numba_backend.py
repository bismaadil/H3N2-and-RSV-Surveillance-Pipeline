"""Numba-compiled CPU backend for repeated likelihood evaluations.

The equations and RK4 update order mirror model.py. This backend exists to avoid
Python interpreter overhead during tens of thousands of optimizer evaluations.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

# theta vector order. Keep in sync with PARAMETER_NAMES below.
PARAMETER_NAMES = (
    "beta_f0", "beta_r0", "season_f_sin", "season_f_cos",
    "season_r_sin", "season_r_cos", "omega_f0", "omega_r0",
    "a_f", "a_r", "phi_rf", "phi_fr", "theta_seq", "theta_e",
    "q_f", "q_r", "k_f", "k_r", "i0_f", "i0_r", "r0_f", "r0_r",
)


@njit(cache=True)
def _interp(arr, t):
    if t <= 0.0:
        return arr[0]
    if t >= len(arr) - 1:
        return arr[len(arr) - 1]
    i = int(t)
    f = t - i
    return arr[i] * (1.0 - f) + arr[i + 1] * f


@njit(cache=True)
def _rhs(y, t, climate, season_sin, season_cos, ep, esm, th, fixed):
    Y = y[:25].reshape((5, 5))
    dY = np.zeros((5, 5), dtype=np.float64)
    c = _interp(climate, t)
    ss = _interp(season_sin, t)
    sc = _interp(season_cos, t)
    e = _interp(ep, t)
    m = _interp(esm, t)

    log_bf = math.log(th[0]) - th[8] * c + th[2] * ss + th[3] * sc
    log_br = math.log(th[1]) - th[9] * c + th[4] * ss + th[5] * sc
    bf = math.exp(min(20.0, max(-20.0, log_bf)))
    br = math.exp(min(20.0, max(-20.0, log_br)))
    omega_f = th[6] * math.exp(min(10.0, max(-10.0, th[12] * e + th[13] * m)))
    omega_r = th[7]
    inf_f = 0.0
    inf_r = 0.0
    for a in range(5):
        for b in range(5):
            inf_f += Y[2, b] if a == 2 else 0.0
            inf_r += Y[a, 2] if b == 2 else 0.0
    lam_f = bf * inf_f
    lam_r = br * inf_r
    inc_f = 0.0
    inc_r = 0.0
    for a in range(5):
        for b in range(5):
            v = Y[a, b]
            if a == 0:
                mod = 1.0 - th[10] if b == 2 or b == 3 else 1.0
                flow = lam_f * mod * v
                dY[a, b] -= flow
                dY[1, b] += flow
                inc_f += flow
            elif a == 1:
                flow = fixed[0] * v
                dY[a, b] -= flow
                dY[2, b] += flow
            elif a == 2:
                flow = fixed[1] * v
                dY[a, b] -= flow
                dY[3, b] += flow
            elif a == 3:
                flow = fixed[4] * v
                dY[a, b] -= flow
                dY[4, b] += flow
            else:
                flow = omega_f * v
                dY[a, b] -= flow
                dY[0, b] += flow

            if b == 0:
                mod = 1.0 - th[11] if a == 2 or a == 3 else 1.0
                flow = lam_r * mod * v
                dY[a, b] -= flow
                dY[a, 1] += flow
                inc_r += flow
            elif b == 1:
                flow = fixed[2] * v
                dY[a, b] -= flow
                dY[a, 2] += flow
            elif b == 2:
                flow = fixed[3] * v
                dY[a, b] -= flow
                dY[a, 3] += flow
            elif b == 3:
                flow = fixed[5] * v
                dY[a, b] -= flow
                dY[a, 4] += flow
            else:
                flow = omega_r * v
                dY[a, b] -= flow
                dY[a, 0] += flow
    out = np.zeros(27, dtype=np.float64)
    out[:25] = dY.ravel()
    out[25] = inc_f
    out[26] = inc_r
    return out


@njit(cache=True)
def _simulate(th, climate, season_sin, season_cos, ep, esm, fixed, substeps):
    n_weeks = len(climate)
    pf = np.array([1.0 - th[20] - 2.0 * th[18], th[18], th[18], 0.0, th[20]], dtype=np.float64)
    pr = np.array([1.0 - th[21] - 2.0 * th[19], th[19], th[19], 0.0, th[21]], dtype=np.float64)
    # Match model.initial_state(): reject non-physical starting marginals instead
    # of allowing negative susceptible fractions into the compiled optimiser.
    if (np.min(pf) < -1e-12 or np.min(pr) < -1e-12 or
            np.min(pf) > 1.0 or np.min(pr) > 1.0 or
            abs(np.sum(pf) - 1.0) > 1e-10 or abs(np.sum(pr) - 1.0) > 1e-10):
        return np.zeros((n_weeks, 2), dtype=np.float64), False
    y = np.zeros(27, dtype=np.float64)
    y[:25] = np.outer(pf, pr).ravel()
    dt = 1.0 / substeps
    incidence = np.zeros((n_weeks, 2), dtype=np.float64)
    for w in range(n_weeks):
        f0 = y[25]
        r0 = y[26]
        for s in range(substeps):
            t = w + s * dt
            k1 = _rhs(y, t, climate, season_sin, season_cos, ep, esm, th, fixed)
            k2 = _rhs(y + 0.5 * dt * k1, t + 0.5 * dt, climate, season_sin, season_cos, ep, esm, th, fixed)
            k3 = _rhs(y + 0.5 * dt * k2, t + 0.5 * dt, climate, season_sin, season_cos, ep, esm, th, fixed)
            k4 = _rhs(y + dt * k3, t + dt, climate, season_sin, season_cos, ep, esm, th, fixed)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        incidence[w, 0] = max(0.0, y[25] - f0)
        incidence[w, 1] = max(0.0, y[26] - r0)
        if not np.isfinite(y).all():
            return incidence, False
        for j in range(25):
            if y[j] < -1e-5:
                return incidence, False
    return incidence, True


@njit(cache=True)
def _bb_logpmf(y, n, p, concentration):
    if concentration <= 0.0 or y < 0.0 or y > n or n < 0.0:
        return -1e12
    p = min(1.0 - 1e-10, max(1e-10, p))
    alpha = p * concentration
    beta = (1.0 - p) * concentration
    return (math.lgamma(n + 1.0) - math.lgamma(y + 1.0) - math.lgamma(n - y + 1.0)
            + math.lgamma(y + alpha) + math.lgamma(n - y + beta) - math.lgamma(n + alpha + beta)
            - math.lgamma(alpha) - math.lgamma(beta) + math.lgamma(alpha + beta))


@njit(cache=True)
def loglik_numba(th, climate, season_sin, season_cos, ep, esm,
                 tests_f, pos_f, tests_r, pos_r, valid_f, valid_r, fixed, substeps):
    incidence, ok = _simulate(th, climate, season_sin, season_cos, ep, esm, fixed, substeps)
    if not ok:
        return -1e12
    total = 0.0
    for i in range(len(climate)):
        if valid_f[i]:
            p = 1.0 - math.exp(-th[14] * incidence[i, 0])
            val = _bb_logpmf(pos_f[i], tests_f[i], p, th[16])
            if val <= -1e11:
                return -1e12
            total += val
        if valid_r[i]:
            p = 1.0 - math.exp(-th[15] * incidence[i, 1])
            val = _bb_logpmf(pos_r[i], tests_r[i], p, th[17])
            if val <= -1e11:
                return -1e12
            total += val
    if not math.isfinite(total):
        return -1e12
    return total


def theta_dict_to_array(theta: dict) -> np.ndarray:
    return np.asarray([float(theta[name]) for name in PARAMETER_NAMES], dtype=np.float64)


def fast_loglik(theta: dict, cov: dict, data: dict, fixed: dict | None = None,
                substeps: int = 8, mask: np.ndarray | None = None) -> float:
    n = len(data["tests_f"])
    if mask is None:
        mask = np.ones(n, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    tests_f = np.asarray(data["tests_f"], dtype=np.float64)
    pos_f = np.asarray(data["pos_f"], dtype=np.float64)
    tests_r = np.asarray(data["tests_r"], dtype=np.float64)
    pos_r = np.asarray(data["pos_r"], dtype=np.float64)
    valid_f = mask & np.isfinite(tests_f) & np.isfinite(pos_f) & (tests_f > 0)
    valid_r = mask & np.isfinite(tests_r) & np.isfinite(pos_r) & (tests_r > 0)
    fixed0 = {"kappa_f": 3.5, "gamma_f": 1.75, "kappa_r": 1.5, "gamma_r": 0.9, "tau_f": 1/3, "tau_r": 1/3}
    fixed0.update(fixed or {})
    fixed_arr = np.asarray([fixed0[k] for k in ("kappa_f", "gamma_f", "kappa_r", "gamma_r", "tau_f", "tau_r")], dtype=np.float64)
    return float(loglik_numba(
        theta_dict_to_array(theta),
        np.asarray(cov["climate"], dtype=np.float64),
        np.asarray(cov["season_sin"], dtype=np.float64),
        np.asarray(cov["season_cos"], dtype=np.float64),
        np.asarray(cov["ep"], dtype=np.float64),
        np.asarray(cov["esm"], dtype=np.float64),
        tests_f, pos_f, tests_r, pos_r, valid_f, valid_r, fixed_arr, int(substeps)))


def prepare_fast_likelihood(cov: dict, data: dict, fixed: dict | None = None,
                            substeps: int = 8, mask: np.ndarray | None = None):
    """Prepare invariant arrays once, then return a low-overhead theta->logLik callable."""
    n = len(data["tests_f"])
    if mask is None:
        mask = np.ones(n, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    tests_f = np.asarray(data["tests_f"], dtype=np.float64)
    pos_f = np.asarray(data["pos_f"], dtype=np.float64)
    tests_r = np.asarray(data["tests_r"], dtype=np.float64)
    pos_r = np.asarray(data["pos_r"], dtype=np.float64)
    valid_f = mask & np.isfinite(tests_f) & np.isfinite(pos_f) & (tests_f > 0)
    valid_r = mask & np.isfinite(tests_r) & np.isfinite(pos_r) & (tests_r > 0)
    fixed0 = {"kappa_f": 3.5, "gamma_f": 1.75, "kappa_r": 1.5, "gamma_r": 0.9, "tau_f": 1/3, "tau_r": 1/3}
    fixed0.update(fixed or {})
    fixed_arr = np.asarray([fixed0[k] for k in ("kappa_f", "gamma_f", "kappa_r", "gamma_r", "tau_f", "tau_r")], dtype=np.float64)
    cov_arr = [np.asarray(cov[k], dtype=np.float64) for k in ("climate", "season_sin", "season_cos", "ep", "esm")]

    def objective(theta: dict) -> float:
        return float(loglik_numba(
            theta_dict_to_array(theta), *cov_arr,
            tests_f, pos_f, tests_r, pos_r, valid_f, valid_r, fixed_arr, int(substeps)))
    return objective
