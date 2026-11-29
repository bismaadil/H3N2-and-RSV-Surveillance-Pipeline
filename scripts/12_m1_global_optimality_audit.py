#!/usr/bin/env python3
"""Independent global-search audit for M1_climate.

This script does NOT mathematically certify a global optimum. It applies several
complementary global-search algorithms over the complete transformed parameter
box, then independently polishes and checks the best point. It saves a complete
search log and a transparent numerical-evidence assessment.

Methods:
  * deterministic unbiased DIRECT (box-partition global search)
  * Sobol-initialised differential evolution with two strategies
  * dual annealing (independent stochastic global-search family)
  * optional Sobol multi-start local basin audit

A formal proof would require validated interval/global bounds for the complete
ODE-likelihood objective; none of these finite floating-point searches alone
provides that proof.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, dual_annealing, direct, minimize
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import qmc

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))

from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.inference import _from_unit, _to_unit
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model

MODEL_NAME = "M1_climate"
OUT = ROOT / "results" / "global_optimality"


def dump_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct-maxfun", type=int, default=120000)
    ap.add_argument("--direct-maxiter", type=int, default=5000)
    ap.add_argument("--de-maxiter", type=int, default=400)
    ap.add_argument("--de-popsize", type=int, default=12)
    ap.add_argument("--anneal-maxfun", type=int, default=80000)
    ap.add_argument("--local-starts", type=int, default=32)
    ap.add_argument("--skip-local-basin-audit", action="store_true")
    ap.add_argument("--methods", nargs="+", default=["direct", "de", "anneal", "local"])
    args = ap.parse_args()

    cfg = load_config()
    meta = json.loads((ROOT / "results/tables/fit_run_metadata.json").read_text())
    saved = json.loads((ROOT / "results/tables/fit_results.json").read_text())
    if meta.get("quick_smoke_fit") or MODEL_NAME not in saved:
        raise RuntimeError("A completed full-data M1 fit is required.")
    if meta.get("sequence_reference_numbering_verified"):
        raise RuntimeError("This audit expects the released non-sequence M1 definition; run signature changed.")

    master = pd.read_csv(ROOT / "data/processed/master_weekly.csv", parse_dates=["week_start"])
    cov, data, _, fixed, substeps = prepare_for_diagnostics(master, cfg)
    n = len(data["tests_f"])
    mask = np.ones(n, dtype=bool)
    ll = prepare_fast_likelihood(cov, data, fixed=fixed, substeps=substeps, mask=mask)
    names = list(model.MODELS[MODEL_NAME])
    bounds = [(0.0, 1.0)] * len(names)

    BASE_THETA = {
        "beta_f0": 2.0, "beta_r0": 1.5, "season_f_sin": 0.0, "season_f_cos": 0.0,
        "season_r_sin": 0.0, "season_r_cos": 0.0, "omega_f0": 1/90, "omega_r0": 1/60,
        "a_f": 0.0, "a_r": 0.0, "phi_rf": 0.0, "phi_fr": 0.0,
        "theta_seq": 0.0, "theta_e": 0.0, "q_f": 50.0, "q_r": 50.0,
        "k_f": 30.0, "k_r": 30.0, "i0_f": 1e-3, "i0_r": 1e-3,
        "r0_f": 0.35, "r0_r": 0.40,
    }
    def unpack(u):
        theta = dict(BASE_THETA)
        theta.update({name: _from_unit(name, float(value)) for name, value in zip(names, u)})
        return theta

    def objective(u):
        return -ll(unpack(u))

    baseline = saved[MODEL_NAME]
    baseline_theta = baseline["theta"]
    baseline_u = np.asarray([_to_unit(name, baseline_theta[name]) for name in names], dtype=float)
    baseline_loglik = float(ll(baseline_theta))
    baseline_aic = float(model.aic(baseline_loglik, len(names)))
    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    candidates: list[tuple[str, np.ndarray, float]] = [("published_v2.3_baseline", baseline_u, -baseline_loglik)]
    started = time.time()

    def save_progress(label, **extra):
        dump_json(OUT / "progress.json", {"status": "running", "label": label,
            "elapsed_seconds": time.time() - started, "baseline_loglik": baseline_loglik,
            "best_loglik_so_far": -min(v[2] for v in candidates), **extra})

    if "direct" in args.methods:
        for locally_biased in (False, True):
            label = "DIRECT_unbiased" if not locally_biased else "DIRECT_L_locally_biased"
            cp = OUT / f"{label}.json"
            if cp.exists():
                old = json.loads(cp.read_text())
                if old.get("run_signature") == meta["run_signature"]:
                    u = np.asarray(old["x_unit"], dtype=float)
                    candidates.append((label + "_checkpoint", u, float(old["objective"])))
                    records.append(old)
                    print(f"Reusing {label} checkpoint: logLik={-old['objective']:.6f}", flush=True)
                    continue
            tick = time.time()
            best_so_far = [baseline_loglik]
            calls = [0]
            def f(u):
                calls[0] += 1
                val = objective(u)
                if -val > best_so_far[0]:
                    best_so_far[0] = -val
                return val
            def cb(x):
                if calls[0] % 5000 < 40:
                    print(f"[{label}] nfev~{calls[0]} best logLik={best_so_far[0]:.6f}", flush=True)
                    save_progress(label, function_evaluations=calls[0])
            print(f"\nStarting {label}; maxfun={args.direct_maxfun}", flush=True)
            res = direct(f, bounds, maxfun=args.direct_maxfun, maxiter=args.direct_maxiter,
                         locally_biased=locally_biased, eps=1e-4, vol_tol=1e-14,
                         len_tol=1e-5, callback=cb)
            row = {"method": label, "success": bool(res.success), "message": str(res.message),
                   "objective": float(res.fun), "logLik": float(-res.fun), "AIC": float(model.aic(-res.fun, len(names))),
                   "nfev": int(res.nfev), "nit": int(res.nit), "elapsed_seconds": time.time()-tick,
                   "x_unit": np.asarray(res.x).tolist(), "run_signature": meta["run_signature"]}
            dump_json(cp, row)
            records.append(row); candidates.append((label, np.asarray(res.x), float(res.fun)))
            print(f"{label} finished: logLik={-res.fun:.6f}, nfev={res.nfev}, success={res.success}", flush=True)

    if "de" in args.methods:
        de_specs = [
            ("DE_Sobol_rand1bin", "rand1bin", 2201),
            ("DE_Halton_rand2bin", "rand2bin", 2202),
            ("DE_Sobol_best1bin", "best1bin", 2203),
        ]
        for label, strategy, seed in de_specs:
            cp = OUT / f"{label}.json"
            if cp.exists():
                old = json.loads(cp.read_text())
                if old.get("run_signature") == meta["run_signature"]:
                    u = np.asarray(old["x_unit"], dtype=float)
                    candidates.append((label + "_checkpoint", u, float(old["objective"])))
                    records.append(old); print(f"Reusing {label} checkpoint: logLik={-old['objective']:.6f}", flush=True)
                    continue
            init = "halton" if "Halton" in label else "sobol"
            tick = time.time(); best_so_far = [baseline_loglik]; gen = [0]
            def cb(xk, convergence=0.0):
                gen[0] += 1
                if gen[0] == 1 or gen[0] % 25 == 0:
                    val = -objective(xk)
                    best_so_far[0] = max(best_so_far[0], val)
                    print(f"[{label}] generation {gen[0]} best logLik={best_so_far[0]:.6f}", flush=True)
                    save_progress(label, generation=gen[0])
                return False
            print(f"\nStarting {label}; strategy={strategy}; init={init}; popsize={args.de_popsize}; maxiter={args.de_maxiter}", flush=True)
            res = differential_evolution(objective, bounds, strategy=strategy,
                maxiter=args.de_maxiter, popsize=args.de_popsize, tol=1e-8, atol=1e-8,
                mutation=(0.45, 1.4), recombination=0.8, seed=seed, init=init,
                x0=baseline_u, polish=False, updating="immediate", workers=1, callback=cb)
            row = {"method": label, "success": bool(res.success), "message": str(res.message),
                   "objective": float(res.fun), "logLik": float(-res.fun), "AIC": float(model.aic(-res.fun, len(names))),
                   "nfev": int(res.nfev), "nit": int(res.nit), "elapsed_seconds": time.time()-tick,
                   "x_unit": np.asarray(res.x).tolist(), "run_signature": meta["run_signature"]}
            dump_json(cp, row); records.append(row); candidates.append((label, np.asarray(res.x), float(res.fun)))
            print(f"{label} finished: logLik={-res.fun:.6f}, nfev={res.nfev}, success={res.success}", flush=True)

    if "anneal" in args.methods:
        for seed in (3301, 3302):
            label = f"dual_annealing_seed{seed}"
            cp = OUT / f"{label}.json"
            if cp.exists():
                old = json.loads(cp.read_text())
                if old.get("run_signature") == meta["run_signature"]:
                    u = np.asarray(old["x_unit"], dtype=float)
                    candidates.append((label + "_checkpoint", u, float(old["objective"])))
                    records.append(old); print(f"Reusing {label} checkpoint: logLik={-old['objective']:.6f}", flush=True)
                    continue
            tick = time.time(); calls = [0]; best_seen = [baseline_loglik]
            def f(u):
                calls[0] += 1
                val = objective(u)
                if -val > best_seen[0]: best_seen[0] = -val
                if calls[0] % 10000 == 0:
                    print(f"[{label}] evaluations={calls[0]} best logLik={best_seen[0]:.6f}", flush=True)
                return val
            print(f"\nStarting {label}; maxfun={args.anneal_maxfun}", flush=True)
            res = dual_annealing(f, bounds, maxiter=5000, maxfun=args.anneal_maxfun,
                seed=seed, x0=baseline_u,
                minimizer_kwargs={"method": "L-BFGS-B", "bounds": bounds,
                                  "options": {"maxiter": 1200, "ftol": 1e-12, "maxls": 40}})
            row = {"method": label, "success": bool(res.success), "message": str(res.message),
                   "objective": float(res.fun), "logLik": float(-res.fun), "AIC": float(model.aic(-res.fun, len(names))),
                   "nfev": int(res.nfev), "nit": int(res.nit), "elapsed_seconds": time.time()-tick,
                   "x_unit": np.asarray(res.x).tolist(), "run_signature": meta["run_signature"]}
            dump_json(cp, row); records.append(row); candidates.append((label, np.asarray(res.x), float(res.fun)))
            print(f"{label} finished: logLik={-res.fun:.6f}, nfev={res.nfev}, success={res.success}", flush=True)

    # Global best across all candidate methods, then independent local polishers.
    best_label, best_u, best_fun = min(candidates, key=lambda item: item[2])
    polished = []
    for method in ("L-BFGS-B", "Powell"):
        tick = time.time()
        options = ({"maxiter": 5000, "ftol": 1e-13, "gtol": 1e-7, "maxls": 50}
                   if method == "L-BFGS-B" else {"maxiter": 5000, "xtol": 1e-8, "ftol": 1e-10})
        res = minimize(objective, best_u, method=method, bounds=bounds, options=options)
        polished.append({"method": method, "success": bool(res.success), "message": str(res.message),
                         "objective": float(res.fun), "logLik": float(-res.fun),
                         "nfev": int(res.nfev), "nit": int(getattr(res, "nit", -1)),
                         "elapsed_seconds": time.time()-tick, "x_unit": np.asarray(res.x).tolist()})
        if res.fun < best_fun:
            best_fun = float(res.fun); best_u = np.asarray(res.x); best_label = method + "_polish"
        print(f"Polish {method}: logLik={-res.fun:.9f}, success={res.success}", flush=True)

    if "local" in args.methods and not args.skip_local_basin_audit:
        local_rows = []
        sampler = qmc.Sobol(d=len(names), scramble=True, seed=4401)
        points = sampler.random(args.local_starts)
        for i, x0 in enumerate(points):
            tick = time.time()
            res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 1200, "ftol": 1e-10, "maxls": 40})
            row = {"start": i, "success": bool(res.success), "message": str(res.message),
                   "logLik": float(-res.fun), "AIC": float(model.aic(-res.fun, len(names))),
                   "nfev": int(res.nfev), "elapsed_seconds": time.time()-tick}
            local_rows.append(row)
            if res.fun < best_fun:
                best_fun = float(res.fun); best_u = np.asarray(res.x); best_label = f"sobol_local_{i}"
            if (i+1) % 4 == 0:
                print(f"Sobol local basin audit {i+1}/{args.local_starts}; best logLik={-best_fun:.9f}", flush=True)
        pd.DataFrame(local_rows).to_csv(OUT / "sobol_local_basin_starts.csv", index=False)
        dump_json(OUT / "sobol_local_basin_summary.json", {
            "n_starts": len(local_rows), "n_converged": sum(r["success"] for r in local_rows),
            "basin_counts_rounded_0.1_loglik": pd.Series([round(r["logLik"], 1) for r in local_rows]).value_counts().to_dict(),
            "best_loglik": max(r["logLik"] for r in local_rows), "rows": local_rows})

    # Hessian in unit coordinates around selected point; positive eigenvalues support
    # a strict local minimum of negative log likelihood, not global optimality.
    h = 2e-4
    def gradient(x):
        x = np.asarray(x, dtype=float); g = np.zeros_like(x)
        for j in range(len(x)):
            xp=x.copy(); xm=x.copy(); xp[j]=min(1.0,x[j]+h); xm[j]=max(0.0,x[j]-h)
            denom=xp[j]-xm[j]
            g[j]=(objective(xp)-objective(xm))/denom
        return g
    H = approx_derivative(gradient, best_u, method="3-point", rel_step=5e-4)
    H = 0.5*(H+H.T)
    eig = np.linalg.eigvalsh(H)
    grad = gradient(best_u)
    theta = unpack(best_u)
    best_ll = float(ll(theta))
    summary = {
        "run_signature": meta["run_signature"], "model": MODEL_NAME,
        "parameter_names": names, "parameter_bounds_unit": [0.0, 1.0],
        "baseline_loglik": baseline_loglik, "baseline_AIC": baseline_aic,
        "best_method": best_label, "best_loglik": best_ll,
        "best_AIC": float(model.aic(best_ll, len(names))),
        "improvement_over_baseline_loglik": best_ll-baseline_loglik,
        "best_theta": theta,
        "global_search_records": records,
        "local_polish_records": polished,
        "local_basin_audit_file": "sobol_local_basin_starts.csv" if (OUT/"sobol_local_basin_starts.csv").exists() else None,
        "gradient_inf_norm_unit": float(np.linalg.norm(grad, ord=np.inf)),
        "hessian_eigenvalues_unit": eig.tolist(),
        "hessian_min_eigenvalue": float(eig.min()),
        "hessian_positive_definite_at_selected_point": bool(eig.min()>0),
        "selected_parameters_strictly_inside_box": bool(np.all(best_u>1e-6) and np.all(best_u<1-1e-6)),
        "total_elapsed_seconds": time.time()-started,
        "formal_global_optimality_proven": False,
        "interpretation": (
            "Best numerically verified M1 solution found by the recorded deterministic and stochastic global-search methods, "
            "independent local basin starts and local refinements. This is not a mathematical global-optimality certificate. "
            "A formal proof would require validated interval bounds/branch-and-bound for the full ODE likelihood over the 18-D box."
        )
    }
    dump_json(OUT / "m1_global_optimality_audit.json", summary)
    pd.DataFrame([{k:r.get(k) for k in ["method","success","message","logLik","AIC","nfev","nit","elapsed_seconds"]}
                  for r in records]).to_csv(OUT / "global_search_results.csv", index=False)
    print("\n=== M1 GLOBAL OPTIMALITY AUDIT SUMMARY ===", flush=True)
    print(json.dumps({k:summary[k] for k in ["best_method","baseline_loglik","best_loglik","best_AIC",
        "improvement_over_baseline_loglik","gradient_inf_norm_unit","hessian_min_eigenvalue",
        "hessian_positive_definite_at_selected_point","formal_global_optimality_proven","total_elapsed_seconds"]},indent=2),flush=True)


if __name__ == "__main__":
    main()
