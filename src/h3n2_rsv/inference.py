"""Multi-start likelihood inference with compiled objective and progress checkpoints."""
from __future__ import annotations
import os

import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, minimize
from . import model
from .numba_backend import prepare_fast_likelihood


def _to_unit(name: str, value: float) -> float:
    lo, hi, scale = model.PARAMS[name]
    if scale == "log":
        return float((np.log(value) - np.log(lo)) / (np.log(hi) - np.log(lo)))
    return float((value - lo) / (hi - lo))


def _from_unit(name: str, value: float) -> float:
    lo, hi, scale = model.PARAMS[name]
    value = float(np.clip(value, 0.0, 1.0))
    if scale == "log":
        return float(np.exp(np.log(lo) + value * (np.log(hi) - np.log(lo))))
    return float(lo + value * (hi - lo))


def _append_jsonl(path: str | Path | None, obj: dict) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as h:
        h.write(json.dumps(obj, default=float) + "\n")
        h.flush()


def _write_checkpoint(path: str | Path | None, payload: dict) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    tmp.replace(p)


def fit_model(model_name: str, cov: dict, data: dict, fixed_rates: dict | None = None,
              fit_mask: np.ndarray | None = None, seed: int = 1, popsize: int = 8,
              maxiter: int = 100, x0: dict | None = None, fixed_vals: dict | None = None,
              substeps: int = 8, use_global: bool = True,
              progress_label: str | None = None, progress_file: str | Path | None = None,
              checkpoint_file: str | Path | None = None) -> dict:
    """Fit one candidate model. DE generations are reported while running.

    Model equations, likelihood, parameter bounds, requested DE settings and multi-start
    design are retained. Only the repeated numerical kernel is compiled with Numba.
    """
    free_all = model.MODELS[model_name]
    fixed_vals = fixed_vals or {}
    free = [x for x in free_all if x not in fixed_vals]
    base_theta = {
        "beta_f0": 2.0, "beta_r0": 1.5, "season_f_sin": 0.0, "season_f_cos": 0.0,
        "season_r_sin": 0.0, "season_r_cos": 0.0, "omega_f0": 1/90, "omega_r0": 1/60,
        "a_f": 0.0, "a_r": 0.0, "phi_rf": 0.0, "phi_fr": 0.0, "theta_seq": 0.0, "theta_e": 0.0,
        "q_f": 50.0, "q_r": 50.0, "k_f": 30.0, "k_r": 30.0,
        "i0_f": 1e-3, "i0_r": 1e-3, "r0_f": 0.35, "r0_r": 0.40,
    }
    base_theta.update(fixed_vals)

    def make_theta(u):
        th = dict(base_theta)
        for name, value in zip(free, u):
            th[name] = _from_unit(name, value)
        return th

    fast_objective = prepare_fast_likelihood(cov, data, fixed=fixed_rates,
                                             substeps=substeps, mask=fit_mask)

    def objective(u):
        return -fast_objective(make_theta(u))

    start_time = time.perf_counter()
    label = progress_label or f"{model_name}/seed-{seed}"
    if use_global and free:
        generation = {"n": 0}
        def de_callback(xk, convergence=0.0):
            generation["n"] += 1
            g = generation["n"]
            if g == 1 or g % 5 == 0 or g == maxiter:
                best_nll = float(objective(xk))
                elapsed = time.perf_counter() - start_time
                msg = {"stage": "differential_evolution", "model": model_name,
                       "seed": int(seed), "generation": int(g), "max_generations": int(maxiter),
                       "best_loglik": float(-best_nll), "convergence": float(convergence),
                       "elapsed_seconds": round(elapsed, 2)}
                print(f"    [{label}] DE generation {g}/{maxiter}; best logLik={-best_nll:.3f}; elapsed={elapsed/60:.1f} min", flush=True)
                _append_jsonl(progress_file, msg)
            # False means continue. This is not an early-stop or reduced-precision mode.
            return False

        x0_unit = None
        if x0 is not None:
            x0_unit = np.asarray([_to_unit(n, x0.get(n, base_theta[n])) for n in free], dtype=float)
        result = differential_evolution(
            objective, [(0.0, 1.0)] * len(free), seed=seed,
            popsize=popsize, maxiter=maxiter, tol=1e-5,
            mutation=(0.4, 1.0), recombination=0.7,
            polish=False, updating="immediate", callback=de_callback,
            x0=x0_unit, workers=1, disp=False)
        print(f"    [{label}] DE finished: generations={result.nit}; evaluations={result.nfev}; message={result.message}", flush=True)
        _append_jsonl(progress_file, {"stage": "de_finished", "model": model_name, "seed": int(seed),
                                     "generations": int(result.nit), "nfev": int(result.nfev),
                                     "success": bool(result.success), "message": str(result.message)})
        candidates = [(result.x, result.fun, "differential_evolution", bool(result.success), str(result.message), int(result.nfev))]

        local_start = time.perf_counter()
        local_iteration = {"n": 0}
        def local_callback(xk):
            local_iteration["n"] += 1
            if local_iteration["n"] % 25 == 0:
                val = float(objective(xk))
                elapsed = time.perf_counter() - local_start
                print(f"    [{label}] L-BFGS-B iteration {local_iteration['n']}; logLik={-val:.3f}; elapsed={elapsed/60:.1f} min", flush=True)
        local = minimize(objective, result.x, method="L-BFGS-B", bounds=[(0, 1)] * len(free),
                         callback=local_callback, options={"maxiter": 500, "ftol": 1e-9, "maxls": 30})
        candidates.append((local.x, local.fun, "L-BFGS-B", bool(local.success), str(local.message), int(local.nfev)))
    else:
        start_theta = dict(base_theta)
        if x0 is not None:
            start_theta.update(x0)
        start = np.asarray([_to_unit(n, start_theta[n]) for n in free], dtype=float)
        local_iteration = {"n": 0}
        def local_only_callback(xk):
            local_iteration["n"] += 1
            if local_iteration["n"] % 50 == 0:
                val = float(objective(xk))
                elapsed = time.perf_counter() - start_time
                print(f"    [{label}] local continuation iteration {local_iteration['n']}/{maxiter}; logLik={-val:.3f}; elapsed={elapsed/60:.1f} min", flush=True)
                _append_jsonl(progress_file, {"stage": "local_continuation", "model": model_name,
                    "seed": int(seed), "iteration": int(local_iteration["n"]),
                    "max_iterations": int(maxiter), "loglik": float(-val),
                    "elapsed_seconds": round(elapsed, 2)})
        local_options = {
            "maxiter": max(1, int(maxiter)),
            "ftol": 1e-9,
            "maxls": 30,
        }
        nuisance_maxfun = os.environ.get("H3N2_NUISANCE_LBFGSB_MAXFUN")
        if nuisance_maxfun:
            nuisance_maxfun = int(nuisance_maxfun)
            if nuisance_maxfun < 15000:
                raise ValueError("H3N2_NUISANCE_LBFGSB_MAXFUN must be at least 15000.")
            local_options["maxfun"] = nuisance_maxfun

        local = minimize(
            objective, start, method="L-BFGS-B",
            bounds=[(0, 1)] * len(free),
            callback=local_only_callback,
            options=local_options,
        )
        candidates = [(local.x, local.fun, "L-BFGS-B", bool(local.success), str(local.message), int(local.nfev))]

    best = min(candidates, key=lambda x: x[1])
    theta = make_theta(best[0])
    elapsed = time.perf_counter() - start_time
    out = {"theta": theta, "loglik": -float(best[1]), "n_parameters": len(free),
           "optimizer": best[2], "optimizer_success": best[3], "optimizer_message": best[4],
           "optimizer_nfev": best[5], "elapsed_seconds": float(elapsed),
           "seed": int(seed), "model": model_name}
    _write_checkpoint(checkpoint_file, out)
    print(f"[{label}] completed in {elapsed/60:.1f} min; logLik={out['loglik']:.3f}; optimizer={out['optimizer']}", flush=True)
    return out


def fit_all(cov, data, fixed_rates=None, fit_mask=None, seeds=3, popsize=8, maxiter=100,
            substeps=8, models_to_fit=None, use_global=True,
            progress_prefix: str | None = None, checkpoint_dir: str | Path | None = None,
            run_signature: str = ""):
    names = models_to_fit or list(model.MODELS)
    results = {}
    checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)

    for name in names:
        parents = [p for p in model.NESTED_IN.get(name, []) if p in results]
        best = None
        seed_logliks = []
        print(f"\n=== Starting {name}: {len(model.MODELS[name])} free parameters; {seeds} independent DE starts ===", flush=True)
        for i in range(seeds):
            seed = 100 + i
            cp = (checkpoint_root / f"{progress_prefix or 'fit'}_{name}_seed{seed}.json") if checkpoint_root else None
            fit = None
            if cp is not None and cp.exists():
                try:
                    saved = json.loads(cp.read_text(encoding="utf-8"))
                    if saved.get("run_signature") == run_signature and saved.get("model") == name:
                        fit = saved["fit"]
                        print(f"[{progress_prefix or 'fit'}] Reusing completed checkpoint for {name}, seed {seed}.", flush=True)
                except (OSError, ValueError, KeyError):
                    fit = None
            if fit is None:
                pf = (Path(str(checkpoint_root.parent / "logs" / f"{progress_prefix or 'fit'}_progress.jsonl")) if checkpoint_root else None)
                if pf:
                    pf.parent.mkdir(parents=True, exist_ok=True)
                fit = fit_model(name, cov, data, fixed_rates=fixed_rates, fit_mask=fit_mask,
                                seed=seed, popsize=popsize, maxiter=maxiter, substeps=substeps,
                                use_global=use_global, progress_label=f"{progress_prefix or 'fit'}/{name}/seed-{seed}",
                                progress_file=pf)
                if cp is not None:
                    _write_checkpoint(cp, {"run_signature": run_signature, "model": name, "fit": fit})
            seed_logliks.append(float(fit["loglik"]))
            if best is None or fit["loglik"] > best["loglik"]:
                best = fit

        for parent in parents:
            parent_theta = results[parent]["theta"]
            cp = (checkpoint_root / f"{progress_prefix or 'fit'}_{name}_warm_{parent}.json") if checkpoint_root else None
            warm_fit = None
            if cp is not None and cp.exists():
                try:
                    saved = json.loads(cp.read_text(encoding="utf-8"))
                    if saved.get("run_signature") == run_signature:
                        warm_fit = saved["fit"]
                        print(f"[{progress_prefix or 'fit'}] Reusing warm-start checkpoint {name} from {parent}.", flush=True)
                except (OSError, ValueError, KeyError):
                    warm_fit = None
            if warm_fit is None:
                warm_fit = fit_model(name, cov, data, fixed_rates=fixed_rates, fit_mask=fit_mask,
                                     seed=900, popsize=popsize, maxiter=maxiter, substeps=substeps,
                                     x0=parent_theta, use_global=False,
                                     progress_label=f"{progress_prefix or 'fit'}/{name}/warm-{parent}")
                if cp is not None:
                    _write_checkpoint(cp, {"run_signature": run_signature, "model": name, "fit": warm_fit})
            seed_logliks.append(float(warm_fit["loglik"]))
            if warm_fit["loglik"] > best["loglik"]:
                best = warm_fit
            embedded = dict(parent_theta)
            for parameter in model.MODELS[name]:
                if parameter not in embedded:
                    embedded[parameter] = 0.0
            embedded_ll = prepare_fast_likelihood(cov, data, fixed=fixed_rates,
                                                  substeps=substeps, mask=fit_mask)(embedded)
            if embedded_ll > best["loglik"]:
                best = {"theta": embedded, "loglik": embedded_ll, "n_parameters": len(model.MODELS[name]),
                        "optimizer": "exact_nested_embedding", "optimizer_success": True,
                        "optimizer_message": f"Embedded from {parent}", "optimizer_nfev": 1,
                        "elapsed_seconds": 0.0, "model": name}
        best["seed_logliks"] = seed_logliks

        # If none of the DE+local starts converged, continue the best likelihood solution
        # rather than silently treating an iteration-limited result as a finished MLE.
        if not bool(best.get("optimizer_success", False)):
            refine_cp = (checkpoint_root / f"{progress_prefix or 'fit'}_{name}_final_refinement.json") if checkpoint_root else None
            refined = None
            if refine_cp is not None and refine_cp.exists():
                try:
                    saved = json.loads(refine_cp.read_text(encoding="utf-8"))
                    if saved.get("run_signature") == run_signature:
                        refined = saved.get("fit")
                        print(f"[{progress_prefix or 'fit'}] Reusing final-refinement checkpoint for {name}.", flush=True)
                except (OSError, ValueError, KeyError):
                    refined = None
            if refined is None:
                print(f"[{progress_prefix or 'fit'}] Best {name} start did not converge within the first local pass; continuing L-BFGS-B for up to 2000 more iterations.", flush=True)
                pf = (Path(str(checkpoint_root.parent / "logs" / f"{progress_prefix or 'fit'}_progress.jsonl")) if checkpoint_root else None)
                refined = fit_model(name, cov, data, fixed_rates=fixed_rates, fit_mask=fit_mask,
                                    seed=1900, maxiter=2000, substeps=substeps,
                                    x0=best["theta"], use_global=False,
                                    progress_label=f"{progress_prefix or 'fit'}/{name}/final-refinement",
                                    progress_file=pf)
                if refine_cp is not None:
                    _write_checkpoint(refine_cp, {"run_signature": run_signature, "model": name, "fit": refined})
            if float(refined["loglik"]) > float(best["loglik"]):
                refined["seed_logliks"] = seed_logliks
                best = refined
            else:
                best["final_refinement_attempted"] = True
                best["final_refinement_loglik"] = float(refined["loglik"])
                best["final_refinement_success"] = bool(refined.get("optimizer_success", False))

        results[name] = best
        print(f"{name:18s} logLik={best['loglik']:.3f} k={best['n_parameters']} AIC={model.aic(best['loglik'], best['n_parameters']):.3f} optimizer_ok={best.get('optimizer_success', False)}", flush=True)
    return results
