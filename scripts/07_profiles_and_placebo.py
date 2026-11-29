"""Converged profile-likelihood and circular-shift placebo diagnostics.

The script uses the exact saved fitting window, covariate scaling and fitted baseline.
Failed nuisance optimization is retried and explicitly flagged; no low-iteration
profile or placebo fit is silently labelled as a valid result.
"""
from __future__ import annotations
import os
import sys, argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0,str(CODE_ROOT/"src"))
from h3n2_rsv.config import load_config
from h3n2_rsv import model
from h3n2_rsv.inference import fit_model
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.utils import write_json


PROFILE_PARAMETERS = {"theta_seq", "theta_e", "phi_rf", "phi_fr"}


def select_default_profile_model(fits: dict) -> str:
    """Choose the best-AIC fitted model that has at least one profile-worthy parameter."""
    eligible = [name for name, result in fits.items()
                if PROFILE_PARAMETERS.intersection(model.MODELS.get(name, []))]
    if not eligible:
        raise ValueError("No fitted model contains an interaction or sequence parameter suitable for profile likelihood.")
    return min(eligible, key=lambda name: model.aic(fits[name]["loglik"], fits[name]["n_parameters"]))


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    tmp.replace(path)


def fit_nuisance(model_name, cov, data, fixed, substeps, x0, fixed_vals, label,
                 maxiter=2000, checkpoint_file: Path | None = None):
    """Refit all nuisance parameters; retry at a larger budget if convergence fails."""
    fit = fit_model(model_name, cov, data, fixed_rates=fixed, x0=x0, fixed_vals=fixed_vals,
                    popsize=4, maxiter=maxiter, substeps=substeps, use_global=False,
                    progress_label=label)
    if not fit.get("optimizer_success", False):
        retry = fit_model(model_name, cov, data, fixed_rates=fixed, x0=fit["theta"],
                          fixed_vals=fixed_vals, popsize=4, maxiter=maxiter * 2,
                          substeps=substeps, use_global=False,
                          progress_label=label + "/retry")
        if retry["loglik"] >= fit["loglik"]:
            retry["retry_attempted"] = True
            retry["first_attempt_loglik"] = float(fit["loglik"])
            fit = retry
        else:
            fit["retry_attempted"] = True
            fit["retry_loglik"] = float(retry["loglik"])
            fit["retry_success"] = bool(retry.get("optimizer_success", False))
    if checkpoint_file is not None:
        _atomic_json(checkpoint_file, {"fit": fit, "fixed_values": fixed_vals})
    return fit


def _profile_interval(group: pd.DataFrame, cutoff: float = -1.920729410347062) -> dict:
    """Grid-based LR interval summary; explicitly marks truncation/non-closure."""
    rows = group.sort_values("value")
    x = rows["value"].to_numpy(float)
    y = rows["delta_logLik"].to_numpy(float)
    good = rows["optimizer_success"].astype(bool).to_numpy()
    if not good.all() or not np.isfinite(y).all():
        return {"lower": None, "upper": None, "status": "not_estimable_nonconverged_profile",
                "cutoff_delta_logLik": cutoff, "grid_points": int(len(rows))}
    inside = y >= cutoff
    if not inside.any():
        return {"lower": None, "upper": None, "status": "profile_never_enters_95pct_region",
                "cutoff_delta_logLik": cutoff, "grid_points": int(len(rows))}
    ids = np.flatnonzero(inside)
    lo_i, hi_i = int(ids[0]), int(ids[-1])
    lower = float(x[lo_i])
    upper = float(x[hi_i])
    lower_open = lo_i == 0 and inside[0]
    upper_open = hi_i == len(x)-1 and inside[-1]
    # Linear interpolation at a threshold crossing, where the neighbouring point exists.
    if lo_i > 0 and y[lo_i-1] < cutoff < y[lo_i]:
        lower = float(x[lo_i-1] + (cutoff-y[lo_i-1]) * (x[lo_i]-x[lo_i-1])/(y[lo_i]-y[lo_i-1]))
    if hi_i < len(x)-1 and y[hi_i] >= cutoff > y[hi_i+1]:
        upper = float(x[hi_i] + (cutoff-y[hi_i]) * (x[hi_i+1]-x[hi_i])/(y[hi_i+1]-y[hi_i]))
    status = "grid_interpolated_95pct_profile_interval"
    if lower_open or upper_open:
        status = "one_or_both_limits_truncated_at_parameter_bound"
    return {"lower": lower, "upper": upper, "status": status,
            "lower_truncated": bool(lower_open), "upper_truncated": bool(upper_open),
            "cutoff_delta_logLik": cutoff, "grid_points": int(len(rows))}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default=None)
    parser.add_argument("--quick",action="store_true",help="Create a software smoke diagnostic only; do not use as inferential output.")
    parser.add_argument("--grid-points",type=int,default=11,help="Number of equally spaced values across each parameter's full bounds (plus exact MLE).")
    parser.add_argument("--profile-maxiter",type=int,default=2000,help="Maximum L-BFGS-B iterations per nuisance refit; failed fits are retried at double budget.")
    args=parser.parse_args()
    cfg=load_config()
    df=pd.read_csv(ROOT/"data/processed/master_weekly.csv",parse_dates=["week_start"])
    fit_path=ROOT/"results/tables/fit_results.json"
    fit_meta_path=ROOT/"results/tables/fit_run_metadata.json"
    if not fit_meta_path.exists(): raise FileNotFoundError("Fit run metadata is required; rerun Script 06.")
    fit_meta=json.loads(fit_meta_path.read_text(encoding="utf-8"))
    run_signature=str(fit_meta.get("run_signature", ""))
    if not run_signature: raise ValueError("Fit metadata has no run_signature; refusing untraceable diagnostics.")
    if not fit_path.exists(): raise FileNotFoundError("Run scripts/06_fit_models.py first.")
    fits=json.loads(fit_path.read_text(encoding="utf-8"))
    if not fits: raise ValueError("fit_results.json is empty.")
    selected = args.model or select_default_profile_model(fits)
    if selected not in fits: raise ValueError(f"Unknown model {selected}.")
    if not PROFILE_PARAMETERS.intersection(model.MODELS.get(selected, [])):
        raise ValueError(f"Model {selected} has no interaction/sequence parameter to profile. Choose M2_interference or an eligible sequence-feature model.")
    cov,data,stats,fixed,substeps=prepare_for_diagnostics(df,cfg)
    result=fits[selected]; theta_hat=result["theta"]; free=model.MODELS[selected]
    profile_names=[p for p in ["theta_seq","theta_e","phi_rf","phi_fr"] if p in free]
    grid_n = int(args.grid_points)
    if grid_n < 9:
        raise ValueError("Use at least 9 profile grid points to describe a bounded likelihood profile.")
    maxiter=int(args.profile_maxiter)
    profile_rows=[]
    profile_checkpoint_root=ROOT/"results/checkpoints/profiles"
    profile_checkpoint_root.mkdir(parents=True,exist_ok=True)
    profile_signature = __import__("hashlib").sha256(json.dumps({
        "fit_run_signature": run_signature, "model": selected,
        "parameters": profile_names, "grid_points": grid_n,
        "profile_maxiter": maxiter, "script": Path(__file__).read_bytes().hex()
    }, sort_keys=True).encode()).hexdigest()

    for name in profile_names:
        lo,hi,_=model.PARAMS[name]
        center=float(theta_hat[name])
        # Cover the complete declared parameter bounds and include the joint MLE exactly.
        grid=np.unique(np.round(np.concatenate([np.linspace(lo,hi,grid_n),[center]]),12))
        center_idx=int(np.argmin(np.abs(grid-center)))
        # Start at the joint MLE and sweep outward in both directions, warm-starting
        # from the nearest converged nuisance solution in each direction.
        order=[center_idx] + list(range(center_idx-1,-1,-1)) + list(range(center_idx+1,len(grid)))
        warm=dict(theta_hat)
        parameter_fits={}
        for ordinal,idx in enumerate(order,1):
            value=float(grid[idx])
            cp=profile_checkpoint_root/f"{selected}_{name}_{idx:03d}.json"
            cached=None
            if cp.exists():
                try:
                    payload=json.loads(cp.read_text(encoding="utf-8"))
                    if payload.get("profile_signature")==profile_signature and payload.get("fit",{}).get("optimizer_success",False):
                        cached=payload["fit"]
                except (OSError,ValueError,KeyError):
                    cached=None
            if cached is not None:
                fitted=cached
                print(f"Reusing completed profile checkpoint: {name}={value:.5g}",flush=True)
            else:
                fitted=fit_nuisance(selected,cov,data,fixed,substeps,warm,{name:value},
                    f"profile/{selected}/{name}/{ordinal}-{len(order)}",maxiter=maxiter)
                _atomic_json(cp,{"profile_signature":profile_signature,"fit_run_signature":run_signature,
                    "model":selected,"parameter":name,"value":value,"fit":fitted})
            if fitted.get("optimizer_success",False):
                warm=dict(fitted["theta"])
            parameter_fits[idx]=fitted
            print(f"Profile {name}: {ordinal}/{len(order)} value={value:.5g}; logLik={fitted['loglik']:.3f}; converged={fitted.get('optimizer_success',False)}",flush=True)

        for idx in sorted(parameter_fits):
            value=float(grid[idx]); fitted=parameter_fits[idx]
            lo_bound,hi_bound,_=model.PARAMS[name]
            profile_rows.append({"model":selected,"parameter":name,"value":value,
                "logLik":float(fitted["loglik"]),"optimizer_success":bool(fitted.get("optimizer_success",False)),
                "near_parameter_bound":bool(abs(value-lo_bound)<=1e-8 or abs(value-hi_bound)<=1e-8),
                "optimizer_message":str(fitted.get("optimizer_message","")),
                "optimizer_nfev":int(fitted.get("optimizer_nfev",0)),
                "retry_attempted":bool(fitted.get("retry_attempted",False))})

    if profile_rows:
        pframe=pd.DataFrame(profile_rows)
        baseline_loglik=float(result["loglik"])
        profile_max=float(pframe.logLik.max())
        pframe["delta_logLik"]=pframe.logLik-baseline_loglik
        exceeds=bool(profile_max > baseline_loglik + 1e-4)
        pframe["profile_exceeds_saved_full_fit"]=exceeds
        pframe.to_csv(ROOT/"results/tables/profile_likelihoods.csv",index=False)
        interval_rows=[]
        cutoff=-0.5*3.841458820694124
        for parameter,group in pframe.groupby("parameter",sort=False):
            interval=_profile_interval(group,cutoff=cutoff)
            interval_rows.append({"model":selected,"parameter":parameter,
                "mle_estimate":float(theta_hat[parameter]),**interval})
        intervals=pd.DataFrame(interval_rows)
        intervals.to_csv(ROOT/"results/tables/profile_likelihood_intervals.csv",index=False)
        write_json({"model":selected,"fit_run_signature":run_signature,
                    "profile_signature":profile_signature,
                    "saved_full_fit_logLik":baseline_loglik,"profile_max_logLik":profile_max,
                    "profile_exceeds_saved_full_fit":exceeds,
                    "all_profile_points_converged":bool(pframe.optimizer_success.astype(bool).all()),
                    "n_profile_points":int(len(pframe)),"grid_points_per_parameter_requested":grid_n,
                    "parameter_grid_covered_full_bounds":True,
                    "interval_method":"grid-based linear interpolation at the chi-square(1) 95% likelihood-ratio cutoff; limits marked truncated if they reach parameter bounds",
                    "intervals_file":"results/tables/profile_likelihood_intervals.csv",
                    "interpretation":"A profile point exceeding the saved joint-fit likelihood indicates the original fit may not be at the joint optimum; grid-based intervals are approximate and require finer refinement near crossings."},
                   ROOT/"results/tables/profile_validation.json")
        fig,axes=plt.subplots(1,len(profile_names),figsize=(4.5*len(profile_names),4.0),squeeze=False)
        for ax,name in zip(axes[0],profile_names):
            group=pframe[pframe.parameter.eq(name)].sort_values("value")
            ax.plot(group.value,group.delta_logLik,"o-",lw=1.6,ms=4)
            ax.axhline(cutoff,ls="--",color="grey",label="Approx. 95% LR cutoff")
            ax.axvline(float(theta_hat[name]),ls=":",color="#c84630",label="Joint-fit estimate")
            ax.set_title(name); ax.set_xlabel("Fixed parameter value"); ax.set_ylabel("Profile Δ log-likelihood")
            ax.legend(fontsize=7)
        fig.suptitle(f"Profile likelihoods — {selected}; nuisance parameters re-optimized")
        fig.tight_layout(); fig.savefig(ROOT/"results/figures/Fig8_Profile_Likelihood.png",dpi=200); plt.close(fig)

    # Block/circular shifts preserve the serial structure of the sequence covariate.
    placebo_rows=[]
    n_shifts=5 if args.quick else int(cfg["model"]["placebo_shifts"])
    rng=np.random.default_rng(4507)
    base_name="M2_interference"
    candidates=[("pairwise_dominant_site_divergence","theta_seq","M3_sequence_novelty"),
                ("esm_embedding_novelty","theta_e","M3_esm2")]
    for cov_key,theta_name,alt_name in candidates:
        if alt_name not in fits or base_name not in fits: continue
        alt_base=fits[alt_name]; base_fit=fits[base_name]
        cov_key_name="ep" if theta_name=="theta_seq" else "esm"
        observed=float(alt_base["loglik"]-base_fit["loglik"])
        n=len(cov[cov_key_name]); min_shift=max(13,int(n*0.10)); max_shift=n-min_shift
        if max_shift<=min_shift: raise ValueError("Not enough weeks for the configured circular-shift placebo.")
        possible=np.arange(min_shift,max_shift+1,dtype=int)
        shifts=rng.choice(possible,size=min(n_shifts,len(possible)),replace=False)
        null=[]
        for j,shift in enumerate(shifts,1):
            shifted={k:np.asarray(v).copy() for k,v in cov.items()}
            shifted[cov_key_name]=np.roll(shifted[cov_key_name],int(shift))
            fitted=fit_nuisance(alt_name,shifted,data,fixed,substeps,base_fit["theta"],{},
                                f"placebo/{alt_name}/{j}-{len(shifts)}",maxiter=(100 if args.quick else 2000))
            null.append(float(fitted["loglik"]-base_fit["loglik"]))
            placebo_rows.append({"feature":cov_key,"shift_weeks":int(shift),"observed_gain":observed,
                "null_gain":null[-1],"optimizer_success":bool(fitted.get("optimizer_success",False)),
                "optimizer_message":str(fitted.get("optimizer_message",""))})
            print(f"Placebo {alt_name}: {j}/{len(shifts)} circular shifts",flush=True)
        valid=[r for r in placebo_rows if r["feature"]==cov_key and r["optimizer_success"]]
        valid_null=np.asarray([r["null_gain"] for r in valid],dtype=float)
        minimum_valid = max(20, int(0.8 * len(shifts))) if not args.quick else len(shifts)
        pvalue=((1+int(np.sum(valid_null>=observed)))/(1+len(valid_null))
                if len(valid_null) >= minimum_valid and not args.quick else np.nan)
        summary={"feature":cov_key,"model":alt_name,"baseline_model":base_name,"fit_run_signature":run_signature,
            "observed_loglik_gain":observed,"null_median_gain":float(np.median(valid_null)) if len(valid_null) else None,
            "n_shifts_attempted":int(len(shifts)),"n_shifts_converged":int(len(valid_null)),
            "minimum_converged_shifts_required":int(minimum_valid),
            "empirical_p_value":float(pvalue) if np.isfinite(pvalue) else None,
            "inference_eligible":bool(np.isfinite(pvalue)),
            "interpretation":"Exploratory circular-shift placebo; not causal evidence. Only converged nuisance fits count; fewer than 80% converged shifts are reported without a p-value."}
        write_json(summary,ROOT/f"results/tables/placebo_{cov_key}_summary.json")
    if placebo_rows:
        pd.DataFrame(placebo_rows).to_csv(ROOT/"results/tables/placebo_shift_details.csv",index=False)
        placebo_status={"status":"completed_for_available_sequence_models","n_rows":len(placebo_rows),
                        "fit_run_signature":run_signature}
    else:
        placebo_status={"status":"not_run","reason":"No sequence-feature model was eligible: HA1 H3 numbering has not been manually verified and ESM-2 embeddings have not been computed. No placebo statistics are fabricated.",
                        "fit_run_signature":run_signature}
    write_json(placebo_status,ROOT/"results/tables/placebo_run_status.json")
    print(f"Profile diagnostics saved for {selected}; placebo status={placebo_status['status']}.",flush=True)

if __name__=="__main__": main()
