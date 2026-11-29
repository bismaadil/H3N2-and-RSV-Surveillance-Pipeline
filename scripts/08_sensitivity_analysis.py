"""Fixed biological transition-rate sensitivity analysis from the fitted baseline.

Each scenario is refit from the saved main-model optimum and two deterministic nearby
starts. The baseline scenario must reproduce the saved AIC within tolerance; otherwise
the script stops rather than publishing incomparable sensitivity AIC values.
"""
from __future__ import annotations
import os
import sys,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0,str(CODE_ROOT/"src"))
from h3n2_rsv.config import load_config
from h3n2_rsv import model
from h3n2_rsv.inference import fit_model
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.utils import write_json


def perturb_theta(theta,free,seed):
    rng=np.random.default_rng(seed); out=dict(theta)
    for name in free:
        lo,hi,scale=model.PARAMS[name]
        if scale=="log": out[name]=float(np.clip(theta[name]*np.exp(rng.normal(0,0.10)),lo,hi))
        else: out[name]=float(np.clip(theta[name]+rng.normal(0,0.04)*(hi-lo),lo,hi))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="M2_interference")
    parser.add_argument("--quick",action="store_true",help="Software-only low-iteration run; labelled smoke output, not inferential sensitivity.")
    args=parser.parse_args(); cfg=load_config()
    df=pd.read_csv(ROOT/"data/processed/master_weekly.csv",parse_dates=["week_start"])
    fit_path=ROOT/"results/tables/fit_results.json"
    if not fit_path.exists(): raise FileNotFoundError("Run scripts/06_fit_models.py first.")
    saved=json.loads(fit_path.read_text(encoding="utf-8"))
    meta_path=ROOT/"results/tables/fit_run_metadata.json"
    if not meta_path.exists(): raise FileNotFoundError("Fit run metadata is required; rerun Script 06.")
    fit_meta=json.loads(meta_path.read_text(encoding="utf-8"))
    run_signature=str(fit_meta.get("run_signature", ""))
    if not run_signature: raise ValueError("Fit metadata has no run_signature; refusing untraceable sensitivity analysis.")
    if args.model not in saved: raise ValueError(f"Baseline model {args.model} not found in saved fit results.")
    baseline=saved[args.model]; theta0=baseline["theta"]; free=model.MODELS[args.model]
    cov,data,stats,fixed,substeps=prepare_for_diagnostics(df,cfg)
    scenarios=[("baseline",1.0,1.0,1.0),
        ("slower_latent_progression",0.8,1.0,1.0),("faster_latent_progression",1.2,1.0,1.0),
        ("slower_infectious_clearance",1.0,0.8,1.0),("faster_infectious_clearance",1.0,1.2,1.0),
        ("slower_temporary_protection_decay",1.0,1.0,0.75),
        ("faster_temporary_protection_decay",1.0,1.0,1.25)]
    rows=[]
    maxiter=80 if args.quick else 2000
    for label,latent_mult,infectious_mult,temp_mult in scenarios:
        rates=dict(fixed)
        for k in ["kappa_f","kappa_r"]: rates[k]*=latent_mult
        for k in ["gamma_f","gamma_r"]: rates[k]*=infectious_mult
        for k in ["tau_f","tau_r"]: rates[k]*=temp_mult
        candidates=[]
        starts=[dict(theta0),perturb_theta(theta0,free,7101),perturb_theta(theta0,free,7102)]
        for j,start in enumerate(starts,1):
            fit=fit_model(args.model,cov,data,fixed_rates=rates,x0=start,seed=7100+j,
                          popsize=4,maxiter=maxiter,substeps=substeps,use_global=False,
                          progress_label=f"sensitivity/{label}/start-{j}")
            if not fit.get("optimizer_success",False) and not args.quick:
                retry=fit_model(args.model,cov,data,fixed_rates=rates,x0=fit["theta"],seed=8100+j,
                                popsize=4,maxiter=maxiter*2,substeps=substeps,use_global=False,
                                progress_label=f"sensitivity/{label}/start-{j}/retry")
                retry["retry_attempted"]=True
                if retry["loglik"] >= fit["loglik"]:
                    fit=retry
                else:
                    fit["retry_success"]=bool(retry.get("optimizer_success",False))
                    fit["retry_loglik"]=float(retry["loglik"])
            candidates.append(fit)
        converged=[x for x in candidates if bool(x.get("optimizer_success",False))]
        if not args.quick and not converged:
            raise RuntimeError(f"No converged optimizer start for sensitivity scenario {label}; no inferential table will be written.")
        best=max(converged if converged else candidates,key=lambda x:x["loglik"])
        rows.append({"variant":label,"logLik":float(best["loglik"]),
            "AIC":float(model.aic(best["loglik"],best["n_parameters"])),
            "optimizer_success":bool(best.get("optimizer_success",False)),
            "optimizer_message":str(best.get("optimizer_message","")),
            "starts_attempted":len(candidates),"starts_converged":sum(bool(x.get("optimizer_success",False)) for x in candidates),
            "kappa_f":rates["kappa_f"],"gamma_f":rates["gamma_f"],
            "kappa_r":rates["kappa_r"],"gamma_r":rates["gamma_r"],
            "tau_f":rates["tau_f"],"tau_r":rates["tau_r"]})
        print(f"{label}: AIC={rows[-1]['AIC']:.3f}; best optimizer success={rows[-1]['optimizer_success']}",flush=True)
    out=pd.DataFrame(rows)
    baseline_row=out.loc[out.variant.eq("baseline")].iloc[0]
    main_aic=float(model.aic(baseline["loglik"],baseline["n_parameters"]))
    reproduction_error=float(baseline_row.AIC-main_aic)
    tolerance=0.05 if not args.quick else float("inf")
    if abs(reproduction_error)>tolerance:
        raise RuntimeError(f"Sensitivity baseline failed to reproduce main MLE (difference={reproduction_error:.4f} AIC). Do not interpret this table.")
    if not args.quick and not out.optimizer_success.astype(bool).all():
        raise RuntimeError("At least one sensitivity scenario lacks a converged fit; no inferential sensitivity table will be written.")
    out["delta_AIC_vs_fitted_main_baseline"]=out.AIC-main_aic
    out["is_quick_smoke_not_inferential"]=bool(args.quick)
    out.to_csv(ROOT/"results/tables/fixed_rate_sensitivity.csv",index=False)
    write_json({"model":args.model,"fit_run_signature":run_signature,"main_fit_aic":main_aic,"sensitivity_baseline_aic":float(baseline_row.AIC),
        "baseline_reproduction_error_aic":reproduction_error,"tolerance_aic":tolerance,
        "baseline_reproduced":bool(abs(reproduction_error)<=tolerance),"quick_smoke":bool(args.quick),
        "note":"Every scenario uses the same prepared fitting window and three local starts centred on the fitted MLE. Unsuccessful starts are retried at double iteration budget. Scenarios without a converged start and baseline mismatch abort inferential output.",
        "all_scenarios_converged": bool(out.optimizer_success.astype(bool).all()),
        "starts_attempted_per_scenario": 3},
        ROOT/"results/tables/sensitivity_validation.json")

if __name__=="__main__": main()
