"""Compare the two available NASA POWER climate covariates on the same M1 model window.

The main fit's selected climate variable is read from fit metadata. The alternative
variable (T2M or QV2M) is refitted independently and saved separately; primary results
are never overwritten. This is a sensitivity analysis, not evidence that either variable
is causal. QV2M is specific humidity, not relative humidity.
"""
from __future__ import annotations
import os
import sys, json, argparse, hashlib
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


def training_standardise(values: np.ndarray, n_train: int) -> tuple[np.ndarray, dict]:
    values=np.asarray(values,dtype=float)
    train=values[:n_train]
    if not np.isfinite(values).all() or not np.isfinite(train).all():
        raise ValueError("Climate comparison requires a complete weekly climate series; do not silently impute.")
    mean=float(train.mean()); sd=float(train.std(ddof=0))
    if not np.isfinite(sd) or sd<=0: raise ValueError("Climate covariate has zero/invalid training SD.")
    return (values-mean)/sd, {"training_mean":mean,"training_sd":sd,"training_n":int(n_train)}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maxiter",type=int,default=None,help="Override DE max generations for a planned sensitivity run.")
    parser.add_argument("--popsize",type=int,default=None,help="Override DE population multiplier.")
    parser.add_argument("--seeds",type=int,default=None,help="Number of independent global starts (minimum 3 recommended).")
    args=parser.parse_args()
    cfg=load_config(); df=pd.read_csv(ROOT/"data/processed/master_weekly.csv",parse_dates=["week_start"])
    meta_path=ROOT/"results/tables/fit_run_metadata.json"
    fit_path=ROOT/"results/tables/fit_results.json"
    if not meta_path.is_file() or not fit_path.is_file(): raise FileNotFoundError("Run scripts/06_fit_models.py first.")
    meta=json.loads(meta_path.read_text(encoding="utf-8")); fits=json.loads(fit_path.read_text(encoding="utf-8"))
    if "M1_climate" not in fits: raise ValueError("The primary fit did not include M1_climate.")
    window=meta["common_observation_window"]
    expected_rows=int(window["fit_rows"])
    if expected_rows == len(df):
        # Current release fits the complete common window. Dates are derived from
        # the saved source snapshot rather than duplicated in metadata.
        df=df.copy().reset_index(drop=True)
    elif "fit_start" in window and "fit_end" in window:
        df=df[(df.week_start>=pd.Timestamp(window["fit_start"]))&(df.week_start<=pd.Timestamp(window["fit_end"]))].copy().reset_index(drop=True)
    else:
        raise ValueError("Saved fit window is row-trimmed but has no explicit date bounds; regenerate fit metadata before climate comparison.")
    if len(df)!=expected_rows: raise ValueError("Master data do not match the saved fitting window.")
    n=len(df); n_train=int(n*float(cfg["model"]["train_fraction"]))
    cov,data,_,fixed,substeps=prepare_for_diagnostics(pd.read_csv(ROOT/"data/processed/master_weekly.csv",parse_dates=["week_start"]),cfg)
    primary=str(meta["climate_variable"])
    if primary not in {"specific_humidity","temperature"}: raise ValueError(f"Unsupported primary climate variable: {primary}")
    alternatives=[("specific_humidity","specific_humidity_raw"),("temperature","temp_raw")]
    results=[]
    primary_fit=fits["M1_climate"]
    results.append({"variable":primary,"source_parameter":"QV2M" if primary=="specific_humidity" else "T2M",
        "AIC":float(model.aic(primary_fit["loglik"],primary_fit["n_parameters"])),"logLik":float(primary_fit["loglik"]),
        "optimizer_success":bool(primary_fit.get("optimizer_success",False)),"source":"primary_script06_fit",
        "training_scaling":meta["covariate_standardisation"]["climate"]})
    maxiter=int(args.maxiter or cfg["model"]["differential_evolution_maxiter"])
    popsize=int(args.popsize or cfg["model"]["differential_evolution_popsize"])
    seeds=int(args.seeds or cfg["model"]["fit_seeds"])
    if seeds<3: raise ValueError("Use at least three independent starts for this inferential sensitivity comparison.")
    full_mask=np.ones(n,dtype=bool)
    for variable,column in alternatives:
        if variable==primary: continue
        climate_z,scaling=training_standardise(df[column].to_numpy(float),n_train)
        alt_cov={k:np.asarray(v).copy() for k,v in cov.items()}; alt_cov["climate"]=climate_z
        candidates=[]
        for i in range(seeds):
            label=f"climate-covariate/{variable}/seed-{100+i}"
            cp=ROOT/f"results/checkpoints/climate_covariate_{variable}_seed{100+i}.json"
            fit=fit_model("M1_climate",alt_cov,data,fixed_rates=fixed,fit_mask=full_mask,
                seed=100+i,popsize=popsize,maxiter=maxiter,substeps=substeps,use_global=True,
                progress_label=label,progress_file=ROOT/"results/logs/climate_covariate_progress.jsonl",
                checkpoint_file=cp)
            candidates.append(fit)
        converged=[f for f in candidates if f.get("optimizer_success",False)]
        if not converged: raise RuntimeError(f"No converged M1 fit for climate variable {variable}; no comparison table written.")
        best=max(converged,key=lambda f:f["loglik"])
        results.append({"variable":variable,"source_parameter":"QV2M" if variable=="specific_humidity" else "T2M",
            "AIC":float(model.aic(best["loglik"],best["n_parameters"])),"logLik":float(best["loglik"]),
            "optimizer_success":True,"n_converged_starts":len(converged),"n_starts":len(candidates),
            "source":"independent_M1_refit","training_scaling":scaling,
            "theta":best["theta"]})
        print(f"{variable}: AIC={results[-1]['AIC']:.3f}; converged starts={len(converged)}/{len(candidates)}",flush=True)
    frame=pd.DataFrame([{k:v for k,v in r.items() if k!="theta" and k!="training_scaling"} for r in results])
    frame["delta_AIC_vs_best_climate"] = frame.AIC-frame.AIC.min()
    out=ROOT/"results/tables/climate_covariate_comparison.csv"; out.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out,index=False)
    write_json({"primary_climate_variable":primary,"comparison_model":"M1_climate",
        "same_observation_window":window,"train_fraction":float(cfg["model"]["train_fraction"]),
        "training_scaling":{r["variable"]:r["training_scaling"] for r in results},
        "results":results,"interpretation":"Exploratory model sensitivity comparison only; lower AIC does not establish a causal climate effect. QV2M is specific humidity, not relative humidity.",
        "maxiter":maxiter,"popsize":popsize,"seeds":seeds},ROOT/"results/tables/climate_covariate_comparison.json")
    print(f"Saved independent climate-covariate comparison: {out}",flush=True)

if __name__=="__main__": main()
