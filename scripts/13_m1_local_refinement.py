#!/usr/bin/env python3
"""High-budget local refinement of the strongest M1 candidate from the global audit."""
from __future__ import annotations
import os
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve(); sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.inference import _from_unit, _to_unit
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model


def main():
    cfg=load_config(); meta=json.load(open(ROOT/'results/tables/fit_run_metadata.json'))
    master=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
    cov,data,_,fixed,substeps=prepare_for_diagnostics(master,cfg)
    ll=prepare_fast_likelihood(cov,data,fixed=fixed,substeps=substeps,mask=np.ones(len(data['tests_f']),bool))
    names=list(model.MODELS['M1_climate']); bounds=[(0.0,1.0)]*len(names)
    base={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,
      "omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,
      "q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
    audit=json.load(open(ROOT/'results/global_optimality/m1_global_optimality_audit.json'))
    start_theta=audit['best_theta']; base.update(start_theta)
    x0=np.array([_to_unit(k,base[k]) for k in names])
    def unpack(x):
      t=dict(base)
      for k,v in zip(names,x): t[k]=_from_unit(k,float(v))
      return t
    def f(x): return -ll(unpack(x))
    out=ROOT/'results/global_optimality'; out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for method,options in [
      ('L-BFGS-B',{'maxiter':10000,'maxfun':250000,'ftol':1e-13,'gtol':1e-8,'maxls':60,'maxcor':30}),
      ('Powell',{'maxiter':5000,'maxfev':150000,'xtol':1e-9,'ftol':1e-12}),
      ('SLSQP',{'maxiter':5000,'ftol':1e-12,'disp':False}),
    ]:
      print(f'Start {method} from Sobol candidate logLik={-f(x0):.9f}',flush=True)
      t0=time.time(); it=[0]
      def cb(x):
        it[0]+=1
        if it[0]%25==0: print(f'{method} iteration={it[0]} logLik={-f(x):.9f}',flush=True)
      res=minimize(f,x0,method=method,bounds=bounds,callback=cb,options=options)
      row={'method':method,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),
           'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),'nit':int(getattr(res,'nit',-1)),
           'elapsed_seconds':time.time()-t0,'x_unit':np.asarray(res.x).tolist(),'theta':unpack(res.x)}
      rows.append(row)
      (out/f'm1_refinement_{method.replace("-","_")}.json').write_text(json.dumps(row,indent=2)+'\n')
      if res.fun < f(x0): x0=np.asarray(res.x)
      print(f'Finished {method}: logLik={-res.fun:.9f}, success={res.success}, nfev={res.nfev}',flush=True)
    df=pd.DataFrame([{k:r[k] for k in ['method','success','message','logLik','AIC','nfev','nit','elapsed_seconds']} for r in rows])
    df.to_csv(out/'m1_local_refinement_comparison.csv',index=False)
    best=max(rows,key=lambda r:r['logLik'])
    summary={'run_signature':meta['run_signature'],'best_refined_method':best['method'],'best_loglik':best['logLik'],
      'best_AIC':best['AIC'],'theta':best['theta'],'rows':[{k:r[k] for k in ['method','success','message','logLik','AIC','nfev','nit','elapsed_seconds']} for r in rows],
      'note':'Local refinements of Sobol local-start candidate. A convergence flag is required before treating a parameter vector as a valid local MLE.'}
    (out/'m1_local_refinement_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['best_refined_method','best_loglik','best_AIC']},indent=2),flush=True)
if __name__=='__main__': main()
