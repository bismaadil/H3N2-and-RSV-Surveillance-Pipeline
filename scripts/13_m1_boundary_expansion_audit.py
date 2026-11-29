#!/usr/bin/env python3
"""Check whether M1's selected solution is an artefact of active parameter bounds.

The incumbent is re-optimised after widening beta_f0's upper bound and
omega_r0's lower bound, separately and jointly. This is a robustness test,
not a formal global-optimality certificate.
"""
from __future__ import annotations
import os
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve();sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model

BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,
"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,
"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}

def main():
 cfg=load_config(); master=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 cov,data,_,fixed,sub=prepare_for_diagnostics(master,cfg)
 ll=prepare_fast_likelihood(cov,data,fixed=fixed,substeps=sub,mask=np.ones(len(data['tests_f']),bool))
 names=list(model.MODELS['M1_climate'])
 audit=json.load(open(ROOT/'results/global_optimality/m1_global_optimality_audit.json'))
 ref=json.load(open(ROOT/'results/global_optimality/m1_local_refinement_summary.json'))
 start_theta=dict(BASE);start_theta.update(ref['theta'])
 original_bounds={k:model.PARAMS[k][:2] for k in names}
 cases={
  'original_bounds':{},
  'widen_beta_f0_upper':{'beta_f0':(0.5,16.0)},
  'widen_omega_r0_lower':{'omega_r0':(1/520,0.1)},
  'widen_both_active_bounds':{'beta_f0':(0.5,16.0),'omega_r0':(1/520,0.1)},
 }
 rows=[];best_all=None;out=ROOT/'results/global_optimality';out.mkdir(exist_ok=True,parents=True)
 for cname,changes in cases.items():
  bounds_ph={k:changes.get(k,original_bounds[k]) for k in names}
  def to_unit(k,v):
   lo,hi=bounds_ph[k];scale=model.PARAMS[k][2]
   if scale=='log':return (np.log(v)-np.log(lo))/(np.log(hi)-np.log(lo))
   return (v-lo)/(hi-lo)
  def from_unit(k,u):
   lo,hi=bounds_ph[k];scale=model.PARAMS[k][2];u=float(np.clip(u,0,1))
   if scale=='log':return float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo))))
   return float(lo+u*(hi-lo))
  x0=np.array([to_unit(k,start_theta[k]) for k in names]);bnds=[(0.,1.)]*len(names)
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=from_unit(k,u)
   return t
  def f(x):return -ll(unpack(x))
  print(f'\nBoundary case {cname}; start logLik={-f(x0):.9f}',flush=True)
  for method,options in [('L-BFGS-B',{'maxiter':15000,'maxfun':300000,'ftol':1e-13,'gtol':1e-8,'maxls':80,'maxcor':30}),
                         ('Powell',{'maxiter':6000,'maxfev':200000,'xtol':1e-10,'ftol':1e-12})]:
   t0=time.time();res=minimize(f,x0,method=method,bounds=bnds,options=options)
   theta=unpack(res.x);row={'case':cname,'method':method,'success':bool(res.success),'message':str(res.message),
    'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),
    'nit':int(getattr(res,'nit',-1)),'elapsed_seconds':time.time()-t0,
    'beta_f0':theta['beta_f0'],'omega_r0':theta['omega_r0'],'theta':theta}
   rows.append(row);(out/f'boundary_{cname}_{method.replace("-","_")}.json').write_text(json.dumps(row,indent=2)+'\n')
   print(f'  {method}: logLik={-res.fun:.9f}; beta_f0={theta["beta_f0"]:.6g}; omega_r0={theta["omega_r0"]:.6g}; success={res.success}',flush=True)
   if best_all is None or row['logLik']>best_all['logLik']:best_all=row
   x0=np.asarray(res.x)
 df=pd.DataFrame([{k:r[k] for k in ['case','method','success','logLik','AIC','nfev','nit','elapsed_seconds','beta_f0','omega_r0']} for r in rows])
 df.to_csv(out/'m1_boundary_expansion_results.csv',index=False)
 summary={'original_best_loglik':float(-f(np.array([to_unit(k,start_theta[k]) for k in names]))),
  'best_case':best_all['case'],'best_method':best_all['method'],'best_loglik':best_all['logLik'],'best_AIC':best_all['AIC'],
  'best_beta_f0':best_all['beta_f0'],'best_omega_r0':best_all['omega_r0'],'all_results':df.to_dict(orient='records'),
  'interpretation':'This tests robustness to the two active bounds. It does not certify the global optimum.'}
 (out/'m1_boundary_expansion_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('\n',json.dumps({k:summary[k] for k in ['best_case','best_method','best_loglik','best_AIC','best_beta_f0','best_omega_r0']},indent=2),flush=True)
if __name__=='__main__':main()
