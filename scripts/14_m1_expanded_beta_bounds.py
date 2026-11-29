#!/usr/bin/env python3
"""Progressively expand the M1 beta_f0 bound to test for boundary-driven likelihood growth."""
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
BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
def main():
 cfg=load_config();master=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 cov,data,_,fixed,sub=prepare_for_diagnostics(master,cfg);ll=prepare_fast_likelihood(cov,data,fixed=fixed,substeps=sub,mask=np.ones(len(data['tests_f']),bool))
 names=list(model.MODELS['M1_climate']);out=ROOT/'results/global_optimality';
 ref=json.load(open(out/'m1_boundary_expansion_summary.json'))
 start=dict(BASE); start.update(ref['all_results'][-2].get('theta',{}))
 # Use best L-BFGS row from joint-bound extension as the starting point.
 joint=json.load(open(out/'boundary_widen_both_active_bounds_L_BFGS_B.json'));start=dict(BASE);start.update(joint['theta'])
 allrows=[]
 for beta_hi,omega_lo in [(32.0,1/1040),(64.0,1/1040),(128.0,1/1040)]:
  bounds_ph={k:model.PARAMS[k][:2] for k in names};bounds_ph['beta_f0']=(0.5,beta_hi);bounds_ph['omega_r0']=(omega_lo,0.1)
  def to_unit(k,v):
   lo,hi=bounds_ph[k];sc=model.PARAMS[k][2]
   return (np.log(v)-np.log(lo))/(np.log(hi)-np.log(lo)) if sc=='log' else (v-lo)/(hi-lo)
  def from_unit(k,u):
   lo,hi=bounds_ph[k];sc=model.PARAMS[k][2];u=float(np.clip(u,0,1))
   return float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo)))) if sc=='log' else float(lo+u*(hi-lo))
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=from_unit(k,u)
   return t
  x0=np.array([to_unit(k,start[k]) for k in names]); bnds=[(0,1)]*len(names)
  def f(x):return -ll(unpack(x))
  print(f'Expanded beta upper={beta_hi}, omega lower={omega_lo}; start ll={-f(x0):.9f}',flush=True)
  t0=time.time();res=minimize(f,x0,method='L-BFGS-B',bounds=bnds,options={'maxiter':20000,'maxfun':400000,'ftol':1e-13,'gtol':1e-8,'maxls':80,'maxcor':30})
  theta=unpack(res.x);row={'beta_f0_upper':beta_hi,'omega_r0_lower':omega_lo,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),'nit':int(res.nit),'elapsed_seconds':time.time()-t0,'beta_f0':theta['beta_f0'],'omega_r0':theta['omega_r0'],'theta':theta}
  allrows.append(row);(out/f'm1_expanded_beta_upper_{int(beta_hi)}.json').write_text(json.dumps(row,indent=2)+'\n')
  print(f'  result ll={row["logLik"]:.9f}; beta_f0={row["beta_f0"]}; omega_r0={row["omega_r0"]}; success={row["success"]}',flush=True)
  start=theta
 pd.DataFrame([{k:r[k] for k in ['beta_f0_upper','omega_r0_lower','success','logLik','AIC','nfev','nit','elapsed_seconds','beta_f0','omega_r0']} for r in allrows]).to_csv(out/'m1_expanded_beta_bound_results.csv',index=False)
 summary={'results':allrows,'interpretation':'If beta_f0 repeatedly reaches each widened upper limit with an improving likelihood, the M1 fit is boundary-driven and the original bound cannot be treated as evidence of a stable unconstrained maximum.'}
 (out/'m1_expanded_beta_bound_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
