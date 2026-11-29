#!/usr/bin/env python3
"""Expand remaining active M1 bounds and verify initial population validity."""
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
from h3n2_rsv.inference import _to_unit
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model
BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
def main():
 cfg=load_config();master=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 cov,data,_,fixed,sub=prepare_for_diagnostics(master,cfg);ll=prepare_fast_likelihood(cov,data,fixed=fixed,substeps=sub,mask=np.ones(len(data['tests_f']),bool))
 names=list(model.MODELS['M1_climate']); out=ROOT/'results/global_optimality';
 st=json.load(open(out/'m1_expanded_beta_upper_128.json'))['theta']; rows=[]
 cases=[
  ('moderate',{'beta_f0':(0.5,128.),'beta_r0':(0.2,16.),'omega_f0':(1/1040,.05),'omega_r0':(1/1040,.1),'r0_f':(.05,.95)}),
  ('wide',{'beta_f0':(0.5,128.),'beta_r0':(0.2,32.),'omega_f0':(1/2080,.05),'omega_r0':(1/1040,.1),'r0_f':(.05,.98)}),
  ('wider',{'beta_f0':(0.5,128.),'beta_r0':(0.2,64.),'omega_f0':(1/4160,.05),'omega_r0':(1/1040,.1),'r0_f':(.05,.995)}),
 ]
 for cname,changes in cases:
  def to_unit(k,v):
   lo,hi=changes.get(k,model.PARAMS[k][:2]);sc=model.PARAMS[k][2]
   return (np.log(v)-np.log(lo))/(np.log(hi)-np.log(lo)) if sc=='log' else (v-lo)/(hi-lo)
  def from_unit(k,u):
   lo,hi=changes.get(k,model.PARAMS[k][:2]);sc=model.PARAMS[k][2];u=float(np.clip(u,0,1))
   return float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo)))) if sc=='log' else float(lo+u*(hi-lo))
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=from_unit(k,u)
   return t
  def f(x):return -ll(unpack(x))
  x0=np.array([to_unit(k,st[k]) for k in names]);bounds=[(0.,1.)]*len(names)
  print(f'\n{cname} bounds; start ll={-f(x0):.9f}',flush=True)
  t0=time.time();res=minimize(f,x0,method='L-BFGS-B',bounds=bounds,options={'maxiter':25000,'maxfun':500000,'ftol':1e-13,'gtol':1e-8,'maxls':100,'maxcor':40})
  theta=unpack(res.x)
  initial_s_f=1-theta['r0_f']-2*theta['i0_f']; initial_s_r=1-theta['r0_r']-2*theta['i0_r']
  row={'case':cname,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),
       'nfev':int(res.nfev),'nit':int(res.nit),'elapsed_seconds':time.time()-t0,'theta':theta,
       'initial_susceptible_f':initial_s_f,'initial_susceptible_r':initial_s_r,
       'active_bounds':{k:{'value':theta[k],'lower':changes.get(k,model.PARAMS[k][:2])[0],
                               'upper':changes.get(k,model.PARAMS[k][:2])[1]} for k in changes}}
  rows.append(row); st=theta
  (out/f'm1_allbounds_{cname}.json').write_text(json.dumps(row,indent=2)+'\n')
  print(f'  result logLik={row["logLik"]:.9f} AIC={row["AIC"]:.6f} beta_f={theta["beta_f0"]:.6g} beta_r={theta["beta_r0"]:.6g} omega_f={theta["omega_f0"]:.6g} omega_r={theta["omega_r0"]:.6g} r0_f={theta["r0_f"]:.6g} success={res.success}',flush=True)
 df=pd.DataFrame([{k:r[k] for k in ['case','success','message','logLik','AIC','nfev','nit','elapsed_seconds','initial_susceptible_f','initial_susceptible_r']} for r in rows])
 df.to_csv(out/'m1_all_active_bounds_results.csv',index=False)
 best=max(rows,key=lambda x:x['logLik'])
 (out/'m1_all_active_bounds_summary.json').write_text(json.dumps({'best_case':best['case'],'best_logLik':best['logLik'],'best_AIC':best['AIC'],'best_theta':best['theta'],'rows':df.to_dict(orient='records')},indent=2)+'\n')
 print('\nBest',best['case'],best['logLik'],best['theta'],flush=True)
if __name__=='__main__':main()
