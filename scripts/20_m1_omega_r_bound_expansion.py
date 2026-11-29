#!/usr/bin/env python3
"""Check whether M1 is constrained by the lower bound on RSV immune waning."""
from __future__ import annotations
import os
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model
BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
def main():
 cfg=load_config(); master=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 cov,data,_,fixed,sub=prepare_for_diagnostics(master,cfg)
 ll=prepare_fast_likelihood(cov,data,fixed=fixed,substeps=sub,mask=np.ones(len(data['tests_f']),bool))
 names=list(model.MODELS['M1_climate']); out=ROOT/'results/global_optimality';out.mkdir(exist_ok=True)
 start=json.load(open(out/'m1_r0r_upper_0_995.json'))['theta']; rows=[]
 for lo_omega in [1/2080,1/4160,1/8320,1/16640]:
  custom={'beta_f0':(.5,128.),'beta_r0':(.2,128.),'omega_f0':(1/520,.4),'omega_r0':(lo_omega,.1),'r0_f':(0.,.9),'r0_r':(.05,.995)}
  def bounds(k): return custom.get(k,model.PARAMS[k][:2])
  def to_u(k,v):
   lo,up=bounds(k);sc=model.PARAMS[k][2]
   return (np.log(v)-np.log(lo))/(np.log(up)-np.log(lo)) if sc=='log' else (v-lo)/(up-lo)
  def from_u(k,u):
   lo,up=bounds(k);sc=model.PARAMS[k][2];u=float(np.clip(u,0,1))
   return float(np.exp(np.log(lo)+u*(np.log(up)-np.log(lo)))) if sc=='log' else float(lo+u*(up-lo))
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=from_u(k,u)
   return t
  def f(x):return -ll(unpack(x))
  x0=np.array([to_u(k,start[k]) for k in names]);t0=time.time()
  res=minimize(f,x0,method='L-BFGS-B',bounds=[(0,1)]*len(names),options={'maxiter':30000,'maxfun':500000,'ftol':1e-14,'gtol':1e-9,'maxls':100,'maxcor':50})
  th=unpack(res.x);row={'omega_r0_lower':lo_omega,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),
   'nfev':int(res.nfev),'elapsed_seconds':time.time()-t0,'omega_r0':th['omega_r0'],'beta_r0':th['beta_r0'],'r0_r':th['r0_r'],'r0_f':th['r0_f'],'theta':th}
  rows.append(row);start=th
  (out/f'm1_omega_r_lower_{str(lo_omega).replace(".","_")}.json').write_text(json.dumps(row,indent=2)+'\n')
  print(f'omega_r lower {lo_omega:.8g}: LL={row["logLik"]:.9f} omega_r={th["omega_r0"]:.8g} beta_r={th["beta_r0"]:.6g} r0_r={th["r0_r"]:.6g} success={res.success}',flush=True)
 df=pd.DataFrame([{k:r[k] for k in ['omega_r0_lower','success','logLik','AIC','nfev','elapsed_seconds','omega_r0','beta_r0','r0_r','r0_f']} for r in rows])
 df.to_csv(out/'m1_omega_r_bound_expansion.csv',index=False)
 (out/'m1_omega_r_bound_expansion_summary.json').write_text(json.dumps({'rows':df.to_dict(orient='records'),'best':max(rows,key=lambda r:r['logLik'])},indent=2)+'\n')
if __name__=='__main__':main()
