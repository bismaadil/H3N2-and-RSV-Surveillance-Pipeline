#!/usr/bin/env python3
"""Check active omega_f0, omega_r0 and r0_f bounds for the latest M1 mode."""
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
 names=list(model.MODELS['M1_climate']);out=ROOT/'results/global_optimality'
 incumbent=json.load(open(out/'m1_original_box_global_recheck.json'))['best_theta'];rows=[]
 cases=[
  ('widen_omega_f_only',{'omega_f0':(1/520,.1),'omega_r0':(1/1040,.1),'r0_f':(.05,.9)}),
  ('widen_r0f_lower',{'omega_f0':(1/520,.1),'omega_r0':(1/1040,.1),'r0_f':(0.,.9)}),
  ('widen_omega_f_02',{'omega_f0':(1/520,.2),'omega_r0':(1/1040,.1),'r0_f':(0.,.9)}),
  ('widen_omega_f_04',{'omega_f0':(1/520,.4),'omega_r0':(1/1040,.1),'r0_f':(0.,.9)}),
 ]
 for case,changes in cases:
  def to_u(k,v):
   lo,hi=changes.get(k,model.PARAMS[k][:2]);sc=model.PARAMS[k][2]
   return (np.log(v)-np.log(lo))/(np.log(hi)-np.log(lo)) if sc=='log' else (v-lo)/(hi-lo)
  def from_u(k,u):
   lo,hi=changes.get(k,model.PARAMS[k][:2]);sc=model.PARAMS[k][2];u=float(np.clip(u,0,1))
   return float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo)))) if sc=='log' else float(lo+u*(hi-lo))
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=from_u(k,u)
   return t
  def f(x):return -ll(unpack(x))
  x=np.array([to_u(k,incumbent[k]) for k in names]);
  print(f'{case} start LL={-f(x):.9f}',flush=True)
  t0=time.time();res=minimize(f,x,method='L-BFGS-B',bounds=[(0,1)]*len(names),
     options={'maxiter':20000,'maxfun':300000,'ftol':1e-13,'gtol':1e-8,'maxls':80,'maxcor':40})
  th=unpack(res.x);row={'case':case,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),
   'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),'elapsed_seconds':time.time()-t0,
   'omega_f0':th['omega_f0'],'omega_r0':th['omega_r0'],'r0_f':th['r0_f'],'theta':th,
   'initial_s_f':1-th['r0_f']-2*th['i0_f']}
  rows.append(row);(out/f'm1_newmode_{case}.json').write_text(json.dumps(row,indent=2)+'\n')
  print(f'  LL={row["logLik"]:.9f} AIC={row["AIC"]:.6f} omega_f={row["omega_f0"]:.6g} omega_r={row["omega_r0"]:.6g} r0f={row["r0_f"]:.6g} success={row["success"]}',flush=True)
 df=pd.DataFrame([{k:r[k] for k in ['case','success','message','logLik','AIC','nfev','elapsed_seconds','omega_f0','omega_r0','r0_f','initial_s_f']} for r in rows]);df.to_csv(out/'m1_newmode_boundary_expansion.csv',index=False)
 best=max(rows,key=lambda r:r['logLik']);(out/'m1_newmode_boundary_expansion_summary.json').write_text(json.dumps({'best_case':best['case'],'best_loglik':best['logLik'],'best_AIC':best['AIC'],'best_theta':best['theta'],'rows':df.to_dict(orient='records')},indent=2)+'\n')
if __name__=='__main__':main()
