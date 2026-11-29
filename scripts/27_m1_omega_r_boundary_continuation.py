#!/usr/bin/env python3
"""Continue M1 lower-bound expansion for RSV waning from high-precision solution."""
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
 cfg=load_config();m=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start']);c,d,_,fixed,sub=prepare_for_diagnostics(m,cfg)
 ll=prepare_fast_likelihood(c,d,fixed=fixed,substeps=sub,mask=np.ones(len(d['tests_f']),bool));names=list(model.MODELS['M1_climate'])
 out=ROOT/'results/global_optimality';start=json.load(open(out/'m1_high_precision_slsqp.json'))['theta'];rows=[]
 for lo in [1/33280,1/66560,1/133120,1/266240]:
  custom={'beta_f0':(.5,128.),'beta_r0':(.2,2048.),'omega_f0':(1/520,.4),'omega_r0':(lo,.1),'r0_f':(0.,.9),'r0_r':(.05,.99999)}
  def b(k):return custom.get(k,model.PARAMS[k][:2])
  def tou(k,v):
   a,z=b(k);return (np.log(v)-np.log(a))/(np.log(z)-np.log(a)) if model.PARAMS[k][2]=='log' else (v-a)/(z-a)
  def fru(k,u):
   a,z=b(k);u=float(np.clip(u,0,1));return float(np.exp(np.log(a)+u*(np.log(z)-np.log(a)))) if model.PARAMS[k][2]=='log' else float(a+u*(z-a))
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=fru(k,u)
   return t
  def f(x):return -float(ll(unpack(x)))
  x0=np.array([tou(k,start[k]) for k in names]);t0=time.time()
  res=minimize(f,x0,method='L-BFGS-B',bounds=[(0,1)]*len(names),options={'maxiter':40000,'maxfun':700000,'ftol':1e-15,'gtol':1e-8,'maxls':100,'maxcor':50})
  th=unpack(res.x);sr=1-th['r0_r']-2*th['i0_r'];row={'omega_r0_lower':lo,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),
    'nfev':int(res.nfev),'elapsed_seconds':time.time()-t0,'omega_r0':th['omega_r0'],'beta_r0':th['beta_r0'],'r0_r':th['r0_r'],'initial_s_r':sr,'beta_r0_times_initial_s_r':th['beta_r0']*sr,'theta':th}
  rows.append(row);start=th;(out/f'm1_omega_r_continuation_{str(lo).replace(".","_")}.json').write_text(json.dumps(row,indent=2)+'\n')
  print(f'omega_r lower {lo:.9g}: LL={row["logLik"]:.9f} omega_r={th["omega_r0"]:.9g} beta_r={th["beta_r0"]:.8g} r0_r={th["r0_r"]:.8g} S0={sr:.8g} beta*S0={th["beta_r0"]*sr:.8g} success={res.success}',flush=True)
 df=pd.DataFrame([{k:r[k] for k in ['omega_r0_lower','success','logLik','AIC','nfev','elapsed_seconds','omega_r0','beta_r0','r0_r','initial_s_r','beta_r0_times_initial_s_r']} for r in rows]);df.to_csv(out/'m1_omega_r_continuation.csv',index=False)
 (out/'m1_omega_r_continuation.json').write_text(json.dumps({'rows':df.to_dict(orient='records'),'best':max(rows,key=lambda r:r['logLik'])},indent=2)+'\n')
if __name__=='__main__':main()
