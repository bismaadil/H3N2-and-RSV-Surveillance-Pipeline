#!/usr/bin/env python3
"""Assess whether M1 is driven toward the physical r0_r<1 boundary."""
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
 cfg=load_config();m=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 c,d,_,fixed,sub=prepare_for_diagnostics(m,cfg);ll=prepare_fast_likelihood(c,d,fixed=fixed,substeps=sub,mask=np.ones(len(d['tests_f']),bool))
 names=list(model.MODELS['M1_climate']);out=ROOT/'results/global_optimality';start=json.load(open(out/'m1_beta_r0_upper_2048.json'))['theta'];rows=[]
 for hi in [.997,.999,.9999,.99999]:
  custom={'beta_f0':(.5,128.),'beta_r0':(.2,2048.),'omega_f0':(1/520,.4),'omega_r0':(1/16640,.1),'r0_f':(0.,.9),'r0_r':(.05,hi)}
  def b(k):return custom.get(k,model.PARAMS[k][:2])
  def tou(k,v):
   lo,up=b(k);return (np.log(v)-np.log(lo))/(np.log(up)-np.log(lo)) if model.PARAMS[k][2]=='log' else (v-lo)/(up-lo)
  def fru(k,u):
   lo,up=b(k);u=float(np.clip(u,0,1));return float(np.exp(np.log(lo)+u*(np.log(up)-np.log(lo)))) if model.PARAMS[k][2]=='log' else float(lo+u*(up-lo))
  def unpack(x):
   t=dict(BASE)
   for k,u in zip(names,x):t[k]=fru(k,u)
   return t
  def f(x):return -ll(unpack(x))
  x0=np.array([tou(k,start[k]) for k in names]);t0=time.time()
  res=minimize(f,x0,method='L-BFGS-B',bounds=[(0,1)]*len(names),options={'maxiter':40000,'maxfun':700000,'ftol':1e-14,'gtol':1e-9,'maxls':100,'maxcor':50})
  th=unpack(res.x);sr=1-th['r0_r']-2*th['i0_r'];row={'r0_r_upper':hi,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),
   'nfev':int(res.nfev),'elapsed_seconds':time.time()-t0,'r0_r':th['r0_r'],'initial_s_r':sr,'beta_r0':th['beta_r0'],'omega_r0':th['omega_r0'],'theta':th}
  rows.append(row);start=th;(out/f'm1_r0r_physical_upper_{str(hi).replace(".","_")}.json').write_text(json.dumps(row,indent=2)+'\n')
  print(f'r0_r upper {hi}: LL={row["logLik"]:.9f} r0_r={th["r0_r"]:.8g} S0_R={sr:.8g} beta_r={th["beta_r0"]:.7g} success={res.success}',flush=True)
 df=pd.DataFrame([{k:r[k] for k in ['r0_r_upper','success','logLik','AIC','nfev','elapsed_seconds','r0_r','initial_s_r','beta_r0','omega_r0']} for r in rows]);df.to_csv(out/'m1_r0r_physical_boundary_audit.csv',index=False)
 (out/'m1_r0r_physical_boundary_audit.json').write_text(json.dumps({'rows':df.to_dict(orient='records'),'best':max(rows,key=lambda r:r['logLik'])},indent=2)+'\n')
if __name__=='__main__':main()
