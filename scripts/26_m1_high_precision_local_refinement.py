#!/usr/bin/env python3
"""High-precision constrained local refinement of current expanded-box M1 candidate."""
from __future__ import annotations
import os
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve();sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model
BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
def main():
 p=json.load(open(ROOT/'results/global_optimality/m1_r0r_physical_upper_0_99999.json'));theta=p['theta']
 cfg=load_config();m=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start']);c,d,_,fixed,sub=prepare_for_diagnostics(m,cfg);ll=prepare_fast_likelihood(c,d,fixed=fixed,substeps=sub,mask=np.ones(len(d['tests_f']),bool))
 names=list(model.MODELS['M1_climate']);free=[k for k in names if k!='r0_f']
 custom={'beta_f0':(.5,128.),'beta_r0':(.2,2048.),'omega_f0':(1/520,.4),'omega_r0':(1/16640,.1),'r0_f':(0.,.9),'r0_r':(.05,.99999)}
 def b(k):return custom.get(k,model.PARAMS[k][:2])
 def tou(k,v):
  lo,hi=b(k);return (np.log(v)-np.log(lo))/(np.log(hi)-np.log(lo)) if model.PARAMS[k][2]=='log' else (v-lo)/(hi-lo)
 def fru(k,u):
  lo,hi=b(k);u=float(u);return float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo)))) if model.PARAMS[k][2]=='log' else float(lo+u*(hi-lo))
 def unpack(z):
  t=dict(BASE);t['r0_f']=0.
  for k,u in zip(free,z):t[k]=fru(k,u)
  return t
 def f(z):return -float(ll(unpack(z)))
 z0=np.array([tou(k,theta[k]) for k in free]);rows=[]
 for method in ['L-BFGS-B','SLSQP']:
  t0=time.time();opts={'maxiter':50000,'ftol':1e-15,'finite_diff_rel_step':1e-6}
  if method=='L-BFGS-B':opts.update({'maxfun':800000,'gtol':1e-8,'maxls':100,'maxcor':50})
  else:opts.update({'maxiter':20000,'disp':False})
  res=minimize(f,z0,method=method,jac='3-point',bounds=[(0,1)]*len(free),options=opts)
  th=unpack(res.x);g=approx_derivative(f,res.x,method='3-point',abs_step=1e-6)
  row={'method':method,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),'AIC':float(model.aic(-res.fun,len(names))),
   'nit':int(getattr(res,'nit',-1)),'nfev':int(getattr(res,'nfev',-1)),'elapsed_seconds':time.time()-t0,'max_abs_gradient_abs_step_1e-6':float(np.max(np.abs(g))),
   'gradient_norm_abs_step_1e-6':float(np.linalg.norm(g)),'theta':th}
  rows.append(row);z0=res.x
  print({k:v for k,v in row.items() if k!='theta'},flush=True)
  (ROOT/f'results/global_optimality/m1_high_precision_{method.lower().replace("-","_")}.json').write_text(json.dumps(row,indent=2)+'\n')
 (ROOT/'results/global_optimality/m1_high_precision_refinement_summary.json').write_text(json.dumps({'input_logLik':p['logLik'],'results':rows},indent=2)+'\n')
if __name__=='__main__':main()
