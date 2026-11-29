#!/usr/bin/env python3
"""Check finite-difference stationarity across step sizes; local diagnostic only."""
from __future__ import annotations
import os
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve();sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model
BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
def main():
 candidate=json.load(open(ROOT/'results/global_optimality/m1_high_precision_slsqp.json'))
 t0=candidate['theta'];cfg=load_config();m=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 c,d,_,fixed,sub=prepare_for_diagnostics(m,cfg);ll=prepare_fast_likelihood(c,d,fixed=fixed,substeps=sub,mask=np.ones(len(d['tests_f']),bool))
 names=list(model.MODELS['M1_climate']);free=[x for x in names if x!='r0_f']
 custom={'beta_f0':(.5,128.),'beta_r0':(.2,2048.),'omega_f0':(1/520,.4),'omega_r0':(1/16640,.1),'r0_f':(0.,.9),'r0_r':(.05,.99999)}
 def b(k):return custom.get(k,model.PARAMS[k][:2])
 def tou(k,v):
  lo,hi=b(k);return (np.log(v)-np.log(lo))/(np.log(hi)-np.log(lo)) if model.PARAMS[k][2]=='log' else (v-lo)/(hi-lo)
 def fru(k,u):
  lo,hi=b(k);return float(np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo)))) if model.PARAMS[k][2]=='log' else float(lo+u*(hi-lo))
 z=np.array([tou(k,t0[k]) for k in free])
 def unpack(x):
  t=dict(BASE);t['r0_f']=0.
  for k,u in zip(free,x):t[k]=fru(k,u)
  return t
 def f(x):return -float(ll(unpack(x)))
 f0=f(z);outs=[]
 for h in [1e-4,3e-5,1e-5,3e-6,1e-6]:
  n=len(z);g=np.zeros(n);H=np.zeros((n,n));eye=np.eye(n)
  fp=[];fm=[]
  for i in range(n):
   fp.append(f(z+h*eye[i]));fm.append(f(z-h*eye[i]));g[i]=(fp[-1]-fm[-1])/(2*h);H[i,i]=(fp[-1]-2*f0+fm[-1])/(h*h)
  for i in range(n):
   for j in range(i+1,n):
    v1=f(z+h*eye[i]+h*eye[j]);v2=f(z+h*eye[i]-h*eye[j]);v3=f(z-h*eye[i]+h*eye[j]);v4=f(z-h*eye[i]-h*eye[j])
    H[i,j]=H[j,i]=(v1-v2-v3+v4)/(4*h*h)
  eig=np.linalg.eigvalsh(H)
  outs.append({'step_unit':h,'max_abs_gradient':float(np.max(np.abs(g))),'gradient_norm':float(np.linalg.norm(g)),'hessian_min_eigenvalue':float(eig.min()),'hessian_max_eigenvalue':float(eig.max()),'hessian_positive_definite':bool(eig.min()>0)})
  print(outs[-1],flush=True)
 # Feasible one-sided derivative for r0_f at its physical lower bound (minimisation objective = -logLik).
 def f_r0f(v):
  t=dict(t0);t['r0_f']=float(v)
  return -float(ll(t))
 base_f=f_r0f(0.0); kkt=[]
 for h0 in [1e-3,1e-4,1e-5,1e-6,1e-7]:
  der=(f_r0f(h0)-base_f)/h0
  kkt.append({'forward_step_r0_f':h0,'one_sided_derivative_negative_loglik':float(der),'lower_bound_kkt_direction_consistent':bool(der >= 0)})
 # One-dimensional exact conditional profile in r0_r holding other parameters fixed.
 def f_r(r):
  t=dict(t0);t['r0_r']=float(r)
  return -float(ll(t))
 rr=minimize_scalar(f_r,bounds=(.9970,.9973),method='bounded',options={'xatol':1e-12,'maxiter':500})
 one={'success':bool(rr.success),'r0_r':float(rr.x),'logLik':float(-rr.fun),'original_r0_r':t0['r0_r'],'original_logLik':candidate['logLik'],'nfev':int(rr.nfev)}
 out={'candidate_logLik':candidate['logLik'],'step_sensitivity':outs,'r0_f_lower_bound_kkt_check':kkt,'conditional_r0_r_profile_fixed_other_params':one,
  'interpretation':'Finite-difference local stationarity checks are step-sensitive in this stiff/ill-conditioned likelihood. They are diagnostics, not a global certificate.'}
 (ROOT/'results/global_optimality/m1_stationarity_step_sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
 print('R0R_PROFILE',one)
if __name__=='__main__':main()
