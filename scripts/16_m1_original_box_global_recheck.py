#!/usr/bin/env python3
"""Final independent M1 search within the repository's original declared bounds.

This reports the strongest constrained candidate and a KKT/local-curvature check.
It does not claim a mathematical proof of global optimality.
"""
from __future__ import annotations
import os
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import differential_evolution,dual_annealing,minimize
from scipy.stats import qmc
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve();sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.inference import _from_unit,_to_unit
from h3n2_rsv.numba_backend import prepare_fast_likelihood
from h3n2_rsv import model
BASE={"beta_f0":2.,"beta_r0":1.5,"season_f_sin":0.,"season_f_cos":0.,"season_r_sin":0.,"season_r_cos":0.,"omega_f0":1/90,"omega_r0":1/60,"a_f":0.,"a_r":0.,"phi_rf":0.,"phi_fr":0.,"theta_seq":0.,"theta_e":0.,"q_f":50.,"q_r":50.,"k_f":30.,"k_r":30.,"i0_f":1e-3,"i0_r":1e-3,"r0_f":.35,"r0_r":.4}
def main():
 cfg=load_config();meta=json.load(open(ROOT/'results/tables/fit_run_metadata.json'))
 master=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 cov,data,_,fixed,sub=prepare_for_diagnostics(master,cfg)
 ll=prepare_fast_likelihood(cov,data,fixed=fixed,substeps=sub,mask=np.ones(len(data['tests_f']),bool))
 names=list(model.MODELS['M1_climate']);bounds=[(0.,1.)]*len(names)
 def unpack(u):
  t=dict(BASE)
  for k,v in zip(names,u):t[k]=_from_unit(k,float(v))
  return t
 def f(u):return -ll(unpack(u))
 p=ROOT/'results/global_optimality';p.mkdir(exist_ok=True,parents=True)
 ref=json.load(open(p/'m1_local_refinement_summary.json'))
 incumbent_theta=dict(BASE);incumbent_theta.update(ref['theta'])
 incumbent=np.array([_to_unit(k,incumbent_theta[k]) for k in names])
 incumbent_ll=float(ll(incumbent_theta)); candidates=[('original_box_refined_candidate',incumbent, -incumbent_ll)]
 rows=[];start_time=time.time()
 def store(label,res,elapsed):
  row={'method':label,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),
       'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),'nit':int(getattr(res,'nit',-1)),
       'elapsed_seconds':elapsed,'x_unit':np.asarray(res.x).tolist()}
  (p/f'm1_originalbox_{label}.json').write_text(json.dumps(row,indent=2)+'\n')
  rows.append(row);candidates.append((label,np.asarray(res.x),float(res.fun)))
  print(f'{label}: ll={row["logLik"]:.9f} success={row["success"]} nfev={row["nfev"]}',flush=True)
 for label,strategy,init,seed,use_x0 in [
  ('DE_Sobol_rand1bin_unseeded','rand1bin','sobol',5501,False),
  ('DE_Halton_rand2bin_incumbent','rand2bin','halton',5502,True),
  ('DE_Sobol_best1bin_incumbent','best1bin','sobol',5503,True),
 ]:
  t=time.time();gen=[0]
  def cb(x,convergence=0.):
   gen[0]+=1
   if gen[0]%50==0:print(f'{label} generation {gen[0]} best ll={-f(x):.9f}',flush=True)
   return False
  kwargs={'x0':incumbent} if use_x0 else {}
  res=differential_evolution(f,bounds,strategy=strategy,init=init,seed=seed,popsize=12,maxiter=350,
    tol=1e-8,atol=1e-8,mutation=(.45,1.4),recombination=.8,updating='immediate',polish=False,callback=cb,**kwargs)
  store(label,res,time.time()-t)
 # Independent annealing started at incumbent (can move away and return elsewhere).
 for seed in (6601,6602):
  label=f'dual_annealing_seed{seed}';t=time.time()
  res=dual_annealing(f,bounds,maxiter=5000,maxfun=50000,seed=seed,x0=incumbent,
    minimizer_kwargs={'method':'L-BFGS-B','bounds':bounds,'options':{'maxiter':2000,'ftol':1e-12,'maxls':60}})
  store(label,res,time.time()-t)
 # Sobol local-start audit from the whole original unit box.
 sampler=qmc.Sobol(d=len(names),scramble=True,seed=7701)
 loc_rows=[]
 for j,x0 in enumerate(sampler.random(16)):
  t=time.time();res=minimize(f,x0,method='L-BFGS-B',bounds=bounds,
    options={'maxiter':2000,'maxfun':50000,'ftol':1e-10,'maxls':40})
  r={'start':j,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),
     'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),'elapsed_seconds':time.time()-t}
  loc_rows.append(r)
  candidates.append((f'Sobol_local_{j}',np.asarray(res.x),float(res.fun)))
  if (j+1)%4==0:print(f'Sobol local {j+1}/16 best ll={-min(c[2] for c in candidates):.9f}',flush=True)
 pd.DataFrame(loc_rows).to_csv(p/'m1_originalbox_sobol_local_starts.csv',index=False)
 # Polish the best candidate found by every method.
 label,xbest,funbest=min(candidates,key=lambda c:c[2])
 polished=[]
 for method,options in [('L-BFGS-B',{'maxiter':15000,'maxfun':300000,'ftol':1e-13,'gtol':1e-9,'maxls':80,'maxcor':40}),
                        ('Powell',{'maxiter':6000,'maxfev':200000,'xtol':1e-10,'ftol':1e-12})]:
  t=time.time();res=minimize(f,xbest,method=method,bounds=bounds,options=options)
  polished.append({'method':method,'success':bool(res.success),'message':str(res.message),'logLik':float(-res.fun),
    'AIC':float(model.aic(-res.fun,len(names))),'nfev':int(res.nfev),'nit':int(getattr(res,'nit',-1)),
    'elapsed_seconds':time.time()-t,'x_unit':np.asarray(res.x).tolist()})
  if res.fun<funbest:funbest=float(res.fun);xbest=np.asarray(res.x);label=method+'_final_polish'
  print(f'Polish {method}: ll={-res.fun:.9f} success={res.success}',flush=True)
 theta=unpack(xbest);best_ll=float(ll(theta));best_aic=float(model.aic(best_ll,len(names)))
 # First-order KKT check in unit coordinates. At lower bounds grad >=0; at upper bounds grad <=0.
 h=1e-5;grad=np.zeros(len(names));kkt=[]
 for i,name in enumerate(names):
  xp=xbest.copy();xm=xbest.copy()
  if xbest[i]<=1e-7:
   xp[i]=min(1.,xbest[i]+h);grad[i]=(f(xp)-f(xbest))/(xp[i]-xbest[i]);viol=max(-grad[i],0.)
  elif xbest[i]>=1-1e-7:
   xm[i]=max(0.,xbest[i]-h);grad[i]=(f(xbest[i:i+1] if False else xbest)-f(xm))/(xbest[i]-xm[i]);viol=max(grad[i],0.)
  else:
   xp[i]=min(1.,xbest[i]+h);xm[i]=max(0.,xbest[i]-h);grad[i]=(f(xp)-f(xm))/(xp[i]-xm[i]);viol=abs(grad[i])
  kkt.append({'parameter':name,'unit_value':float(xbest[i]),'physical_value':float(theta[name]),'gradient':float(grad[i]),'kkt_violation':float(viol),
              'status':'lower_active' if xbest[i]<=1e-7 else ('upper_active' if xbest[i]>=1-1e-7 else 'interior')})
 # Interior-coordinate Hessian: local curvature check on free tangent coordinates.
 interior=np.where((xbest>1e-6)&(xbest<1-1e-6))[0]
 def grad_interior(z):
  out=[]
  for i in interior:
   xp=z.copy();xm=z.copy();xp[i]=min(1.,z[i]+2e-4);xm[i]=max(0.,z[i]-2e-4)
   out.append((f(xp)-f(xm))/(xp[i]-xm[i]))
  return np.asarray(out)
 H=np.zeros((len(interior),len(interior)))
 for j,idx in enumerate(interior):
  xp=xbest.copy();xm=xbest.copy();xp[idx]=min(1.,xp[idx]+2e-4);xm[idx]=max(0.,xm[idx]-2e-4)
  H[:,j]=(grad_interior(xp)-grad_interior(xm))/(xp[idx]-xm[idx])
 H=(H+H.T)/2;eigs=np.linalg.eigvalsh(H)
 local_summary={'run_signature':meta['run_signature'],'model':'M1_climate','parameter_box':'original config model.PARAMS bounds',
  'incumbent_loglik':incumbent_ll,'best_loglik':best_ll,'best_AIC':best_aic,'improvement_loglik':best_ll-incumbent_ll,
  'best_source':label,'best_theta':theta,'global_searches':rows,'local_refinements':polished,
  'sobol_local_starts':{'n':len(loc_rows),'n_converged':sum(r['success'] for r in loc_rows),'best_loglik':max(r['logLik'] for r in loc_rows),
                         'basin_counts_round_2dp':pd.Series([round(r['logLik'],2) for r in loc_rows]).value_counts().to_dict()},
  'kkt_gradient_audit':kkt,'max_kkt_violation':max(x['kkt_violation'] for x in kkt),
  'interior_hessian_dimension':len(interior),'interior_hessian_min_eigenvalue':float(eigs.min()) if len(eigs) else None,
  'interior_hessian_positive_definite':bool(np.all(eigs>0)) if len(eigs) else None,
  'formal_global_optimality_proven':False,
  'interpretation':'Best constrained M1 solution found inside the original declared parameter box. Multiple global-search families, independent Sobol starts, local optimizers, KKT and interior-curvature diagnostics were applied. This is strong numerical evidence for a constrained local optimum, not a mathematical global certificate.'}
 (p/'m1_original_box_global_recheck.json').write_text(json.dumps(local_summary,indent=2)+'\n')
 pd.DataFrame(kkt).to_csv(p/'m1_original_box_kkt_audit.csv',index=False)
 print('\nFINAL',json.dumps({k:local_summary[k] for k in ['best_loglik','best_AIC','best_source','max_kkt_violation','interior_hessian_min_eigenvalue','interior_hessian_positive_definite','formal_global_optimality_proven']},indent=2),flush=True)
if __name__=='__main__':main()
