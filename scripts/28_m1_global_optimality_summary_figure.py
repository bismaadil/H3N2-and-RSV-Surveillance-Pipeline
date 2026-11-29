#!/usr/bin/env python3
"""Generate a reproducible plot of M1 bound sensitivity and local profile."""
from __future__ import annotations
import os
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve();sys.path.insert(0,str(CODE_ROOT/'src'))
from h3n2_rsv.config import load_config
from h3n2_rsv.diagnostics import prepare_for_diagnostics
from h3n2_rsv.numba_backend import prepare_fast_likelihood

def readj(name):return json.load(open(ROOT/'results/global_optimality'/name))
def main():
 out=ROOT/'results/global_optimality'; figdir=ROOT/'results/figures';figdir.mkdir(parents=True,exist_ok=True)
 cand=readj('m1_high_precision_slsqp.json');th=cand['theta']
 cfg=load_config();m=pd.read_csv(ROOT/'data/processed/master_weekly.csv',parse_dates=['week_start'])
 c,d,_,fixed,sub=prepare_for_diagnostics(m,cfg);ll=prepare_fast_likelihood(c,d,fixed=fixed,substeps=sub,mask=np.ones(len(d['tests_f']),bool))
 # Conditional r0_r profile holding every other parameter at the final candidate.
 rr=np.linspace(.9965,.9977,61);prof=[]
 for r in rr:
  t=dict(th);t['r0_r']=float(r)
  S=1-r-2*t['i0_r'];prof.append({'r0_r':r,'logLik':float(ll(t)),'initial_s_r':S})
 pd.DataFrame(prof).to_csv(out/'m1_r0r_conditional_profile.csv',index=False)
 # Collect boundary-expansion fits, using saved JSONs to calculate S0 exactly.
 files=['m1_r0r_upper_0_995.json','m1_omega_r_lower_0_0004807692307692308.json','m1_omega_r_lower_0_0002403846153846154.json',
        'm1_omega_r_lower_0_0001201923076923077.json','m1_omega_r_lower_6_009615384615385e-05.json',
        'm1_beta_r0_upper_256.json','m1_beta_r0_upper_512.json','m1_beta_r0_upper_1024.json','m1_beta_r0_upper_2048.json',
        'm1_r0r_physical_upper_0_99999.json','m1_high_precision_slsqp.json']
 points=[]
 for fn in files:
  dct=readj(fn);t=dct['theta'];S=1-t['r0_r']-2*t['i0_r']
  points.append({'file':fn,'logLik':dct['logLik'],'AIC':dct.get('AIC',float('nan')),'beta_r0':t['beta_r0'],'omega_r0':t['omega_r0'],'r0_r':t['r0_r'],'initial_s_r':S,'beta_r0_times_initial_s_r':t['beta_r0']*S})
 pd.DataFrame(points).to_csv(out/'m1_boundary_path_points.csv',index=False)
 # Plot four panels.
 fig,ax=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
 # beta vs S
 x=np.array([p['beta_r0'] for p in points]);y=np.array([p['initial_s_r'] for p in points]);
 ax[0,0].scatter(x,y)
 ax[0,0].set_xscale('log');ax[0,0].set_yscale('log');ax[0,0].set_xlabel(r'Fitted RSV transmission rate $\beta_{r0}$ (per week)');ax[0,0].set_ylabel('Initial RSV susceptible fraction')
 ax[0,0].set_title(r'Compensation between $\beta_{r0}$ and $S_{r0}$')
 for p in points[-5:]:ax[0,0].annotate(f"{p['beta_r0']:.0f}",(p['beta_r0'],p['initial_s_r']),fontsize=8)
 # likelihood path
 ax[0,1].plot(range(len(points)),[p['logLik'] for p in points],marker='o')
 ax[0,1].set_xticks(range(len(points)));ax[0,1].set_xticklabels([str(i+1) for i in range(len(points))]);ax[0,1].set_xlabel('Successive bound-expansion/refinement fit');ax[0,1].set_ylabel('Log-likelihood')
 ax[0,1].set_title('Likelihood improvements during bound expansion')
 # omegaR lower vs fit estimate
 ome=pd.read_csv(out/'m1_omega_r_bound_expansion.csv');cont=pd.read_csv(out/'m1_omega_r_continuation.csv')
 lower=np.r_[ome['omega_r0_lower'].to_numpy(),cont['omega_r0_lower'].to_numpy()]
 fitted=np.r_[ome['omega_r0'].to_numpy(),cont['omega_r0'].to_numpy()]
 ax[1,0].plot(lower,fitted,marker='o');ax[1,0].set_xscale('log');ax[1,0].set_yscale('log');ax[1,0].invert_xaxis()
 ax[1,0].set_xlabel(r'Imposed lower bound for $\omega_{r0}$');ax[1,0].set_ylabel(r'Fitted $\omega_{r0}$')
 ax[1,0].set_title('RSV immune-waning lower-bound stability')
 # r0 profile
 ax[1,1].plot(rr,[p['logLik'] for p in prof]);ax[1,1].axvline(th['r0_r'],linestyle='--')
 ax[1,1].set_xlabel('Initial RSV recovered fraction r0_r');ax[1,1].set_ylabel('Conditional log-likelihood')
 ax[1,1].set_title('Conditional profile (other parameters fixed)')
 fig.suptitle('M1 numerical optimality and identifiability audit',fontsize=15)
 path=figdir/'Fig_M1_Global_Optimality_Audit.png';fig.savefig(path,dpi=180);plt.close(fig)
 # summary JSON
 summary={'candidate_source':'m1_high_precision_slsqp.json','model':'M1_climate','free_parameter_count':18,'logLik':cand['logLik'],'AIC':cand['AIC'],
  'S0_r':1-th['r0_r']-2*th['i0_r'],'beta_r_times_S0_r':th['beta_r0']*(1-th['r0_r']-2*th['i0_r']),
  'mean_rsv_recovered_duration_years':(1/th['omega_r0'])/52.1775,'mean_flu_recovered_duration_weeks':1/th['omega_f0'],
  'local_solvers':{'L-BFGS-B':readj('m1_high_precision_l_bfgs_b.json')['logLik'],'SLSQP':cand['logLik']},
  'conditional_r0_r_profile_max':max(prof,key=lambda p:p['logLik']),'figure':str(path.relative_to(ROOT)),
  'important':'Best numerical candidate in the tested expanded box; not a global-optimality certificate.'}
 (out/'m1_global_optimality_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
