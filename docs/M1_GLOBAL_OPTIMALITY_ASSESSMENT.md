# M1 global-optimality and identifiability assessment

**Audit addendum:** 2.3.1  
**Model:** `M1_climate`  
**Objective:** maximise the full-data Beta-Binomial log-likelihood for the 18 free M1 parameters on the 222-week analysis window in the bundled `master_weekly.csv` snapshot.

## Executive conclusion

**A mathematical global-optimality certificate has not been established.** The best numerical candidate found in the tested expanded search region is reproducible under two independent local solvers, but the objective is strongly ill-conditioned and the fitted epidemiological state is biologically extreme. It would be inaccurate to describe this as a proven global MLE or to present its parameter values as reliable biological estimates.

The defensible description is:

> The M1 climate model's best numerical candidate found in an expanded parameter search has log-likelihood −722.646583 and AIC 1481.293166. Independent L-BFGS-B and SLSQP refinements agree to approximately 3 × 10⁻¹¹ in log-likelihood. Multiple global-search and multi-start investigations found several distinct modes and substantial parameter-bound sensitivity. Global optimality is not certified, and the candidate exhibits strong confounding between RSV transmission and initial susceptibility.

This audit therefore **does not authorise the claim that M1's global optimum has been established**.

## Objective and analysis window

- Model: `M1_climate`.
- Free parameters: 18.
- Full-data weekly observations: 222.
- Observation likelihood: the repository's Beta-Binomial likelihood and compiled RK4 forward model.
- Climate covariate: the same `QV2M` specific-humidity feature used in the v2.3.0 pipeline.
- All candidate refinements in this audit use the same bundled `master_weekly.csv`, likelihood implementation, fixed natural-history transition rates and 222-week mask. Parameter bounds are changed only in the explicit bound-expansion experiments below.

The 18 free parameters are the 16 baseline parameters in `model.BASE` plus `a_f` and `a_r`. The interaction and sequence/ESM coefficients are not M1 free parameters.

## Best numerical candidate found

The final high-precision solution is saved in:

- `results/global_optimality/m1_high_precision_l_bfgs_b.json`
- `results/global_optimality/m1_high_precision_slsqp.json`
- `results/global_optimality/m1_high_precision_refinement_summary.json`

| Quantity | Result |
|---|---:|
| Log-likelihood | **−722.6465830733** |
| AIC (18 parameters) | **1481.2931661465** |
| L-BFGS-B log-likelihood | −722.6465830732946 |
| SLSQP log-likelihood | −722.6465830732659 |
| Absolute difference between solvers | 2.87 × 10⁻¹¹ |
| L-BFGS-B iterations | 269 |
| SLSQP iterations | 29 |

The near-identical objective values and parameter vectors provide strong evidence that both solvers reached the same local basin. This is local numerical agreement, not proof that no better basin exists elsewhere.

### Parameter estimates at this candidate

| Parameter | Estimate | Interpretation |
|---|---:|---|
| `beta_f0` | 1.78172 / week | Baseline influenza A(H3) transmission coefficient |
| `beta_r0` | 437.497 / week | Baseline RSV transmission coefficient |
| `omega_f0` | 0.114026 / week | Influenza recovered-to-susceptible transition rate |
| `omega_r0` | 0.0000600962 / week | RSV recovered-to-susceptible transition rate |
| `r0_f` | 0.00000 | Initial influenza recovered fraction at its physical lower bound |
| `r0_r` | 0.997143 | Initial RSV recovered fraction |
| `i0_r` | 0.000003854 | Initial RSV infected fraction used by the initial-state construction |
| `a_f` | 0.20915 | Influenza climate coefficient |
| `a_r` | −0.31601 | RSV climate coefficient |
| `q_r` | 690.946 | RSV observation scaling parameter |

Other estimates are preserved in the two JSON fit files above.

## Why this candidate is biologically problematic

The model's initial RSV susceptible fraction is constructed as:

\[
S_{r,0}=1-r_{r,0}-2i_{r,0}.
\]

At the best numerical candidate:

- `r0_r` = 0.997143, meaning approximately **99.714%** of the population starts in the recovered compartment.
- `S0_r` = approximately **0.002850**, meaning only **0.285%** starts susceptible.
- `beta_r0` = approximately **437.5 per week**.
- `beta_r0 × S0_r` = approximately **1.24669**, which stays nearly constant across several bound-expansion solutions while the two individual values move substantially.
- `omega_r0` = approximately 0.00006010 per week. Since the model transitions from R to S at this rate, its implied mean recovered-state duration is `1 / omega_r0`, approximately **16,640 weeks or 319 years**.

This is an extreme model-implied initial condition and an effectively permanent recovered state. The bundled surveillance data do not independently establish that 99.7% of the German population was in a fully protected RSV-recovered compartment at the start of the model window. The fit therefore appears to exploit compensation among transmission, initial immunity, waning and observation parameters.

The nearly stable product `beta_r0 × S0_r` is evidence of **strong parameter compensation / weak identifiability**. It is not by itself a proof of exact structural non-identifiability, but it is sufficient to prohibit a confident biological interpretation of `beta_r0` and `r0_r` separately without further data or constraints.

## Search history and reproducibility

All scripts and machine-readable outputs are stored under `scripts/` and `results/global_optimality/`.

### 1. Original parameter box

The original bounds are defined in `src/h3n2_rsv/model.py`.

- A 16-start Sobol local audit in the original box found a best log-likelihood of **−734.357961** (AIC 1504.715922); only one of the 16 starts reached that basin.
- An unseeded Sobol-initialised differential-evolution run (350 generations) did not reach that basin and stopped at a much lower likelihood.
- Two incumbent-seeded differential-evolution strategies and two dual-annealing runs did not improve the incumbent within their configured iteration/evaluation budgets. The DE/annealing records include their termination messages; maximum-iteration or maximum-function-call termination is not a proof of convergence.

See `m1_original_box_global_recheck.json`, `m1_originalbox_sobol_local_starts.csv` and the individual DE/annealing JSON records.

### 2. Parameter-bound expansion

The original box constrained the solution. Successive experiments widened selected ranges and re-optimised from the previous best candidate:

- `beta_f0` upper limit was expanded from 8 to 128.
- `beta_r0` upper limit was expanded through 16, 32, 64, 128, 256, 512, 1024 and 2048.
- `omega_f0` upper limit was expanded to 0.4 per week.
- `omega_r0` lower limit was reduced through 1/1040, 1/2080, 1/4160, 1/8320, 1/16640 and then 1/33280, 1/66560, 1/133120 and 1/266240.
- `r0_f` lower limit was allowed to reach its physical limit of zero.
- `r0_r` upper limit was raised through 0.92, 0.95, 0.98, 0.995, 0.997, 0.999, 0.9999 and 0.99999.

The likelihood continued to improve as some original bounds were relaxed. In the final lower-waning continuation, the fitted `omega_r0` stayed at approximately 6.0096 × 10⁻⁵ per week even when its lower limit was reduced to 1/266240. The fitted `r0_r` also remained below the expanded 0.99999 upper limit. The best high-precision candidate therefore does not sit on those two expanded bounds, but its estimates remain biologically extreme.

The parameter-bound trajectories are summarised in:

- `m1_omega_r_bound_expansion.csv`
- `m1_omega_r_continuation.csv`
- `m1_beta_r0_upper_expansion.csv`
- `m1_r0r_physical_boundary_audit.csv`
- `m1_boundary_path_points.csv`

The expanded bounds were exploratory numerical ranges, **not independently justified biological priors**. Do not silently replace the model's published/default bounds with these values.

### 3. High-precision local refinement

L-BFGS-B and SLSQP started from the same best expanded-box candidate and converged to the same likelihood to approximately 3 × 10⁻¹¹. Their full settings and fitted parameters are saved in the high-precision JSON files.

The one-dimensional conditional profile of `r0_r`, with all other parameters fixed at the final candidate, peaks at approximately 0.997142703 and reproduces the same log-likelihood (−722.6465830738). This is a **conditional** profile, not a nuisance-reoptimised profile for every parameter.

### 4. Local curvature and numerical conditioning

`m1_stationarity_step_sensitivity.json` reports finite-difference gradient and Hessian checks at several step sizes. At a unit-space step of 1 × 10⁻⁶, the 17-dimensional interior Hessian estimate is positive definite, with minimum eigenvalue approximately 0.455 and maximum eigenvalue approximately 1.0004 × 10⁹. The resulting condition number is approximately 2.2 × 10⁹.

The finite-difference gradient is also step-sensitive: the maximum absolute gradient decreases from very large values at coarse steps to approximately 0.101 at a 1 × 10⁻⁶ step. This supports a well-defined local basin but also demonstrates severe numerical ill-conditioning. `r0_f=0` is a physical lower bound; one-sided feasible perturbations increase the negative log-likelihood, with derivative approximately +37.10 in the negative-log-likelihood objective at a 1 × 10⁻⁶ forward step, consistent with an active lower-bound condition.

These checks support local constrained optimality in the tested numerical precision. They do not establish global optimality.

## Why global optimality is not certified

The objective is an 18-dimensional, nonlinear ODE-based likelihood with parameter bounds, invalid-state penalties and poorly identified parameter combinations. The search methods used here are valuable exploration tools but do not provide a proof from finite runs:

- SciPy describes differential evolution as stochastic; its runs terminate according to population convergence or configured iteration limits.
- Dual annealing also has explicit iteration and function-evaluation limits.
- A formal certificate would require a validated global method with defensible assumptions and a complete bound over the declared parameter domain (for example, interval branch-and-bound with validated ODE and likelihood bounds). Such a certificate has not been produced here.
- SciPy's SHGO documentation describes a theoretical finite-time convergence result for its default simplicial sampling under its assumptions, while also characterising SHGO as most appropriate for low-dimensional problems. This 18-parameter ODE likelihood is not a routine SHGO certification problem.

References:

- SciPy differential evolution: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html
- SciPy dual annealing: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.dual_annealing.html
- SciPy SHGO: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.shgo.html

## Consequences for model comparison

**Do not replace the main M0–M2 AIC table with this M1 AIC alone.** The M1 search used expanded exploratory bounds, while the existing M0 and M2 fits were not rerun under a matched, scientifically justified expanded-bound protocol. A valid model-selection table requires all competing models to use the same observation window, likelihood, data masks and a comparably thorough optimisation protocol. Refit M0 and M2 under the same final, pre-registered bounds before updating a comparative AIC ranking.

The current M1 candidate is a numerical optimisation audit result, not a validated epidemiological conclusion.

## What would be needed next

1. Obtain independent evidence or a defensible prior for initial RSV seroprevalence / immune fraction in the target population and time window.
2. Reparameterise or regularise the RSV initial state and transmission to address the `beta_r0`–`S0_r` compensation. Consider estimating the identifiable product or a more directly informed initial-state quantity rather than reporting both unconstrained values.
3. Use biologically supported priors/bounds for RSV immune waning; a fitted mean recovered duration of 319 years is not a credible natural-history estimate without a specific interpretation.
4. Refit M0, M1 and M2 under matched parameter constraints and identical data windows.
5. Repeat global exploration and nuisance-reoptimised profile likelihoods after the biological constraints are pre-registered.
6. If a mathematical certificate is genuinely required, formulate a reduced, well-scaled problem suitable for validated interval global optimisation.

## Reproduction commands

From the repository root (CPU-only; uses the bundled data snapshots):

```bash
python scripts/16_m1_original_box_global_recheck.py
python scripts/19_m1_expand_r0r_bound.py
python scripts/20_m1_omega_r_bound_expansion.py
python scripts/21_m1_beta_r_upper_expansion.py
python scripts/22_m1_r0r_physical_boundary_audit.py
python scripts/26_m1_high_precision_local_refinement.py
python scripts/27_m1_omega_r_boundary_continuation.py
python scripts/24_m1_stationarity_step_sensitivity.py
python scripts/28_m1_global_optimality_summary_figure.py
```

These commands reproduce finite numerical audits. They do not turn the result into a mathematical global-optimality proof.
