# Scientific assumptions, definitions and interpretation limits

## 1. Research question

Can a mechanistic two-pathogen model describe German primary-care sentinel influenza A(H3) and RSV detections as a function of annual seasonality, one climate covariate and possible cross-pathogen susceptibility reduction? Does an exploratory human H3N2 HA1 sequence-pool feature add explanatory information after those terms are included?

This is an observational modelling exercise. It is not designed to establish causality, population-level incidence, antibody escape or vaccine effectiveness.

## 2. Epidemiological outcome and surveillance denominator

The ECDC series provides German primary-care sentinel detections by pathogen/subtype and testing counts. The influenza numerator used here is `A(H3)`; the ECDC weekly stream used in this repository does not provide N2 confirmation for every A(H3) detection. Consequently, the epidemiological outcome is **influenza A(H3)**, not confirmed H3N2.

The available influenza denominator is the total influenza sentinel testing count, not an H3-specific test count. Therefore `pos_f / tests_f` is a detection-share proxy. It must not be called an H3-specific positivity rate or population incidence. RSV detections are paired with RSV tests. Missing subtype observations remain missing and are not converted to zero.

Sentinel systems test a subset of patients seen in sentinel practices. Testing behaviour, sampling frames and reporting completeness can vary over time. Any model fit is conditional on this surveillance process.

## 3. Joint SEITR state space

Each pathogen has five states: susceptible (S), exposed/latent (E), infectious (I), temporarily protected after infection (T), and recovered/immune (R). The joint model tracks every influenza-by-RSV state combination, giving 5 × 5 = 25 compartments, plus two cumulative-incidence accumulators.

- S → E: infection according to pathogen-specific force of infection, with temporary cross-pathogen susceptibility reduction.
- E → I: progression at rate `kappa`.
- I → T: leaving infectiousness at rate `gamma`.
- T → R: transition out of the temporary cross-protection state at rate `tau`.
- R → S: waning of pathogen-specific immunity at rate `omega`.

The T state represents a temporary post-infectious period during which susceptibility to the other pathogen is reduced in this model. On transition T → R, this modelled heterologous protection ends, while pathogen-specific (homologous) recovered/immune status persists until R → S. The model therefore separates temporary cross-protection from longer-lived pathogen-specific immunity. This is a simplifying mechanistic hypothesis, not a directly measured immune mechanism.

All transition rates are per week. Their reciprocal is the implied mean waiting time in weeks. The configured fixed rates imply the following mean durations:

| Transition rate | Value (per week) | Implied mean waiting time |
|---|---:|---:|
| Influenza latent progression `kappa_f` | 3.5 | 0.286 weeks (~2.0 days) |
| Influenza infectious clearance `gamma_f` | 1.75 | 0.571 weeks (~4.0 days) |
| RSV latent progression `kappa_r` | 1.5 | 0.667 weeks (~4.7 days) |
| RSV infectious clearance `gamma_r` | 0.9 | 1.111 weeks (~7.8 days) |
| Temporary cross-protection decay `tau_f`, `tau_r` | 0.3333 | 3.0 weeks |

These are fixed modelling assumptions, not values estimated from this dataset. Their pathogen-specific definitions, literature ranges and appropriateness must be verified before biological interpretation. In particular, incubation-period estimates from the literature are not automatically equivalent to a model's latent-state duration.

For influenza and RSV infectious prevalences `I_f(t)` and `I_r(t)`:

`lambda_f(t) = beta_f(t) * I_f(t)`

`lambda_r(t) = beta_r(t) * I_r(t)`

A person in RSV I or T has influenza susceptibility multiplied by `1 - phi_rf`; a person in influenza I or T has RSV susceptibility multiplied by `1 - phi_fr`. These terms represent a hypothesised temporary reduction in susceptibility, not demonstrated causal interference.

The initial joint distribution is constructed from independent pathogen-state marginals. This is a simplifying assumption.

## 4. Transmission forcing and climate

One climate covariate is used at a time:

`log(beta_f(t)) = log(beta_f0) - a_f * climate_z(t) + s_f*sin(t) + c_f*cos(t)`

`log(beta_r(t)) = log(beta_r0) - a_r * climate_z(t) + s_r*sin(t) + c_r*cos(t)`

The main configuration uses NASA POWER `QV2M`, which is **specific humidity at 2 m**. It is not relative humidity (`RH2M`). `T2M` is air temperature at 2 m. Climate values are averaged equally across five selected German city points; this is not a population-weighted national exposure estimate.

The bundled historical NASA daily CSV does not retain the original API parameter-unit metadata. The pipeline therefore avoids an absolute-unit claim for the cached QV2M values and stores API metadata on refreshed downloads. Verify the AG-community parameter dictionary and units before interpreting absolute values. Standardisation is a modelling transform, not proof of the original unit.

Temperature and specific humidity should be compared in a separate pre-specified sensitivity run; they should not be fitted simultaneously in the primary model because both may track seasonality.

## 5. HA1 sequence feature

### Reference and numbering

The bundled reference is `YEL88091.1`, a mature HA1 annotation extracted from the GenBank snapshot. It is an alignment template, not a WHO vaccine strain and not a biological antigenic baseline. The script aligns each query HA1 to this reference and maps the canonical site coordinates onto the alignment.

**Manual prerequisite:** verify that the selected mature HA1 reference coordinates correspond to the intended published H3 numbering convention. Alignment coordinates and standard H3 numbering are not automatically interchangeable in the presence of insertions/deletions. The reference should be reviewed against a curated influenza reference or by a domain expert before treating individual residue calls as final.

### Canonical sites A–E

The core 131-residue panel is based on the previously identified five-site panel in Gupta et al. (2010), Table 3:

- Site A: 19 residues
- Site B: 22 residues
- Site C: 27 residues
- Site D: 41 residues
- Site E: 22 residues

Total: 131 residues. Koel et al. seven positions are retained as a separate descriptive feature, not merged into the A–E definition.

### Project-specific metric (not classical p-epitope)

For each pair of sequences, the pipeline calculates the mismatch fraction separately within each eligible site and takes the maximum site-specific fraction. It then compares a trailing current H3N2 sequence pool with an earlier H3N2 pool, using country-pair-stratified pair weights.

The weekly feature is named `pairwise_dominant_site_divergence`. It is a **project-specific pairwise dominant-site sequence divergence measure**. It is not the classical vaccine-strain-based `p_epitope`, which compares circulating and vaccine/reference strains and defines the dominant epitope from the largest fractional amino-acid change. No vaccine strain is used in the current feature calculation.

The current pool uses sequences collected in the 12 weeks before the target week, excluding the target week itself. The historical comparison pool uses sequences 14–130 weeks before the target week. No sequence collected on or after the target week is used. The current and historical pools are sampled with a per-country cap and equal weighting of represented country-pair strata. This reduces domination by heavily sequenced countries but does not create a representative sample.

Only short missing runs are carried forward from the last prior observed feature value. No linear interpolation from future weeks is used. Leading gaps and long gaps remain missing.

The sequence feature is not an HI titre, neutralisation measurement, antibody-binding measurement or clinical immune-escape measurement. Claims about antigenic phenotype require independent HI/neutralisation data and validation.

## 6. Optional ESM-2 feature

`esm_embedding_novelty` is a cosine-distance-based comparison of pooled ESM-2 hidden-state representations. ESM-2 is a protein language model. Generic embedding distance is not antigenic distance and does not establish immune escape. It is disabled by default and should be included in model comparison only when embeddings have actually been generated, their model/revision signature is saved, and the feature has adequate non-missing coverage. Independent assay validation is needed for biological interpretation.

## 7. Observation likelihood

The model maps latent model incidence to a weekly sentinel detection probability using an estimated observation/reporting parameter:

`p_t = 1 - exp(-q * incidence_t)`

Observed positive detections `Y_t` among `N_t` tests are modelled as:

`Y_t ~ BetaBinomial(N_t, alpha_t, beta_t)`

where `alpha_t = p_t*k` and `beta_t = (1-p_t)*k`.

This enforces `0 ≤ Y_t ≤ N_t` and allows overdispersion relative to a Binomial model. Weeks with missing tests or missing detections contribute no likelihood term. The H3 detection numerator is paired with total influenza sentinel tests; it is not a subtype-specific denominator. Interpretation of the observation model should remain at the level of a sentinel detection-share proxy.

## 8. Competing hypotheses

- M0: annual seasonality only.
- M1: M0 plus one climate covariate.
- M2: M1 plus bidirectional cross-pathogen susceptibility reduction.
- M3 sequence novelty: M2 plus the project-specific pairwise dominant-site sequence feature.
- M3 ESM-2: M2 plus optional ESM-2 embedding novelty, only if computed and eligible.
- M4 combined: M2 plus both sequence and ESM-2 features, only if both have valid computed coverage.

All models in an AIC table must use the same observation weeks, outcome definition and likelihood. Parameter counts and optimizer status must be reported. AIC measures relative in-sample fit; time-held-out likelihood is a separate predictive diagnostic.

## 9. Validation and limits

1. Profile likelihood must re-optimise nuisance parameters to convergence; failed profile points are flagged and not interpreted as confidence limits.
2. Circular-shift placebo optimisation must converge for each accepted shift; it is an exploratory temporal-alignment check, not causal evidence.
3. Sensitivity analysis must reproduce the main-model baseline AIC before scenario differences are interpreted.
4. Parameter estimates at or near bounds signal possible weak identifiability; the boundary audit must be reviewed before biological interpretation.
5. A retrospective time holdout is conditional on the covariates available for those dates. It is not a prospective forecast. Feature construction must not use data collected after the target week.
6. NCBI sequence submissions are not population-representative. The bundled 10,000-record snapshot may be truncated at the historical fetch cap.
7. The H3 subtype series is incomplete for many weeks in the bundled Germany snapshot. Missing values remain missing.
8. Climate city means are coarse proxies and may be collinear with annual seasonality.
9. No causal, antibody escape, immunity, vaccine effectiveness or population incidence conclusion should be made from this observational pipeline alone.


## RSV immunity-waning sensitivity values

The optional 359-, 203-, 183- and 63-day scenarios are drawn from heterogeneous literature-specified RSV transmission-model assumptions summarised in Lang JC (2022), *Journal of Mathematical Biology*, 84:26, DOI: 10.1007/s00285-021-01706-y. They are not universal biological estimates or population-specific priors for this German sentinel dataset. The literature review distinguishes natural-immunity waning from other immunity-waning parameterisations; users must ensure that the compartment transition in this project is conceptually comparable before interpreting any fixed-duration scenario.
