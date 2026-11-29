# H3N2 and RSV Surveillance Pipeline

A reproducible Nextflow and Python research pipeline for integrating Influenza A(H3), respiratory syncytial virus (RSV), climate observations, and curated human H3N2 haemagglutinin (HA) sequence data. The workflow supports epidemiological data processing, exploratory mechanistic modelling, numerical diagnostics, sensitivity analysis, sequence-derived feature analysis, and chronological machine-learning baselines.

> **Research scope:** This repository is an exploratory computational research pipeline. It is not a clinical diagnostic tool, a validated population-incidence estimator, or an operational public-health forecasting system.

## Project at a glance

| Item | Description |
|---|---|
| Project name | H3N2 and RSV Surveillance Pipeline |
| Workflow engine | Nextflow |
| Main language | Python |
| Execution | Docker containers and Nextflow |
| Epidemiological source | ECDC ERVISS sentinel surveillance |
| Climate source | NASA POWER |
| Sequence source | NCBI GenBank |
| Curated analysis period | 4 July 2022 to 28 September 2026 |
| Weekly observations | 222 |
| Curated result package | 38 files, including 11 figures |

## Scientific meaning and overall conclusion

The central research question is whether changes in weekly Influenza A(H3) and RSV sentinel surveillance patterns can be meaningfully examined alongside climate observations and human H3N2 haemagglutinin (HA) sequence data. The pipeline brings these different data sources into a reproducible analytical framework and evaluates their potential explanatory and predictive value.

Its current scientific contribution is primarily methodological and exploratory: it provides an auditable way to integrate heterogeneous surveillance, climate, and sequence data; compare model specifications; examine numerical reliability; and identify limitations that affect biological interpretation.

The current results support the following cautious conclusions:

- **Surveillance coverage:** The analysis contains 222 weekly observations, but Influenza A(H3) surveillance observations are missing in 111 weeks. Both influenza and RSV outcomes are sentinel detection-share proxies, not population-wide incidence estimates.
- **Climate comparison:** The QV2M specific-humidity model has an AIC of 1553.734, compared with 1555.805 for the T2M temperature model. The difference is approximately 2.07 AIC units. This is a modest difference between the evaluated model specifications; it does not demonstrate that humidity causes changes in viral transmission.
- **Machine-learning baselines:** On the current chronological holdouts, Random Forest achieved an influenza MAE of 0.06038, while Ridge Regression achieved an RSV MAE of 0.03803. Both improved on their respective simple baselines in this evaluation. These are internal holdout results, not independent or operational forecast validation.
- **Exploratory placebo comparisons:** The empirical values for pairwise dominant-site divergence (0.94949) and ESM embedding novelty (0.59375) do not indicate unusually extreme observed statistics relative to the corresponding circular-shift comparisons. These exploratory results neither establish a biological mechanism nor prove that an association is absent.
- **Sequence interpretation:** HA1 reference numbering still requires independent verification. The curated sequence snapshot is subject to a 10,000-record retrieval cap, sampling bias, and an absence of 2021 records. Dominant-site divergence should not be treated as a validated antigenic-distance, p-epitope, or haemagglutination-inhibition measurement.
- **Model reliability:** The M2 sensitivity check reproduced its baseline AIC of 1557.343792 to within approximately 2.95e-7, supporting numerical reproducibility rather than biological evidence of cross-pathogen interference. The M1 multistart assessment does not certify a global optimum. In addition, 24 of 132 parameter estimates were flagged at boundaries, which warrants caution about parameter identifiability and interpretation.

**Overall conclusion:** The pipeline establishes a reproducible framework for exploratory analysis of H3 and RSV surveillance, climate observations, and H3N2 sequence data. The present evidence is not sufficient to claim causal climate effects, antigenic escape, biological interference, population-wide disease incidence, or validated public-health forecasting. Stronger conclusions require improved surveillance completeness, independently verified sequence numbering, more representative sequence sampling, further model-identifiability work, and external validation.

## 1. Research objectives

The pipeline is designed to:

1. Retrieve and process weekly ECDC sentinel surveillance observations for Influenza A(H3) and RSV.
2. Retrieve and process NASA POWER temperature and specific-humidity observations.
3. Retrieve human H3N2 HA sequence records from NCBI GenBank.
4. Prepare HA1 sequence-derived features and coverage audits.
5. Integrate epidemiological, climate, and sequence data into a common weekly dataset.
6. Fit eligible seasonal, climate, and mechanistic model specifications.
7. Evaluate model fit, parameter boundaries, profile likelihoods, and numerical sensitivity.
8. Compare exploratory placebo analyses.
9. Evaluate chronological Ridge Regression and Random Forest baselines.
10. Produce auditable tables, figures, predictions, and run metadata.

## 2. Data sources and outcome definitions

| Provider | Data used | Role in the pipeline |
|---|---|---|
| ECDC ERVISS | Influenza A(H3) and RSV primary-care sentinel surveillance | Weekly epidemiological outcomes |
| NASA POWER | T2M temperature and QV2M specific humidity | Exploratory climate covariates |
| NCBI GenBank | Human H3N2 HA sequence records | Sequence and HA1 feature preparation |

### Epidemiological outcomes

- **Influenza:** The outcome is an ECDC primary-care sentinel Influenza A(H3) detection-share proxy. It is not a confirmed H3N2 population-incidence series.
- **RSV:** The outcome is an RSV sentinel detection-share proxy. It is not a population-wide RSV-incidence series.
- **Missingness:** Influenza A(H3) observations are missing for 111 of the 222 weeks in the curated analysis. A weekly row in the integrated dataset does not imply that every input source has an observation for that week.

### Climate variables

- **T2M:** NASA POWER temperature at 2 metres.
- **QV2M:** NASA POWER specific humidity at 2 metres. QV2M is not relative humidity.
- The current climate summary is an equal-weight mean across five cities. It is not a population-weighted national climate exposure.

### Sequence data and reference

The curated sequence collection contains human H3N2 HA records used for HA1 analysis. The historical NCBI retrieval snapshot was subject to a 10,000-record cap and may be incomplete. The convenience sample may have temporal and geographic sampling bias; the 2021 period is absent from the current curated sequence collection.

The repository retains the core reference file `data/reference/h3_ha1_reference.fasta`. HA1 reference numbering still requires independent verification before strong residue-level or antigenic interpretation.

Raw provider downloads are not bundled as a complete dataset. They must be retrieved from the original providers or supplied from a valid local cache. Local raw downloads are excluded from the Git deliverable.

See [data sources](docs/DATA_SOURCES.md), [scientific assumptions](docs/SCIENTIFIC_ASSUMPTIONS.md), and [references](docs/REFERENCES.md).

## 3. Workflow architecture

```mermaid
flowchart TD
    A[Project configuration] --> B[Input validation]
    B --> C[ECDC epidemiology preparation]
    B --> D[NASA POWER climate preparation]
    B --> E[NCBI H3N2 sequence retrieval]
    C --> F[HA1 and antigenic feature preparation]
    E --> F
    C --> G[Integrated weekly dataset]
    D --> G
    F --> G
    G --> H[Mechanistic model fitting]
    H --> I[Profile and placebo diagnostics]
    I --> J[Fixed-rate sensitivity analysis]
    J --> K[Climate covariate comparison]
    K --> L[M1 multistart stability analysis]
    G --> M[Chronological ML baseline]
    L --> N[Final figures and report]
    M --> N
    N --> O[Curated results]
```

### Main workflow components

| Component | Responsibility |
|---|---|
| `main.nf` | Main Nextflow workflow and stage selection |
| `nextflow.config` | Nextflow project settings, profiles, and output configuration |
| `config.yaml` | Project and analysis configuration |
| `modules/` | Individual Nextflow processes |
| `subworkflows/` | Connected workflow sections |
| `scripts/` | Data retrieval, preparation, fitting, diagnostics, and reporting scripts |
| `src/h3n2_rsv/` | Reusable Python modelling and numerical code |
| `data/reference/` | Required reference inputs, including the HA1 reference FASTA |
| `tests/` | Automated software tests and workflow-contract checks |

### How Nextflow orchestrates execution

Nextflow controls the order of execution, connects the individual analysis tasks, and manages their input and output files. The workflow is organised into three levels:

- **`main.nf`:** The entry point. It reads the selected stage and starts the appropriate workflow.
- **Subworkflows:** `DATA_PREPARATION` groups the input validation, epidemiological preparation, climate preparation, sequence retrieval, HA1 feature preparation, and weekly dataset integration. `MODEL_ANALYSIS` connects the modelling and reporting tasks.
- **Modules and processes:** Individual tasks execute Python scripts inside the configured Docker image. Each process declares its required input files, output files, computing resources, and published output directory.

Nextflow channels carry files between processes. A downstream process starts when its required inputs become available. This creates a dependency-driven workflow rather than relying on one large manually executed Python script.

The `nextflow.config` file controls project parameters, execution profiles, the working directory, resource limits, and output location. The Docker profile enables container execution; the standard pipeline command uses this profile to run tasks in the `h3n2-rsv-surveillance:1.0.0` image.

With `--stage all`, `main.nf` first runs `DATA_PREPARATION` and then passes its outputs to `MODEL_ANALYSIS`. The analysis workflow performs mechanistic fitting, profile and placebo diagnostics, fixed-rate sensitivity analysis, climate comparison, M1 multistart analysis, the chronological machine-learning baseline, and final report generation.

The main published analysis outputs are organised under the configured output directory in the `06_fit`, `07_diagnostics`, `08_sensitivity`, `10_climate_comparison`, `11_m1_stability`, `12_ml_baseline`, and `09_report` folders.

ESM-2 embedding generation is an optional, resource-intensive pathway. It is not required for the standard CPU workflow.

## 4. Model specifications

The model family includes the following specifications:

| Model | Purpose |
|---|---|
| M0 | Seasonal baseline |
| M1 | Climate covariate model |
| M2 | Interference model |
| M3 | Sequence-derived novelty model |
| ESM-2 feature model | Optional embedding-derived novelty analysis |
| M4 | Combined model specification |

Model eligibility and interpretation must be considered alongside fit statistics, parameter boundaries, profile likelihoods, sensitivity results, and multistart behaviour. A more complex model does not automatically establish a better biological explanation.

## 5. Curated results package

The final curated package is stored in `results/final_analysis/`. It contains 38 files:

| Category | Number of files |
|---|---:|
| Figures | 11 |
| Tables and diagnostic summaries | 22 |
| Machine-learning files | 2 |
| Weekly data and audit files | 3 |
| **Total** | **38** |

### 5.1 Weekly data and audit files

Located in `results/final_analysis/data/`:

- `master_weekly.csv`
- `antigenic_weekly.csv`
- `antigenic_coverage_audit.json`

### 5.2 Machine-learning files

Located in `results/final_analysis/ml_baseline/`:

- `ml_baseline_summary.json`
- `ml_baseline_predictions.csv`

### 5.3 Tables and diagnostic files

Located in `results/final_analysis/tables/`:

1. `aic_table.csv`
2. `climate_covariate_comparison.csv`
3. `climate_covariate_comparison.json`
4. `descriptive_cross_correlation.csv`
5. `fit_results.json`
6. `fit_run_metadata.json`
7. `fixed_rate_sensitivity.csv`
8. `holdout_scores.csv`
9. `m1_additional_multistart.csv`
10. `m1_additional_multistart.json`
11. `parameter_boundary_audit.csv`
12. `parameter_boundary_audit.json`
13. `pearson_residuals.csv`
14. `placebo_esm_embedding_novelty_summary.json`
15. `placebo_pairwise_dominant_site_divergence_summary.json`
16. `placebo_run_status.json`
17. `placebo_shift_details.csv`
18. `plot_provenance.json`
19. `profile_likelihood_intervals.csv`
20. `profile_likelihoods.csv`
21. `profile_validation.json`
22. `sensitivity_validation.json`

## 6. Main numerical findings and interpretation

### 6.1 Climate covariate comparison

| Covariate | AIC |
|---|---:|
| Specific humidity (QV2M) | 1553.734 |
| Temperature (T2M) | 1555.805 |

The difference is approximately 2.07 AIC units for the tested specifications. This is an exploratory comparison of the fitted model specifications. It does not establish that humidity or temperature causes changes in viral circulation.

### 6.2 Chronological machine-learning baseline

| Outcome | Training weeks | Holdout weeks | Baseline MAE | Ridge MAE | Random Forest MAE |
|---|---:|---:|---:|---:|---:|
| Influenza A(H3) detection-share proxy | 49 | 20 | 0.1543 | 0.07535 | 0.06038 |
| RSV detection-share proxy | 54 | 21 | 0.05788 | 0.03803 | 0.04684 |

Reported holdout RMSE values:

| Outcome | Ridge RMSE | Random Forest RMSE |
|---|---:|---:|
| Influenza A(H3) | Not reported in the curated summary | 0.07374 |
| RSV | 0.04312 | 0.05470 |

This is a rolling one-week-ahead evaluation in which each prediction uses observed previous weeks. It is not a fixed-origin multi-week forecast. There is one final chronological holdout and no independent external validation dataset. These results are exploratory and do not demonstrate operational forecast performance or causal effects.

### 6.3 Exploratory circular-shift placebo comparisons

| Feature | Empirical p-value |
|---|---:|
| Pairwise dominant-site divergence | 0.94949 |
| ESM embedding novelty | 0.59375 |

These placebo comparisons are exploratory. They do not establish causal effects or biological validation.

### 6.4 Parameter boundaries and optimisation

The parameter-boundary audit contains 132 parameter estimates, with 24 boundary flags. Estimates at or near configured bounds should not be presented as well-identified interior estimates.

The M2 sensitivity analysis reproduced its baseline AIC of approximately 1557.344 with a numerical reproduction error of approximately `-2.95e-7`. This checks numerical reproducibility; it does not prove biological cross-pathogen interference.

The available M1 multistart assessment does not certify a global optimum. Different starts and boundary behaviour require cautious interpretation.

See [results interpretation](docs/RESULTS_INTERPRETATION.md), [ML baseline](docs/ML_BASELINE.md), [scientific claims ledger](docs/CLAIMS_LEDGER.md), and [M1 optimality assessment](docs/M1_GLOBAL_OPTIMALITY_ASSESSMENT.md).

## 7. All 11 final figures

The following links point to the actual PNG files in `results/final_analysis/figures/`. GitHub will render these figures when the README and the results folder are committed together.

### Figure 1 — Epidemic fit

![Figure 1 — Epidemic fit](results/final_analysis/figures/Fig1_Epidemic_Fit.png)

### Figure 2 — Model selection

![Figure 2 — Model selection](results/final_analysis/figures/Fig2_Model_Selection.png)

### Figure 3 — Sensitivity heatmap

![Figure 3 — Sensitivity heatmap](results/final_analysis/figures/Fig3_Sensitivity_Heatmap.png)

### Figure 4 — Phase space

![Figure 4 — Phase space](results/final_analysis/figures/Fig4_Phase_Space.png)

### Figure 5 — Descriptive cross-correlation

![Figure 5 — Descriptive cross-correlation](results/final_analysis/figures/Fig5_Descriptive_Cross_Correlation.png)

### Figure 6 — Antigenic features

![Figure 6 — Antigenic features](results/final_analysis/figures/Fig6_Antigenic_Features.png)

### Figure 7 — Model fit

![Figure 7 — Model fit](results/final_analysis/figures/Fig7_Model_Fit.png)

### Figure 8 — Profile likelihood

![Figure 8 — Profile likelihood](results/final_analysis/figures/Fig8_Profile_Likelihood.png)

### Figure 9 — Climate covariate sensitivity

![Figure 9 — Climate covariate sensitivity](results/final_analysis/figures/Fig9_Climate_Covariate_Sensitivity.png)

### Figure 10 — M1 multistart stability

![Figure 10 — M1 multistart stability](results/final_analysis/figures/Fig10_M1_Multistart_Stability.png)

### Figure 11 — Machine-learning baseline

![Figure 11 — Machine-learning baseline](results/final_analysis/figures/Fig11_ML_Baseline.png)

## 8. Installation and execution

### Requirements

- Linux, macOS, or Windows with WSL2.
- Docker.
- Git.
- Nextflow.
- Internet access for retrieving source data, unless suitable local source snapshots are available.
- An NVIDIA GPU and compatible container runtime only for the optional CUDA ESM pathway.

A Nextflow launcher is included in the repository as `./nextflow`.

### Build the standard Docker image

```bash
docker build -t h3n2-rsv-surveillance:1.0.0 .
```

### Run software tests only (recommended first)

After building the Docker image, create the local directories and run:

```bash
mkdir -p data/raw .cache/esm-hf .cache/esm-chunks
./nextflow run main.nf -profile docker,test
```

This test-only stage runs the Python unit and workflow-contract tests.
It does not download ECDC, NASA POWER, or NCBI data, or run model analysis.

### Run the standard CPU workflow

When NCBI sequence data must be downloaded, set your NCBI contact email before running the full workflow:

```bash
export NCBI_EMAIL="your-email@example.org"
```

The standard CPU workflow skips optional ESM embedding generation:

```bash
./nextflow run main.nf \
  -profile docker \
  --stage all \
  --skip_esm true
```

The configured output directory is:

`results/h3n2_rsv_surveillance/`

The `--stage all` option executes the complete standard analysis path. It includes data preparation, mechanistic model analysis and diagnostics, the machine-learning baseline, and final report generation.

For workflows that have already prepared their inputs, `--stage data` can be used for data preparation alone, while `--stage fit` starts the analysis workflow from existing prepared outputs. The standalone `ml_baseline` and `report` stages are also available for their respective tasks when their required input files already exist.


### Request refreshed source data

```bash
./nextflow run main.nf \
  -profile docker \
  --stage all \
  --skip_esm true \
  --refresh_data true
```

This requires internet access to the relevant providers unless valid raw source files are already available locally.

### Optional CUDA ESM image

For an environment with a compatible NVIDIA GPU runtime:

```bash
docker build \
  -f Dockerfile.esm.cuda \
  -t h3n2-rsv-surveillance-esm:1.0.0-cu126 \
  .
```

ESM-2 is optional and requires additional model dependencies, model assets, and compute resources. It is not required for the standard CPU workflow.

## 9. Scientific limitations

1. The Influenza A(H3) outcome is a sentinel detection-share proxy, not confirmed H3N2 population incidence.
2. The RSV outcome is a sentinel detection-share proxy, not population-wide RSV incidence.
3. Influenza A(H3) observations are missing in 111 of 222 weeks.
4. The NCBI sequence snapshot is capped and may be temporally or geographically biased.
5. HA1 reference numbering requires independent verification.
6. Pairwise dominant-site divergence is not a classical p-epitope measure or an experimental antigenic measurement.
7. No HI or neutralisation assay measurements are included.
8. Climate comparisons are exploratory and do not establish causal effects.
9. Parameter-boundary and profile-likelihood results indicate identifiability limitations.
10. M1 global optimality has not been certified.
11. The ML evaluation has one chronological holdout and no independent external validation.

The project should be presented as an exploratory computational research pipeline, not as a clinically validated or operationally validated surveillance prediction system.

## 10. Future work

- Improve completeness and geographic and temporal representation of the H3N2 sequence collection.
- Document sequence retrieval coverage and sampling bias.
- Independently verify HA1 reference numbering.
- Validate sequence-derived features against HI or neutralisation measurements.
- Improve subtype-specific surveillance outcome definitions and missing-data handling.
- Evaluate alternative climate aggregation and spatial weighting methods.
- Strengthen parameter identifiability, recovery simulations, profile-likelihood analysis, and multistart optimisation.
- Add independent geographic and temporal validation for machine-learning models.
- Evaluate calibration before describing model outputs as forecasts.

## 11. Repository structure

```text
H3N2-and-RSV-Surveillance-Pipeline/
├── README.md
├── main.nf
├── nextflow.config
├── config.yaml
├── pipeline.py
├── nextflow
├── Dockerfile
├── Dockerfile.esm
├── Dockerfile.esm.cuda
├── Makefile
├── requirements.txt
├── requirements.lock
├── requirements-esm.lock
├── .env.example
├── .gitignore
├── .dockerignore
├── .devcontainer/
├── .github/
├── data/
│   └── reference/
│       └── h3_ha1_reference.fasta
├── modules/
├── subworkflows/
├── scripts/
├── src/
│   └── h3n2_rsv/
├── tests/
├── docs/
│   ├── DATA_SOURCES.md
│   ├── REFERENCES.md
│   ├── SCIENTIFIC_ASSUMPTIONS.md
│   ├── MANUAL_REVIEW_CHECKLIST.md
│   ├── RESULTS_INTERPRETATION.md
│   ├── ML_BASELINE.md
│   ├── CLAIMS_LEDGER.md
│   ├── VALIDATION_REPORT.md
│   ├── M1_GLOBAL_OPTIMALITY_ASSESSMENT.md
│
└── results/
    └── final_analysis/
        ├── data/
        ├── figures/
        ├── ml_baseline/
        └── tables/
```
## 12. Separate documentation

| Document | Contents |
|---|---|
| `docs/DATA_SOURCES.md` | Data providers, source records, and input details |
| `docs/REFERENCES.md` | Scientific and technical references |
| `docs/SCIENTIFIC_ASSUMPTIONS.md` | Modelling assumptions and interpretation boundaries |
| `docs/MANUAL_REVIEW_CHECKLIST.md` | Required scientific and data review tasks |
| `docs/RESULTS_INTERPRETATION.md` | Interpretation of the curated analysis results |
| `docs/ML_BASELINE.md` | Machine-learning evaluation design and scores |
| `docs/CLAIMS_LEDGER.md` | Supported claims and claims to avoid |
| `docs/VALIDATION_REPORT.md` | Recorded software validation snapshot |
| `docs/M1_GLOBAL_OPTIMALITY_ASSESSMENT.md` | M1 multistart and optimality assessment |

## 13. Recorded software validation

The recorded Docker validation snapshot includes:

| Check | Recorded result |
|---|---|
| Core Docker image build | Passed |
| Python test suite | 72 passed |
| Python syntax check | 66 files passed |
| Fixed-parameter numerical smoke evaluation | Passed |
| Nextflow version | 26.10.6 |
| Nextflow workflow preview | Passed |

The fixed-parameter numerical smoke evaluation processed 222 weeks and returned a finite log-likelihood of `-3308.6952`. The maximum population-mass error was approximately `1.55e-15`. Parameter optimisation was not performed in that smoke evaluation.

These are recorded software checks. A Nextflow preview is not a complete end-to-end data acquisition and analysis run, and the numerical smoke evaluation is not a fitted research result. The project has not undergone independent clinical or public-health validation.
