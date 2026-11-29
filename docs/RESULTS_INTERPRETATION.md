# Results Interpretation

## Study Period

The curated analysis contains 222 weekly observations from 4 July 2022
to 28 September 2026. Influenza A(H3) observations are missing in
111 of the 222 weeks.

## Surveillance Outcomes

The influenza outcome is an ECDC primary-care sentinel
Influenza A(H3) detection-share proxy. It is not confirmed
H3N2 population incidence.

The RSV outcome is a sentinel detection-share proxy, not
population-wide RSV incidence.

## Climate Comparison

The climate comparison uses NASA POWER T2M temperature and
QV2M specific humidity. The climate summary is an equal-weight
mean across five cities.

| Covariate | AIC |
|---|---:|
| Specific humidity (QV2M) | 1553.734 |
| Temperature (T2M) | 1555.805 |

The difference is approximately 2.07 AIC units for the tested
specifications. This is exploratory model comparison, not evidence
of causal climate effects. QV2M is specific humidity, not relative
humidity.

## Sequence-Derived Features

Pairwise dominant-site divergence is an exploratory sequence-derived
feature. It is not a classical vaccine-strain p-epitope measure,
an HI assay, or direct evidence of antigenic escape.

HA1 reference numbering still requires independent verification.
The NCBI sequence snapshot was subject to a 10,000-record retrieval
cap and may have temporal and geographic sampling bias.

The 2021 period is absent from the current curated sequence collection.

## Mechanistic Models

The project includes seasonal, climate, interference,
sequence-derived and combined model specifications.

The parameter-boundary audit contains 132 estimates and 24 boundary
flags. Boundary estimates should not be interpreted as well-identified
interior parameter estimates.

The M2 sensitivity check reproduced its baseline AIC of approximately
1557.344 with a numerical error of approximately -2.95e-7.
This is a reproducibility check, not evidence of biological
cross-pathogen interference.

The available M1 multistart assessment does not certify a global
optimum.

## Machine Learning

The ML evaluation uses chronological training and a final chronological
holdout. Predictions use observed previous weeks. This is a rolling
one-week-ahead evaluation, not a fixed-origin multi-week forecast.

There is no independent external validation dataset.
