# Software Validation Report

## Recorded validation snapshot

| Check | Result |
|---|---|
| Core Docker image build | Passed |
| Python test suite in Docker | 72 passed |
| Python syntax check | 66 files passed |
| Fixed-parameter numerical smoke evaluation | Passed |
| Nextflow version | 26.10.6 |
| Nextflow workflow preview | Passed |

## Numerical smoke evaluation

The fixed-parameter numerical evaluation processed 222 weekly observations and reported:

- Finite log-likelihood: -3308.6952
- Maximum population-mass error: approximately 1.55e-15
- Parameter optimisation performed: no

This is a numerical implementation check, not a fitted research result.

## Validation scope

The test suite and workflow preview validate code-level contracts and workflow construction.

The Nextflow preview does not execute the complete end-to-end data acquisition and analysis workflow.

The project has not undergone independent external clinical or public-health validation.
