# Manual scientific checks before a formal submission

The scripts automate data processing, model fitting, diagnostics and figure generation. They cannot replace the following biological/source decisions.

## 1. Confirm the HA1 reference and residue numbering (required)

The bundled `data/reference/h3_ha1_reference.fasta` uses accession `YEL88091.1` as an alignment template. Confirm the mature HA1 boundaries and verify that its coordinate system maps to the published H3 numbering used by the A–E site panel. The FASTA is not a vaccine strain. Record the reviewer, reference accession/version, date and evidence for the numbering decision in `data/reference/README.md` and `antigenic.reference_numbering_verification_evidence` in `config.yaml`. Only then set `antigenic.reference_numbering_verified: true`, rerun Scripts 04–05, and rerun Script 06. Until this sign-off is complete, Scripts 06 excludes sequence- and ESM-based model candidates by design; M0–M2 remain available.

## 2. Refresh the capped NCBI snapshot (strongly recommended)

The bundled raw GenBank snapshot contains exactly 10,000 records and matches the historical retrieval cap. It may be truncated. Set `NCBI_EMAIL` and run:

```bash
python scripts/03_download_sequences.py --refresh
```

Inspect `data/processed/sequence_retrieval_audit.json`. Check record count, query-reported count, truncation flag, human/serotype filters, country and quarter distributions, collection-date completeness and HA1 extraction success. If the reported query count exceeds the configured cap, either raise the cap responsibly or explicitly retain the limitation.

## 3. Check ECDC outcome scope (required for interpretation)

The bundled epidemiological outcome is influenza A(H3), not N2-confirmed H3N2. If an H3N2 epidemiological outcome is required, obtain a compatible source that reports neuraminidase subtype N2 and documents the same country, surveillance stream and week definition. Do not infer N2 from H3 alone.

The influenza numerator uses total influenza sentinel tests as denominator. Confirm this choice is acceptable for the research question. Do not label it H3-specific positivity or population incidence.

## 4. Refresh NASA POWER and confirm units (required before interpreting climate coefficients)

Run:

```bash
python scripts/02_download_climate.py --refresh
```

Inspect `data/processed/climate_data_audit.json` for the returned API metadata, units, community, time standard and data source. `QV2M` is specific humidity, not relative humidity. If relative humidity is the intended exposure, configure `RH2M` instead and rerun the entire climate/model workflow. Keep a copy of the API response metadata with the analysis.

The five-city mean is unweighted. Consider whether a population-weighted or gridded Germany-wide summary is more appropriate.

## 5. Verify natural-history rates (required before biological interpretation)

The fixed transition rates in `config.yaml` are per week. Review pathogen-specific literature for latent duration, infectious duration, temporary cross-protection duration and immunity waning. Record source, parameter range, uncertainty and reason for the selected values. Do not present the configured constants as estimated by the model.

## 6. HI / neutralisation evidence (required for antigenic claims)

The sequence-derived metric is exploratory and is not an antigenic assay. Do not claim antibody escape or loss of neutralisation unless the feature is validated against independent HI/neutralisation assay measurements. If no assay dataset is available, retain the cautious sequence-divergence terminology.

## 7. Optional ESM-2

ESM-2 is disabled by default. Site-restricted ESM-2 generation is blocked until HA1 H3 numbering is manually verified and documented. Enable it only after that sign-off, after deciding that it adds a testable scientific question and after confirming sufficient compute/storage. Build the optional ESM image and check `antigenic_coverage_audit.json`; it must report `esm_computed: true`, non-zero coverage and the expected model revision before ESM models are considered.

## 8. Review fitted diagnostics

Before sharing results, inspect:

- `results/tables/parameter_boundary_audit.csv`
- `results/tables/profile_likelihoods.csv` and optimizer flags
- placebo shift convergence and empirical p-value
- `results/tables/sensitivity_validation.json` (must say baseline reproduced)
- full fit and holdout results
- `results/tables/plot_provenance.json`

Parameters at bounds are not automatically invalid, but their biological meaning is not established. If profile nuisance fits fail, fix/retry them before reporting confidence intervals.

## 9. GitHub release choices

Do not commit credentials, API keys, personal email values, ESM model weights or temporary caches. Confirm the data redistribution terms for bundled source snapshots. Select a software license only after deciding the appropriate code license and reviewing source-data terms; this repository does not assume a license.
