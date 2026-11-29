# Data sources and bundled snapshot inventory

| Source | Bundled file | Data used | Important limitation |
|---|---|---|---|
| ECDC ERVISS | `data/raw/erviss_sentinelTestsDetectionsPositivity.csv` | Germany, primary-care sentinel, weekly influenza A(H3) and RSV tests/detections | H3 is not N2-confirmed H3N2; influenza numerator is paired with total influenza tests; missing H3 weeks remain missing. |
| NASA POWER | `data/raw/nasa_power_daily_by_city.csv` | Daily T2M and QV2M for Berlin, Hamburg, Munich, Cologne and Frankfurt | QV2M is specific humidity, not RH2M; cached unit metadata was not preserved; city mean is unweighted. |
| NCBI GenBank | `data/raw/ncbi_h3n2_ha_records.gb` | Human H3N2 protein records with HA1 annotation | Contains exactly 10,000 records, equal to the historical retrieval cap, and may be truncated. |

## Derived data

- `data/processed/epi_weekly.csv`: selected and audited weekly ECDC time series.
- `data/processed/climate_weekly.csv`: weekly mean climate data.
- `data/processed/h3n2_ha1_sequences.csv` and `.fasta`: strictly filtered human H3N2 HA1 records with `geo_loc_name`-derived country values.
- `data/processed/antigenic_weekly.csv`: project-specific pairwise dominant-site sequence divergence and optional ESM feature.
- `data/processed/master_weekly.csv`: joined 222-week dataset used by the model.
- JSON audit files alongside processed data preserve filters, counts, dates, missingness, hashes and limitations.

## Snapshot completeness

The NCBI raw snapshot count is exactly 10,000 and the retrieval audit marks it as potentially truncated. A fresh E-utilities retrieval is recommended before treating sequence coverage as complete. Even a larger refreshed sample remains a convenience sample unless the sampling design is understood.

The included NASA snapshot predates the current variable-naming correction: historical `hum_*` columns were sourced from QV2M and are therefore interpreted as specific humidity. The original API response parameter metadata and unit dictionary are not bundled. Refresh the NASA snapshot and inspect the stored response metadata before interpreting physical units.

The ECDC raw data may be retrospectively revised by the source. The local raw-file SHA-256 in `epi_data_audit.json` identifies the exact snapshot analysed.
