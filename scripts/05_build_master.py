"""Merge weekly surveillance, climate and sequence novelty data without silently filling missing values."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.utils import ensure_dirs, assert_weekly_contiguous, forward_fill_short_gaps, validate_observations, write_json


def main() -> None:
    cfg = load_config(); ensure_dirs(ROOT)
    paths = {name: ROOT / f"data/processed/{name}_weekly.csv" for name in ["epi", "climate", "antigenic"]}
    for p in paths.values():
        if not p.exists(): raise FileNotFoundError(f"Run prior data stages first: {p}")
    epi = pd.read_csv(paths["epi"], parse_dates=["week_start"]).set_index("week_start")
    climate = pd.read_csv(paths["climate"], parse_dates=["week_start"]).set_index("week_start")
    antigenic = pd.read_csv(paths["antigenic"], parse_dates=["week_start"]).set_index("week_start")
    m = epi.join(climate[["temp_raw", "specific_humidity_raw"]], how="left").join(
        antigenic[["pairwise_dominant_site_divergence", "pairwise_dominant_site_divergence_observed", "esm_embedding_novelty", "esm_embedding_novelty_observed",
                   "koel7_mismatch", "n_current", "n_reference"]], how="left")
    m = m.reset_index().sort_values("week_start").reset_index(drop=True)
    assert_weekly_contiguous(m.week_start)
    validate_observations(m.tests_f, m.pos_f, "Influenza H3 observations")
    validate_observations(m.tests_r, m.pos_r, "RSV observations")
    max_clim_gap = int(cfg["quality_control"]["max_missing_climate_weeks"])
    for c in ["specific_humidity_raw", "temp_raw"]:
        m[c] = forward_fill_short_gaps(m[c], max_clim_gap)
    m["ep_missing_after_short_fill"] = m.pairwise_dominant_site_divergence.isna()
    m["esm_missing_after_short_fill"] = m.esm_embedding_novelty.isna()
    # Annual harmonic controls reduce the risk of attributing generic seasonality to weather.
    elapsed_years = (m.week_start - m.week_start.iloc[0]).dt.days / 365.2425
    m["season_sin"] = np.sin(2*np.pi*elapsed_years)
    m["season_cos"] = np.cos(2*np.pi*elapsed_years)
    m.to_csv(ROOT / "data/processed/master_weekly.csv", index=False)
    audit = {
        "n_weeks": len(m), "first_week": str(m.week_start.min().date()), "last_week": str(m.week_start.max().date()),
        "missing": {c: int(m[c].isna().sum()) for c in m.columns if c not in ["week_start"]},
        "pairwise_dominant_site_divergence_observed_coverage": float(m.pairwise_dominant_site_divergence_observed.notna().mean()),
        "pairwise_dominant_site_divergence_after_short_gap_fill_coverage": float(m.pairwise_dominant_site_divergence.notna().mean()),
        "esm_observed_coverage": float(m.esm_embedding_novelty_observed.notna().mean()),
        "climate_short_gap_carry_forward_limit_weeks": max_clim_gap,
        "note": "Short missing runs are carried forward from the prior observation only; no future-value interpolation is used. Long gaps remain missing. Model stage checks required covariates before fitting.",
    }
    write_json(audit, ROOT / "data/processed/master_data_audit.json")
    print(pd.DataFrame([audit["missing"]]).T.rename(columns={0:"missing_count"}))
    print(f"Master table saved: {len(m)} weekly rows")


if __name__ == "__main__": main()
