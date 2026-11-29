"""Download and audit ECDC ERVISS primary-care sentinel data for Germany (or configured country).

The script preserves missing values. It never converts an unreported subtype count to zero.
Run from repository root: python scripts/01_download_epi_data.py
"""
from __future__ import annotations
import os
import sys, hashlib, argparse, json
from pathlib import Path
import requests
import pandas as pd
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.utils import (ensure_dirs, parse_yearweek, validate_observations, write_json,
                           atomic_write_bytes, atomic_write_text)


def normalise(x: pd.Series) -> pd.Series:
    return x.astype(str).str.strip().str.casefold().str.replace(" ", "", regex=False)




def select_surveillance_rows(frame: pd.DataFrame, requested: str) -> tuple[pd.DataFrame, str, list[str]]:
    """Select one exact surveillance stream; never combine sentinel and non-sentinel rows."""
    surv_col = next((c for c in ["survtype", "surveillance_type", "surveillance"] if c in frame.columns), None)
    if surv_col is None:
        raise ValueError("ECDC source has no surveillance-type column; refusing to combine unverified surveillance series.")
    selected = frame.copy()
    selected[surv_col] = selected[surv_col].astype(str).str.strip().str.casefold()
    vals = sorted(selected[surv_col].dropna().unique().tolist())
    normalised_request = str(requested).strip().casefold()
    if normalised_request not in vals:
        raise ValueError(f"Could not identify {normalised_request!r} surveillance rows. Available: {vals}")
    return selected.loc[selected[surv_col].eq(normalised_request)].copy(), surv_col, vals

def pick_series(frame: pd.DataFrame, pathogen: str, subtype: str, indicator: str) -> pd.Series:
    sel = frame[
        normalise(frame["pathogen"]).eq(pathogen.casefold())
        & normalise(frame["pathogensubtype"]).eq(subtype.casefold())
        & normalise(frame["indicator"]).eq(indicator.casefold())
    ]
    if sel.empty:
        return pd.Series(dtype=float, name=f"{pathogen}_{subtype}_{indicator}")
    # Duplicate records can occur across surveillance strata. After filtering to total age and
    # primary-care sentinel surveillance, summing remaining distinct rows is the intended aggregation.
    out = sel.groupby("yearweek", dropna=False)["value"].sum(min_count=1)
    out.name = f"{pathogen}_{subtype}_{indicator}"
    return out


def main() -> None:
    cfg = load_config()
    ensure_dirs(ROOT)
    dc = cfg["data_sources"]
    epi_cfg = cfg["project"]
    parser = argparse.ArgumentParser(description="Download and audit the configured ECDC primary-care sentinel series.")
    parser.add_argument("--refresh", action="store_true", help="Re-download the current source CSV instead of using the cached snapshot.")
    parser.add_argument("--offline", action="store_true", help="Never access the network; require a valid local raw snapshot.")
    args = parser.parse_args()
    if args.offline and args.refresh:
        parser.error("--offline and --refresh cannot be used together")
    raw_path = ROOT / "data/raw/erviss_sentinelTestsDetectionsPositivity.csv"
    raw_meta_path = ROOT / "data/raw/erviss_download_metadata.json"
    cache_used = raw_path.exists() and not args.refresh
    required = {"countryname", "age", "yearweek", "pathogen", "pathogensubtype", "indicator", "value"}
    if not cache_used:
        if args.offline:
            raise FileNotFoundError(f"Offline mode requires a valid cached ECDC snapshot at {raw_path}")
        try:
            response = requests.get(dc["ecdc_url"], timeout=180)
            response.raise_for_status()
            candidate = pd.read_csv(pd.io.common.BytesIO(response.content))
            missing = required - set(candidate.columns)
            if missing:
                raise ValueError(f"Downloaded ECDC schema is missing columns: {sorted(missing)}")
            if candidate.empty:
                raise ValueError("Downloaded ECDC CSV contains no data rows.")
            if len(response.content) < 1000:
                raise ValueError("Downloaded ECDC CSV is unexpectedly small; refusing to replace the cache.")
        except (requests.RequestException, ValueError, pd.errors.ParserError) as exc:
            raise RuntimeError(f"Could not validate the ECDC CSV. Existing cache, if any, was preserved. Original error: {exc}") from exc
        atomic_write_bytes(raw_path, response.content)
        raw_meta = {"downloaded_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "source_url": dc["ecdc_url"], "byte_count": len(response.content),
                    "sha256": hashlib.sha256(response.content).hexdigest(),
                    "required_columns_validated": sorted(required)}
        atomic_write_text(raw_meta_path, json.dumps(raw_meta, indent=2))
    else:
        raw_meta = json.loads(raw_meta_path.read_text(encoding="utf-8")) if raw_meta_path.exists() else {}
    raw = pd.read_csv(raw_path)
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Unexpected ECDC schema; missing columns: {sorted(missing)}. See source README and update the mapper.")

    country = epi_cfg["country"]
    age = epi_cfg["age_group"]
    d = raw[raw["countryname"].astype(str).str.casefold().eq(country.casefold())].copy()
    d = d[d["age"].astype(str).str.casefold().eq(str(age).casefold())].copy()
    if d.empty:
        raise ValueError(f"No rows for country={country!r}, age={age!r}. Available age groups: {sorted(raw['age'].dropna().astype(str).unique())[:20]}")

    requested = str(epi_cfg.get("surveillance_type", "primary care sentinel"))
    d, surv_col, vals = select_surveillance_rows(d, requested)

    # Convert source values to numeric; non-numeric markers remain missing.
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["yearweek"] = d["yearweek"].astype(str)
    series = {
        "tests_f": pick_series(d, "Influenza", "total", "tests"),
        "flu_total_pos": pick_series(d, "Influenza", "total", "detections"),
        "pos_f": pick_series(d, "Influenza", "A(H3)", "detections"),
        "h1_pos": pick_series(d, "Influenza", "A(H1)pdm09", "detections"),
        "tests_r": pick_series(d, "RSV", "RSV", "tests"),
        "pos_r": pick_series(d, "RSV", "RSV", "detections"),
    }
    required_series = ["tests_f", "pos_f", "tests_r", "pos_r"]
    empty = [name for name in required_series if series[name].empty]
    if empty:
        available = d[["pathogen", "pathogensubtype", "indicator"]].drop_duplicates().astype(str).to_dict("records")
        raise ValueError(f"Could not map required ECDC series {empty}. Inspect current source labels and update explicit mapping. Available combinations (sample): {available[:60]}")
    # Do not fill missing subtype rows with zero. The separate audit makes the missingness visible.
    tbl = pd.concat(series, axis=1).sort_index()
    tbl.index.name = "yearweek"
    tbl = tbl.loc[tbl.index.notna()]
    tbl["week_start"] = [parse_yearweek(w) for w in tbl.index]
    start = pd.Timestamp(epi_cfg["start_date"])
    tbl = tbl[tbl["week_start"] >= start]
    if epi_cfg.get("end_date"):
        tbl = tbl[tbl["week_start"] <= pd.Timestamp(epi_cfg["end_date"])]
    if tbl.empty:
        raise ValueError("No observations remain after applying the configured date range.")
    full_weeks = pd.date_range(tbl.week_start.min(), tbl.week_start.max(), freq="W-MON")
    tbl = tbl.set_index("week_start").reindex(full_weeks)
    tbl.index.name = "week_start"
    tbl = tbl.reset_index()

    validate_observations(tbl["tests_f"], tbl["pos_f"], "Influenza A(H3) detections / total influenza tests")
    validate_observations(tbl["tests_r"], tbl["pos_r"], "RSV detections / RSV tests")
    # The H3 numerator uses all influenza sentinel tests as denominator, not an H3-only test count.
    # This is a surveillance positivity proxy and is called out explicitly in the methods.

    from h3n2_rsv.utils import atomic_write_csv
    atomic_write_csv(tbl, ROOT / "data/processed/epi_weekly.csv", index=False)
    audit = {
        "analysis_run_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source_downloaded_at_utc": raw_meta.get("downloaded_at_utc"),
        "raw_cache_used": bool(cache_used),
        "source_url": dc["ecdc_url"],
        "raw_file_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "country": country,
        "age_group": age,
        "surveillance_type_column": surv_col,
        "surveillance_type_requested": epi_cfg.get("surveillance_type"),
        "surveillance_type_available_values": vals,
        "n_weeks": int(len(tbl)),
        "outcome_definition": {
            "influenza": "ECDC pathogensubtype A(H3) detections; neuraminidase subtype N2 is not supplied by this surveillance series, so this is not confirmed H3N2.",
            "influenza_denominator": "All influenza primary-care sentinel tests, not an H3-specific test denominator; pos_f/tests_f is a detection-share proxy, not population incidence or H3-specific positivity.",
            "rsv": "ECDC primary-care sentinel RSV detections divided by RSV tests.",
            "missing_subtype_rows": "Missing A(H3) source rows remain NA and are not converted to zero."
        },
        "first_week": str(tbl.week_start.min().date()),
        "last_week": str(tbl.week_start.max().date()),
        "missing_counts": {c: int(tbl[c].isna().sum()) for c in tbl.columns if c not in ["week_start"]},
        "observed_zero_counts": {c: int((tbl[c] == 0).sum()) for c in tbl.columns if c not in ["week_start"]},
        "note": "Missing source rows are retained as NaN; zero is used only when source value is explicitly zero.",
    }
    write_json(audit, ROOT / "data/processed/epi_data_audit.json")
    print(pd.DataFrame([audit["missing_counts"], audit["observed_zero_counts"]], index=["missing", "observed_zero"]).T)
    print(f"Saved {len(tbl)} weeks: {tbl.week_start.min().date()} to {tbl.week_start.max().date()}")


if __name__ == "__main__":
    main()
