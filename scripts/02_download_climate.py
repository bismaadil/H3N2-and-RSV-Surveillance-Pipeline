"""Download NASA POWER daily T2M and QV2M (specific humidity) and aggregate to weeks."""
from __future__ import annotations
import os
import sys, json, hashlib, argparse
from pathlib import Path
import requests
import pandas as pd
import numpy as np
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.utils import ensure_dirs, write_json, atomic_write_csv, atomic_write_text


def fetch_city(name: str, lat: float, lon: float, start: str, end: str, climate_cfg: dict) -> pd.DataFrame:
    params = {
        "parameters": ",".join(climate_cfg["parameters"]),
        "community": climate_cfg["community"],
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    r = requests.get(load_config()["data_sources"]["nasa_power_base_url"], params=params, timeout=180)
    r.raise_for_status()
    payload = r.json()
    try:
        values = payload["properties"]["parameter"]
    except KeyError as exc:
        raise ValueError(f"Unexpected NASA POWER response for {name}: {payload}") from exc
    frame = pd.DataFrame({"temp_raw": values["T2M"], "specific_humidity_raw": values["QV2M"]})
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    response_metadata = {
        "header": payload.get("header", {}),
        "parameters": payload.get("parameters", {}),
        "messages": payload.get("messages", []),
    }
    # The date-keyed property.parameter object contains the full daily data, not unit metadata.
    # The exact daily values are preserved separately in nasa_power_daily_by_city.csv.
    frame = frame.replace(-999, np.nan).apply(pd.to_numeric, errors="coerce")
    frame["city"] = name
    frame.attrs["response_metadata"] = response_metadata
    return frame


def main() -> None:
    cfg = load_config(); ensure_dirs(ROOT)
    parser = argparse.ArgumentParser(description="Build weekly NASA POWER climate features from a cached snapshot by default.")
    parser.add_argument("--refresh", action="store_true", help="Download a new NASA POWER snapshot instead of using the saved daily CSV.")
    parser.add_argument("--offline", action="store_true", help="Never access the network; require a complete local daily snapshot.")
    args = parser.parse_args()
    if args.offline and args.refresh:
        parser.error("--offline and --refresh cannot be used together")
    epi = pd.read_csv(ROOT / "data/processed/epi_weekly.csv", parse_dates=["week_start"])
    if epi.empty:
        raise FileNotFoundError("Run scripts/01_download_epi_data.py first.")
    start = epi.week_start.min().strftime("%Y%m%d")
    end = (epi.week_start.max() + pd.Timedelta(days=6)).strftime("%Y%m%d")
    raw_daily_path = ROOT / "data/raw/nasa_power_daily_by_city.csv"
    response_metadata = {}
    if raw_daily_path.exists() and not args.refresh:
        daily_wide = pd.read_csv(raw_daily_path, parse_dates=["date"]).set_index("date").sort_index()
        requested_start, requested_end = pd.Timestamp(start), pd.Timestamp(end)
        if daily_wide.empty or daily_wide.index.min() > requested_start or daily_wide.index.max() < requested_end:
            raise ValueError("Cached NASA POWER snapshot does not cover the ECDC date range. Re-run with --refresh.")
        print(f"Using cached NASA POWER snapshot: {raw_daily_path.relative_to(ROOT)}", flush=True)
    else:
        if args.offline:
            raise FileNotFoundError(f"Offline mode requires cached NASA daily data at {raw_daily_path}")
        city_frames = []
        for city, coords in cfg["climate"]["cities"].items():
            print(f"Downloading NASA POWER: {city}", flush=True)
            frame = fetch_city(city, coords[0], coords[1], start, end, cfg["climate"])
            response_metadata[city] = frame.attrs.get("response_metadata", {})
            city_frames.append(frame[["temp_raw", "specific_humidity_raw"]].rename(columns={"temp_raw": f"temp_{city}", "specific_humidity_raw": f"qv2m_{city}"}))
        daily_wide = pd.concat(city_frames, axis=1).sort_index()
        # Validate date coverage/columns before atomically replacing the last known-good cache.
        if daily_wide.empty or not daily_wide.index.is_monotonic_increasing:
            raise ValueError("NASA POWER response is empty or dates are not monotonic; cache was not replaced.")
        required_daily = [f"temp_{city}" for city in cfg["climate"]["cities"]] + [f"qv2m_{city}" for city in cfg["climate"]["cities"]]
        missing_daily = sorted(set(required_daily) - set(daily_wide.columns))
        if missing_daily:
            raise ValueError(f"NASA POWER response missing expected columns: {missing_daily}")
        atomic_write_csv(daily_wide.reset_index(names="date"), raw_daily_path, index=False)
        daily_wide.index.name = "date"

    temp_city = daily_wide.filter(like="temp_")
    qv2m_city = daily_wide.filter(like="qv2m_")
    # Backward-compatible interpretation: legacy hum_* columns in the included snapshot
    # were sourced from NASA QV2M and therefore represent specific humidity, not RH.
    if qv2m_city.empty:
        qv2m_city = daily_wide.filter(like="hum_")
    min_cities = int(cfg["climate"].get("minimum_cities_per_day", 3))
    # Equal weighting of five cities is a convenience proxy, not a population-weighted national mean.
    city_mean = pd.DataFrame({"temp_raw": temp_city.mean(axis=1),
                              "specific_humidity_raw": qv2m_city.mean(axis=1),
                              "n_cities_temp": temp_city.notna().sum(axis=1),
                              "n_cities_specific_humidity": qv2m_city.notna().sum(axis=1)})
    city_mean.loc[city_mean.n_cities_temp < min_cities, "temp_raw"] = np.nan
    city_mean.loc[city_mean.n_cities_specific_humidity < min_cities, "specific_humidity_raw"] = np.nan
    weekly = city_mean.resample("W-MON", label="left", closed="left").mean()
    weekly.index.name = "week_start"
    weekly = weekly.reset_index()
    atomic_write_csv(weekly, ROOT / "data/processed/climate_weekly.csv", index=False)
    audit = {
        "source": "NASA POWER Daily API",
        "parameters": cfg["climate"]["parameters"],
        "QV2M_interpretation": "specific humidity at 2 m; it is not relative humidity (RH2M).",
        "specific_humidity_units": "NASA POWER API units are community-specific. The included cached snapshot does not preserve the original parameter-unit metadata; verify the live response metadata on refresh. Model fitting standardizes the series and does not assume a physical unit conversion.",
        "cities": cfg["climate"]["cities"],
        "aggregation": "unweighted mean across available city values (minimum city count enforced per day), then weekly mean",
        "response_metadata_by_city": response_metadata,
        "response_metadata_present": bool(response_metadata),
        "unit_metadata_verified": bool(response_metadata) and all(
            bool(meta.get("parameters")) for meta in response_metadata.values()),
        "cached_snapshot_reused": bool(raw_daily_path.exists() and not args.refresh),
        "daily_city_snapshot_path": str(raw_daily_path.relative_to(ROOT)),
        "daily_city_snapshot_sha256": hashlib.sha256(raw_daily_path.read_bytes()).hexdigest(),
        "minimum_cities_required_per_day": min_cities,
        "start_date": start,
        "end_date": end,
        "n_weeks": len(weekly),
        "missing": {c: int(weekly[c].isna().sum()) for c in ["temp_raw", "specific_humidity_raw"]},
        "units_note": "NASA POWER QV2M is specific humidity, not relative humidity. The included cached snapshot lacks original unit metadata; retain the response metadata after a --refresh and verify the AG community unit before interpreting absolute values. Standardisation does not establish units.",
    }
    write_json(audit, ROOT / "data/processed/climate_data_audit.json")
    print(weekly[["temp_raw", "specific_humidity_raw"]].describe())


if __name__ == "__main__":
    main()
