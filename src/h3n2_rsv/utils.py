from __future__ import annotations
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def ensure_dirs(root: Path) -> None:
    for rel in ["data/raw", "data/processed", "results/figures", "results/tables", "results/logs"]:
        (root / rel).mkdir(parents=True, exist_ok=True)


def parse_yearweek(value: str) -> pd.Timestamp:
    """Convert ISO year-week (e.g. 2022-W27) to Monday of that week."""
    return pd.to_datetime(f"{value}-1", format="%G-W%V-%u", errors="raise")


def zscore(series: pd.Series) -> tuple[pd.Series, float, float]:
    x = pd.to_numeric(series, errors="coerce")
    mean = float(x.mean())
    sd = float(x.std(ddof=0))
    if not np.isfinite(sd) or sd == 0:
        raise ValueError(f"Cannot z-score constant or empty series: {series.name}")
    return (x - mean) / sd, mean, sd


def forward_fill_short_gaps(series: pd.Series, max_gap: int) -> pd.Series:
    """Causally carry the last observed value across short gaps; never use future observations.

    Only a missing run with an observed value immediately before it and length <= max_gap
    is filled. Leading gaps remain missing. This is suitable for retrospective time-indexed
    covariates when future-value interpolation would leak information into a held-out period.
    """
    s = pd.to_numeric(series, errors="coerce").copy()
    if max_gap <= 0 or s.empty:
        return s
    missing = s.isna().to_numpy()
    i = 0
    while i < len(s):
        if not missing[i]:
            i += 1
            continue
        start = i
        while i < len(s) and missing[i]:
            i += 1
        stop = i
        gap_len = stop - start
        if start > 0 and gap_len <= max_gap and pd.notna(s.iloc[start - 1]):
            s.iloc[start:stop] = float(s.iloc[start - 1])
    return s

def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(payload: dict, path: Path) -> None:
    """Atomically write JSON so interrupted processes preserve the last valid file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, default=str) + "\n")
        handle.flush()
        import os
        os.fsync(handle.fileno())
    tmp.replace(path)


def assert_weekly_contiguous(dates: pd.Series) -> None:
    dt = pd.to_datetime(dates).sort_values().reset_index(drop=True)
    if len(dt) < 2:
        raise ValueError("At least two weekly observations are required.")
    gaps = dt.diff().dropna().dt.days
    if not (gaps == 7).all():
        bad = sorted(set(gaps[gaps != 7].tolist()))
        raise ValueError(f"Time grid is not contiguous weekly (observed day gaps: {bad}).")


def validate_observations(tests: pd.Series, positives: pd.Series, label: str) -> None:
    n = pd.to_numeric(tests, errors="coerce")
    y = pd.to_numeric(positives, errors="coerce")
    both = n.notna() & y.notna()
    if (n[both] < 0).any() or (y[both] < 0).any():
        raise ValueError(f"Negative counts found in {label}.")
    if ((n[both] % 1) != 0).any() or ((y[both] % 1) != 0).any():
        raise ValueError(f"Non-integer counts found in {label}; Beta-Binomial requires integer counts.")
    if (y[both] > n[both]).any():
        bad = (y[both] > n[both]).sum()
        raise ValueError(f"{label}: {bad} rows have positives > tests. Check denominator/subtype mapping.")
    if ((n[both] == 0) & (y[both] > 0)).any():
        raise ValueError(f"{label}: positive detections reported when tests are zero.")


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write bytes atomically in the destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as handle:
        handle.write(content)
        handle.flush()
        import os
        os.fsync(handle.fileno())
    tmp.replace(path)


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically; an interrupted refresh cannot clobber a valid cache."""
    atomic_write_bytes(Path(path), content.encode(encoding))


def atomic_write_csv(frame: pd.DataFrame, path: Path, **kwargs) -> None:
    """Write a CSV to a temporary sibling and atomically replace the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    frame.to_csv(tmp, **kwargs)
    # Validate the serialization before replacing the last known-good copy.
    check = pd.read_csv(tmp)
    if len(check) != len(frame):
        raise IOError(f"CSV round-trip row-count mismatch for {path}")
    tmp.replace(path)
