#!/usr/bin/env python3
"""Preflight validation for configuration, HA1 reference and available source snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()

BASE_REQUIRED = {
    "config": ROOT / "config.yaml",
    "reference_fasta": ROOT / "data/reference/h3_ha1_reference.fasta",
}

SOURCE_SNAPSHOTS = {
    "ecdc": ROOT / "data/raw/erviss_sentinelTestsDetectionsPositivity.csv",
    "climate": ROOT / "data/raw/nasa_power_daily_by_city.csv",
    "genbank": ROOT / "data/raw/ncbi_h3n2_ha_records.gb",
}

ECDC_COLUMNS = {
    "countryname", "age", "yearweek", "pathogen",
    "pathogensubtype", "indicator", "value",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(offline: bool = False) -> dict:
    missing_base = [
        f"{name}: {path}"
        for name, path in BASE_REQUIRED.items()
        if not path.is_file()
    ]
    if missing_base:
        raise FileNotFoundError(
            "Required configuration/reference files are missing:\n"
            + "\n".join(missing_base)
        )

    missing_sources = [
        name for name, path in SOURCE_SNAPSHOTS.items()
        if not path.is_file()
    ]

    if offline and missing_sources:
        details = [
            f"{name}: {SOURCE_SNAPSHOTS[name]}"
            for name in missing_sources
        ]
        raise FileNotFoundError(
            "Offline mode requires all three cached source snapshots:\n"
            + "\n".join(details)
        )

    all_present = {**BASE_REQUIRED}
    source_checks = {
        name: "download_pending" if name in missing_sources else "pending_validation"
        for name in SOURCE_SNAPSHOTS
    }

    for name, path in SOURCE_SNAPSHOTS.items():
        if path.is_file():
            if path.stat().st_size == 0:
                raise ValueError(f"Source snapshot is empty: {name}: {path}")
            all_present[name] = path

    cfg = yaml.safe_load(BASE_REQUIRED["config"].read_text(encoding="utf-8"))
    if (not isinstance(cfg, dict)
            or "project" not in cfg
            or "data_sources" not in cfg
            or "antigenic" not in cfg):
        raise ValueError(
            "config.yaml must contain project, data_sources and antigenic sections"
        )

    antigenic_cfg = cfg.get("antigenic", {})
    verified = bool(
        antigenic_cfg.get("reference_numbering_verified", False)
    )
    evidence = str(
        antigenic_cfg.get("reference_numbering_verification_evidence", "")
    ).strip()

    if verified and not evidence:
        raise ValueError(
            "Reference numbering cannot be marked verified without "
            "written reviewer/evidence metadata"
        )

    checks = {
        "config_schema": "passed",
        "reference_fasta": "passed",
    }

    ecdc_columns = None
    if "ecdc" in all_present:
        ecdc_header = set(
            pd.read_csv(SOURCE_SNAPSHOTS["ecdc"], nrows=0).columns.str.lower()
        )
        missing_columns = ECDC_COLUMNS - ecdc_header
        if missing_columns:
            raise ValueError(
                f"ECDC snapshot schema mismatch; missing {sorted(missing_columns)}"
            )
        ecdc_columns = sorted(ecdc_header)
        source_checks["ecdc"] = "passed"

    climate_date_min = None
    climate_date_max = None
    if "climate" in all_present:
        climate_path = SOURCE_SNAPSHOTS["climate"]
        climate_header = set(pd.read_csv(climate_path, nrows=0).columns)
        if "date" not in climate_header:
            raise ValueError("Climate snapshot must contain a 'date' column")

        climate = pd.read_csv(climate_path, usecols=["date"])
        dates = pd.to_datetime(climate["date"], errors="coerce")
        if climate.empty or dates.isna().any():
            raise ValueError(
                "Climate snapshot contains no dates or unparseable dates"
            )

        climate_date_min = str(dates.min().date())
        climate_date_max = str(dates.max().date())
        source_checks["climate"] = "passed"

    if "genbank" in all_present:
        with SOURCE_SNAPSHOTS["genbank"].open("rb") as handle:
            prefix = handle.read(4096)
        if b"LOCUS" not in prefix:
            raise ValueError("GenBank snapshot does not look like a GenBank flat file")
        source_checks["genbank"] = "passed"

    fasta_text = BASE_REQUIRED["reference_fasta"].read_text(encoding="utf-8")
    if not fasta_text.lstrip().startswith(">"):
        raise ValueError("Reference FASTA must begin with a FASTA header")

    sequence = "".join(
        line.strip()
        for line in fasta_text.splitlines()
        if line.strip() and not line.startswith(">")
    )
    if len(sequence) < 100:
        raise ValueError("Reference FASTA sequence is unexpectedly short")

    return {
        "status": "passed",
        "acquisition_mode": "offline" if offline else "online",
        "missing_source_snapshots": missing_sources,
        "checks": checks,
        "source_snapshot_checks": source_checks,
        "files": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for name, path in all_present.items()
        },
        "ecdc_columns": ecdc_columns,
        "climate_date_min": climate_date_min,
        "climate_date_max": climate_date_max,
        "reference_sequence_length": len(sequence),
        "reference_numbering_verified": verified,
        "reference_numbering_evidence_present": bool(evidence),
        "limitations": [
            "This preflight validates configuration, reference FASTA and any available source snapshots.",
            "Missing source snapshots are acquired by the downstream data-preparation processes in online mode.",
            "A syntactically valid reference FASTA does not establish correct mature HA1 boundaries or H3 numbering.",
            "A GenBank signature check does not establish complete NCBI retrieval or population representativeness.",
            "Downstream processing performs additional biological parsing and quality control.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/input_validation_report.json",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require all three source snapshots to be present locally.",
    )
    args = parser.parse_args()

    report = validate(offline=args.offline)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    temporary = args.output.with_name(args.output.name + ".part")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
