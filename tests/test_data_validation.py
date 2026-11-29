import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import pytest
from h3n2_rsv.utils import validate_observations, forward_fill_short_gaps


def test_missing_observation_is_not_converted_to_zero():
    tests = pd.Series([100, 100, 100], dtype=float)
    positives = pd.Series([3, float("nan"), 0], dtype=float)
    validate_observations(tests, positives, "test")
    assert pd.isna(positives.iloc[1])
    assert positives.iloc[2] == 0


def test_positive_count_cannot_exceed_test_denominator():
    with pytest.raises(ValueError):
        validate_observations(pd.Series([10]), pd.Series([11]), "test")


def test_forward_fill_short_gaps_is_causal():
    s = pd.Series([1.0, float("nan"), 3.0, float("nan"), float("nan"), 8.0, float("nan")])
    out = forward_fill_short_gaps(s, 2)
    assert out.iloc[1] == 1.0  # does not interpolate toward the future value 3
    assert out.iloc[3] == 3.0 and out.iloc[4] == 3.0
    assert out.iloc[6] == 8.0  # trailing gap uses only the past observed value


def test_atomic_json_and_csv_writes_leave_complete_outputs(tmp_path):
    import json
    from h3n2_rsv.utils import write_json, atomic_write_csv

    json_path = tmp_path / "nested" / "audit.json"
    csv_path = tmp_path / "nested" / "table.csv"
    write_json({"status": "passed", "n": 3}, json_path)
    atomic_write_csv(pd.DataFrame({"x": [1, 2, 3]}), csv_path, index=False)
    assert json.loads(json_path.read_text()) == {"status": "passed", "n": 3}
    assert pd.read_csv(csv_path)["x"].tolist() == [1, 2, 3]
    assert not json_path.with_name(json_path.name + ".part").exists()
    assert not csv_path.with_name(csv_path.name + ".part").exists()


def test_preflight_input_validator_checks_schema_and_hashes(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import yaml

    root = tmp_path / "project"
    (root / "data/raw").mkdir(parents=True)
    (root / "data/reference").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({
        "project": {"title": "test"},
        "data_sources": {},
        "antigenic": {
            "reference_numbering_verified": False,
            "reference_numbering_verification_evidence": "",
        },
    }))
    pd.DataFrame(columns=["countryname", "age", "yearweek", "pathogen", "pathogensubtype", "indicator", "value"]).to_csv(
        root / "data/raw/erviss_sentinelTestsDetectionsPositivity.csv", index=False
    )
    pd.DataFrame({"date": ["2024-01-01"], "temp_A": [10.0]}).to_csv(
        root / "data/raw/nasa_power_daily_by_city.csv", index=False
    )
    (root / "data/raw/ncbi_h3n2_ha_records.gb").write_text("LOCUS       TEST\nDEFINITION  test\n")
    (root / "data/reference/h3_ha1_reference.fasta").write_text(">TEST\n" + "A" * 120 + "\n")
    output = root / "data/processed/input_validation_report.json"
    env = os.environ.copy()
    env["H3N2_RSV_ROOT"] = str(root)
    script = Path(__file__).resolve().parents[1] / "scripts/00_validate_inputs.py"
    result = subprocess.run([sys.executable, str(script), "--output", str(output)],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads(output.read_text())
    assert report["status"] == "passed"
    assert set(report["files"]) == {"ecdc", "climate", "genbank", "reference_fasta", "config"}
    assert report["reference_numbering_verified"] is False


def test_preflight_validator_rejects_verified_numbering_without_evidence(tmp_path):
    import os
    import subprocess
    import sys
    import yaml

    root = tmp_path / "project"
    (root / "data/raw").mkdir(parents=True)
    (root / "data/reference").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({
        "project": {"title": "test"},
        "data_sources": {},
        "antigenic": {"reference_numbering_verified": True,
                      "reference_numbering_verification_evidence": ""},
    }))
    pd.DataFrame(columns=["countryname", "age", "yearweek", "pathogen", "pathogensubtype", "indicator", "value"]).to_csv(
        root / "data/raw/erviss_sentinelTestsDetectionsPositivity.csv", index=False
    )
    pd.DataFrame({"date": ["2024-01-01"]}).to_csv(root / "data/raw/nasa_power_daily_by_city.csv", index=False)
    (root / "data/raw/ncbi_h3n2_ha_records.gb").write_text("LOCUS       TEST\n")
    (root / "data/reference/h3_ha1_reference.fasta").write_text(">TEST\n" + "A" * 120 + "\n")
    env = os.environ.copy()
    env["H3N2_RSV_ROOT"] = str(root)
    script = Path(__file__).resolve().parents[1] / "scripts/00_validate_inputs.py"
    result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "cannot be marked verified" in result.stderr
