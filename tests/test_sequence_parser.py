"""Regression checks for current GenBank source qualifiers and strict sequence metadata."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("sequence_stage", ROOT / "scripts" / "03_download_sequences.py")
sequence_stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sequence_stage)


def test_current_geo_loc_name_qualifier_is_parsed():
    record = SimpleNamespace(features=[SimpleNamespace(type="source", qualifiers={
        "geo_loc_name": ["Germany: Bavaria"], "host": ["Homo sapiens"], "serotype": ["H3N2"]
    })])
    geo = sequence_stage.source_qualifier(record, "geo_loc_name")
    assert geo == "Germany: Bavaria"
    assert sequence_stage.country_from_geo(geo) == "Germany"


def test_legacy_country_qualifier_remains_supported():
    record = SimpleNamespace(features=[SimpleNamespace(type="source", qualifiers={"country": ["Germany: Bavaria"]})])
    geo = sequence_stage.source_qualifier(record, "country")
    assert sequence_stage.country_from_geo(geo) == "Germany"


def test_country_missing_is_not_fabricated():
    assert sequence_stage.country_from_geo("") == ""
    assert sequence_stage.country_from_geo(" ") == ""


def test_only_full_day_collection_dates_are_accepted():
    assert str(sequence_stage.full_day_date("2025-04-12").date()) == "2025-04-12"
    assert str(sequence_stage.full_day_date("12-Apr-2025").date()) == "2025-04-12"
    assert sequence_stage.full_day_date("2025-04") is None
    assert sequence_stage.full_day_date("2025") is None


def test_genbank_null_geo_locations_are_treated_as_missing():
    assert sequence_stage.country_from_geo("missing: lab stock") == ""
    assert sequence_stage.country_from_geo("not provided") == ""
    assert sequence_stage.country_from_geo("Germany: Bavaria") == "Germany"
