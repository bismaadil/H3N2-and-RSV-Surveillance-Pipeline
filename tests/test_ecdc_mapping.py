import importlib.util
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("epi_download", ROOT / "scripts" / "01_download_epi_data.py")
epi_download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(epi_download)


def test_config_selects_primary_care_sentinel_category():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from h3n2_rsv.config import load_config
    assert load_config()["project"]["surveillance_type"] == "primary care sentinel"


def test_ecdc_h3_and_rsv_series_labels_map_explicitly():
    frame = pd.DataFrame([
        {"pathogen": "Influenza", "pathogensubtype": "total", "indicator": "tests", "yearweek": "2026-W10", "value": 100},
        {"pathogen": "Influenza", "pathogensubtype": "A(H3)", "indicator": "detections", "yearweek": "2026-W10", "value": 16},
        {"pathogen": "RSV", "pathogensubtype": "RSV", "indicator": "tests", "yearweek": "2026-W10", "value": 100},
        {"pathogen": "RSV", "pathogensubtype": "RSV", "indicator": "detections", "yearweek": "2026-W10", "value": 21},
    ])
    assert epi_download.pick_series(frame, "Influenza", "total", "tests").iloc[0] == 100
    assert epi_download.pick_series(frame, "Influenza", "A(H3)", "detections").iloc[0] == 16
    assert epi_download.pick_series(frame, "RSV", "RSV", "tests").iloc[0] == 100
    assert epi_download.pick_series(frame, "RSV", "RSV", "detections").iloc[0] == 21


def test_surveillance_filter_selects_only_configured_stream():
    frame = pd.DataFrame({
        "survtype": ["primary care sentinel", "hospital sentinel"],
        "countryname": ["Germany", "Germany"],
    })
    selected, col, available = epi_download.select_surveillance_rows(frame, "primary care sentinel")
    assert col == "survtype"
    assert available == ["hospital sentinel", "primary care sentinel"]
    assert selected.survtype.tolist() == ["primary care sentinel"]


def test_ecdc_pipeline_uses_named_series_and_excludes_other_surveillance(tmp_path, monkeypatch):
    rows = []
    for week in ["2022-W27", "2022-W28", "2022-W29"]:
        for pathogen, subtype, indicator, value in [
            ("Influenza", "total", "tests", 100),
            ("Influenza", "total", "detections", 5),
            ("Influenza", "A(H3)", "detections", 2),
            ("RSV", "RSV", "tests", 100),
            ("RSV", "RSV", "detections", 3),
        ]:
            rows.append({"survtype": "primary care sentinel", "countryname": "Germany",
                         "yearweek": week, "pathogen": pathogen, "pathogentype": pathogen,
                         "pathogensubtype": subtype, "indicator": indicator, "age": "total", "value": value})
    rows.append({"survtype": "hospital sentinel", "countryname": "Germany",
                 "yearweek": "2022-W27", "pathogen": "Influenza", "pathogentype": "Influenza",
                 "pathogensubtype": "total", "indicator": "tests", "age": "total", "value": 999})
    raw_path = tmp_path / "data" / "raw" / "erviss_sentinelTestsDetectionsPositivity.csv"
    raw_path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    cfg = {"data_sources": {"ecdc_url": "https://example.invalid/data.csv"},
           "project": {"country": "Germany", "age_group": "total",
                       "surveillance_type": "primary care sentinel",
                       "start_date": "2022-07-04", "end_date": None}}
    monkeypatch.setattr(epi_download, "ROOT", tmp_path)
    monkeypatch.setattr(epi_download, "load_config", lambda: cfg)
    monkeypatch.setattr("sys.argv", ["01_download_epi_data.py"])
    epi_download.main()
    output = pd.read_csv(tmp_path / "data" / "processed" / "epi_weekly.csv")
    assert output.columns.tolist()[:5] == ["week_start", "tests_f", "flu_total_pos", "pos_f", "h1_pos"]
    assert output.tests_f.iloc[0] == 100
    assert output.pos_f.iloc[0] == 2
    assert output.tests_r.iloc[0] == 100
    assert output.pos_r.iloc[0] == 3
    assert len(output) == 3
