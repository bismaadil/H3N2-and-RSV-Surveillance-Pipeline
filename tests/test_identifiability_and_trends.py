"""Tests for the v2.6.0 research-grade additions (scripts 38 and 39)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trend = _load("scripts/39_sequence_trend_statistics.py", "trend39")


def test_cochran_armitage_detects_trend_and_ignores_flat():
    scores = np.array([2019.0, 2022.0, 2023.0, 2024.0])
    n = np.full((4, 2), 100.0)
    x = np.array([[90, 50], [70, 50], [40, 50], [10, 50]], dtype=float)
    z, p = trend.cochran_armitage(x, n, scores)
    assert p[0] < 1e-10 and z[0] < 0  # negative z = baseline allele declining
    assert p[1] > 0.99  # perfectly flat


def test_bh_fdr_properties():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = trend.bh_fdr(p)
    assert np.all(q >= p - 1e-12) and np.all(q <= 1.0)
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)  # monotone in p
    assert q[0] == pytest.approx(0.01)


def test_capped_indices_respects_cap_and_keeps_small_groups():
    rng = np.random.default_rng(0)
    groups = np.array(["a"] * 50 + ["b"] * 3)
    keep = trend.capped_indices(rng, groups, 10)
    assert (groups[keep] == "a").sum() == 10
    assert (groups[keep] == "b").sum() == 3
    assert len(set(keep.tolist())) == len(keep)


def test_trend_script_end_to_end_on_planted_signal(tmp_path):
    """One planted sweeping site must be called robust; a noisy flat site must not."""
    rng = np.random.default_rng(1)
    ref = "ACDEFGHIKLMNPQRSTVWY"
    (tmp_path / "ref.fasta").write_text(f">ref\n{ref}\n")
    rows = []
    for y_i, year in enumerate([2019, 2020, 2022, 2023, 2024, 2025]):
        for k in range(120):
            seq = list(ref)
            seq[4] = "F" if rng.random() > (0.05 + 0.18 * y_i) else "Y"  # planted sweep at position 5
            seq[7] = "I" if rng.random() > 0.5 else "V"  # flat 50/50 at position 8
            rows.append({"accession": f"X{year}{k}", "collection_date": f"{year}-03-01",
                         "country": ["USA", "France", "Japan", "Brazil"][k % 4], "ha1_sequence": "".join(seq)})
    pd.DataFrame(rows).to_csv(tmp_path / "seq.csv", index=False)
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/39_sequence_trend_statistics.py"),
                    "--sequences", str(tmp_path / "seq.csv"), "--reference", str(tmp_path / "ref.fasta"),
                    "--outdir", str(out), "--resamples", "30", "--cap-per-country-year", "10",
                    "--min-year-n", "30"], check=True, capture_output=True)
    summary = json.loads((out / "sequence_trend_summary.json").read_text())
    assert 5 in summary["robust_sites"]
    assert 8 not in summary["robust_sites"]
    tbl = pd.read_csv(out / "site_trend_tests.csv").set_index("reference_position")
    assert tbl.loc[5, "baseline_aa_first_year"] == "F"
    assert bool(tbl.loc[5, "baseline_replaced"]) is True


def test_recovery_simulation_keeps_missing_pattern_and_counts_valid(monkeypatch):
    """Test the simulator independently of real fitted data and result files."""
    ident = _load("scripts/38_identifiability_recovery.py", "ident38")

    n_weeks = 6
    data = {
        "tests_f": np.array([100, 110, 120, 130, 140, 150], dtype=float),
        "pos_f": np.array([12, np.nan, 26, 34, np.nan, 18], dtype=float),
        "tests_r": np.array([90, 95, 105, 115, 125, 135], dtype=float),
        "pos_r": np.array([9, 11, np.nan, 23, 17, np.nan], dtype=float),
    }

    theta = {
        "q_f": 0.2,
        "q_r": 0.25,
        "k_f": 20.0,
        "k_r": 25.0,
    }

    p_f = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.18])
    p_r = np.array([0.12, 0.16, 0.22, 0.28, 0.32, 0.20])

    def fake_expected_positive_probability(
        theta, cov, n_weeks, fixed=None, substeps=8
    ):
        assert n_weeks == 6
        return p_f, p_r, None, None

    monkeypatch.setattr(
        ident.model,
        "expected_positive_probability",
        fake_expected_positive_probability,
    )

    syn = ident.simulate_dataset(
        theta,
        cov={},
        data=data,
        fixed={},
        substeps=2,
        rng=np.random.default_rng(3),
    )

    for suffix in ("f", "r"):
        pos_key = f"pos_{suffix}"
        tests_key = f"tests_{suffix}"

        assert np.array_equal(
            np.isnan(syn[pos_key]),
            np.isnan(data[pos_key]),
        )

        assert np.array_equal(syn[tests_key], data[tests_key])

        observed = np.isfinite(syn[pos_key])
        assert np.all(syn[pos_key][observed] >= 0)
        assert np.all(
            syn[pos_key][observed] <= syn[tests_key][observed]
        )
