import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "antigenic_stage", ROOT / "scripts" / "04_build_antigenic_features.py"
)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)

from h3n2_rsv.antigenic import ALL_POSITIONS, KOEL7, SITES, pairwise_dominant_site_divergence


def _test_arrays():
    rng = np.random.default_rng(31)
    amino = np.array(list(stage.AMINO_ACIDS) + ["X"])
    rows = []
    for _ in range(12):
        residues = rng.choice(amino, size=len(ALL_POSITIONS), p=[*([0.0475] * 20), 0.05])
        rows.append(dict(zip(ALL_POSITIONS, residues)))
    encoded = stage.encode_residues(rows)
    pos_to_col = {p: i for i, p in enumerate(ALL_POSITIONS)}
    site_cols = {s: np.array([pos_to_col[p] for p in ps]) for s, ps in SITES.items()}
    koel_cols = np.array([pos_to_col[p] for p in KOEL7])
    idx_a = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    idx_b = np.array([11, 10, 9, 8, 7, 6, 5, 4])
    return rows, encoded, site_cols, koel_cols, idx_a, idx_b


def test_vectorized_pair_metrics_match_original_pair_function():
    rows, encoded, site_cols, koel_cols, idx_a, idx_b = _test_arrays()
    pair_p, fractions, dominant_idx, pair_k = stage.vectorized_pair_metrics(
        encoded, site_cols, koel_cols, idx_a, idx_b
    )
    for pair_i, (a_i, b_i) in enumerate(zip(idx_a, idx_b)):
        old_p, old_dom, old_fr = pairwise_dominant_site_divergence(rows[a_i], rows[b_i])
        assert np.isclose(pair_p[pair_i], old_p, equal_nan=True)
        for site_i, site in enumerate(SITES):
            assert np.isclose(fractions[pair_i, site_i], old_fr[site], equal_nan=True)
        if old_dom is None:
            assert not np.isfinite(pair_p[pair_i])
        else:
            assert stage.SITE_NAMES[dominant_idx[pair_i]] == old_dom
        valid = [p for p in KOEL7 if rows[a_i].get(p) in stage.AMINO_ACIDS and rows[b_i].get(p) in stage.AMINO_ACIDS]
        old_k = float(np.mean([rows[a_i][p] != rows[b_i][p] for p in valid])) if valid else np.nan
        assert np.isclose(pair_k[pair_i], old_k, equal_nan=True)


def test_cosine_mean_avoids_cartesian_matrix_and_matches_reference():
    rng = np.random.default_rng(44)
    embeddings = rng.normal(size=(9, 16)).astype(np.float32)
    idx_a = np.array([0, 2, 2, 4, 6])
    idx_b = np.array([1, 3, 5, 7, 8])
    a = embeddings[idx_a]
    b = embeddings[idx_b]
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    expected = float(1.0 - (a @ b.T).mean())
    actual = stage.cosine_distance_mean(embeddings, idx_a, idx_b)
    assert np.isclose(actual, expected, atol=1e-7)


def test_embedding_cache_requires_matching_signature(tmp_path):
    embedding = np.arange(12, dtype=np.float32).reshape(3, 4)
    cache = tmp_path / "embeddings.npz"
    metadata = tmp_path / "embeddings.json"
    stage.save_embedding_cache(cache, metadata, embedding, "sig-1", "esm", "rev")
    loaded = stage.load_embedding_cache(cache, metadata, "sig-1", 3)
    assert np.array_equal(loaded, embedding)
    assert stage.load_embedding_cache(cache, metadata, "different-sig", 3) is None


def test_embedding_chunk_checkpoints_are_reused_without_loading_torch(tmp_path):
    cache = tmp_path / "chunks" / "sig-abc"
    cache.mkdir(parents=True)
    expected = np.arange(15, dtype=np.float32).reshape(3, 5)
    for start, end in [(0, 2), (2, 3)]:
        np.savez(
            cache / f"chunk_{start:06d}_{end:06d}.npz",
            signature=np.asarray("sig-abc"), start=np.asarray(start), end=np.asarray(end),
            embeddings=expected[start:end],
        )
    actual = stage.load_esm_embeddings(
        ["AAA", "CCC", "DDD"], [[0], [1], [2]], "model", "revision", 2,
        tmp_path / "chunks", "sig-abc", chunk_size=2,
    )
    assert np.array_equal(actual, expected)


def test_week_checkpoint_round_trip(tmp_path):
    path = tmp_path / "week.json"
    row = {"week_start": pd.Timestamp("2024-01-01"), "pairwise_dominant_site_divergence_observed": 0.2}
    stage.save_week_checkpoint(path, "signature", row)
    restored = stage.load_week_checkpoint(path, "signature")
    assert restored["week_start"] == row["week_start"]
    assert restored["pairwise_dominant_site_divergence_observed"] == row["pairwise_dominant_site_divergence_observed"]
    assert stage.load_week_checkpoint(path, "changed") is None


def test_esm_is_explicit_opt_in_and_nextflow_skip_avoids_redundant_alignment():
    source = (ROOT / "scripts" / "04_build_antigenic_features.py").read_text(encoding="utf-8")
    module = (ROOT / "modules" / "artifact_data.nf").read_text(encoding="utf-8")
    config = (ROOT / "config.yaml").read_text(encoding="utf-8")
    assert '"--compute-esm"' in source
    assert "args.compute_esm" in source
    assert "compute_esm: false" in config
    assert "container params.skip_esm ? 'h3n2-rsv-surveillance:1.0.0' : 'h3n2-rsv-surveillance-esm:1.0.0-cu126'" in module
    assert "def esmCommand = params.skip_esm" in module
    assert "--features-only --skip-esm" in module
    assert "--compute-esm --embeddings-only" in module
    assert "--compute-esm --features-only" in module


def test_country_pair_strata_remain_equally_weighted_when_valid_pair_counts_differ():
    values = np.array([0.0, 0.0, 0.0, 1.0])
    strata = np.array([0, 0, 0, 1])
    mean, used = stage.stratified_nanmean(values, strata, 2)
    assert used == 2
    assert mean == 0.5  # (stratum 0 mean 0 + stratum 1 mean 1) / 2


def test_missing_location_null_terms_are_not_treated_as_countries():
    current = np.array([0, 1, 2])
    reference = np.array([3, 4])
    countries = np.array(["Germany", "missing", "USA", "Germany", "not provided"])
    ai, bi, strata, n_strata = stage.country_balanced_pair_indices(
        current, reference, countries, max_sequences_per_country=10, max_pairs=100,
        rng=np.random.default_rng(4),
    )
    assert n_strata == 2  # Germany×Germany and USA×Germany
    assert len(ai) == len(bi) == len(strata) == 2
