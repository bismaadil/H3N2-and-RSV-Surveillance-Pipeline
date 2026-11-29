"""Build weekly H3 HA1 antigenic novelty covariates from aligned, curated HA1 sequences.

Required manual prerequisite: data/reference/h3_ha1_reference.fasta must contain exactly one
mature HA1 reference sequence whose first amino acid is position 1 in the published H3 HA1
numbering scheme. See data/reference/README.md. The script refuses to guess a signal-peptide
or HA1 offset from a short motif.
"""
from __future__ import annotations
import sys, argparse, hashlib, json, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import SeqIO
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("H3N2_RSV_ROOT", str(CODE_ROOT))).expanduser().resolve()
sys.path.insert(0, str(CODE_ROOT / "src"))
from h3n2_rsv.config import load_config
from h3n2_rsv.antigenic import SITES, KOEL7, ALL_POSITIONS, make_aligner, mapped_residues
from h3n2_rsv.utils import ensure_dirs, forward_fill_short_gaps, write_json

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_CODE = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
SITE_NAMES = list(SITES)


def encode_residues(residue_rows: list[dict[int, str]]) -> np.ndarray:
    """Encode aligned residues once so pair calculations can use NumPy arrays."""
    return np.asarray(
        [[AA_TO_CODE.get(row.get(position, "X"), -1) for position in ALL_POSITIONS]
         for row in residue_rows],
        dtype=np.int8,
    )


def vectorized_pair_metrics(
    encoded: np.ndarray, site_cols: dict[str, np.ndarray], koel_cols: np.ndarray,
    idx_a: np.ndarray, idx_b: np.ndarray, min_site_coverage: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-pair dominant-site mismatch fraction, site fractions, dominant site and Koel-7.

    This preserves the original pairwise rules while doing residue comparisons in NumPy.
    The input pair indices are unchanged, including their original random sampling order.
    """
    a = encoded[idx_a]
    b = encoded[idx_b]
    fractions = np.full((len(idx_a), len(SITE_NAMES)), np.nan, dtype=np.float64)
    for site_i, site in enumerate(SITE_NAMES):
        ac = a[:, site_cols[site]]
        bc = b[:, site_cols[site]]
        valid = (ac >= 0) & (bc >= 0)
        valid_count = valid.sum(axis=1)
        min_count = int(np.ceil(len(site_cols[site]) * min_site_coverage))
        eligible = valid_count >= min_count
        mismatch_count = ((ac != bc) & valid).sum(axis=1)
        fractions[eligible, site_i] = mismatch_count[eligible] / valid_count[eligible]

    eligible_pairs = np.isfinite(fractions).any(axis=1)
    safe = np.where(np.isfinite(fractions), fractions, -np.inf)
    dominant_idx = np.argmax(safe, axis=1)  # ties resolve in original A-E order
    pair_p = safe[np.arange(len(idx_a)), dominant_idx]
    pair_p[~eligible_pairs] = np.nan

    ka = a[:, koel_cols]
    kb = b[:, koel_cols]
    koel_valid = (ka >= 0) & (kb >= 0)
    koel_n = koel_valid.sum(axis=1)
    koel_mismatch = ((ka != kb) & koel_valid).sum(axis=1)
    pair_k = np.divide(
        koel_mismatch, koel_n, out=np.full(len(idx_a), np.nan, dtype=np.float64),
        where=koel_n > 0,
    )
    return pair_p, fractions, dominant_idx, pair_k


def load_esm_embeddings(sequences: list[str], query_positions: list[list[int]], model_name: str,
                        revision: str, batch_size: int, cache_dir: Path,
                        signature: str, chunk_size: int = 100) -> np.ndarray:
    """Compute pooled ESM vectors with restart-safe, signature-checked chunk files."""
    signature_dir = cache_dir / signature
    signature_dir.mkdir(parents=True, exist_ok=True)
    chunks: dict[int, np.ndarray] = {}
    missing: list[tuple[int, int]] = []
    dimension = None
    for start in range(0, len(sequences), chunk_size):
        end = min(start + chunk_size, len(sequences))
        chunk_path = signature_dir / f"chunk_{start:06d}_{end:06d}.npz"
        cached = None
        if chunk_path.is_file():
            try:
                with np.load(chunk_path, allow_pickle=False) as archive:
                    cached_signature = str(archive["signature"].item())
                    cached_start = int(archive["start"].item())
                    cached_end = int(archive["end"].item())
                    candidate = archive["embeddings"]
                if (cached_signature == signature and cached_start == start and cached_end == end
                        and candidate.ndim == 2 and candidate.shape[0] == end - start
                        and not np.isinf(candidate).any()):
                    cached = candidate.astype(np.float32, copy=False)
                    dimension = cached.shape[1]
            except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
                cached = None
        if cached is None:
            missing.append((start, end))
        else:
            chunks[start] = cached

    if missing:
        try:
            import torch
            from transformers import AutoTokenizer, EsmModel
        except ImportError as exc:
            raise RuntimeError("ESM-2 requires torch and transformers. Install requirements or run with --skip-esm.") from exc
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = EsmModel.from_pretrained(model_name, revision=revision).to(device).eval()
        dimension = int(model.config.hidden_size)
        for chunk_start, chunk_end in missing:
            out = []
            for start in range(chunk_start, chunk_end, batch_size):
                end = min(start + batch_size, chunk_end)
                seq_batch = sequences[start:end]
                pos_batch = query_positions[start:end]
                encoded = tokenizer(seq_batch, return_tensors="pt", padding=True, truncation=False)
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with torch.inference_mode():
                    hidden = model(**encoded).last_hidden_state.detach().cpu().numpy()
                for i, positions in enumerate(pos_batch):
                    token_idx = [p + 1 for p in positions if p + 1 < hidden.shape[1]]
                    if not token_idx:
                        out.append(np.full(hidden.shape[-1], np.nan, dtype=np.float32))
                    else:
                        out.append(hidden[i, token_idx, :].mean(axis=0))
            chunk = np.asarray(out, dtype=np.float32)
            chunk_path = signature_dir / f"chunk_{chunk_start:06d}_{chunk_end:06d}.npz"
            temp_path = chunk_path.with_name(chunk_path.name + ".tmp.npz")
            np.savez(temp_path, signature=np.asarray(signature), start=np.asarray(chunk_start),
                     end=np.asarray(chunk_end), embeddings=chunk)
            os.replace(temp_path, chunk_path)
            chunks[chunk_start] = chunk
            done = sum(len(value) for value in chunks.values())
            total_chunks = (len(sequences) + chunk_size - 1) // chunk_size
            print(f"ESM-2 embeddings: {done}/{len(sequences)} sequences "
                  f"({len(chunks)}/{total_chunks} chunks saved)", flush=True)
    else:
        print(f"Reused all {len(sequences)} ESM-2 embeddings from validated chunks.", flush=True)

    if dimension is None:
        dimension = next(iter(chunks.values())).shape[1]
    result = np.empty((len(sequences), dimension), dtype=np.float32)
    for start, chunk in chunks.items():
        result[start:start + len(chunk)] = chunk
    if np.isinf(result).any():
        raise ValueError("ESM cache contains infinite values; check HA1 site mapping before continuing.")
    return result


def cosine_distance_mean(emb: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    a = emb[idx_a]; b = emb[idx_b]
    valid_a = np.isfinite(a).all(axis=1); valid_b = np.isfinite(b).all(axis=1)
    a, b = a[valid_a], b[valid_b]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    # Mean(a @ b.T) equals mean(a) @ mean(b). This avoids allocating/computing
    # the full sampled-pair cross-product (up to 50,000 x 50,000 similarities).
    return float(1.0 - np.dot(a.mean(axis=0), b.mean(axis=0)))


def embedding_cache_signature(sequences: list[str], positions: list[list[int]], model: str, revision: str) -> str:
    payload = json.dumps(
        {"schema": 1, "sequences": sequences, "positions": positions, "model": model, "revision": revision},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_embedding_cache(cache_path: Path, metadata_path: Path, signature: str, count: int) -> np.ndarray | None:
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("signature") != signature:
            return None
        with np.load(cache_path, allow_pickle=False) as archive:
            embeddings = archive["embeddings"]
        if embeddings.ndim != 2 or embeddings.shape[0] != count or np.isinf(embeddings).any():
            return None
        return embeddings.astype(np.float32, copy=False)
    except (OSError, EOFError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile):
        return None


def save_embedding_cache(cache_path: Path, metadata_path: Path, embeddings: np.ndarray, signature: str,
                         model: str, revision: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_cache = cache_path.with_name(cache_path.name + ".tmp.npz")
    temp_metadata = metadata_path.with_name(metadata_path.name + ".tmp")
    np.savez(temp_cache, embeddings=embeddings)
    os.replace(temp_cache, cache_path)
    metadata = {"signature": signature, "model": model, "revision": revision,
                "shape": list(embeddings.shape), "dtype": str(embeddings.dtype)}
    temp_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_metadata, metadata_path)


def load_week_checkpoint(path: Path, signature: str) -> dict | None:
    try:
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("signature") == signature and isinstance(item.get("row"), dict):
            item["row"]["week_start"] = pd.Timestamp(item["row"]["week_start"])
            return item["row"]
    except (OSError, EOFError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile):
        pass
    return None


def save_week_checkpoint(path: Path, signature: str, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(row)
    serializable["week_start"] = pd.Timestamp(serializable["week_start"]).strftime("%Y-%m-%d")
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_text(json.dumps({"signature": signature, "row": serializable}, allow_nan=True) + "\n",
                         encoding="utf-8")
    os.replace(temp_path, path)



def country_balanced_pair_indices(cur_idx: np.ndarray, ref_idx: np.ndarray, countries: np.ndarray,
                                  max_sequences_per_country: int, max_pairs: int,
                                  rng: np.random.Generator):
    """Sample current-country × historical-country strata with equal final weight.

    Returns pair indices and an integer stratum ID for each pair. The aggregation step
    first averages valid comparisons within each stratum, then averages stratum means
    equally. This preserves equal stratum weight even when missing residues make some
    pair comparisons invalid. Country balancing reduces domination by oversampled
    locations but does not make GenBank submissions population-representative.
    """
    null_locations = {"", "nan", "none", "missing", "not provided", "not collected",
                      "not applicable", "restricted access", "missing: control sample",
                      "missing: sample group", "missing: synthetic construct",
                      "missing: lab stock", "missing: third party data",
                      "missing: data agreement established pre-2023",
                      "missing: endangered species", "missing: human-identifiable"}

    def grouped(indices):
        out = {}
        for idx in indices:
            country = str(countries[int(idx)]).strip()
            if country.casefold() in null_locations or country.casefold().startswith("missing:"):
                continue
            out.setdefault(country, []).append(int(idx))
        sampled = {}
        for country, values in sorted(out.items()):
            arr = np.asarray(values, dtype=int)
            if len(arr) > max_sequences_per_country:
                arr = np.sort(rng.choice(arr, size=max_sequences_per_country, replace=False))
            sampled[country] = arr
        return sampled

    current = grouped(cur_idx)
    reference = grouped(ref_idx)
    strata = [(a, b) for a in sorted(current) for b in sorted(reference)]
    if not strata:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=int), 0

    per_stratum = max(1, int(max_pairs // len(strata)))
    out_a, out_b, out_strata = [], [], []
    for stratum_id, (country_a, country_b) in enumerate(strata):
        aa, bb = current[country_a], reference[country_b]
        total = len(aa) * len(bb)
        take = min(total, per_stratum)
        if total <= per_stratum:
            ia = np.repeat(aa, len(bb))
            ib = np.tile(bb, len(aa))
        else:
            flat = rng.choice(total, size=take, replace=False)
            ia = aa[flat // len(bb)]
            ib = bb[flat % len(bb)]
        if len(ia):
            out_a.append(ia)
            out_b.append(ib)
            out_strata.append(np.full(len(ia), stratum_id, dtype=np.int32))
    if not out_a:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=int), len(strata)
    return np.concatenate(out_a), np.concatenate(out_b), np.concatenate(out_strata), len(strata)


def stratified_nanmean(values: np.ndarray, stratum_ids: np.ndarray, n_strata: int) -> tuple[float, int]:
    """Average valid values within each stratum, then give each contributing stratum equal weight."""
    values = np.asarray(values, dtype=float)
    stratum_ids = np.asarray(stratum_ids, dtype=int)
    means = []
    for sid in range(int(n_strata)):
        vals = values[(stratum_ids == sid) & np.isfinite(values)]
        if len(vals):
            means.append(float(vals.mean()))
    if not means:
        return float("nan"), 0
    return float(np.mean(means)), len(means)


def stratified_cosine_distance(emb: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray,
                               stratum_ids: np.ndarray, n_strata: int) -> tuple[float, int]:
    a = emb[idx_a]
    b = emb[idx_b]
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if not valid.any():
        return float("nan"), 0
    a = a[valid]
    b = b[valid]
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    distances = 1.0 - np.sum(a * b, axis=1)
    return stratified_nanmean(distances, np.asarray(stratum_ids)[valid], n_strata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-esm", action="store_true", help="Do not compute ESM-2; do not create fake/random embeddings.")
    parser.add_argument("--compute-esm", action="store_true", help="Explicitly enable the optional ESM-2 model even when config.yaml keeps it disabled by default.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--embeddings-only", action="store_true", help="Compute and save reusable ESM-2 embeddings, then exit.")
    modes.add_argument("--features-only", action="store_true", help="Build weekly antigenic features from a valid embedding cache.")
    args = parser.parse_args()
    cfg = load_config(); ensure_dirs(ROOT)
    seq_path = ROOT / "data/processed/h3n2_ha1_sequences.csv"
    epi_path = ROOT / "data/processed/epi_weekly.csv"
    ref_path = ROOT / cfg["data_sources"]["reference_ha1_fasta"]
    for p in [seq_path, epi_path, ref_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")
    ref_records = list(SeqIO.parse(ref_path, "fasta"))
    if len(ref_records) != 1:
        raise ValueError("Reference FASTA must contain exactly one curated mature HA1 reference sequence.")
    reference = str(ref_records[0].seq).upper()
    if not (300 <= len(reference) <= 360):
        raise ValueError(f"Reference length {len(reference)} is not a plausible mature H3 HA1 length. Check reference FASTA/numbering.")

    seqs = pd.read_csv(seq_path, parse_dates=["collection_date"], dtype={"country": "string"})
    seqs = seqs.dropna(subset=["collection_date", "ha1_sequence"]).drop_duplicates("accession").reset_index(drop=True)
    seqs["country"] = seqs["country"].fillna("").astype(str).str.strip()
    n_before_country = len(seqs)
    n_missing_country = int((seqs.country.eq("") | seqs.country.str.casefold().eq("nan")).sum())
    seqs = seqs.loc[seqs.country.ne("") & seqs.country.str.casefold().ne("nan")].reset_index(drop=True)
    if "serotype" in seqs.columns:
        seqs = seqs.loc[seqs.serotype.astype(str).str.contains("H3N2", case=False, na=False)].reset_index(drop=True)
    if seqs.empty:
        raise RuntimeError("No HA1 sequences with explicit country and H3N2 serotype remain. Inspect NCBI metadata before feature construction.")
    print(f"Sequences with known country and explicit H3N2 serotype: {len(seqs)}/{n_before_country}", flush=True)
    aligner = make_aligner()
    residue_rows, position_maps = [], []
    for row in seqs.itertuples():
        residue_map, position_map = mapped_residues(reference, row.ha1_sequence, ALL_POSITIONS, aligner)
        residue_rows.append(residue_map)
        position_maps.append(position_map)
    seqs["mapped_site_count"] = [len(x) for x in residue_rows]
    seqs["mapped_site_fraction"] = seqs.mapped_site_count / len(ALL_POSITIONS)
    keep = seqs.mapped_site_fraction >= 0.80
    seqs = seqs.loc[keep].reset_index(drop=True)
    residue_rows = [x for x, ok in zip(residue_rows, keep) if ok]
    position_maps = [x for x, ok in zip(position_maps, keep) if ok]
    if len(seqs) < 10:
        raise RuntimeError(f"Only {len(seqs)} sequences passed alignment coverage; inspect reference choice and sequence extraction.")
    print(f"Sequences passing site mapping: {len(seqs)}")

    aa = encode_residues(residue_rows)
    pos_to_col = {p: j for j, p in enumerate(ALL_POSITIONS)}
    site_cols = {k: np.array([pos_to_col[p] for p in v], dtype=int) for k, v in SITES.items()}
    koel_cols = np.array([pos_to_col[p] for p in KOEL7], dtype=int)

    reference_numbering_verified = bool(cfg["antigenic"].get("reference_numbering_verified", False)
                                        and str(cfg["antigenic"].get("reference_numbering_verification_evidence", "")).strip())
    do_esm = bool(args.compute_esm or cfg["antigenic"].get("compute_esm", False)) and not args.skip_esm
    if do_esm and not reference_numbering_verified:
        raise RuntimeError("ESM-2 site-restricted embeddings are blocked until HA1 H3 numbering is manually verified and documented in config.yaml.")
    model_name = cfg["antigenic"]["esm_model"]
    revision = cfg["antigenic"]["esm_revision"]
    site_positions = sorted({p for positions in SITES.values() for p in positions})
    esm_positions = [
        [position_maps[i][p] for p in site_positions if p in position_maps[i]]
        for i in range(len(seqs))
    ]
    cache_path = ROOT / "data/processed/esm_embedding_cache.npz"
    metadata_path = ROOT / "data/processed/esm_embedding_cache.json"
    cache_signature = embedding_cache_signature(seqs.ha1_sequence.tolist(), esm_positions, model_name, revision)
    chunk_cache_dir = Path(os.environ.get("ESM_CACHE_DIR", str(ROOT / "data/processed/.esm_chunks")))

    if args.embeddings_only:
        if not do_esm:
            print("ESM-2 disabled; embedding task has nothing to compute.", flush=True)
            return
        cached = load_embedding_cache(cache_path, metadata_path, cache_signature, len(seqs))
        if cached is not None:
            print(f"Reusing valid ESM-2 cache: {cache_path.relative_to(ROOT)}", flush=True)
            return
        embeddings = load_esm_embeddings(seqs.ha1_sequence.tolist(), esm_positions,
                                         model_name, revision,
                                         int(cfg["antigenic"]["esm_batch_size"]),
                                         chunk_cache_dir, cache_signature)
        save_embedding_cache(cache_path, metadata_path, embeddings, cache_signature, model_name, revision)
        print(f"Saved reusable ESM-2 embeddings: {cache_path.relative_to(ROOT)}", flush=True)
        return

    if do_esm:
        embeddings = load_embedding_cache(cache_path, metadata_path, cache_signature, len(seqs))
        if embeddings is None:
            if args.features_only:
                raise FileNotFoundError(
                    "Valid ESM cache is missing. Run the ESM embeddings task first, or pass --skip-esm."
                )
            embeddings = load_esm_embeddings(seqs.ha1_sequence.tolist(), esm_positions,
                                             model_name, revision,
                                             int(cfg["antigenic"]["esm_batch_size"]),
                                             chunk_cache_dir, cache_signature)
            save_embedding_cache(cache_path, metadata_path, embeddings, cache_signature, model_name, revision)
        else:
            print(f"Reusing valid ESM-2 cache: {cache_path.relative_to(ROOT)}", flush=True)
    else:
        embeddings = None

    if args.features_only and not do_esm:
        print("Building antigenic features without ESM-2, as requested.", flush=True)

    weeks = pd.read_csv(epi_path, parse_dates=["week_start"]).week_start
    dates = pd.to_datetime(seqs.collection_date)
    rows = []
    rng = np.random.default_rng(int(cfg["antigenic"]["random_seed"]))
    acfg = cfg["antigenic"]
    weekly_signature_payload = {
        "algorithm": "country-pair-equal-stratum-pairwise-dominant-site-divergence-v4-causal-forward-fill",
        "site_panel": SITES,
        "reference_accession": ref_records[0].id,
        "reference_sequence_sha256": hashlib.sha256(reference.encode("ascii")).hexdigest(),
        "sequence_metadata_sha256": hashlib.sha256(seqs[["accession", "collection_date", "country", "serotype"]].to_csv(index=False).encode("utf-8")).hexdigest(),
        "embedding_signature": cache_signature,
        "compute_esm": do_esm,
        "dates": dates.dt.strftime("%Y-%m-%d").tolist(),
        "weeks": weeks.dt.strftime("%Y-%m-%d").tolist(),
        "antigenic_config": acfg,
    }
    weekly_signature = hashlib.sha256(json.dumps(
        weekly_signature_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    weekly_cache_root = Path(os.environ.get(
        "ANTIGENIC_CHECKPOINT_DIR", str(ROOT / "data/processed/.antigenic_weekly")
    )) / weekly_signature
    weekly_cache_root.mkdir(parents=True, exist_ok=True)
    total_weeks = len(weeks)
    for week_number, w in enumerate(weeks, start=1):
        delta = (dates - w).dt.days / 7.0
        # Strictly trailing windows: no sequence collected after the target week is used.
        cur = np.where((delta >= -float(acfg["current_window_trailing_weeks"])) & (delta < 0))[0]
        ref = np.where((delta <= -float(acfg["reference_window_min_weeks"])) & (delta >= -float(acfg["reference_window_max_weeks"])))[0]
        p_value = np.nan; koel_value = np.nan; site_means = {f"p_{s}": np.nan for s in SITES}; dominant = ""
        esm_value = np.nan
        ai = np.array([], dtype=int); bi = np.array([], dtype=int); pair_strata = np.array([], dtype=int)
        country_pair_strata = 0
        p_strata_used = koel_strata_used = esm_strata_used = 0
        if len(cur) >= acfg["min_current_sequences"] and len(ref) >= acfg["min_reference_sequences"]:
            ai, bi, pair_strata, country_pair_strata = country_balanced_pair_indices(
                cur, ref, seqs.country.to_numpy(str),
                int(acfg["max_sequences_per_country_per_window"]),
                int(acfg["max_pairs_per_week"]), rng)
        checkpoint_path = weekly_cache_root / f"week_{week_number:04d}.json"
        cached_row = load_week_checkpoint(checkpoint_path, weekly_signature)
        if cached_row is not None:
            rows.append(cached_row)
            if week_number == 1 or week_number % 10 == 0 or week_number == total_weeks:
                print(f"Antigenic weekly comparisons: {week_number}/{total_weeks} weeks (checkpoint reused)", flush=True)
            continue
        if len(cur) >= acfg["min_current_sequences"] and len(ref) >= acfg["min_reference_sequences"]:
            pair_p, pair_sites, dominant_idx, pair_k = vectorized_pair_metrics(
                aa, site_cols, koel_cols, ai, bi,
            )
            if np.isfinite(pair_p).any():
                p_value, p_strata_used = stratified_nanmean(pair_p, pair_strata, country_pair_strata)
                koel_value, koel_strata_used = stratified_nanmean(pair_k, pair_strata, country_pair_strata)
                for site_i, site_name in enumerate(SITE_NAMES):
                    site_means[f"p_{site_name}"], _ = stratified_nanmean(pair_sites[:, site_i], pair_strata, country_pair_strata)
                # Dominant-site label: compute the within-stratum proportions, then
                # average strata equally so high-count country pairs cannot dominate.
                valid_dom = np.isfinite(pair_p)
                dom_stratum_props = []
                for sid in np.unique(pair_strata[valid_dom]):
                    selected = dominant_idx[valid_dom & (pair_strata == sid)]
                    if len(selected):
                        dom_stratum_props.append([float(np.mean(selected == i)) for i in range(len(SITE_NAMES))])
                if dom_stratum_props:
                    site_weight = np.asarray(dom_stratum_props, dtype=float).mean(axis=0)
                    dominant = SITE_NAMES[int(np.argmax(site_weight))]
            if embeddings is not None:
                esm_value, esm_strata_used = stratified_cosine_distance(embeddings, ai, bi, pair_strata, country_pair_strata)
        row = {"week_start": w, "pairwise_dominant_site_divergence_observed": p_value,
               "esm_embedding_novelty_observed": esm_value,
               "koel7_mismatch_observed": koel_value,
               **site_means, "n_current": len(cur), "n_reference": len(ref),
               "n_pairs_sampled": len(ai), "n_country_pair_strata": country_pair_strata,
               "n_strata_with_sequence_feature": int(p_strata_used),
               "n_strata_with_koel7_feature": int(koel_strata_used),
               "n_strata_with_esm_feature": int(esm_strata_used),
               "dominant_site": dominant}
        save_week_checkpoint(checkpoint_path, weekly_signature, row)
        rows.append(row)
        if week_number == 1 or week_number % 10 == 0 or week_number == total_weeks:
            print(f"Antigenic weekly comparisons: {week_number}/{total_weeks} weeks", flush=True)
    out = pd.DataFrame(rows)
    max_gap = int(acfg["max_carry_forward_gap_weeks"])
    out["pairwise_dominant_site_divergence"] = forward_fill_short_gaps(out.pairwise_dominant_site_divergence_observed, max_gap)
    out["esm_embedding_novelty"] = forward_fill_short_gaps(out.esm_embedding_novelty_observed, max_gap)
    out["koel7_mismatch"] = forward_fill_short_gaps(out.koel7_mismatch_observed, max_gap)
    out.to_csv(ROOT / "data/processed/antigenic_weekly.csv", index=False)
    coverage = {
        "sequence_count_after_mapping": int(len(seqs)),
        "country_balancing": {"enabled": True, "max_sequences_per_country_per_window": int(acfg["max_sequences_per_country_per_window"]),
                              "country_pair_strata_equally_weighted": True,
                              "aggregation": "mean within each valid current-country × historical-country stratum, then equal mean across contributing strata", "unknown_country_sequences_excluded": n_missing_country},
        "time_window_policy": {"current_pool": f"trailing {int(acfg['current_window_trailing_weeks'])} weeks ending before target week",
                               "historical_pool": f"{int(acfg['reference_window_min_weeks'])} to {int(acfg['reference_window_max_weeks'])} weeks before target week",
                               "future_sequence_information_used": False},
        "week_count": int(len(out)),
        "pairwise_dominant_site_divergence_observed_week_coverage": float(out.pairwise_dominant_site_divergence_observed.notna().mean()),
        "pairwise_dominant_site_divergence_after_short_gap_fill_coverage": float(out.pairwise_dominant_site_divergence.notna().mean()),
        "esm_computed": bool(embeddings is not None),
        "esm_observed_week_coverage": float(out.esm_embedding_novelty_observed.notna().mean()),
        "short_internal_gap_limit_weeks": max_gap,
        "gap_policy": "causal forward-fill from the last observed value only; no linear interpolation from future weeks",
        "reference_fasta": str(ref_path.relative_to(ROOT)),
        "reference_id": ref_records[0].id,
        "reference_numbering_verified": bool(acfg.get("reference_numbering_verified", False)
                                               and str(acfg.get("reference_numbering_verification_evidence", "")).strip()),
        "reference_numbering_verification_evidence": str(acfg.get("reference_numbering_verification_evidence", "")).strip(),
        "site_panel": {k: len(v) for k, v in SITES.items()},
        "metric_definition": "Project-specific pairwise dominant-site amino-acid mismatch between a trailing current H3N2 sequence pool and an earlier H3N2 pool; NOT classical vaccine-strain p-epitope, NOT an HI titre, and NOT a measurement of antibody escape.",
        "note": "Leading gaps and long gaps remain missing. Short gaps are filled only from the immediately preceding observed value (causal carry-forward); future weeks are never used. Current and historical pools use only sequences collected before the target week.",
    }
    write_json(coverage, ROOT / "data/processed/antigenic_coverage_audit.json")
    print(coverage)


if __name__ == "__main__":
    main()
