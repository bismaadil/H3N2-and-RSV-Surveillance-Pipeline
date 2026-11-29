#!/usr/bin/env python3
"""Build curated HA1 variant tables from the filtered human H3N2 HA1 sequence set.

Reads data/processed/h3n2_ha1_sequences.csv, aligns each *unique* sequence to the HA1
reference, and writes per-site allele frequencies by collection year plus the two
variant tables used by downstream HA1 sequence analyses.

Coordinates: `reference_position` / `sequence_position` are 1-based indices into the
reference FASTA. They are NOT asserted to be H3 numbering. See scripts/35 and the
structure-mapping step (scripts/34) for the numbering bridge.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices

ROOT = Path(__file__).resolve().parents[1]
AA = set("ACDEFGHIKLMNPQRSTVWY")


def make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aligner.end_gap_score = 0.0  # allow ragged termini without penalty
    return aligner


def project_to_reference(ref: str, seq: str, aligner: PairwiseAligner):
    """Return (list of aa-or-None per reference position, n_indel_columns)."""
    if len(seq) == len(ref):
        return list(seq), 0
    aln = aligner.align(ref, seq)[0]
    out = [None] * len(ref)
    indel = 0
    for (r0, r1), (q0, q1) in zip(*aln.aligned):
        for k in range(r1 - r0):
            out[r0 + k] = seq[q0 + k]
    indel = sum(1 for x in out if x is None)
    return out, indel


def shannon(counts: Counter) -> float:
    total = sum(counts.values())
    return -sum((c / total) * math.log2(c / total) for c in counts.values()) if total else 0.0


def build(sequences: Path, reference: Path, outdir: Path, min_count: int, min_freq: float,
          min_year_n: int) -> dict:
    with reference.open("r", encoding="utf-8") as handle:
        ref_rec = list(SeqIO.parse(handle, "fasta"))
    if len(ref_rec) != 1:
        raise ValueError("Reference FASTA must contain exactly one sequence.")
    ref = str(ref_rec[0].seq).upper()
    df = pd.read_csv(sequences, usecols=["accession", "collection_date", "ha1_sequence"])
    df["year"] = pd.to_datetime(df["collection_date"], errors="coerce").dt.year
    df = df.dropna(subset=["year", "ha1_sequence"]).copy()
    df["year"] = df["year"].astype(int)
    df["ha1_sequence"] = df["ha1_sequence"].str.upper()

    aligner = make_aligner()
    uniq = df.groupby(["ha1_sequence", "year"]).size().rename("n").reset_index()
    projected: dict[str, list] = {}
    n_indel_seq = 0
    for seq in uniq["ha1_sequence"].unique():
        proj, indel = project_to_reference(ref, seq, aligner)
        projected[seq] = proj
        n_indel_seq += int(indel > 0)

    site_year: dict[tuple[int, int], Counter] = defaultdict(Counter)
    site_all: dict[int, Counter] = defaultdict(Counter)
    for seq, year, n in uniq.itertuples(index=False):
        for i, aa in enumerate(projected[seq]):
            if aa is None or aa not in AA:
                continue
            site_year[(i + 1, year)][aa] += n
            site_all[i + 1][aa] += n

    long_rows, site_rows = [], []
    years = sorted(df["year"].unique())
    for pos in range(1, len(ref) + 1):
        tot = site_all.get(pos, Counter())
        n_tot = sum(tot.values())
        ref_aa = ref[pos - 1]
        alts = {a: c for a, c in tot.items() if a != ref_aa}
        top_alt, top_c = (max(alts.items(), key=lambda kv: kv[1]) if alts else (None, 0))
        for y in years:
            cy = site_year.get((pos, y), Counter())
            ny = sum(cy.values())
            for a, c in cy.items():
                long_rows.append((pos, ref_aa, a, y, c, ny, c / ny))
        first = last = math.nan
        if top_alt:
            ys = [y for y in years if sum(site_year.get((pos, y), Counter()).values()) >= min_year_n]
            if len(ys) >= 2:
                f = lambda y: site_year[(pos, y)][top_alt] / sum(site_year[(pos, y)].values())
                first, last = f(ys[0]), f(ys[-1])
        site_rows.append({
            "reference_position": pos, "reference_aa": ref_aa, "n_sequences": n_tot,
            "n_alleles": len(tot), "shannon_entropy_bits": round(shannon(tot), 4),
            "top_alt_aa": top_alt, "top_alt_count": top_c,
            "top_alt_freq": (top_c / n_tot) if n_tot else 0.0,
            "top_alt_freq_first_year": first, "top_alt_freq_last_year": last,
            "top_alt_freq_change": (last - first) if not math.isnan(first) else math.nan,
        })
    sites = pd.DataFrame(site_rows)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(long_rows, columns=["reference_position", "reference_aa", "allele", "year",
                                     "count", "n_year", "freq"]).to_csv(
        outdir / "ha1_allele_frequency_by_year.csv", index=False)
    sites.to_csv(outdir / "ha1_site_variability.csv", index=False)

    keep = sites[(sites["top_alt_count"] >= min_count) & (sites["top_alt_freq"] >= min_freq)].copy()
    keep["variant_id"] = (keep["reference_aa"] + keep["reference_position"].astype(str)
                          + keep["top_alt_aa"])
    curated = keep.rename(columns={"top_alt_aa": "alternate_aa", "top_alt_count": "support_count",
                                   "top_alt_freq": "overall_alt_freq"})[
        ["variant_id", "reference_position", "reference_aa", "alternate_aa",
         "support_count", "overall_alt_freq", "top_alt_freq_change"]]
    curated.to_csv(outdir / "curated_ha1_variants.csv", index=False)
    curated.assign(sequence_position=curated["reference_position"])[
        ["variant_id", "sequence_position", "reference_aa", "alternate_aa"]].to_csv(
        outdir / "sequence_position_variants.csv", index=False)

    audit = {
        "n_sequences_used": int(len(df)), "n_unique_sequences": int(len(projected)),
        "n_sequences_with_indels_vs_reference": n_indel_seq, "years": [int(y) for y in years],
        "reference_length": len(ref), "thresholds": {"min_count": min_count, "min_freq": min_freq,
                                                     "min_year_n": min_year_n},
        "n_curated_variants": int(len(curated)),
        "coordinate_system": "reference FASTA index (1-based); H3 numbering NOT asserted",
        "caveat": "Alternates are alleles that differ from a 2025 reference; direction of change "
                  "must be read from the by-year frequencies, not assumed.",
    }
    (outdir / "variant_table_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sequences", default=str(ROOT / "data/processed/h3n2_ha1_sequences.csv"))
    p.add_argument("--reference", default=str(ROOT / "data/reference/h3_ha1_reference.fasta"))
    p.add_argument("--outdir", default=str(ROOT / "data/processed"))
    p.add_argument("--min-count", type=int, default=25)
    p.add_argument("--min-freq", type=float, default=0.02)
    p.add_argument("--min-year-n", type=int, default=30)
    a = p.parse_args()
    audit = build(Path(a.sequences), Path(a.reference), Path(a.outdir), a.min_count, a.min_freq,
                  a.min_year_n)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
