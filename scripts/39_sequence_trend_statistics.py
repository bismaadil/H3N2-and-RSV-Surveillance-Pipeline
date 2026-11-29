#!/usr/bin/env python3
"""Statistically controlled HA1 site-frequency trends (replaces eyeballing frequency changes).

Problems this addresses (each is a standard reviewer objection)
----------------------------------------------------------------
1. Polarity.  Alleles are no longer called "alternate" relative to a 2025 reference.  Each site is
   polarised by the consensus allele of the EARLIEST well-sampled year (the baseline), and the
   trend of that baseline allele is tested over time.  The 2025 reference is reported separately.
2. Multiple testing.  ~329 sites are tested; Benjamini-Hochberg FDR is applied across all tested
   sites.
3. Sampling bias.  GenBank over-represents a few countries/outbreaks.  The test is repeated on
   B resamples that cap sequences per country-year; a site is called "stable" only if it stays
   FDR-significant, with the same direction, in at least `--stable-fraction` of resamples.
4. Sparse years.  Years with fewer than `--min-year-n` sequences are excluded; the missing year
   (e.g. 2021) is reported, not interpolated.

Test: Cochran-Armitage trend test of the baseline-allele frequency against calendar year.
Coordinates are 1-based indices into the reference FASTA; H3 numbering is NOT asserted.
Output is descriptive population-genetic evidence of frequency change.  It is not evidence of
antigenic escape, fitness, or antibody binding.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
AA = "ACDEFGHIKLMNPQRSTVWY"
CODE = {a: i for i, a in enumerate(AA)}


def _load_alignment_helpers():
    spec = importlib.util.spec_from_file_location("variant_tables", ROOT / "scripts/33_build_variant_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encode_sequences(df: pd.DataFrame, ref: str) -> np.ndarray:
    """(n_sequences x len(ref)) int8 matrix of amino-acid codes; -1 = gap/unknown."""
    helpers = _load_alignment_helpers()
    aligner = helpers.make_aligner()
    cache: dict[str, np.ndarray] = {}
    out = np.full((len(df), len(ref)), -1, dtype=np.int8)
    for i, seq in enumerate(df["ha1_sequence"].to_numpy()):
        row = cache.get(seq)
        if row is None:
            proj, _ = helpers.project_to_reference(ref, seq, aligner)
            row = np.array([CODE.get(a, -1) if a is not None else -1 for a in proj], dtype=np.int8)
            cache[seq] = row
        out[i] = row
    return out


def cochran_armitage(x: np.ndarray, n: np.ndarray, scores: np.ndarray):
    """Vectorised trend test.  x, n: (n_groups x n_sites).  Returns (z, p, slope_sign)."""
    N = n.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_hat = x.sum(axis=0) / N
        s = scores[:, None]
        T = (s * (x - n * p_hat)).sum(axis=0)
        var = p_hat * (1 - p_hat) * ((n * s**2).sum(axis=0) - (n * s).sum(axis=0) ** 2 / N)
        z = T / np.sqrt(var)
    z = np.where(np.isfinite(z), z, 0.0)
    return z, 2 * norm.sf(np.abs(z))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.clip(ranked, 0, 1)
    return q


def year_counts(codes, baseline, year_idx, n_years, keep):
    """Per-year baseline-allele counts and valid counts for the selected rows."""
    sub = codes[keep]
    valid = (sub >= 0).astype(np.float64)
    is_base = ((sub == baseline[None, :]) & (sub >= 0)).astype(np.float64)
    Y = np.zeros((len(sub), n_years))
    Y[np.arange(len(sub)), year_idx[keep]] = 1.0
    return Y.T @ is_base, Y.T @ valid


def capped_indices(rng, groups: np.ndarray, cap: int) -> np.ndarray:
    keep = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        keep.append(idx if len(idx) <= cap else rng.choice(idx, size=cap, replace=False))
    return np.concatenate(keep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sequences", default=str(ROOT / "data/processed/h3n2_ha1_sequences.csv"))
    ap.add_argument("--reference", default=str(ROOT / "data/reference/h3_ha1_reference.fasta"))
    ap.add_argument("--outdir", default=str(ROOT / "results/sequence_trends"))
    ap.add_argument("--min-year-n", type=int, default=30)
    ap.add_argument("--min-minor-count", type=int, default=15)
    ap.add_argument("--cap-per-country-year", type=int, default=20)
    ap.add_argument("--resamples", type=int, default=200)
    ap.add_argument("--stable-fraction", type=float, default=0.9)
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--linkage-r", type=float, default=0.9,
                    help="|correlation| of allele indicators above which robust sites count as one linked signal")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    from Bio import SeqIO
    ref = str(next(SeqIO.parse(a.reference, "fasta")).seq).upper()
    df = pd.read_csv(a.sequences, usecols=["accession", "collection_date", "country", "ha1_sequence"])
    df["year"] = pd.to_datetime(df["collection_date"], errors="coerce").dt.year
    df = df.dropna(subset=["year", "ha1_sequence"]).copy()
    df["year"] = df["year"].astype(int)
    df["ha1_sequence"] = df["ha1_sequence"].str.upper()
    df["country"] = df["country"].fillna("unknown").astype(str)

    year_n = df["year"].value_counts().sort_index()
    years = [int(y) for y, n in year_n.items() if n >= a.min_year_n]
    excluded_years = {int(y): int(n) for y, n in year_n.items() if n < a.min_year_n}
    all_years = list(range(min(years), max(years) + 1))
    missing_years = [y for y in all_years if y not in year_n.index]
    df = df[df["year"].isin(years)].reset_index(drop=True)
    year_idx = df["year"].map({y: i for i, y in enumerate(years)}).to_numpy()
    scores = np.array(years, dtype=float)

    codes = encode_sequences(df, ref)
    ref_codes = np.array([CODE.get(c, -1) for c in ref], dtype=np.int8)

    # Baseline allele = consensus of the earliest well-sampled year.
    first = codes[year_idx == 0]
    baseline = np.array([np.bincount(col[col >= 0], minlength=len(AA)).argmax() if (col >= 0).any() else -1
                         for col in first.T], dtype=np.int8)
    last = codes[year_idx == len(years) - 1]
    last_consensus = np.array([np.bincount(col[col >= 0], minlength=len(AA)).argmax() if (col >= 0).any() else -1
                               for col in last.T], dtype=np.int8)

    all_rows = np.arange(len(df))
    x, n = year_counts(codes, baseline, year_idx, len(years), all_rows)
    z, p = cochran_armitage(x, n, scores)
    total_valid = n.sum(axis=0)
    base_count = x.sum(axis=0)
    minor = np.minimum(base_count, total_valid - base_count)
    testable = (minor >= a.min_minor_count) & ((n > 0).sum(axis=0) >= 3)
    q = np.ones(len(ref))
    q[testable] = bh_fdr(p[testable])
    with np.errstate(divide="ignore", invalid="ignore"):
        freq = np.where(n > 0, x / n, np.nan)
    first_f, last_f = freq[0], freq[-1]
    direction = np.sign(-z)  # +1 = baseline allele is being replaced

    # Robustness to country/outbreak over-representation.
    rng = np.random.default_rng(a.seed)
    groups = (df["country"] + "|" + df["year"].astype(str)).to_numpy()
    stable_hits = np.zeros(len(ref))
    for _ in range(a.resamples):
        keep = capped_indices(rng, groups, a.cap_per_country_year)
        xb, nb = year_counts(codes, baseline, year_idx, len(years), keep)
        zb, pb = cochran_armitage(xb, nb, scores)
        mb = np.minimum(xb.sum(axis=0), nb.sum(axis=0) - xb.sum(axis=0))
        tb = (mb >= max(3, a.min_minor_count // 4)) & ((nb > 0).sum(axis=0) >= 3)
        qb = np.ones(len(ref))
        if tb.any():
            qb[tb] = bh_fdr(pb[tb])
        stable_hits += ((qb < a.fdr) & (np.sign(-zb) == direction)).astype(float)
    stability = stable_hits / a.resamples

    letters = np.array(list(AA) + ["-"])
    table = pd.DataFrame({
        "reference_position": np.arange(1, len(ref) + 1),
        "reference_aa_2025": list(ref),
        "baseline_aa_first_year": letters[baseline],
        "consensus_aa_last_year": letters[last_consensus],
        "baseline_allele_freq_first_year": first_f,
        "baseline_allele_freq_last_year": last_f,
        "change_in_baseline_freq": last_f - first_f,
        "n_sequences": total_valid.astype(int),
        "minor_allele_count": minor.astype(int),
        "trend_z": z, "p_value": np.where(testable, p, np.nan), "q_value_BH": np.where(testable, q, np.nan),
        "tested": testable,
        "resample_stability": np.where(testable, stability, np.nan),
        "baseline_replaced": direction > 0,
    })
    table["significant_fdr"] = table["tested"] & (table["q_value_BH"] < a.fdr)
    table["robust_call"] = table["significant_fdr"] & (table["resample_stability"] >= a.stable_fraction)
    table["consensus_changed_first_to_last"] = table["baseline_aa_first_year"] != table["consensus_aa_last_year"]
    table["baseline_differs_from_2025_reference"] = table["baseline_aa_first_year"] != table["reference_aa_2025"]
    table = table.sort_values(["robust_call", "q_value_BH"], ascending=[False, True])

    # Linkage: sites on the same lineage change together, so many "significant" sites are ONE event.
    robust_pos = table.loc[table["robust_call"], "reference_position"].astype(int).to_numpy() - 1
    cluster_of = {}
    if len(robust_pos):
        ind = ((codes[:, robust_pos] == baseline[robust_pos][None, :]) & (codes[:, robust_pos] >= 0)).astype(float)
        sd = ind.std(axis=0)
        sd[sd == 0] = 1.0
        corr = np.corrcoef(((ind - ind.mean(axis=0)) / sd).T)
        corr = np.nan_to_num(corr)
        parent = list(range(len(robust_pos)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(len(robust_pos)):
            for j in range(i + 1, len(robust_pos)):
                if abs(corr[i, j]) >= a.linkage_r:
                    parent[find(i)] = find(j)
        roots = {}
        for i, pos in enumerate(robust_pos):
            cluster_of[int(pos) + 1] = roots.setdefault(find(i), len(roots) + 1)
    table["linkage_cluster"] = table["reference_position"].map(cluster_of)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "site_trend_tests.csv", index=False)
    summary = {
        "analysis": "cochran_armitage_baseline_allele_trend_with_BH_FDR_and_country_year_resampling",
        "n_sequences": int(len(df)), "years_used": years, "years_excluded_too_few_sequences": excluded_years,
        "years_with_no_sequences_inside_range": missing_years,
        "sequences_per_year": {int(y): int(year_n[y]) for y in years},
        "n_countries": int(df["country"].nunique()),
        "top_country_share": float(df["country"].value_counts(normalize=True).iloc[0]),
        "top_country": str(df["country"].value_counts().index[0]),
        "n_sites_tested": int(testable.sum()), "fdr_threshold": a.fdr,
        "n_significant_fdr": int(table["significant_fdr"].sum()),
        "n_robust_calls": int(table["robust_call"].sum()),
        "robust_sites": table.loc[table["robust_call"], "reference_position"].astype(int).tolist(),
        "resamples": a.resamples, "cap_per_country_year": a.cap_per_country_year,
        "stable_fraction_required": a.stable_fraction, "seed": a.seed,
        "linkage_threshold_abs_r": a.linkage_r,
        "n_linked_signal_groups_among_robust_sites": int(len(set(cluster_of.values()))),
        "linked_groups": {str(c): sorted(p for p, g in cluster_of.items() if g == c)
                          for c in sorted(set(cluster_of.values()))},
        "n_robust_sites_where_baseline_differs_from_2025_reference": int(
            (table["robust_call"] & table["baseline_differs_from_2025_reference"]).sum()),
        "coordinate_system": "reference FASTA index (1-based); H3 numbering NOT asserted",
        "interpretation_boundary": ("Frequency-trend evidence only. Not antigenic escape, fitness, binding "
                                    "or neutralisation. Sampling is opportunistic GenBank deposition."),
    }
    (out / "sequence_trend_summary.json").write_text(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = table[table["robust_call"]].head(8)
        if len(top):
            fig, ax = plt.subplots(figsize=(7.5, 4.6))
            for _, r in top.iterrows():
                pos = int(r["reference_position"]) - 1
                ax.plot(years, freq[:, pos], marker="o", lw=1.6,
                        label=(f"site {pos + 1}: {r['baseline_aa_first_year']} "
                               f"{'declining' if r['baseline_replaced'] else 'rising'}"))
            ax.set_xlabel("Collection year"); ax.set_ylabel("Frequency of the 2019 consensus allele")
            ax.set_title("HA1 sites with robust frequency change (FDR 5%, resample-stable)")
            ax.set_ylim(-0.02, 1.02); ax.legend(fontsize=7, ncol=2, frameon=False, loc="center right")
            for y in missing_years:
                ax.axvline(y, color="grey", ls=":", lw=1)
            fig.tight_layout()
            fig.savefig(out / "Fig13_HA1_Robust_Trends.png", dpi=160)
            plt.close(fig)
    except Exception as exc:  # figure is optional
        print(f"figure skipped: {exc}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
