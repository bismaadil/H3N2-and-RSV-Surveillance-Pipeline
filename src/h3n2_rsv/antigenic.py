"""H3 HA1 antigenic-site mapping and exploratory pairwise sequence divergence.

The A-E site panel follows the previously identified 131-residue set reported in
Gupta et al., Bioinformatics (2010), Table 3. Residues are expressed in H3 numbering.
This module deliberately does NOT call the project-specific sequence-pool metric
"classical p-epitope": classical p-epitope compares a circulating isolate with a
specified vaccine/reference strain and takes the maximal fractional substitution
among the five sites. Here we instead calculate pairwise dominant-site divergence
between temporally separated sequence pools. This is an exploratory sequence feature,
not a measurement of antibody escape or antigenic phenotype.
"""
from __future__ import annotations
import numpy as np
from Bio.Align import PairwiseAligner

SITES = {
    "A": [122,124,126,130,131,132,133,135,137,138,140,142,143,144,145,146,150,152,168],
    "B": [128,129,155,156,157,158,159,160,163,164,165,186,187,188,189,190,192,193,194,196,197,198],
    "C": [44,45,46,47,48,50,51,53,54,273,275,276,278,279,280,294,297,299,300,304,305,307,308,309,310,311,312],
    "D": [96,102,103,117,121,167,170,171,172,173,174,175,176,177,179,182,201,203,207,208,209,212,213,214,215,216,217,218,219,226,227,228,229,230,238,240,242,244,246,247,248],
    "E": [57,59,62,63,67,75,78,80,81,82,83,86,87,88,91,92,94,109,260,261,262,265],
}
KOEL7 = [145, 155, 156, 158, 159, 189, 193]
ALL_POSITIONS = sorted(set(p for values in SITES.values() for p in values) | set(KOEL7))


def make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.5
    return aligner


def reference_to_query_map(reference: str, query: str, aligner: PairwiseAligner | None = None) -> dict[int, int]:
    """Map 1-based reference HA1 coordinates to 0-based query coordinates."""
    aligner = aligner or make_aligner()
    alignment = aligner.align(reference, query)[0]
    ref_blocks, query_blocks = alignment.aligned
    mapping: dict[int, int] = {}
    for (r0, r1), (q0, q1) in zip(ref_blocks, query_blocks):
        length = min(int(r1-r0), int(q1-q0))
        for offset in range(length): mapping[int(r0+offset)+1] = int(q0+offset)
    return mapping


def mapped_residues(reference: str, query: str, positions: list[int], aligner: PairwiseAligner | None = None):
    mapping = reference_to_query_map(reference, query, aligner)
    residues = {p: query[mapping[p]].upper() for p in positions if p in mapping and mapping[p] < len(query)}
    return residues, mapping


def pairwise_dominant_site_divergence(a: dict[int,str], b: dict[int,str], min_site_coverage: float=0.80):
    """Return max site-wise amino-acid mismatch fraction; not classical p-epitope."""
    fractions={}
    aa=set("ACDEFGHIKLMNPQRSTVWY")
    for site, positions in SITES.items():
        valid=[p for p in positions if a.get(p) in aa and b.get(p) in aa]
        if len(valid) < int(np.ceil(len(positions)*min_site_coverage)):
            fractions[site]=np.nan
        else:
            fractions[site]=float(sum(a[p]!=b[p] for p in valid)/len(valid))
    eligible={k:v for k,v in fractions.items() if np.isfinite(v)}
    if not eligible: return np.nan, None, fractions
    dominant=max(eligible, key=eligible.get)
    return eligible[dominant], dominant, fractions
