#!/usr/bin/env python3
"""Figure: per-site HA1 variability and allele-frequency trajectories of curated variants."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--indir", default=str(ROOT / "data/processed"))
    p.add_argument("--output", default=str(ROOT / "results/figures/Fig12_HA1_Variant_Dynamics.png"))
    p.add_argument("--top", type=int, default=8)
    a = p.parse_args()
    ind = Path(a.indir)
    sites = pd.read_csv(ind / "ha1_site_variability.csv")
    freq = pd.read_csv(ind / "ha1_allele_frequency_by_year.csv")
    cur = pd.read_csv(ind / "curated_ha1_variants.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    ax[0].bar(sites["reference_position"], sites["shannon_entropy_bits"], width=1.0, color="#44546A")
    ax[0].set_xlabel("HA1 reference index (not asserted to be H3 numbering)")
    ax[0].set_ylabel("Shannon entropy (bits)")
    ax[0].set_title("A. Per-site variability, human H3N2 HA1 (2019-2026 snapshot)")
    top = cur.reindex(cur["top_alt_freq_change"].abs().sort_values(ascending=False).index).head(a.top)
    for r in top.itertuples():
        d = freq[(freq.reference_position == r.reference_position) & (freq.allele == r.alternate_aa)]
        d = d[d.n_year >= 30]
        ax[1].plot(d["year"], d["freq"], marker="o", label=r.variant_id)
    ax[1].set_xlabel("Collection year")
    ax[1].set_ylabel("Frequency of alternate allele")
    ax[1].set_title("B. Largest frequency shifts among curated variants")
    ax[1].legend(ncol=2, fontsize=8)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=200)
    print(a.output)


if __name__ == "__main__":
    main()
