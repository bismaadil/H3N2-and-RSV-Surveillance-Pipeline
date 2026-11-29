import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from h3n2_rsv.antigenic import reference_to_query_map, pairwise_dominant_site_divergence, SITES


def test_alignment_mapping_handles_an_insertion():
    ref = "ACDEFGHIKLMNPQRSTVWY"
    query = "ACDEFGHIKXXLMNPQRSTVWY"
    mapping = reference_to_query_map(ref, query)
    assert mapping[1] == 0
    assert mapping[11] > mapping[10]


def test_dominant_epitope_is_maximum_of_site_fractions():
    a = {}; b = {}
    for site, positions in SITES.items():
        for p in positions:
            a[p] = "A"; b[p] = "A"
    for p in SITES["B"][:3]: b[p] = "V"
    value, site, fractions = pairwise_dominant_site_divergence(a, b)
    assert site == "B"
    assert abs(value - 3/len(SITES["B"])) < 1e-9


def test_canonical_site_panel_has_131_previously_identified_residues():
    assert {site: len(values) for site, values in SITES.items()} == {"A": 19, "B": 22, "C": 27, "D": 41, "E": 22}
    assert sum(map(len, SITES.values())) == 131
