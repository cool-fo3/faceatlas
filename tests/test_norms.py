"""Wen 2015 norm data integrity + lookup semantics.

VERIFIED_CELLS are the cells I read back off the publisher's PDF myself during
transcription (10 per table). They are pinned here so a future edit to the data
module that corrupts a value fails loudly instead of silently shipping a wrong
"cited" norm.
"""
from __future__ import annotations

import pytest

from faceatlas import norms_wen2015 as W

# (sex, measurement, group, mean, cri_low, cri_high, n_studies, n_subjects)
VERIFIED_CELLS = [
    ("male", "Nasofrontal angle", "African", 129.7, 126.5, 133.1, 11, 1043),
    ("male", "Nasofrontal angle", "Caucasian", 137.9, 133.6, 142.0, 7, 360),
    ("male", "Nasolabial angle", "Caucasian", 100.1, 94.0, 105.8, 7, 360),
    ("male", "Nasofacial angle", "African", 39.2, 36.8, 41.4, 7, 600),
    ("male", "Nasofacial angle", "Asian", 31.9, 26.4, 38.3, 1, 75),
    ("male", "Mentocervical angle", "African", 89.2, 84.1, 94.6, 9, 774),
    ("male", "Mentocervical angle", "Asian", 97.4, 85.7, 111.6, 1, 60),
    ("male", "Width of the nose", "Asian", 38.5, 31.2, 46.6, 1, 75),
    ("male", "Width of the mouth", "Asian", 48.4, 37.6, 59.3, 2, 836),
    ("male", "Height of the nose", "Asian", 57.7, 45.4, 70.2, 1, 75),
    ("female", "Nasofrontal angle", "Asian", 139.3, 132.7, 145.9, 6, 436),
    ("female", "Nasolabial angle", "African", 85.9, 69.5, 101.0, 1, 123),
    ("female", "Nasolabial angle", "Caucasian", 103.3, 96.9, 109.3, 8, 628),
    ("female", "Nasofacial angle", "Asian", 31.5, 25.8, 37.2, 1, 75),
    ("female", "Mentocervical angle", "African", 88.9, 85.9, 92.0, 8, 620),
    ("female", "Width of the mandible", "Asian", 113.7, 77.7, 148.8, 1, 75),
    ("female", "Height of forehead II", "Asian", 72.8, 64.6, 77.8, 1, 72),
    ("female", "Nasal tip protrusion", "African", 13.1, 4.4, 20.2, 1, 85),
    ("female", "Height of the upper lip", "Caucasian", 19.7, 18.7, 20.6, 8, 830),
    ("female", "Height of the mandible", "Asian", 40.4, 33.0, 48.1, 2, 195),
]

# rows the paper prints as ".." across all three groups, in both sexes
FULLY_MISSING = [
    "Angle of the medium facial third", "Angle of the inferior facial third",
    "Height of the upper face", "Height of the lower lip",
    "Vermilion height of the upper lip", "Vermilion height of the lower lip",
]


@pytest.mark.parametrize("cell", VERIFIED_CELLS, ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
def test_spot_verified_cells_unchanged(cell):
    sex, meas, group, *expected = cell
    assert W.WEN2015[sex][meas][group] == tuple(expected)


def test_both_sexes_have_all_29_measurements():
    for sex in W.SEXES:
        assert len(W.WEN2015[sex]) == 29
    assert set(W.WEN2015["male"]) == set(W.WEN2015["female"])


def test_missing_cells_are_none_never_zero():
    for sex in W.SEXES:
        for meas in FULLY_MISSING:
            for g in W.GROUPS:
                assert W.WEN2015[sex][meas][g] is None, (sex, meas, g)


def test_cell_shape_and_interval_ordering():
    for sex in W.SEXES:
        for meas, groups in W.WEN2015[sex].items():
            for g, cell in groups.items():
                if cell is None:
                    continue
                mean, lo, hi, ns, nsub = cell
                assert lo < mean < hi, (sex, meas, g)
                assert ns >= 1 and nsub >= ns, (sex, meas, g)


def test_every_mapped_metric_names_a_real_row():
    for key, wen_name in W.METRIC_TO_WEN.items():
        assert wen_name in W.WEN2015["male"], key


def test_lookup_group_sex_returns_that_exact_interval():
    hit = W.lookup("nasofrontal", "Caucasian", "male")
    assert hit["band"] == (133.6, 142.0)
    assert "Caucasian" in hit["label"] and "male" in hit["label"]


def test_lookup_without_group_spans_all_groups():
    hit = W.lookup("nasofrontal", None, None)
    # spans African male low (126.2 female / 126.5 male) .. Caucasian female high
    assert hit["band"][0] <= 126.5 and hit["band"][1] >= 146.8
    assert hit["basis"] == "all groups"


def test_lookup_without_sex_merges_both():
    both = W.lookup("mentocervical", "African", None)["band"]
    m = W.lookup("mentocervical", "African", "male")["band"]
    f = W.lookup("mentocervical", "African", "female")["band"]
    assert both[0] == min(m[0], f[0]) and both[1] == max(m[1], f[1])


def test_lookup_returns_none_for_absent_cell_rather_than_guessing():
    assert W.WEN2015["male"]["Nasal tip protrusion"]["Asian"] is None
    assert W.lookup("nasal_protrusion_mm", "Asian", "male") is None


def test_lookup_unmapped_metric_is_none():
    assert W.lookup("fwhr", "Asian", "male") is None


def test_coverage_lists_only_available_metrics():
    cov = W.coverage("Caucasian", "male")
    assert "nasofrontal" in cov and "nasal_protrusion_mm" in cov
    assert "nasal_protrusion_mm" not in W.coverage("Asian", "male")
