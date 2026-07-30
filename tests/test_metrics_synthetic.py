"""Metric invariants on a synthetic face — run anywhere, no photo or model needed."""
from __future__ import annotations

import math

import pytest

from faceatlas import metrics
from .synthetic import synthetic_face

EXPECTED_KEYS = {
    "fwhr", "canthal_right", "canthal_left", "fifths", "eye_spacing", "eye_mouth",
    "mid_lower", "lower_thirds", "nose_icd", "mouth_nose", "lips", "jaw_cheek",
    "facial_index", "symmetry", "chin_dev", "brow_right", "brow_left",
}


@pytest.fixture(scope="module")
def findings():
    return metrics.compute_all(synthetic_face())


def test_all_v01_metrics_present(findings):
    assert EXPECTED_KEYS <= {f.key for f in findings}


def test_keys_unique(findings):
    keys = [f.key for f in findings]
    assert len(keys) == len(set(keys))


def test_values_finite(findings):
    for f in findings:
        assert math.isfinite(f.value), f"{f.key} is not finite"


def test_finding_fields_well_formed(findings):
    for f in findings:
        assert f.unit in ("", "%", "deg", "ratio"), f.key
        assert f.band_label and f.verdict and f.confidence and f.citation, f.key
        if f.band is not None:
            lo, hi = f.band
            assert lo < hi, f.key


def test_symmetric_face_measures_symmetric(findings):
    by = {f.key: f for f in findings}
    assert by["symmetry"].value < 0.5
    assert abs(by["chin_dev"].value) < 0.5
    # canthal tilt is measured per-eye against horizontal, so a mirror-symmetric
    # face yields EQUAL tilts on both sides, not opposite signs
    assert by["canthal_right"].value == pytest.approx(by["canthal_left"].value, abs=0.2)
    assert by["brow_right"].value == pytest.approx(by["brow_left"].value, abs=0.2)


def test_display_value_formats(findings):
    for f in findings:
        s = f.display_value
        if f.unit == "deg":
            assert s.endswith("°")
        elif f.unit == "%":
            assert s.endswith("%")


def test_in_band_logic(findings):
    for f in findings:
        if f.band is None:
            assert f.in_band is None
        else:
            assert f.in_band == (f.band[0] <= f.value <= f.band[1])
