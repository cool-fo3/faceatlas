"""Profile module: pose gate honesty + fiducial/metric sanity on the local test photos."""
from __future__ import annotations

import numpy as np
import pytest

from faceatlas import profile, report
from .conftest import FRONT_PHOTO, PROFILE_PHOTO, needs_front, needs_profile

FIDUCIAL_ORDER = ["glabella", "nasion", "pronasale", "subnasale", "labrale_superius",
                  "labrale_inferius", "pogonion", "menton", "cervical"]
EXPECTED_KEYS = {"nasofrontal", "nasolabial", "nasofacial", "mentocervical",
                 "eline_lower", "eline_upper", "nasomental", "facial_convexity",
                 "total_facial_convexity", "nose_height_mm", "nasal_protrusion_mm"}


@pytest.fixture(scope="module")
def pface():
    return profile.detect_profile(PROFILE_PHOTO)


@needs_front
def test_pose_gate_rejects_frontal_photo():
    with pytest.raises(profile.ProfileRejected, match="yaw"):
        profile.detect_profile(FRONT_PHOTO)


@needs_profile
def test_profile_accepted_and_fiducials_ordered(pface):
    assert set(FIDUCIAL_ORDER) <= set(pface.fiducials)
    ys = [pface.fiducials[k][1] for k in FIDUCIAL_ORDER]
    assert ys == sorted(ys)
    # nose must protrude beyond every other fiducial
    prn_x = pface.fiducials["pronasale"][0]
    assert all(prn_x <= pface.fiducials[k][0] for k in FIDUCIAL_ORDER)


@needs_profile
def test_profile_metrics_complete_and_cited(pface):
    findings = profile.compute_profile_metrics(pface)
    assert {f.key for f in findings} == EXPECTED_KEYS
    for f in findings:
        assert np.isfinite(f.value), f.key
        for c in f.citation.split(";"):
            assert c in report.REFS, f"{f.key} cites unknown {c!r}"
        assert f.band_label and f.verdict and f.confidence, f.key
        if f.unit == "deg":
            assert 0 < f.value < 180, f.key


@needs_profile
def test_gonial_honesty_note_present(pface):
    assert any("Gonial" in q for q in pface.quality_notes)


@needs_profile
def test_mm_scale_is_sane(pface):
    # a human lower face spans hundreds of px in any usable photo
    assert 0.05 < pface.mm_per_px < 2.0


@needs_profile
def test_overlay_written(pface, tmp_path):
    out = profile.draw_profile_overlay(pface, PROFILE_PHOTO, str(tmp_path / "ov.png"))
    import os
    assert os.path.getsize(out) > 10_000
