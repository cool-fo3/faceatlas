"""Shared fixtures.

Two tiers of tests:
- Synthetic tests run anywhere (no photo, no model file needed).
- Regression tests need testdata/ben_front2.png + its stored baseline JSON.
  testdata/ is never committed (photos of humans stay out of git), so these
  tests skip automatically on a fresh clone. Regenerate the baseline with:
      python -m faceatlas testdata/ben_front2.png -o /tmp/base --name ben
      cp /tmp/base/metrics.json testdata/ben_front2.baseline.json
"""
from __future__ import annotations

import json
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONT_PHOTO = os.path.join(REPO, "testdata", "ben_front2.png")
FRONT_BASELINE = os.path.join(REPO, "testdata", "ben_front2.baseline.json")
PROFILE_PHOTO = os.path.join(REPO, "testdata", "ben_profile.png")
MODEL = os.path.join(REPO, "models", "face_landmarker.task")

needs_front = pytest.mark.skipif(
    not (os.path.exists(FRONT_PHOTO) and os.path.exists(FRONT_BASELINE) and os.path.exists(MODEL)),
    reason="local test photo / baseline / model not present (testdata/ is never committed)",
)
needs_profile = pytest.mark.skipif(
    not (os.path.exists(PROFILE_PHOTO) and os.path.exists(MODEL)),
    reason="local profile test photo / model not present",
)


@pytest.fixture(scope="session")
def baseline() -> dict:
    with open(FRONT_BASELINE) as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def front_face():
    from faceatlas import landmarks
    return landmarks.detect(FRONT_PHOTO)


@pytest.fixture(scope="session")
def front_findings(front_face):
    from faceatlas import metrics
    return metrics.compute_all(front_face)
