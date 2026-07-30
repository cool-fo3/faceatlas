"""Bit-for-bit regression against the stored v0.1 baseline.

Every metric that existed in v0.1 must reproduce its baseline value exactly
(values are rounded in metrics.py, so equality is exact, not approximate).
New metrics may be added; existing ones may not drift.
"""
from __future__ import annotations

import dataclasses

from .conftest import needs_front


@needs_front
def test_every_baseline_metric_reproduces(front_findings, baseline):
    computed = {f.key: dataclasses.asdict(f) for f in front_findings}
    for base in baseline["findings"]:
        key = base["key"]
        assert key in computed, f"baseline metric {key} disappeared"
        got = computed[key]
        for field in ("value", "unit", "band", "band_label", "verdict", "citation"):
            b = base[field]
            g = got[field]
            if field == "band" and b is not None:
                b, g = tuple(b), tuple(g)
            assert g == b, f"{key}.{field}: baseline {b!r} != computed {g!r}"


@needs_front
def test_roll_matches_baseline(front_face, baseline):
    assert round(front_face.roll_deg, 2) == baseline["roll_deg"]


@needs_front
def test_quality_notes_match_baseline(front_face, baseline):
    assert front_face.quality_notes == baseline["quality_notes"]
