"""Hard design lines, enforced by tests:

- no composite attractiveness score anywhere,
- every citation resolves to a full reference,
- recommendations never mention surgery / fillers / medication / orthotropics.
"""
from __future__ import annotations

import json

from faceatlas import metrics, report, rules
from .synthetic import synthetic_face

FORBIDDEN_IN_RECS = [
    "surgery", "surgical", "filler", "botox", "implant", "rhinoplasty",
    "medication", "minoxidil", "mewing", "orthotropic", "jaw exercise",
]


def test_no_composite_score_key():
    findings = metrics.compute_all(synthetic_face())
    for f in findings:
        assert "score" not in f.key.lower()
        assert "attractiveness" not in f.name.lower()
        assert "score" not in f.name.lower()


def test_every_citation_resolves():
    findings = metrics.compute_all(synthetic_face())
    for f in findings:
        for c in f.citation.split(";"):
            assert c in report.REFS, f"{f.key} cites unknown key {c!r}"


def test_recommendations_stay_in_scope():
    findings = {f.key: f for f in metrics.compute_all(synthetic_face())}
    recs = rules.recommend(findings)
    assert recs, "the reality-check rec must always be present"
    blob = json.dumps(recs).lower()
    for word in FORBIDDEN_IN_RECS:
        assert word not in blob, f"forbidden term {word!r} in recommendations"


def test_disclaimer_refuses_scores():
    assert "not a beauty score" in report.DISCLAIMER
