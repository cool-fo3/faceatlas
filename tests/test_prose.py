"""The prose validator is the only thing standing between a local LLM and an
unverified claim in the report, so it gets adversarial unit tests. No network."""
from __future__ import annotations

import pytest

from faceatlas import prose
from faceatlas.metrics import Finding

FINDINGS = [
    Finding("fwhr", "Facial width-to-height ratio", 1.49, "ratio", (1.7, 2.1),
            "typical 1.7-2.1", "Narrower, longer midface", "geniole2015", "note"),
    Finding("symmetry", "Bilateral asymmetry", 1.0, "%", (0, 2.5),
            "typical 1-3%", "Within the normal asymmetry range", "rhodes1999", "note"),
    Finding("nasofrontal", "Nasofrontal angle", 135.3, "deg", (133.6, 142.0),
            "Wen Caucasian male", "Within range", "wen2015", "note"),
]

GOOD = ("The measurements land in a mixed pattern rather than a single direction. The facial "
        "width-to-height ratio of 1.49 sits below its reference band, describing a narrower and "
        "longer midface, while bilateral asymmetry falls inside the normal range for real faces. "
        "The nasofrontal angle also sits inside its population band. Taken together the numbers "
        "describe proportions that are unremarkable in the statistical sense, with the vertical "
        "dimension being the one that differs most from the reference figures quoted here.")


def test_accepts_faithful_prose():
    ok, reason = prose.validate(GOOD, FINDINGS)
    assert ok, reason


@pytest.mark.parametrize("bad,expect", [
    (GOOD + " Your gonial angle measures 118 degrees.", "absent from the findings"),
    (GOOD + " Overall this is an attractive arrangement.", "forbidden term"),
    (GOOD + " A filler could balance the midface.", "forbidden term"),
    (GOOD + " I can see a slight deviation in the photo.", "observe the photo"),
    (GOOD + " Your face scores well on these metrics.", "forbidden term"),
    (GOOD + " The chin shows a mild deformity.", "forbidden term"),
    ("Too short.", "too short"),
])
def test_rejects_violations(bad, expect):
    ok, reason = prose.validate(bad, FINDINGS)
    assert not ok
    assert expect in reason


def test_rejects_direct_photo_observation_claims():
    text = GOOD.replace("The measurements land", "In the photo the measurements land")
    ok, reason = prose.validate(text, FINDINGS)
    assert not ok and "observe the photo" in reason


def test_rejects_invented_number_even_when_plausible():
    ok, reason = prose.validate(GOOD + " The typical band here is 1.6 to 2.4.", FINDINGS)
    assert not ok and "1.6" in reason and "2.4" in reason


def test_allowed_numbers_cover_values_and_bounds():
    allowed = prose.allowed_numbers(FINDINGS)
    for n in ("1.49", "2.5", "135.3", "133.6", "142"):
        assert n in allowed, n
    assert "118" not in allowed


def test_rejects_overlong_output():
    ok, reason = prose.validate(GOOD + " word" * 300, FINDINGS)
    assert not ok and "longer" in reason


def test_prompt_template_states_the_hard_rules():
    for phrase in ("Do NOT introduce any number", "cannot see this person",
                   "Do NOT rate, score", "Do NOT mention surgery"):
        assert phrase in prose.PROMPT


def test_unreachable_host_raises_prose_unavailable():
    with pytest.raises(prose.ProseUnavailable):
        prose.generate(FINDINGS, [], host="http://127.0.0.1:9", timeout=2)
