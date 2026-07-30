"""Morph guardrails: watermarking, scope of the templates, ComfyUI graph editing,
identity/change gating. Network-free — the ComfyUI client is exercised via the
pure functions and a deliberately dead host."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pytest

from faceatlas import morphs

WORKFLOW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "workflows", "flux_kontext_edit_api.json")
SURGICAL_TERMS = ["surgery", "surgical", "filler", "implant", "rhinoplasty", "graft",
                  "injection", "botox", "medication", "mewing", "bone", "jaw surgery"]


def test_every_template_is_grooming_only():
    for topic, (slug, roi, instruction) in morphs.MORPH_TEMPLATES.items():
        low = instruction.lower()
        for term in SURGICAL_TERMS:
            assert term not in low, f"{topic} instruction mentions {term!r}"


def test_every_template_pins_identity_and_names_a_roi():
    for topic, (slug, roi, instruction) in morphs.MORPH_TEMPLATES.items():
        assert "same person" in instruction and "same facial features" in instruction, topic
        assert "ONLY" in instruction, topic
        assert roi in ("above_brows", "lower_face", "brow_band"), topic


def test_applicable_only_matches_templated_topics():
    recs = [{"topic": "Hair"}, {"topic": "Reality check"}, {"topic": "Photography"},
            {"topic": "Beard"}, {"topic": "Hair"}]
    got = morphs.applicable(recs)
    assert [g[0] for g in got] == ["Hair", "Beard"]      # deduped, order preserved


def test_no_morph_for_untemplated_advice():
    assert morphs.applicable([{"topic": "Reality check"}, {"topic": "Grooming"}]) == []


def test_watermark_marks_the_image_visibly_and_fits_width():
    img = np.full((600, 400, 3), 128, np.uint8)
    out = morphs.watermark(img)
    assert out.shape == img.shape
    # top and bottom banners are the flat warning colour
    assert (out[2, :, 2] > 150).all() and (out[-3, :, 2] > 150).all()
    # the interior is altered by the diagonal stamps
    assert not np.array_equal(out[300], img[300])
    # banner text must not be clipped: rightmost banner column stays background red
    assert out[10, -2, 2] > 150


def test_watermark_scales_to_small_images():
    out = morphs.watermark(np.full((120, 90, 3), 60, np.uint8))
    assert out.shape == (120, 90, 3)


def test_change_score_flags_an_identical_render(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (240, 200, 3), dtype=np.uint8)
    p = tmp_path / "orig.png"
    cv2.imwrite(str(p), img)
    res = morphs.change_score(str(p), img.copy(), roi=None)
    assert not res["changed"] and "not applied" in res["reason"]


def test_change_score_accepts_a_real_difference(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (240, 200, 3), dtype=np.uint8)
    p = tmp_path / "orig.png"
    cv2.imwrite(str(p), img)
    other = rng.integers(0, 255, (240, 200, 3), dtype=np.uint8)
    assert morphs.change_score(str(p), other, roi=None)["changed"]


def test_workflow_shipped_is_a_kontext_graph():
    graph = morphs.load_workflow("", None, WORKFLOW)
    for ct in ("LoadImage", "KSampler", "SaveImage", "CLIPTextEncode", "ReferenceLatent"):
        assert morphs._find_node(graph, ct)


def test_queue_one_rewrites_image_prompt_seed_and_prefix(monkeypatch):
    graph = morphs.load_workflow("", None, WORKFLOW)
    captured = {}

    def fake_post(host, path, payload, timeout=60):
        captured.update(payload["prompt"])
        return {}                                    # no prompt_id -> raises below

    monkeypatch.setattr(morphs, "_post_json", fake_post)
    with pytest.raises(morphs.MorphsUnavailable):
        morphs.queue_one("http://x", graph, "myphoto.png", "MY INSTRUCTION", 777, "pfx")

    assert captured[morphs._find_node(captured, "LoadImage")]["inputs"]["image"] == "myphoto.png"
    assert captured[morphs._find_node(captured, "KSampler")]["inputs"]["seed"] == 777
    assert captured[morphs._find_node(captured, "SaveImage")]["inputs"]["filename_prefix"] == "pfx"
    assert captured[morphs._positive_prompt_node(captured)]["inputs"]["text"] == "MY INSTRUCTION"


def test_queue_one_does_not_mutate_the_caller_graph(monkeypatch):
    graph = morphs.load_workflow("", None, WORKFLOW)
    before = json.dumps(graph, sort_keys=True)
    monkeypatch.setattr(morphs, "_post_json", lambda *a, **k: {})
    with pytest.raises(morphs.MorphsUnavailable):
        morphs.queue_one("http://x", graph, "p.png", "t", 1, "pfx")
    assert json.dumps(graph, sort_keys=True) == before


def test_missing_workflow_is_an_honest_error():
    with pytest.raises(morphs.MorphsUnavailable, match="no Kontext workflow"):
        morphs.load_workflow("", None, "/nonexistent/workflow.json")


def test_generate_reports_nothing_to_do_without_templated_recs(tmp_path):
    res = morphs.generate("unused.png", [{"topic": "Reality check"}], str(tmp_path))
    assert res["accepted"] == [] and "nothing to render" in res["note"]


def test_generate_raises_when_comfyui_is_down(tmp_path):
    with pytest.raises(morphs.MorphsUnavailable):
        morphs.generate("unused.png", [{"topic": "Hair"}], str(tmp_path),
                        host="http://127.0.0.1:9", workflow_path=WORKFLOW)
