"""CLI smoke test — end-to-end on the local test photo (skips on a fresh clone)."""
from __future__ import annotations

import json
import os

from faceatlas import cli
from .conftest import FRONT_PHOTO, needs_front


@needs_front
def test_cli_end_to_end(tmp_path):
    rc = cli.main([FRONT_PHOTO, "-o", str(tmp_path), "--name", "smoke"])
    assert rc == 0
    for name in ("report.html", "metrics.json", "overlay.png", "mirror_right.png", "mirror_left.png"):
        p = tmp_path / name
        assert p.exists() and p.stat().st_size > 0, name

    data = json.loads((tmp_path / "metrics.json").read_text())
    assert data["subject"] == "smoke"
    assert len(data["findings"]) >= 17

    html_doc = (tmp_path / "report.html").read_text()
    assert "Read this first" in html_doc
    assert "not a beauty score" in html_doc
