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


@needs_front
def test_cli_two_photo(tmp_path):
    from .conftest import PROFILE_PHOTO
    import os
    if not os.path.exists(PROFILE_PHOTO):
        import pytest
        pytest.skip("no profile photo")
    rc = cli.main(["--front", FRONT_PHOTO, "--profile", PROFILE_PHOTO,
                   "-o", str(tmp_path), "--name", "smoke2"])
    assert rc == 0
    data = json.loads((tmp_path / "metrics.json").read_text())
    assert len(data["findings"]) >= 17
    assert len(data["profile_findings"]) == 11
    html_doc = (tmp_path / "report.html").read_text()
    assert "Front-view findings" in html_doc
    assert "Profile-view findings" in html_doc
    assert (tmp_path / "profile_overlay.png").exists()


@needs_front
def test_cli_rejects_front_photo_as_profile(tmp_path, capsys):
    rc = cli.main(["--profile", FRONT_PHOTO, "-o", str(tmp_path)])
    assert rc == 2
    assert "rejected" in capsys.readouterr().err
