"""faceatlas CLI: photo in -> metrics JSON + overlay + mirror composites + HTML report."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from . import landmarks, metrics, overlay, report, rules


def main(argv=None):
    ap = argparse.ArgumentParser(prog="faceatlas",
                                 description="Local, citation-honest facial geometry report. No scores. No cloud.")
    ap.add_argument("photo", help="Front-facing photo (jpg/png), eyes level at the camera")
    ap.add_argument("-o", "--out", default="out", help="Output directory (default: out/)")
    ap.add_argument("--name", default="subject", help="Subject label for the report")
    ap.add_argument("--model", default=None, help="Path to face_landmarker.task (default: models/)")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    face = landmarks.detect(args.photo, args.model)
    findings = metrics.compute_all(face)
    by_key = {f.key: f for f in findings}

    ov = overlay.draw_overlay(face, args.photo, os.path.join(args.out, "overlay.png"))
    m_right, m_left = overlay.mirror_composites(
        face, args.photo,
        os.path.join(args.out, "mirror_right.png"),   # image-left half = subject's RIGHT side
        os.path.join(args.out, "mirror_left.png"),
    )
    recs = rules.recommend(by_key)

    json_path = os.path.join(args.out, "metrics.json")
    with open(json_path, "w") as fh:
        json.dump({
            "subject": args.name,
            "quality_notes": face.quality_notes,
            "roll_deg": round(face.roll_deg, 2),
            "findings": [dataclasses.asdict(f) for f in findings],
            "recommendations": recs,
        }, fh, indent=2)

    html_path = report.build(face, findings, recs, args.name, ov, m_right, m_left,
                             os.path.join(args.out, "report.html"))

    print(f"faceatlas: {len(findings)} findings")
    for q in face.quality_notes:
        print(f"  quality: {q}")
    print(f"  report:  {html_path}\n  json:    {json_path}\n  overlay: {ov}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
