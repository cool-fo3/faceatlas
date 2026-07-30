"""faceatlas CLI: photo(s) in -> metrics JSON + overlays + HTML report.

Modes:
  faceatlas photo.jpg                       front analysis (v0.1 behavior)
  faceatlas --front f.jpg                   same, explicit
  faceatlas --profile p.jpg                 profile-only analysis
  faceatlas --front f.jpg --profile p.jpg   merged two-photo report
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from . import (landmarks, metrics, morphs, norms_wen2015, overlay, profile, prose,
               report, rules)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="faceatlas",
                                 description="Local, citation-honest facial geometry report. No scores. No cloud.")
    ap.add_argument("photo", nargs="?", default=None,
                    help="Front-facing photo (shorthand for --front)")
    ap.add_argument("--front", default=None, help="Front-facing photo (jpg/png), eyes level at the camera")
    ap.add_argument("--profile", default=None, help="True side-profile photo (~90°), plain background")
    ap.add_argument("-o", "--out", default="out", help="Output directory (default: out/)")
    ap.add_argument("--name", default="subject", help="Subject label for the report")
    ap.add_argument("--model", default=None, help="Path to face_landmarker.task (default: models/)")
    ap.add_argument("--lower-face-mm", type=float, default=profile.DEFAULT_LOWER_FACE_MM,
                    help="Your real subnasale-to-chin height in mm, to calibrate profile "
                         "E-line distances (default: %(default)s mm population mean)")
    ap.add_argument("--norms", choices=norms_wen2015.GROUPS, default=None,
                    help="Self-declared ethnic/racial group; swaps classical aesthetic bands for "
                         "Wen 2015's measured population norms. Off by default.")
    ap.add_argument("--sex", choices=norms_wen2015.SEXES, default=None,
                    help="Sex for the Wen 2015 norm tables (they are sex-specific). Without it, "
                         "the male and female intervals are merged.")
    ap.add_argument("--prose", action="store_true",
                    help="Add a plain-language section written by a LOCAL LLM that may only "
                         "restate the measured findings (validated; dropped if it invents anything)")
    ap.add_argument("--prose-host", default=prose.DEFAULT_HOST,
                    help="Ollama base URL for --prose (default: %(default)s)")
    ap.add_argument("--prose-model", default=None,
                    help=f"Model for --prose (default: {prose.DEFAULT_MODEL}, "
                         f"or {prose.DEFAULT_VISION_MODEL} with --prose-image)")
    ap.add_argument("--prose-image", action="store_true",
                    help="Also send the photo to the prose model. Off by default on purpose: a "
                         "model that can see the photo describes things nothing measured.")
    ap.add_argument("--morphs", action="store_true",
                    help="Render one LOCAL FLUX Kontext image per grooming suggestion, every "
                         "output visibly watermarked SYNTHETIC. Needs a local ComfyUI.")
    ap.add_argument("--morph-host", default=morphs.DEFAULT_HOST,
                    help="ComfyUI base URL for --morphs (default: %(default)s)")
    ap.add_argument("--morph-workflow", default=None,
                    help="ComfyUI API-format Kontext workflow JSON "
                         "(default: the one shipped in workflows/)")
    ap.add_argument("--refresh", action="store_true",
                    help="Recompute cached --prose/--morphs outputs instead of reusing them. "
                         "(Caching exists so prose and morphs can be produced in separate runs — "
                         "the GPU box cannot serve the LLM and the image model at the same time.)")
    args = ap.parse_args(argv)

    if args.photo and args.front:
        ap.error("give the front photo either positionally or via --front, not both")
    front_path = args.front or args.photo
    if not front_path and not args.profile:
        ap.error("nothing to analyze: give a front photo and/or --profile")

    os.makedirs(args.out, exist_ok=True)
    payload = {"subject": args.name}
    front_pack = prof_pack = None
    front_by_key = prof_by_key = {}

    if front_path:
        face = landmarks.detect(front_path, args.model)
        findings = metrics.compute_all(face)
        front_by_key = {f.key: f for f in findings}
        ov = overlay.draw_overlay(face, front_path, os.path.join(args.out, "overlay.png"))
        m_right, m_left = overlay.mirror_composites(
            face, front_path,
            os.path.join(args.out, "mirror_right.png"),   # image-left half = subject's RIGHT side
            os.path.join(args.out, "mirror_left.png"),
        )
        front_pack = report.FrontSection(face, findings, ov, m_right, m_left)
        payload.update({
            "quality_notes": face.quality_notes,
            "roll_deg": round(face.roll_deg, 2),
            "findings": [dataclasses.asdict(f) for f in findings],
        })

    if args.profile:
        try:
            pface = profile.detect_profile(args.profile, args.model, args.lower_face_mm)
        except profile.ProfileRejected as e:
            print(f"faceatlas: profile photo rejected — {e}", file=sys.stderr)
            if not front_path:
                return 2
            pface = None
            payload["profile_rejected"] = str(e)
        if args.profile and pface is not None:
            p_findings = profile.compute_profile_metrics(
                pface, group=args.norms, sex=args.sex, use_wen=args.norms is not None)
            prof_by_key = {f.key: f for f in p_findings}
            p_ov = profile.draw_profile_overlay(
                pface, args.profile, os.path.join(args.out, "profile_overlay.png"))
            prof_pack = report.ProfileSection(pface, p_findings, p_ov)
            payload.update({
                "profile_quality_notes": pface.quality_notes,
                "profile_findings": [dataclasses.asdict(f) for f in p_findings],
            })

    recs = rules.recommend(front_by_key, prof_by_key)
    payload["recommendations"] = recs
    norm_set = report.norm_set_description(args.norms, args.sex)
    payload["norm_set"] = norm_set

    prose_pack = None
    prose_cache = os.path.join(args.out, "prose.json")
    if args.prose:
        all_findings = (front_pack.findings if front_pack else []) + \
                       (prof_pack.findings if prof_pack else [])
        caveats = payload.get("quality_notes", []) + payload.get("profile_quality_notes", [])
        if os.path.exists(prose_cache) and not args.refresh:
            with open(prose_cache) as fh:
                prose_pack = json.load(fh)
            print(f"  prose:   reused cached {prose_cache} (--refresh to regenerate)")
        else:
            try:
                prose_pack = prose.generate(
                    all_findings, caveats, host=args.prose_host, model=args.prose_model,
                    image_path=(front_path if args.prose_image else None))
                with open(prose_cache, "w") as fh:
                    json.dump(prose_pack, fh, indent=2)
                print(f"  prose:   generated by {prose_pack['model']} "
                      f"(attempt {prose_pack['attempts']})")
            except prose.ProseUnavailable as e:
                print(f"faceatlas: prose skipped — {e}", file=sys.stderr)
                payload["prose_skipped"] = str(e)
    if prose_pack:
        payload["prose"] = prose_pack

    morph_pack = None
    morph_cache = os.path.join(args.out, "morphs", "morphs.json")
    if args.morphs:
        if not front_path:
            print("faceatlas: --morphs needs a front photo; skipped", file=sys.stderr)
        elif os.path.exists(morph_cache) and not args.refresh:
            with open(morph_cache) as fh:
                morph_pack = json.load(fh)
            print(f"  morphs:  reused cached {morph_cache} (--refresh to regenerate)")
        else:
            try:
                morph_pack = morphs.generate(
                    front_path, recs, args.out, host=args.morph_host,
                    workflow_path=args.morph_workflow, model_path=args.model)
                with open(morph_cache, "w") as fh:
                    json.dump(morph_pack, fh, indent=2)
                print(f"  morphs:  {len(morph_pack['accepted'])} accepted, "
                      f"{len(morph_pack['rejected'])} rejected")
                for r in morph_pack["rejected"]:
                    print(f"    rejected {r['slug']}: {r['reason'][:110]}")
            except morphs.MorphsUnavailable as e:
                print(f"faceatlas: morphs skipped — {e}", file=sys.stderr)
                payload["morphs_skipped"] = str(e)
    if morph_pack:
        payload["morphs"] = morph_pack

    json_path = os.path.join(args.out, "metrics.json")
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    html_path = report.build(args.name, os.path.join(args.out, "report.html"),
                             front=front_pack, prof=prof_pack, recs=recs, norm_set=norm_set,
                             prose_pack=prose_pack, morph_pack=morph_pack)

    n = len(front_by_key) + len(prof_by_key)
    print(f"faceatlas: {n} findings")
    for q in payload.get("quality_notes", []) + payload.get("profile_quality_notes", []):
        print(f"  quality: {q}")
    if "profile_rejected" in payload:
        print(f"  profile: REJECTED — {payload['profile_rejected']}")
    print(f"  report:  {html_path}\n  json:    {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
