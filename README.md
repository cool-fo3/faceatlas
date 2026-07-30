# faceatlas

**Local, citation-honest facial geometry reports. No scores. No cloud. No surgery talk.**

Commercial "facial assessment" services sell PDF reports built from landmark geometry,
literature lookups and templated prose. faceatlas is that pipeline as transparent open
source: one photo in → 17 named geometric findings → annotated overlay → mirror
composites → a self-contained HTML report where **every claim carries its citation and
an honesty note about measurement reliability**.

## What it deliberately is NOT

- **No attractiveness score.** The literature doesn't support one number
  (Khoshab 2022 — the neoclassical canons and the golden ratio fail in most real faces).
- **No surgical, filler, or medication suggestions.** Grooming, styling and photography
  only. If a finding genuinely bothers you, the right next step is a clinician, not an app.
- **No cloud.** Everything runs on your machine. Your photo never leaves it.
- **No universal "ideal".** Reference bands are population descriptions, mostly from
  specific ethnic samples (see Wen 2015); being outside a band is an observation, not a flaw.

If you are in a bad place about your appearance, this tool is not for you right now —
and that's a feature, not a disclaimer.

## Install

```bash
python3 -m venv .venv && ./.venv/bin/pip install mediapipe opencv-python numpy
mkdir -p models && curl -sL -o models/face_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
```

## Use

```bash
./.venv/bin/python -m faceatlas photo.jpg -o out/ --name "you"
# → out/report.html (self-contained), metrics.json, overlay.png, mirror_*.png
```

Best input: front-facing, eyes level at the camera, neutral expression, even light,
≥800px face height. The tool reports quality flags (head yaw/roll, low resolution)
instead of silently pretending precision.

## How it works

MediaPipe FaceMesh (478 landmarks, Apache-2.0) → roll-normalized pixel geometry →
each metric is a small pure function returning *measured value → cited reference band →
plain-language verdict → confidence note* → OpenCV overlay + Rhodes-style mirror
composites → static HTML. No ML scoring model anywhere: every "beauty prediction"
dataset we audited (SCUT-FBP family) is non-commercial-only and answers the wrong
question anyway.

## Roadmap

- Profile-view module (gonial angle, E-line) — needs a second photo and honest pose gating
- Ethnicity-aware reference bands from Wen 2015's meta-analysis tables (opt-in, self-declared)
- Optional local-VLM prose section (ollama) — off by default
- Optional AI "show me" morphs for grooming suggestions via local FLUX Kontext — clearly watermarked as synthetic

## License

MIT. MediaPipe is Apache-2.0 (model fetched from Google's storage at install time, runs
offline). Key references: Farkas 1985/1994 · Khoshab 2022 · Wen 2015 · Pallett 2010 ·
Geniole 2015 · Bashour 2007 · Rhee 2012 · Rhodes 1999 · Naini 2011.
