# faceatlas

**Local, citation-honest facial geometry reports. No scores. No cloud. No surgery talk.**

Commercial "facial assessment" services sell PDF reports built from landmark geometry,
literature lookups and templated prose. faceatlas is that pipeline as transparent open
source: one or two photos in → 28 named geometric findings (17 front, 11 profile) →
annotated overlays → mirror composites → a self-contained HTML report where **every
claim carries its citation and an honesty note about measurement reliability**.

Optional, all off by default and all local: ethnicity-specific reference norms, a
plain-language section written by a local LLM that is machine-checked for invented
claims, and watermarked "show me" illustrations of the grooming suggestions.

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
python3 -m venv .venv && ./.venv/bin/pip install -e .
mkdir -p models && curl -sL -o models/face_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
```

## Use

```bash
faceatlas photo.jpg -o out/ --name "you"          # front view
faceatlas --profile side.jpg -o out/              # profile view
faceatlas --front photo.jpg --profile side.jpg    # merged two-photo report
# → out/report.html (self-contained), metrics.json, overlay.png(s), mirror_*.png
```

Best front input: front-facing, eyes level at the camera, neutral expression, even
light, ≥800px face height. Best profile input: a true ~90° side view against a plain
background (the silhouette IS the measurement — busy backgrounds break it). The tool
reports quality flags (head yaw/roll, hair overhang, facial-hair interference, low
resolution) instead of silently pretending precision — and it rejects photos it
cannot honestly measure rather than guessing (e.g. an oblique “profile”).

`--lower-face-mm <yours>` calibrates profile millimetre values (E-line) if you know
your real subnasale-to-chin height; otherwise a cited population mean is assumed and
disclosed.

## How it works

MediaPipe FaceMesh (478 landmarks, Apache-2.0) → roll-normalized pixel geometry →
each metric is a small pure function returning *measured value → cited reference band →
plain-language verdict → confidence note* → OpenCV overlay + Rhodes-style mirror
composites → static HTML. No ML scoring model anywhere: every "beauty prediction"
dataset we audited (SCUT-FBP family) is non-commercial-only and answers the wrong
question anyway.

## Profile view — how and why it works differently

MediaPipe FaceMesh is a near-frontal model and simply does not detect a true ~90°
profile (verified: zero detections at any confidence). So the profile module doesn't
use it: it segments the head against the background and reads the classical profile
fiducials (nasion, pronasale, subnasale, the lips, pogonion, menton, cervical point)
directly off the leading-edge silhouette curve — the same curve clinicians eyeball.
From those: nasofrontal / nasolabial / nasofacial / mentocervical angles (Powell &
Humphreys 1984) and Ricketts E-line lip positions (Ricketts 1968). The gonial (jaw
corner) angle is deliberately NOT reported: soft-tissue gonion sits against hair and
ear where a silhouette carries no information, and faceatlas does not guess.

## Ethnicity-aware bands (opt-in)

```bash
faceatlas --front f.jpg --profile p.jpg --norms Caucasian --sex male
```

`--norms {African,Asian,Caucasian}` swaps the classical aesthetic ranges for the
**measured** population norms in Wen 2015 — a Bayesian meta-analysis of
*photogrammetric* studies, i.e. norms measured on 2D photographs, the same modality
faceatlas works in. Tables 2 and 3 are transcribed verbatim in
`faceatlas/norms_wen2015.py`; cells the paper prints as ".." are `None`, never
interpolated, and 20 of them are pinned in `tests/test_norms.py` against a manual
re-read of the publisher's PDF.

Honesty rules baked in:

- **Default is off.** Without `--norms` you get the generic classical bands and their
  existing caveats, plus Wen's all-groups measured range for the metrics Wen covers.
- **Every report states which band set it used**, in its own section.
- Norms apply only where Wen measured *the same quantity* faceatlas measures (9 profile
  metrics). Wen reports absolute mm/degrees; the front-view ratios are dimensionless and
  come from one uncalibrated photo, so no ethnic norm is applied to them and the report
  says so. No band is ever synthesized by dividing or combining independent posterior
  intervals.
- If the paper has no cell for your exact group/sex (e.g. Asian male nasal tip
  protrusion), the band **widens** and the label says it widened.
- The paper's own caution ships with every normed finding: ethnicity/race is a crude
  surrogate for facial form, and a self-declared group is not a biological measurement.

## Plain-language prose (opt-in, local LLM)

```bash
faceatlas --front f.jpg --prose --prose-host http://your-ollama:11434
```

`--prose` adds one short section written by a **local** Ollama model (default
`qwen3:32b`). It is allowed to do exactly one thing: restate and connect findings
faceatlas already measured. That is enforced twice — the prompt forbids new claims, and
then `prose.validate()` rejects output containing any number absent from the findings,
any forbidden term (surgery, fillers, scores, "flaw"…), or any claim to have observed
the photo. **Rejected prose is dropped and the report renders without it** rather than
with unverified text; the validator has adversarial unit tests.

By default the photo is **not** sent to the model — only the findings text. A model that
can see the face will describe things nothing measured, which is exactly what the
validator has to throw away. `--prose-image` opts into the vision path anyway.

`--prose` and `--morphs` cache their outputs (`prose.json`, `morphs/`) so they can be
produced in separate runs; `--refresh` recomputes. That matters on a single-GPU box
where an LLM and an image model cannot be resident at the same time.

## "Show me" morphs (opt-in, local FLUX Kontext)

```bash
faceatlas --front f.jpg --morphs --morph-host http://your-comfyui:8188
```

For each grooming suggestion that has a template (hair, beard, brow grooming) this
renders one image via a **local** ComfyUI running FLUX Kontext — `workflows/
flux_kontext_edit_api.json` is included; it needs `flux1-kontext-dev` (GGUF is fine),
`t5xxl_fp8` + `clip_l`, and the Flux `ae.safetensors` VAE in your ComfyUI.

Every output is **visibly watermarked SYNTHETIC** — a top banner, a bottom label, and
repeated diagonal stamps — because an unmarked morph is a fake photo of a real person.
There is no template for anything surgical or anatomical, so `--morphs` cannot be aimed
at one. Renders are queued strictly one at a time and remain cancellable from ComfyUI's
own queue.

Each render then has to survive two gates before it is shown:

1. **Identity** — landmark-derived, scale-invariant ratios must match the original
   (grooming does not move bone geometry). This is deliberately not a face-recognition
   embedding: those ship non-commercial weights, and faceatlas stays MIT-clean.
2. **Targeted change** — the difference must be *concentrated in the region the
   instruction targets*. A render that leaves the brows alone and merely reflows the hair
   is rejected: displayed under a suggestion, it would imply a change it does not contain.

Failures go to `morphs/rejected/` with the reason recorded, and the report says how many
were discarded and why rather than quietly showing fewer images. **Expect rejections** —
on the author's own photo, 2 of 3 were rejected (a beard render that also reshaped the
mouth, and a brow render with no visible brow change). Morphs are only attempted on the
front photo; Kontext is known to swap the nose in profile views.

## Tests

```bash
./.venv/bin/pip install -e ".[dev]" && ./.venv/bin/pytest -q     # 81 tests
```

Tests needing a real photo skip on a fresh clone — `testdata/` is never committed, and
neither is anything under `out/`. No photograph of a human is in this repository.

## Roadmap

- Calibrated millimetre scale from a reference object in frame, replacing the
  population-mean assumption behind profile mm values
- More morph templates (only hair / beard / brow grooming exist today)
- A second landmark backend so front-view proxies (zygion, gonion, trichion) can be
  cross-checked rather than merely disclosed

## License

MIT. MediaPipe is Apache-2.0 (model fetched from Google's storage at install time, runs
offline). Key references: Farkas 1985/1994 · Khoshab 2022 · Wen 2015 · Pallett 2010 ·
Geniole 2015 · Bashour 2007 · Rhee 2012 · Rhodes 1999 · Naini 2011.
