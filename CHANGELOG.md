# Changelog

All notable changes to faceatlas. Dates are ISO. This project keeps one hard rule
across every release: **no composite attractiveness score, ever**, and no surgical,
filler, or medication advice.

## [1.0.0] — 2026-07-30

The v0.1 front-view prototype becomes a complete, installable, tested tool.

### Added

- **Packaging & tests.** `pyproject.toml` with editable install and a `faceatlas`
  console script; an 81-test pytest suite covering metric invariants on a synthetic
  face, design guardrails (no score, every citation resolves, recommendations stay in
  scope), a bit-for-bit regression against the v0.1 baseline, and CLI smoke tests.
  Tests that need a real photo skip automatically, because `testdata/` is never
  committed.
- **Profile-view module.** MediaPipe FaceMesh does not detect true ~90° profiles at any
  confidence, so profile analysis reads classical fiducials (glabella, nasion,
  pronasale, subnasale, labrale superius/inferius, pogonion, menton, cervical point)
  off the head's leading-edge silhouette instead. New metrics: nasofrontal, nasolabial,
  nasofacial, nasomental, mentocervical, facial convexity and total facial convexity
  angles; Ricketts E-line lip offsets; nose height and nasal tip protrusion in
  estimated millimetres. Citations: Powell & Humphreys 1984, Ricketts 1968, Naini 2011,
  Farkas 1994, Wen 2015.
- **Pose gate for profiles.** A photo the frontal model *can* detect is rejected as
  not-a-profile with its estimated yaw; the silhouette must also produce an ordered
  fiducial chain and pass border-clip and nose-recession checks. Rejection is reported
  honestly instead of measured badly.
- **Two-photo reports.** `--front` + `--profile` produce one merged HTML report;
  `metrics.json` gains `profile_findings` and `profile_quality_notes`.
- **Ethnicity-aware reference bands (opt-in).** `--norms {African,Asian,Caucasian}` with
  optional `--sex` swaps classical aesthetic ranges for Wen 2015's measured
  photogrammetric norms. Tables 2 and 3 are transcribed verbatim into
  `faceatlas/norms_wen2015.py`; 20 cells are pinned in tests against a manual re-read of
  the publisher's PDF. Cells the paper leaves empty stay `None`.
- **Plain-language prose (opt-in).** `--prose` adds a section written by a local Ollama
  model that may only restate measured findings. Enforced by prompt *and* by a validator
  that rejects invented numbers, forbidden terms and photo-observation claims; failing
  prose is dropped rather than shown.
- **"Show me" morphs (opt-in).** `--morphs` renders one local FLUX Kontext illustration
  per grooming suggestion, each visibly watermarked SYNTHETIC, each gated on an identity
  check and on the change landing in the region the instruction targets. Rejects are kept
  in `morphs/rejected/` with reasons and counted in the report.
- **Glossary** section in the report, explaining every anatomical and statistical term it
  uses.
- `--lower-face-mm` to calibrate profile millimetre values; `--refresh` to recompute
  cached prose/morph outputs.

### Changed

- `report.build()` now takes `FrontSection` / `ProfileSection` instead of loose front-view
  arguments.
- Reports state, in their own section, exactly which reference-band set produced the
  numbers.
- `Finding.display_value` renders a `mm` unit.

### Fixed

- Removed unused imports; the package is pyflakes-clean.

### Deliberately not done

- No ethnic norms are applied to front-view ratio metrics: Wen 2015 reports absolute
  millimetres and degrees, and dividing independent posterior intervals would fabricate
  a band. The report says so rather than silently using generic values.
- The gonial (jaw-corner) angle is not measured. Soft-tissue gonion sits against hair and
  ear, where a silhouette carries no information.
- Morphs are not attempted on profile photos: Kontext is known to swap the nose in
  profile views.

## [0.1.0] — 2026-07-29

- Initial front-view prototype: 17 geometric findings, each with a measured value, a cited
  reference band, a plain-language verdict and a confidence note; annotated overlay;
  Rhodes-style mirror composites; self-contained dark HTML report; grooming-only
  recommendations.
