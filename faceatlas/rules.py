"""Grooming-only recommendation rules.

Hard scope line: hairstyle, beard, brows, skincare-adjacent habits, photography.
faceatlas NEVER suggests surgery, fillers, medication, or 'mewing'-style pseudo-
orthotropics — findings that might warrant a professional get exactly one line:
'a clinician, not an app, is the right next step'.
"""
from __future__ import annotations

from .metrics import Finding


def recommend(findings: dict[str, Finding],
              profile_findings: dict[str, Finding] | None = None) -> list[dict]:
    recs: list[dict] = []
    profile_findings = profile_findings or {}

    def add(topic, text, because):
        recs.append({"topic": topic, "text": text, "because": because})

    fi = findings.get("facial_index")
    if fi:
        if fi.value > 1.35:
            add("Hair", "Favor styles that add width at the sides or a fringe over the forehead; "
                        "avoid stacking extra height on top — vertical volume lengthens a long face further.",
                f"facial index {fi.display_value} (long)")
            add("Beard", "If you grow facial hair, fuller at the sides / shorter at the chin balances a long face; "
                         "a long pointed goatee does the opposite.",
                f"facial index {fi.display_value} (long)")
        elif fi.value < 1.15:
            add("Hair", "Height on top and tighter sides elongate a rounder face.",
                f"facial index {fi.display_value} (round)")

    jc = findings.get("jaw_cheek")
    if jc and jc.value > 85:
        add("Hair", "A strong square jaw carries short sides well; softer, textured tops keep it from reading blocky.",
            f"jaw/cheek {jc.display_value}")

    for side in ("right", "left"):
        b = findings.get(f"brow_{side}")
        if b and b.value < -2:
            add("Brows", f"Your {side} brow slopes downward at the tail; a minimal clean-up of the underside "
                         "of the tail lifts the eye area without looking done.",
                f"{side} brow tilt {b.display_value}")

    sym = findings.get("symmetry")
    if sym and sym.value > 2.5:
        add("Photography", "Your asymmetry is above typical — most people's best photos favor one side. "
                           "Compare the two mirror composites, pick the side you prefer, and angle it toward the camera.",
            f"asymmetry {sym.display_value}")

    lips = findings.get("lips")
    if lips and lips.value < 1.0:
        add("Grooming", "An upper-lip-dominant lip pattern is uncommon; mustache styles that sit thin directly "
                        "on the lip line will emphasize it, fuller ones conceal it.",
            f"lip ratio {lips.display_value}")

    ll = profile_findings.get("eline_lower")
    if ll and ll.value > -1:
        add("Beard", "Your lips sit at/ahead of the nose-chin line, which usually reads as a softer "
                     "chin in profile; keeping some length at the chin (and a clean, defined neckline) "
                     "adds visual projection without any intervention.",
            f"E-line lower lip {ll.display_value}")

    mcv = profile_findings.get("mentocervical")
    if mcv and mcv.value > 95:
        add("Beard", "An open chin-neck transition flattens the jawline in photos; a beard neckline "
                     "set just above the natural crease sharpens it visually.",
            f"mentocervical angle {mcv.display_value}")

    nfr = profile_findings.get("nasofrontal")
    if nfr and nfr.value > 130:
        add("Hair", "A flatter brow-nose transition often photographs stronger with some fringe or "
                    "texture breaking the forehead line in profile shots.",
            f"nasofrontal angle {nfr.display_value}")

    add("Reality check",
        "Geometry is a minor input to how you come across. Skin condition, fitness, posture, grooming "
        "consistency and expression dominate every study of real-world impressions — and they are all trainable.",
        "khoshab2022")
    return recs
