"""Wen 2015 ethnicity/race-specific facial norms — transcribed reference data.

Source: Wen YF, Wong HM, Lin R, Yin G, McGrath C (2015). "Inter-Ethnic/Racial
Facial Variations: A Systematic Review and Bayesian Meta-Analysis of
Photogrammetric Studies." PLoS ONE 10(8):e0134525. CC-BY.

Tables 2 (males) and 3 (females), transcribed verbatim from the publisher's
printable PDF. Values are Bayesian posterior means with 95% CREDIBLE intervals
(CrI, not frequentist CIs). `None` = the paper printed ".." meaning
"no data available for meta-analysis" — never a guess or an interpolation.

Why this source fits faceatlas: the pooled studies are PHOTOGRAMMETRIC — norms
measured on 2D photographs, the same modality faceatlas works in, rather than
cephalometric radiographs.

The paper's own caution travels with the data (Discussion): ethnic/racial
categorization is a "cruder surrogate factor" used only until genetic and
environmental determinants of facial form are identified — and for the nose
specifically, "the present study failed to identify such differences".

Row tuple layout: (mean, cri_low, cri_high, n_studies, n_subjects)
"""
from __future__ import annotations

CITATION = "wen2015"
GROUPS = ("African", "Asian", "Caucasian")
SEXES = ("male", "female")

# fmt: off
WEN2015: dict[str, dict[str, dict[str, tuple | None]]] = {
    "male": {
        "Nasofrontal angle": {
            "African":   (129.7, 126.5, 133.1, 11, 1043),
            "Asian":     (133.7, 128.8, 138.8, 4, 202),
            "Caucasian": (137.9, 133.6, 142.0, 7, 360)},
        "Nasal tip angle": {
            "African":   (78.8, 70.6, 87.3, 1, 54),
            "Asian":     (79.7, 72.9, 86.6, 2, 116),
            "Caucasian": (75.7, 70.1, 81.8, 3, 191)},
        "Nasolabial angle": {
            "African":   (87.5, 76.6, 98.5, 2, 163),
            "Asian":     (94.7, 88.5, 100.6, 6, 280),
            "Caucasian": (100.1, 94.0, 105.8, 7, 360)},
        "Nasofacial angle": {
            "African":   (39.2, 36.8, 41.4, 7, 600),
            "Asian":     (31.9, 26.4, 38.3, 1, 75),
            "Caucasian": (36.7, 33.0, 40.5, 2, 97)},
        "Nasomental angle": {
            "African":   (124.1, 119.9, 128.6, 6, 430),
            "Asian":     (132.4, 123.7, 142.0, 1, 75),
            "Caucasian": (129.4, 124.9, 133.9, 5, 247)},
        "Labiomental angle": {
            "African":   (130.2, 122.0, 138.4, 1, 54),
            "Asian":     (134.8, 128.8, 140.4, 3, 185),
            "Caucasian": (128.6, 124.3, 133.3, 5, 290)},
        "Angle of facial convexity": {
            "African":   (168.5, 161.9, 175.3, 1, 54),
            "Asian":     (168.3, 161.5, 175.4, 1, 60),
            "Caucasian": (167.8, 164.1, 171.4, 6, 340)},
        "Angle of total facial convexity": {
            "African":   (145.4, 139.6, 150.3, 1, 54),
            "Asian":     (144.8, 139.3, 149.9, 1, 60),
            "Caucasian": (141.5, 138.2, 145.4, 3, 191)},
        "Mentocervical angle": {
            "African":   (89.2, 84.1, 94.6, 9, 774),
            "Asian":     (97.4, 85.7, 111.6, 1, 60),
            "Caucasian": (94.3, 86.4, 102.8, 3, 191)},
        "Angle of the medium facial third": {
            "African": None, "Asian": None, "Caucasian": None},
        "Angle of the inferior facial third": {
            "African": None, "Asian": None, "Caucasian": None},
        "Width of the face": {
            "African":   (138.1, 113.0, 162.6, 1, 109),
            "Asian":     (140.9, 118.7, 160.9, 2, 293),
            "Caucasian": (130.7, 105.0, 157.1, 1, 149)},
        "Width of the mandible": {
            "African": None, "Asian": None, "Caucasian": None},
        "Width of the nose": {
            "African":   (37.9, 31.5, 44.2, 2, 269),
            "Asian":     (38.5, 31.2, 46.6, 1, 75),
            "Caucasian": (37.9, 32.3, 43.5, 2, 169)},
        "Width of the mouth": {
            "African":   (51.3, 37.8, 64.4, 1, 109),
            "Asian":     (48.4, 37.6, 59.3, 2, 836),
            "Caucasian": (48.2, 35.0, 61.7, 1, 149)},
        "Height of forehead I": {
            "African":   (58.0, 45.1, 71.8, 1, 109),
            "Asian":     (57.6, 45.1, 70.9, 1, 75),
            "Caucasian": (55.1, 46.8, 63.6, 4, 271)},
        "Height of forehead II": {
            "African": None, "Asian": None, "Caucasian": None},
        "Physiognomical height of the face": {
            "African":   None,
            "Asian":     (189.2, 161.9, 215.9, 2, 293),
            "Caucasian": (187.3, 154.8, 220.0, 1, 149)},
        "Height of the upper face": {
            "African": None, "Asian": None, "Caucasian": None},
        "Height of the lower face": {
            "African":   (72.2, 64.4, 80.0, 1, 109),
            "Asian":     (67.4, 59.7, 75.1, 1, 75),
            "Caucasian": (69.4, 64.6, 73.9, 4, 271)},
        "Midface height": {
            "African":   (62.9, 51.9, 73.7, 1, 109),
            "Asian":     (60.3, 48.6, 71.1, 1, 75),
            "Caucasian": (65.5, 58.5, 72.1, 4, 271)},
        "Height of the nose": {
            "African":   (47.9, 39.0, 57.1, 2, 269),
            "Asian":     (57.7, 45.4, 70.2, 1, 75),
            "Caucasian": (51.1, 44.5, 57.6, 4, 271)},
        "Length of the nasal bridge": {
            "African": None, "Asian": None, "Caucasian": None},
        "Nasal tip protrusion": {
            "African":   (14.2, 7.7, 20.7, 2, 269),
            "Asian":     None,
            "Caucasian": (12.6, 7.0, 18.1, 2, 102)},
        "Height of the upper lip": {
            "African":   None,
            "Asian":     (21.9, 13.9, 29.8, 1, 75),
            "Caucasian": (21.6, 16.9, 26.3, 4, 271)},
        "Height of the lower lip": {
            "African": None, "Asian": None, "Caucasian": None},
        "Vermilion height of the upper lip": {
            "African": None, "Asian": None, "Caucasian": None},
        "Vermilion height of the lower lip": {
            "African": None, "Asian": None, "Caucasian": None},
        "Height of the mandible": {
            "African":   None,
            "Asian":     (44.8, 33.2, 59.1, 1, 75),
            "Caucasian": (47.4, 36.4, 57.6, 2, 201)},
    },
    "female": {
        "Nasofrontal angle": {
            "African":   (132.2, 126.2, 138.4, 9, 705),
            "Asian":     (139.3, 132.7, 145.9, 6, 436),
            "Caucasian": (140.6, 134.6, 146.8, 8, 628)},
        "Nasal tip angle": {
            "African":   (79.4, 70.7, 88.5, 1, 123),
            "Asian":     (81.4, 74.1, 88.7, 2, 159),
            "Caucasian": (77.6, 71.3, 84.3, 3, 334)},
        "Nasolabial angle": {
            "African":   (85.9, 69.5, 101.0, 1, 123),
            "Asian":     (94.2, 88.8, 99.8, 9, 619),
            "Caucasian": (103.3, 96.9, 109.3, 8, 628)},
        "Nasofacial angle": {
            "African":   (36.8, 34.5, 39.0, 7, 497),
            "Asian":     (31.5, 25.8, 37.2, 1, 75),
            "Caucasian": (35.0, 31.2, 38.7, 2, 114)},
        "Nasomental angle": {
            "African":   (126.2, 122.1, 130.4, 5, 310),
            "Asian":     (133.3, 125.6, 141.8, 1, 75),
            "Caucasian": (129.5, 125.6, 133.4, 5, 264)},
        "Labiomental angle": {
            "African":   (129.0, 120.1, 136.3, 1, 123),
            "Asian":     (133.4, 128.3, 138.5, 3, 223),
            "Caucasian": (132.0, 127.9, 136.2, 5, 456)},
        "Angle of facial convexity": {
            "African":   (170.8, 167.8, 173.6, 1, 123),
            "Asian":     (170.2, 167.5, 172.9, 1, 96),
            "Caucasian": (168.2, 166.9, 169.6, 6, 506)},
        "Angle of total facial convexity": {
            "African":   (147.4, 137.6, 155.9, 1, 123),
            "Asian":     (147.3, 137.2, 156.0, 1, 96),
            "Caucasian": (141.0, 135.3, 148.1, 3, 334)},
        "Mentocervical angle": {
            "African":   (88.9, 85.9, 92.0, 8, 620),
            "Asian":     (94.2, 87.3, 102.6, 1, 96),
            "Caucasian": (91.1, 86.7, 95.6, 3, 334)},
        "Angle of the medium facial third": {
            "African": None, "Asian": None, "Caucasian": None},
        "Angle of the inferior facial third": {
            "African": None, "Asian": None, "Caucasian": None},
        "Width of the face": {
            "African":   (134.2, 123.0, 145.1, 1, 108),
            "Asian":     (137.9, 130.3, 144.1, 4, 588),
            "Caucasian": (123.3, 114.7, 134.6, 2, 383)},
        "Width of the mandible": {
            "African":   None,
            "Asian":     (113.7, 77.7, 148.8, 1, 75),
            "Caucasian": (105.5, 76.8, 136.1, 2, 383)},
        "Width of the nose": {
            "African":   (34.6, 30.7, 38.1, 2, 193),
            "Asian":     (35.8, 32.8, 39.2, 3, 267),
            "Caucasian": (35.1, 32.5, 37.6, 4, 510)},
        "Width of the mouth": {
            "African":   (49.6, 43.5, 56.9, 1, 108),
            "Asian":     (46.9, 42.9, 50.7, 4, 788),
            "Caucasian": (48.0, 43.8, 52.3, 3, 490)},
        "Height of forehead I": {
            "African":   (55.0, 46.8, 63.9, 1, 108),
            "Asian":     (56.2, 50.4, 62.5, 3, 267),
            "Caucasian": (52.8, 48.3, 57.5, 6, 730)},
        "Height of forehead II": {
            "African":   (68.7, 62.7, 74.3, 1, 108),
            "Asian":     (72.8, 64.6, 77.8, 1, 72),
            "Caucasian": (64.1, 60.7, 69.3, 3, 490)},
        "Physiognomical height of the face": {
            "African":   None,
            "Asian":     (183.2, 173.8, 191.1, 3, 516),
            "Caucasian": (171.7, 163.6, 181.2, 3, 483)},
        "Height of the upper face": {
            "African": None, "Asian": None, "Caucasian": None},
        "Height of the lower face": {
            "African":   (65.5, 59.9, 72.1, 1, 108),
            "Asian":     (64.6, 60.2, 69.4, 2, 147),
            "Caucasian": (63.0, 60.0, 66.2, 6, 730)},
        "Midface height": {
            "African":   (62.8, 54.8, 70.2, 1, 108),
            "Asian":     (63.1, 57.6, 68.4, 3, 267),
            "Caucasian": (63.7, 59.5, 67.8, 6, 730)},
        "Height of the nose": {
            "African":   (44.9, 38.4, 51.0, 2, 193),
            "Asian":     (50.7, 45.7, 55.9, 3, 267),
            "Caucasian": (48.5, 45.1, 52.0, 7, 830)},
        "Length of the nasal bridge": {
            "African":   None,
            "Asian":     (43.1, 32.4, 54.4, 1, 72),
            "Caucasian": (42.2, 34.7, 49.7, 2, 209)},
        "Nasal tip protrusion": {
            "African":   (13.1, 4.4, 20.2, 1, 85),
            "Asian":     (16.7, 10.9, 22.9, 2, 192),
            "Caucasian": (15.3, 11.1, 19.5, 4, 429)},
        "Height of the upper lip": {
            "African":   None,
            "Asian":     (20.9, 19.1, 22.7, 2, 195),
            "Caucasian": (19.7, 18.7, 20.6, 8, 830)},
        "Height of the lower lip": {
            "African": None, "Asian": None, "Caucasian": None},
        "Vermilion height of the upper lip": {
            "African": None, "Asian": None, "Caucasian": None},
        "Vermilion height of the lower lip": {
            "African": None, "Asian": None, "Caucasian": None},
        "Height of the mandible": {
            "African":   None,
            "Asian":     (40.4, 33.0, 48.1, 2, 195),
            "Caucasian": (42.2, 34.7, 49.1, 2, 339)},
    },
}
# fmt: on

# faceatlas metric key -> the paper's own measurement label. Only metrics where
# faceatlas measures the SAME quantity the paper measured are mapped; nothing is
# derived by dividing or combining independent posterior intervals.
METRIC_TO_WEN = {
    "nasofrontal": "Nasofrontal angle",
    "nasolabial": "Nasolabial angle",
    "nasofacial": "Nasofacial angle",
    "mentocervical": "Mentocervical angle",
    "nasomental": "Nasomental angle",
    "facial_convexity": "Angle of facial convexity",
    "total_facial_convexity": "Angle of total facial convexity",
    "nose_height_mm": "Height of the nose",
    "nasal_protrusion_mm": "Nasal tip protrusion",
}


def lookup(metric_key: str, group: str | None, sex: str | None) -> dict | None:
    """Reference band for a faceatlas metric from Wen 2015, or None if unavailable.

    group=None -> the span across all three groups (an honest "no group declared"
    default). sex=None -> the union of the male and female intervals.
    Returns {"band": (lo, hi), "label": str, "basis": str} or None.
    """
    wen_name = METRIC_TO_WEN.get(metric_key)
    if wen_name is None:
        return None
    sexes = [sex] if sex in SEXES else list(SEXES)
    groups = [group] if group in GROUPS else list(GROUPS)

    rows = []
    for s in sexes:
        for g in groups:
            cell = WEN2015[s].get(wen_name, {}).get(g)
            if cell:
                rows.append((s, g, cell))
    if not rows:
        return None

    lo = min(c[1] for _, _, c in rows)
    hi = max(c[2] for _, _, c in rows)
    n_subjects = sum(c[4] or 0 for _, _, c in rows)

    if group in GROUPS and sex in SEXES:
        mean = rows[0][2][0]
        label = (f"Wen 2015 {group} {sex} norm: mean {mean}, 95% credible interval "
                 f"{lo}–{hi} (n={n_subjects} subjects)")
        basis = f"{group}/{sex}"
    elif group in GROUPS:
        label = (f"Wen 2015 {group} norm (both sexes): {lo}–{hi}, spanning the male and "
                 f"female credible intervals (n={n_subjects})")
        basis = f"{group}/both sexes"
    else:
        label = (f"Wen 2015 measured population range: {lo}–{hi}, spanning the African, "
                 f"Asian and Caucasian credible intervals (n={n_subjects})")
        basis = "all groups"
    return {"band": (lo, hi), "label": label, "basis": basis, "wen_name": wen_name}


def coverage(group: str | None, sex: str | None) -> list[str]:
    """Which faceatlas metric keys have a Wen band under this selection."""
    return [k for k in METRIC_TO_WEN if lookup(k, group, sex)]
