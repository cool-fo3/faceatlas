"""Geometric facial metrics.

Every metric returns a Finding: measured value -> cited norm band -> plain-language
verdict -> confidence note. No composite "attractiveness score" exists anywhere in
faceatlas, by design: the literature does not support one (Khoshab 2022).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .landmarks import Face, L, SYM_PAIRS


@dataclass
class Finding:
    key: str
    name: str
    value: float
    unit: str                 # "", "%", "deg", "ratio"
    band: tuple | None        # (lo, hi) typical/reference band, or None = descriptive only
    band_label: str
    verdict: str
    citation: str             # citation key(s), resolved in report references
    confidence: str           # honest note about measurement reliability

    @property
    def display_value(self) -> str:
        if self.unit == "deg":
            return f"{self.value:+.1f}°"
        if self.unit == "%":
            return f"{self.value:.1f}%"
        if self.unit == "mm":
            return f"{self.value:+.1f} mm"
        return f"{self.value:.2f}"

    @property
    def in_band(self) -> bool | None:
        if self.band is None:
            return None
        return self.band[0] <= self.value <= self.band[1]


def _angle_deg(p_from: np.ndarray, p_to: np.ndarray) -> float:
    """Signed angle vs horizontal, positive = p_to is HIGHER in the image (y grows down)."""
    return math.degrees(math.atan2(p_from[1] - p_to[1], abs(p_to[0] - p_from[0]) or 1e-9))


def compute_all(face: Face) -> list[Finding]:
    f: list[Finding] = []
    fw = face.face_width

    # --- fWHR -------------------------------------------------------------
    upper_face_h = abs(face.p("lip_top")[1] - face.p("glabella")[1])
    fwhr = fw / upper_face_h if upper_face_h else float("nan")
    f.append(Finding(
        "fwhr", "Facial width-to-height ratio (fWHR)", round(fwhr, 2), "ratio",
        (1.7, 2.1), "typical adult range ≈ 1.7–2.1",
        "Broader, more compact midface" if fwhr > 2.1 else
        "Narrower, longer midface" if fwhr < 1.7 else "Within the typical range",
        "geniole2015",
        "Actual sex/behavior effects of fWHR are near-zero in meta-analysis; perception effects exist. "
        "Cheek width uses the face-oval landmark, a proxy for true zygion.",
    ))

    # --- Canthal tilt (per eye, after roll correction) --------------------
    tilt_r = _angle_deg(face.p("canthus_inner_r"), face.p("canthus_outer_r"))
    tilt_l = _angle_deg(face.p("canthus_inner_l"), face.p("canthus_outer_l"))
    for side, tilt in (("right", tilt_r), ("left", tilt_l)):
        f.append(Finding(
            f"canthal_{side}", f"Canthal tilt — {side} eye", round(tilt, 1), "deg",
            (0, 8), "population means ≈ +4° to +10°, varying strongly by ethnicity",
            "Positive (upward) tilt" if tilt > 0.5 else
            "Negative (downward) tilt" if tilt < -0.5 else "Neutral tilt",
            "bashour2007;rhee2012",
            "Head roll was normalized using the inter-canthal line, so absolute tilt is "
            "measured relative to your own eye axis; ±1–2° landmark noise is expected.",
        ))

    # --- Facial fifths ----------------------------------------------------
    xs = [face.p("cheek_r")[0], face.p("canthus_outer_r")[0], face.p("canthus_inner_r")[0],
          face.p("canthus_inner_l")[0], face.p("canthus_outer_l")[0], face.p("cheek_l")[0]]
    fifths = np.diff(xs)
    if fw and np.all(fifths > 0):
        spread = float(np.std(fifths / fw * 100))
        f.append(Finding(
            "fifths", "Facial fifths evenness", round(spread, 1), "%",
            (0, 2.5), "σ of the five segments, % of face width (0 = perfectly even)",
            "Fifths are close to even" if spread <= 2.5 else "Fifths deviate from the neoclassical canon",
            "farkas1985;khoshab2022",
            "The 'equal fifths' canon holds in a minority of real faces (Farkas); deviation is the norm, not a flaw.",
        ))

    # --- Pallett ratios (empirical optima, not φ) -------------------------
    eye_spacing = face.d("iris_r", "iris_l") / fw * 100 if fw else float("nan")
    f.append(Finding(
        "eye_spacing", "Eye spacing (pupil distance / face width)", round(eye_spacing, 1), "%",
        (43, 49), "empirical optimum ≈ 46%",
        "Close to the empirically preferred spacing" if 43 <= eye_spacing <= 49 else
        "Wider-set than the empirical optimum" if eye_spacing > 49 else "Closer-set than the empirical optimum",
        "pallett2010",
        "Pallett et al. found preferences peak near population averages — this is a preference statistic, not a rule.",
    ))
    stomion_y = (face.p("lip_up_in")[1] + face.p("lip_low_in")[1]) / 2
    iris_y = (face.p("iris_r")[1] + face.p("iris_l")[1]) / 2
    fl = face.face_length
    eye_mouth = abs(stomion_y - iris_y) / fl * 100 if fl else float("nan")
    f.append(Finding(
        "eye_mouth", "Eye-to-mouth distance / face length", round(eye_mouth, 1), "%",
        (33, 39), "empirical optimum ≈ 36%",
        "Near the empirical optimum" if 33 <= eye_mouth <= 39 else "Outside the empirical optimum band",
        "pallett2010",
        "Face length is measured to the mesh's forehead top, not the true hairline — treat as approximate.",
    ))

    # --- Vertical proportions --------------------------------------------
    mid = abs(face.p("subnasale")[1] - face.p("glabella")[1])
    low = abs(face.p("menton")[1] - face.p("subnasale")[1])
    if low:
        ratio = mid / low
        f.append(Finding(
            "mid_lower", "Midface : lower-face ratio", round(ratio, 2), "ratio",
            (0.9, 1.1), "neoclassical canon ≈ 1.0 (equal thirds)",
            "Balanced midface vs lower face" if 0.9 <= ratio <= 1.1 else
            "Longer lower face than midface" if ratio < 0.9 else "Longer midface than lower face",
            "farkas1985;khoshab2022",
            "The upper third (hairline) cannot be measured by FaceMesh, so only the mid:lower comparison is reported. "
            "The equal-thirds canon itself fails in most measured faces.",
        ))
    sub_sto = abs(stomion_y - face.p("subnasale")[1])
    sto_men = abs(face.p("menton")[1] - stomion_y)
    if sto_men:
        ulr = sub_sto / sto_men
        f.append(Finding(
            "lower_thirds", "Lower face: upper-third : lower-two-thirds", round(ulr, 2), "ratio",
            (0.45, 0.6), "orthodontic reference ≈ 0.5 (1:2)",
            "Classic 1:2 lower-face division" if 0.45 <= ulr <= 0.6 else
            "Short chin section relative to philtrum" if ulr > 0.6 else "Long chin section relative to philtrum",
            "naini2011",
            "Landmark-based, ±1mm-scale noise; clinical measurement uses palpated bone points.",
        ))

    # --- Nose / mouth relations ------------------------------------------
    nose_w = face.d("ala_r", "ala_l")
    icd = face.d("canthus_inner_r", "canthus_inner_l")
    if icd:
        nr = nose_w / icd
        f.append(Finding(
            "nose_icd", "Nose width vs intercanthal distance", round(nr, 2), "ratio",
            (0.9, 1.15), "neoclassical canon ≈ 1.0, ethnicity-dependent",
            "Nose width ≈ intercanthal width (canonical)" if 0.9 <= nr <= 1.15 else
            "Nose wider than the intercanthal canon" if nr > 1.15 else "Nose narrower than the intercanthal canon",
            "farkas1985;wen2015",
            "Alar-base norms vary widely between ethnic groups (Wen 2015) — a single canon is not a target.",
        ))
    if nose_w:
        mn = face.d("mouth_r", "mouth_l") / nose_w
        f.append(Finding(
            "mouth_nose", "Mouth width vs nose width", round(mn, 2), "ratio",
            (1.4, 1.7), "aesthetic reference ≈ 1.5–1.6",
            "Proportionate mouth-to-nose width" if 1.4 <= mn <= 1.7 else
            "Wide mouth relative to nose" if mn > 1.7 else "Narrow mouth relative to nose",
            "naini2011",
            "Both widths from soft-tissue landmarks; smiling or lip tension shifts this noticeably.",
        ))

    # --- Lips -------------------------------------------------------------
    up_h = face.d("lip_top", "lip_up_in")
    low_h = face.d("lip_low_in", "lip_bot")
    if up_h:
        lr = low_h / up_h
        f.append(Finding(
            "lips", "Lower : upper lip fullness", round(lr, 2), "ratio",
            (1.2, 2.2), "commonly cited ideal ≈ 1.6 (lower fuller)",
            "Lower lip fuller — the typical pattern" if 1.2 <= lr <= 2.2 else
            "Distinctly fuller lower lip" if lr > 2.2 else "Upper lip fuller than lower — uncommon pattern",
            "naini2011",
            "Vermilion height depends on expression and lighting shadow; treat ±20% as noise.",
        ))

    # --- Jaw / face shape -------------------------------------------------
    bigonial = face.d("gonion_r", "gonion_l")
    if fw:
        jr = bigonial / fw * 100
        f.append(Finding(
            "jaw_cheek", "Jaw width vs cheekbone width", round(jr, 1), "%",
            (70, 80), "reference ≈ 70–75% (tapered); >85% reads square/strong",
            "Tapered jaw-to-cheek transition" if jr <= 80 else
            "Square, strong jaw relative to cheekbones",
            "naini2011",
            "Gonion is approximated from the face-oval mesh — soft-tissue only, no bone truth.",
        ))
        fi = face.face_length / fw
        f.append(Finding(
            "facial_index", "Face length : width (facial index)", round(fi, 2), "ratio",
            None, "descriptive only — defines face shape, has no ideal",
            "Long face shape" if fi > 1.35 else "Round/short face shape" if fi < 1.15 else "Oval/average face shape",
            "farkas1994",
            "Length is measured to the mesh forehead top, not the hairline; the class boundary is fuzzy.",
        ))

    # --- Symmetry ----------------------------------------------------------
    mx = face.midline_x
    devs = []
    for r_idx, l_idx in SYM_PAIRS:
        pr, pl = face.points[r_idx], face.points[l_idx]
        mirrored_r_x = 2 * mx - pr[0]
        devs.append(math.hypot(mirrored_r_x - pl[0], pr[1] - pl[1]))
    sym = float(np.mean(devs)) / fw * 100 if fw else float("nan")
    f.append(Finding(
        "symmetry", "Bilateral asymmetry (mean, % of face width)", round(sym, 2), "%",
        (0, 2.5), "typical faces measure ≈ 1–3%; perfect symmetry does not occur in nature",
        "Within the normal asymmetry range" if sym <= 2.5 else "More asymmetry than typical — see the mirror composites",
        "rhodes1999",
        "2D photo asymmetry mixes true facial asymmetry with head pose and lens distortion; "
        "the mirror composites visualize what the number cannot separate.",
    ))
    chin_dev = (face.p("menton")[0] - mx) / fw * 100 if fw else float("nan")
    f.append(Finding(
        "chin_dev", "Chin deviation from facial midline", round(chin_dev, 2), "%",
        (-1.5, 1.5), "typical range ≈ ±1.5% of face width",
        "Chin centered on the midline" if abs(chin_dev) <= 1.5 else
        f"Chin deviates to your {'left' if chin_dev > 0 else 'right'}",
        "rhodes1999",
        "Sensitive to residual head yaw — check the quality flags before reading much into this.",
    ))

    # --- Brows -------------------------------------------------------------
    for side in ("right", "left"):
        tilt = _angle_deg(face.p(f"brow_inner_{side[0]}"), face.p(f"brow_outer_{side[0]}"))
        f.append(Finding(
            f"brow_{side}", f"Brow tilt — {side}", round(tilt, 1), "deg",
            (0, 20), "outer brow typically sits above the inner brow",
            "Upward-slanting brow" if tilt > 2 else "Flat brow" if tilt >= -2 else "Downward-slanting brow",
            "naini2011",
            "Brow position is grooming-dependent — this measures the current state, not anatomy.",
        ))

    return f
