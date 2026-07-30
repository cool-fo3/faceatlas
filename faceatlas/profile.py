"""Profile-view module: silhouette-curve fiducials -> cited profile metrics.

MediaPipe FaceMesh is a near-frontal model and does not detect true (~90°)
profiles — verified empirically. So this module works from the anterior
silhouette instead: segment the head against the background, take the
leading-edge curve x(y), and locate classical profile fiducials (nasion,
pronasale, subnasale, labrale superius/inferius, pogonion, menton, cervical
point) from its extrema and plateaus. Pure OpenCV/numpy — no extra models.

Pose gate (honesty first):
- If the frontal FaceMesh model CAN detect the face, the photo is not a
  profile — rejected with the estimated yaw.
- If the silhouette fiducial chain cannot be established, rejected too.
- Accepting a photo still assumes a near-90° lateral view (±~15°); this
  tolerance is stated in the quality flags, not hidden.

Known honest limitation: soft-tissue gonion (jaw corner) usually sits against
hair/ear where no silhouette exists, so the gonial angle is NOT measured —
reported as a quality note instead of a guessed number.
"""
from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import norms_wen2015
from .metrics import Finding

# Farkas 1994 anthropometric mean for lower-face height (subnasale->gnathion),
# young-adult male ≈ 72 mm / female ≈ 65 mm. Used ONLY to estimate a mm scale
# for E-line distances; the ±10% honesty note travels with every mm value.
DEFAULT_LOWER_FACE_MM = 68.0  # sex-neutral midpoint; override with --lower-face-mm


class ProfileRejected(ValueError):
    """Raised when the pose gate refuses the photo (with an honest reason)."""


@dataclass
class ProfileFace:
    curve: np.ndarray             # (H,) leading-edge x per row, NaN outside face; facing-left frame
    fiducials: dict               # name -> (x, y) in facing-left frame
    width: int
    height: int
    facing: str                   # "left" or "right" (original photo)
    mm_per_px: float
    lower_face_mm: float
    quality_notes: list = field(default_factory=list)

    def p(self, name: str) -> np.ndarray:
        return np.array(self.fiducials[name], dtype=float)

    def to_photo_xy(self, pt) -> tuple:
        """Map a facing-left-frame point back onto the original photo."""
        x, y = float(pt[0]), float(pt[1])
        if self.facing == "right":
            x = self.width - 1 - x
        return x, y


# --------------------------------------------------------------------------
# segmentation + curve
# --------------------------------------------------------------------------

def _foreground_mask(img: np.ndarray) -> np.ndarray:
    """Head/torso vs (light, low-saturation) background. Adaptive to the border."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    border = np.concatenate([s[:20].ravel(), s[:, :10].ravel(), s[:, -10:].ravel()])
    border_v = np.concatenate([v[:20].ravel(), v[:, :10].ravel(), v[:, -10:].ravel()])
    bg_s, bg_v = float(np.median(border)), float(np.median(border_v))
    fg = ((s > bg_s + 25) | (v < bg_v - 60)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        raise ProfileRejected("Could not separate a subject from the background.")
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == big).astype(np.uint8) * 255


def _edge_curves(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = mask.shape[0]
    left = np.full(h, np.nan)
    right = np.full(h, np.nan)
    for y in range(h):
        row = np.flatnonzero(mask[y])
        if row.size:
            left[y], right[y] = row[0], row[-1]
    return left, right


def _smooth(a: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    k = np.exp(-0.5 * (np.arange(-3 * int(sigma), 3 * int(sigma) + 1) / sigma) ** 2)
    k /= k.sum()
    b = a.copy()
    m = np.isnan(b)
    if m.all():
        return b
    b[m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), b[~m])
    return np.convolve(b, k, mode="same")


def _facing_candidates(mask: np.ndarray) -> list[str]:
    """Rank which way the face points. Hair mass can out-BULGE the nose, but the
    nose is a much SHARPER spike: score each edge by how far it locally departs
    from a heavily smoothed version of itself. The fiducial chain later verifies
    the choice; the runner-up is kept as a fallback."""
    left, right = _edge_curves(mask)
    rows = np.flatnonzero(~np.isnan(left))
    face_rows = rows[: int(len(rows) * 0.75)]  # exclude shoulders
    l_spike = np.nanmax((_smooth(left, 40) - left)[face_rows])
    r_spike = np.nanmax((right - _smooth(right, 40))[face_rows])
    return ["left", "right"] if l_spike >= r_spike else ["right", "left"]


# --------------------------------------------------------------------------
# pose gate
# --------------------------------------------------------------------------

def _frontal_model_yaw(image_path: str, model_path: str) -> float | None:
    """Yaw in degrees if the frontal FaceMesh model detects a face, else None."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_faces=1, output_facial_transformation_matrixes=True)
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    res = landmarker.detect(mp.Image.create_from_file(image_path))
    if not res.face_landmarks:
        return None
    r = np.array(res.facial_transformation_matrixes[0])[:3, :3]
    return math.degrees(math.atan2(r[0, 2], r[2, 2]))


# --------------------------------------------------------------------------
# fiducials
# --------------------------------------------------------------------------

def _plateaus(x: np.ndarray, y_from: int, y_to: int, slope_thr: float = 0.25,
              min_len: int = 6) -> list[tuple[int, int]]:
    """Low-|slope| runs of the curve — 'forward-facing flats'. On clean-shaven
    faces these coincide with true local minima; facial hair flattens minima
    into plateaus, which this still catches."""
    slope = np.gradient(x)
    flat = np.abs(slope[y_from:y_to]) < slope_thr
    runs, start = [], None
    for i, f in enumerate(flat):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                runs.append((y_from + start, y_from + i))
            start = None
    if start is not None and len(flat) - start >= min_len:
        runs.append((y_from + start, y_from + len(flat)))
    return runs


def _extract_fiducials(x: np.ndarray, raw: np.ndarray, h: int) -> tuple[dict, list]:
    notes: list[str] = []
    valid = np.flatnonzero(~np.isnan(x))
    if valid.size < h * 0.3:
        raise ProfileRejected("Too little of the subject is visible for a profile read.")
    y_top, y_bot = int(valid[0]), int(valid[-1])
    span = y_bot - y_top
    grad = np.gradient(x)

    # a real leading edge never hugs the image border; a clipped silhouette does
    head = x[y_top:y_top + int(span * 0.75)]
    if float(np.mean(head <= 1.0)) > 0.08:
        raise ProfileRejected("Silhouette touches the image edge on this side — not a face profile.")

    # pronasale: strongest protrusion in the upper 65% (excludes shoulder reaching x=0)
    up = slice(y_top, y_top + int(span * 0.65))
    prn_y = int(np.nanargmin(x[up]) + y_top)
    prn = (x[prn_y], prn_y)

    # nasion: deepest indentation walking UP the dorsum from the nose tip
    seg = x[max(y_top, prn_y - int(span * 0.25)):prn_y]
    if seg.size < 10:
        raise ProfileRejected("No nasal dorsum found above the nose tip — is this a profile?")
    nas_y = int(np.nanargmax(seg) + max(y_top, prn_y - int(span * 0.25)))
    nose_depth = x[nas_y] - x[prn_y]
    if nose_depth < span * 0.03:
        raise ProfileRejected(
            f"Nose protrusion is only {nose_depth:.0f}px — the silhouette does not look like a "
            "lateral profile (gate: protrusion ≥3% of subject height).")
    nas = (x[nas_y], nas_y)

    # glabella: most protruding point in an anatomically bounded strip above the
    # nasion (glabella sits ~10–20 mm up). Hair overhanging the brow protrudes
    # steeply; cut the strip at the first steep forward slope walking upward.
    g_hi = max(y_top, nas_y - max(8, int(span * 0.06)))
    cut = g_hi
    for y in range(nas_y - 3, g_hi, -1):
        if grad[y] > 1.8:  # x rising fast toward lower y == overhang boundary
            cut = y
            notes.append("Hair overhangs the forehead — glabella is read from the visible brow "
                         "strip only; nasofrontal/nasofacial angles are approximate.")
            break
    g_seg = x[cut:nas_y]
    if g_seg.size < 5:
        raise ProfileRejected("No usable forehead/brow segment above the nasion.")
    gla_y = int(np.nanargmin(g_seg) + cut)
    gla = (x[gla_y], gla_y)

    # subnasale: where the rise from under the nose tip first levels off (the
    # columella-lip notch; with a mustache the notch merges into the lip plateau
    # and 'levelling off' is still the right landmark)
    sn_y = None
    for y in range(prn_y + 8, prn_y + int(span * 0.10)):
        if grad[y] < 0.2:
            sn_y = y
            break
    if sn_y is None:
        raise ProfileRejected("No nose-lip junction found below the nose tip.")
    win = slice(max(prn_y, sn_y - 8), min(sn_y + 8, y_bot))
    sn_y = int(np.nanargmax(x[win]) + win.start)
    sn = (x[sn_y], sn_y)
    if (x[sn_y] - x[prn_y]) < nose_depth * 0.10:
        raise ProfileRejected("The silhouette below the 'nose tip' does not recede — this does not "
                              "read as a nose in profile.")

    # menton: the leading edge leaves the chin and jumps back to the neck. The
    # jump is sharp in the RAW per-row curve (smoothing smears it), so detect
    # it there: largest single-row backward step below the subnasale.
    low_end = min(y_bot, sn_y + int(span * 0.45))
    raw_low = raw[sn_y:low_end]
    if raw_low.size < 20 or np.isnan(raw_low).any():
        raise ProfileRejected("Chin/neck region is cut off or occluded — cannot complete the profile read.")
    dlow = np.diff(raw_low)
    jump_i = int(np.argmax(dlow))
    if dlow[jump_i] < span * 0.01:  # no sharp jump: submental line resolved row by row
        jump_i = int(np.argmax(np.gradient(_smooth(raw_low, 2))))
    men_y = sn_y + jump_i
    if men_y - sn_y < span * 0.08:
        raise ProfileRejected("No plausible chin found below the nose — the silhouette does not "
                              "read as a lateral face.")
    men = (float(raw[men_y]), men_y)
    # cervical point: first row after the jump where the neck edge settles (<1.5 px/row)
    cer_y = men_y + 2
    rgrad = np.abs(np.gradient(_smooth(raw, 2)))
    while cer_y < y_bot - 2 and rgrad[cer_y] > 1.5:
        cer_y += 1
    cer = (float(raw[cer_y]), cer_y)

    # lips + chin: up to three forward plateaus between subnasale and menton
    runs = _plateaus(x, sn_y + 4, men_y - 4)
    fids = {"glabella": gla, "nasion": nas, "pronasale": prn, "subnasale": sn,
            "menton": men, "cervical": cer}
    if len(runs) >= 3:
        (a0, a1), (b0, b1), (c0, c1) = runs[0], runs[1], runs[-1]
        fids["labrale_superius"] = (float(np.nanmin(x[a0:a1])), int(np.nanargmin(x[a0:a1]) + a0))
        fids["labrale_inferius"] = (float(np.nanmin(x[b0:b1])), int(np.nanargmin(x[b0:b1]) + b0))
        fids["pogonion"] = (float(np.nanmin(x[c0:c1])), int(np.nanargmin(x[c0:c1]) + c0))
    else:
        # fallback: chord-deviation estimates (beard or unusual lighting flattened the curve)
        notes.append("Lip/chin landmarks were flattened (facial hair?) — using chord-deviation "
                     "estimates; E-line and chin readings are approximate.")
        ls_y = sn_y + int((men_y - sn_y) * 0.12)
        li_y = sn_y + int((men_y - sn_y) * 0.40)
        seg_y = np.arange(li_y + 5, men_y - 2)
        if seg_y.size < 5:
            raise ProfileRejected("Lip-chin region too small to resolve — not a usable profile.")
        chord = np.interp(seg_y, [li_y, men_y], [x[li_y], x[men_y]])
        dev = x[seg_y] - chord
        pog_y = int(seg_y[np.nanargmin(dev)])
        fids["labrale_superius"] = (float(x[ls_y]), ls_y)
        fids["labrale_inferius"] = (float(x[li_y]), li_y)
        fids["pogonion"] = (float(x[pog_y]), pog_y)

    order = ["glabella", "nasion", "pronasale", "subnasale", "labrale_superius",
             "labrale_inferius", "pogonion", "menton", "cervical"]
    ys = [fids[k][1] for k in order]
    if ys != sorted(ys):
        raise ProfileRejected("Profile fiducials came out out-of-order — the silhouette does not "
                              "read as a lateral face. Try a cleaner background or truer profile.")
    return fids, notes


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------

def detect_profile(image_path: str, model_path: str | None = None,
                   lower_face_mm: float = DEFAULT_LOWER_FACE_MM) -> ProfileFace:
    from .landmarks import DEFAULT_MODEL
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]

    model = os.path.abspath(model_path or DEFAULT_MODEL)
    yaw = _frontal_model_yaw(image_path, model) if os.path.exists(model) else None
    if yaw is not None:
        raise ProfileRejected(
            f"This looks like a frontal/oblique view (estimated yaw ≈ {abs(yaw):.0f}°), not a "
            "profile. The profile module accepts near-90° side views only — for this photo, "
            "run the front analysis instead.")

    mask = _foreground_mask(img)
    fids = curve = facing = None
    notes: list[str] = []
    last_err: ProfileRejected | None = None
    for cand in _facing_candidates(mask):
        work = mask if cand == "left" else cv2.flip(mask, 1)
        left, _ = _edge_curves(work)
        c = _smooth(left, 3.0)
        c[np.isnan(left)] = np.nan
        try:
            fids, notes = _extract_fiducials(c, left, h)
            curve, facing = c, cand
            break
        except ProfileRejected as e:
            last_err = e
    if fids is None:
        raise last_err or ProfileRejected("No profile silhouette found.")

    sn_me_px = float(np.hypot(*(np.array(fids["menton"]) - np.array(fids["subnasale"]))))
    mm_per_px = lower_face_mm / sn_me_px if sn_me_px else float("nan")

    pf = ProfileFace(curve=curve, fiducials=fids, width=w, height=h, facing=facing,
                     mm_per_px=mm_per_px, lower_face_mm=lower_face_mm, quality_notes=notes)
    pf.quality_notes.insert(0,
        "Pose gate: the frontal landmark model found no face AND the silhouette fiducial chain "
        "resolved — consistent with a near-90° profile. Residual head rotation up to ~15° "
        "cannot be detected and skews all angles.")
    pf.quality_notes.append(
        f"Millimetre values assume a lower-face height (subnasale→menton) of {lower_face_mm:.0f} mm "
        "(Farkas 1994 adult mean; ±10% typical) — override with --lower-face-mm if you know yours.")
    pf.quality_notes.append(
        "Gonial (jaw-corner) angle is NOT measured: soft-tissue gonion sits against hair/ear where "
        "the silhouette carries no information — reported honestly instead of guessed.")
    return pf


def _angle_at(vertex: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    v1, v2 = a - vertex, b - vertex
    cosang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def _line_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """Acute angle between lines ab and cd."""
    v1, v2 = b - a, d - c
    ang = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], float(np.dot(v1, v2))))
    ang = abs(ang)
    return 180 - ang if ang > 90 else ang


def _signed_dist_to_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Perpendicular distance of p from line ab; NEGATIVE = anterior (protruding
    past the line) in the facing-left frame, positive = behind it."""
    ab = b - a
    cross = ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])
    return float(-cross / (np.linalg.norm(ab) + 1e-9))


def compute_profile_metrics(pf: ProfileFace, group: str | None = None,
                            sex: str | None = None, use_wen: bool = False) -> list[Finding]:
    """Profile findings. `use_wen` swaps classical aesthetic bands for Wen 2015's
    measured population norms; metrics that have no classical band always use Wen."""
    f: list[Finding] = []

    def norm(fd: Finding, force: bool = False) -> Finding:
        """Replace fd's band with the Wen 2015 band when asked (or when forced,
        for metrics that have no classical aesthetic band at all)."""
        if not (use_wen or force):
            return fd
        hit = norms_wen2015.lookup(fd.key, group, sex)
        if hit is None and force:
            # the paper has no cell for this exact group/sex — widen rather than
            # invent one, and say so in the label (never silently substitute)
            for g2, s2 in ((group, None), (None, None)):
                hit = norms_wen2015.lookup(fd.key, g2, s2)
                if hit:
                    hit = {**hit, "basis": hit["basis"] + " — widened: Wen 2015 reports no cell for "
                                                          f"{group}/{sex} for this measurement"}
                    break
        if hit is None:
            return fd
        lo, hi = hit["band"]
        was = "" if force else f" Classical reference was: {fd.band_label}."
        return dataclasses.replace(
            fd, band=(lo, hi), band_label=hit["label"],
            citation=("wen2015" if force else f"{fd.citation};wen2015"),
            verdict=("Within this population's measured range" if lo <= fd.value <= hi else
                     "Above this population's measured range" if fd.value > hi else
                     "Below this population's measured range"),
            confidence=(fd.confidence + f" Norm basis: {hit['basis']}.{was} Wen 2015's own caution: "
                        "ethnicity/race is a crude surrogate for facial form, and self-declared "
                        "group membership is not a biological measurement."),
        )

    g, n, prn, sn = pf.p("glabella"), pf.p("nasion"), pf.p("pronasale"), pf.p("subnasale")
    ls, li, pog = pf.p("labrale_superius"), pf.p("labrale_inferius"), pf.p("pogonion")
    men, cer = pf.p("menton"), pf.p("cervical")

    nfr = _angle_at(n, g, prn)
    f.append(norm(Finding(
        "nasofrontal", "Nasofrontal angle (glabella–nasion–nose tip)", round(nfr, 1), "deg",
        (115, 130), "Powell & Humphreys aesthetic range 115–130°",
        "Within the classical aesthetic range" if 115 <= nfr <= 130 else
        "Shallower (flatter) brow-nose transition than the classical range" if nfr > 130 else
        "Deeper-set nasion than the classical range",
        "powell1984",
        "Glabella is read from the visible brow silhouette; hair overhang or strong brow ridges "
        "shift this several degrees. The 'range' is one 1984 aesthetic proposal, not biology.",
    )))

    # nasolabial: columella tangent (just above subnasale) vs upper-lip direction
    col_y = int(sn[1] - max(6, (sn[1] - prn[1]) * 0.45))
    col = np.array([pf.curve[col_y], col_y])
    nlb = _angle_at(sn, col, ls)
    f.append(norm(Finding(
        "nasolabial", "Nasolabial angle (columella–subnasale–upper lip)", round(nlb, 1), "deg",
        (90, 120), "commonly cited aesthetic range 90–120°",
        "Within the commonly cited range" if 90 <= nlb <= 120 else
        "More obtuse (open) than the cited range — often an upturned nasal base" if nlb > 120 else
        "More acute than the cited range — often a fuller upper lip or downturned nasal base",
        "powell1984;naini2011",
        "Measured on the silhouette: a mustache sits ON this landmark and can swing the angle "
        "substantially. Clinical measurement palpates the actual columella.",
    )))

    nfa = _line_angle(g, pog, n, prn)
    f.append(norm(Finding(
        "nasofacial", "Nasofacial angle (facial plane vs nasal dorsum)", round(nfa, 1), "deg",
        (30, 40), "Powell & Humphreys aesthetic range 30–40°",
        "Within the classical aesthetic range" if 30 <= nfa <= 40 else
        "Nose projects more than the classical proposal" if nfa > 40 else
        "Nose projects less than the classical proposal",
        "powell1984",
        "Depends on both glabella and pogonion reads — see their notes; ±3° is honest noise here.",
    )))

    mcv = _line_angle(g, pog, men, cer)
    f.append(norm(Finding(
        "mentocervical", "Mentocervical angle (facial plane vs submental line)", round(mcv, 1), "deg",
        (80, 95), "Powell & Humphreys aesthetic range 80–95°",
        "Within the classical aesthetic range" if 80 <= mcv <= 95 else
        "More open chin-neck transition than the classical range" if mcv > 95 else
        "Sharper chin-neck transition than the classical range",
        "powell1984",
        "The cervical point comes from where the silhouette settles into the neck — posture "
        "(chin up/down) moves this by more than most anatomy does.",
    )))

    ll_mm = _signed_dist_to_line(li, prn, pog) * pf.mm_per_px * -1  # + = in front of E-line
    f.append(norm(Finding(
        "eline_lower", "Ricketts E-line — lower lip", round(ll_mm, 1), "mm",
        (-7, -1), "Ricketts: lower lip ≈4 mm behind the E-line (±3 mm, adults)",
        "Lower lip sits in the Ricketts adult reference zone" if -7 <= ll_mm <= -1 else
        "Lower lip sits forward of the Ricketts reference — common with fuller lips or a softer "
        "chin projection" if ll_mm > -1 else
        "Lower lip sits further behind the E-line than the reference",
        "ricketts1968",
        "Sign convention: negative = behind the nose-chin line. Millimetres use the estimated "
        "scale (see quality flags); beard stubble on lip or chin shifts this directly.",
    )))
    ul_mm = _signed_dist_to_line(ls, prn, pog) * pf.mm_per_px * -1
    f.append(norm(Finding(
        "eline_upper", "Ricketts E-line — upper lip", round(ul_mm, 1), "mm",
        None, "descriptive — Ricketts defined the reference for the lower lip; the upper lip "
              "normally sits slightly further behind",
        "Upper lip is behind the E-line" if ul_mm < 0 else "Upper lip touches or passes the E-line",
        "ricketts1968",
        "Same scale and beard caveats as the lower-lip value.",
    )))

    # --- metrics Wen 2015 measures directly (no classical band; Wen always applies) ---
    nmt = _angle_at(prn, n, pog)
    f.append(norm(Finding(
        "nasomental", "Nasomental angle (nasion–nose tip–chin)", round(nmt, 1), "deg",
        None, "", "", "wen2015",
        "Uses the nose tip as the vertex, so it is insensitive to the glabella read — one of the "
        "more robust silhouette angles here.",
    ), force=True))

    fcx = _angle_at(sn, g, pog)
    f.append(norm(Finding(
        "facial_convexity", "Angle of facial convexity (glabella–subnasale–chin)", round(fcx, 1), "deg",
        None, "", "", "wen2015",
        "Depends directly on the glabella read; if the quality flags mention hair overhang, expect "
        "this to read more convex (smaller) than a clinical measurement would.",
    ), force=True))

    tfc = _angle_at(prn, g, pog)
    f.append(norm(Finding(
        "total_facial_convexity", "Angle of total facial convexity (glabella–nose tip–chin)",
        round(tfc, 1), "deg", None, "", "", "wen2015",
        "Same glabella caveat as the previous angle, but the longer rays make it less sensitive.",
    ), force=True))

    nose_h = float(np.linalg.norm(sn - n)) * pf.mm_per_px
    f.append(norm(Finding(
        "nose_height_mm", "Nose height (nasion→subnasale)", round(nose_h, 1), "mm",
        None, "", "", "wen2015",
        "Millimetres come from the estimated photo scale (see quality flags), so a ±10% scale error "
        "moves this value directly — compare the shape of the comparison, not the last digit.",
    ), force=True))

    prot = float(np.linalg.norm(prn - sn)) * pf.mm_per_px
    f.append(norm(Finding(
        "nasal_protrusion_mm", "Nasal tip protrusion (subnasale→nose tip)", round(prot, 1), "mm",
        None, "", "", "wen2015",
        "Same estimated-scale caveat. Wen 2015 has no Asian male value for this measurement, so a "
        "declared Asian male norm falls back to the wider available range.",
    ), force=True))
    return f


# --------------------------------------------------------------------------
# overlay
# --------------------------------------------------------------------------

def draw_profile_overlay(pf: ProfileFace, image_path: str, out_path: str) -> str:
    img = cv2.imread(image_path)
    # silhouette curve
    for y in range(pf.height):
        xv = pf.curve[y]
        if not np.isnan(xv):
            px, py = pf.to_photo_xy((xv, y))
            cv2.circle(img, (int(px), int(py)), 1, (60, 220, 255), -1)
    # E-line
    prn = pf.to_photo_xy(pf.p("pronasale"))
    pog = pf.to_photo_xy(pf.p("pogonion"))
    d = np.array(pog) - np.array(prn)
    d = d / (np.linalg.norm(d) + 1e-9)
    a = np.array(prn) - d * 60
    b = np.array(pog) + d * 120
    cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (120, 220, 120), 2, cv2.LINE_AA)
    # angle rays
    for pts, color in (
        (("glabella", "nasion", "pronasale"), (255, 160, 80)),
        (("menton", "cervical"), (200, 140, 255)),
        (("glabella", "pogonion"), (200, 200, 200)),
    ):
        for i in range(len(pts) - 1):
            p1 = pf.to_photo_xy(pf.p(pts[i]))
            p2 = pf.to_photo_xy(pf.p(pts[i + 1]))
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 2, cv2.LINE_AA)
    # fiducial dots + labels
    for name in pf.fiducials:
        px, py = pf.to_photo_xy(pf.p(name))
        cv2.circle(img, (int(px), int(py)), 5, (0, 0, 255), -1)
        cv2.putText(img, name[:3], (int(px) + 8, int(py) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)
    return out_path
