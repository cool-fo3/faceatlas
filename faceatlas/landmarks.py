"""Landmark detection: photo -> 478 MediaPipe FaceMesh points (pixels) + quality flags.

Uses the MediaPipe Tasks API (mediapipe>=1.0). Model file: models/face_landmarker.task
(fetch once from Google's model storage; see README).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task")

# Canonical FaceMesh indices used across faceatlas (subject-side naming:
# "right" = subject's right, which appears on the LEFT of an unmirrored photo).
L = {
    "forehead_top": 10,        # top of mesh — NOT the hairline (trichion); see thirds caveat
    "glabella": 9,
    "nasion": 168,
    "subnasale": 2,
    "menton": 152,
    "nose_tip": 1,
    "ala_r": 129, "ala_l": 358,
    "canthus_outer_r": 33, "canthus_inner_r": 133,
    "canthus_inner_l": 362, "canthus_outer_l": 263,
    "iris_r": 468, "iris_l": 473,
    "eye_top_r": 159, "eye_bot_r": 145,
    "eye_top_l": 386, "eye_bot_l": 374,
    "brow_inner_r": 107, "brow_outer_r": 70,
    "brow_inner_l": 336, "brow_outer_l": 300,
    "mouth_r": 61, "mouth_l": 291,
    "lip_top": 0, "lip_up_in": 13, "lip_low_in": 14, "lip_bot": 17,
    "cheek_r": 234, "cheek_l": 454,   # bizygomatic proxy (face-oval at ear level)
    "gonion_r": 172, "gonion_l": 397, # jaw-angle proxy
}

# Salient mirror pairs for the symmetry metric (right_idx, left_idx)
SYM_PAIRS = [
    (33, 263), (133, 362), (159, 386), (145, 374),      # eyes
    (70, 300), (107, 336),                              # brows
    (129, 358),                                         # alae
    (61, 291),                                          # mouth corners
    (234, 454), (172, 397),                             # cheeks, jaw
    (127, 356), (93, 323), (58, 288), (136, 365),       # face oval
]

MIDLINE_IDX = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 13, 14, 17, 18, 200, 152]


@dataclass
class Face:
    points: np.ndarray            # (478, 2) pixel coords, roll-corrected
    raw_points: np.ndarray        # (478, 2) pixel coords as detected
    width: int
    height: int
    roll_deg: float
    yaw_warning: bool
    quality_notes: list = field(default_factory=list)

    def p(self, name: str) -> np.ndarray:
        return self.points[L[name]]

    def d(self, a: str, b: str) -> float:
        return float(np.linalg.norm(self.p(a) - self.p(b)))

    @property
    def midline_x(self) -> float:
        return float(np.mean(self.points[MIDLINE_IDX, 0]))

    @property
    def face_width(self) -> float:
        return self.d("cheek_r", "cheek_l")

    @property
    def face_length(self) -> float:
        return self.d("forehead_top", "menton")


def detect(image_path: str, model_path: str | None = None) -> Face:
    model = os.path.abspath(model_path or DEFAULT_MODEL)
    if not os.path.exists(model):
        raise FileNotFoundError(
            f"Landmark model not found at {model}. "
            "Download face_landmarker.task (see README) — it is fetched once and runs locally."
        )
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model),
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    image = mp.Image.create_from_file(image_path)
    result = landmarker.detect(image)
    if not result.face_landmarks:
        raise ValueError(f"No face detected in {image_path}")
    if len(result.face_landmarks) > 1:
        raise ValueError(f"{len(result.face_landmarks)} faces detected — faceatlas analyzes exactly one.")

    w, h = image.width, image.height
    raw = np.array([[lm.x * w, lm.y * h] for lm in result.face_landmarks[0]], dtype=np.float64)

    # Roll: angle of the inner-canthi line; rotate all points so the eye line is horizontal.
    ic_r, ic_l = raw[L["canthus_inner_r"]], raw[L["canthus_inner_l"]]
    roll = math.degrees(math.atan2(ic_l[1] - ic_r[1], ic_l[0] - ic_r[0]))
    center = raw.mean(axis=0)
    th = math.radians(-roll)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    pts = (raw - center) @ rot.T + center

    face = Face(points=pts, raw_points=raw, width=w, height=h,
                roll_deg=roll, yaw_warning=False)

    # Quality gating (honesty over precision)
    eye_w_r = np.linalg.norm(pts[L["canthus_outer_r"]] - pts[L["canthus_inner_r"]])
    eye_w_l = np.linalg.norm(pts[L["canthus_outer_l"]] - pts[L["canthus_inner_l"]])
    yaw_ratio = abs(eye_w_r - eye_w_l) / max(eye_w_r, eye_w_l)
    if yaw_ratio > 0.12:
        face.yaw_warning = True
        face.quality_notes.append(
            f"Head appears rotated (eye-width asymmetry {yaw_ratio:.0%}) — width ratios and symmetry are less reliable."
        )
    if abs(roll) > 4:
        face.quality_notes.append(f"Head tilt of {roll:.1f}° was corrected mathematically; residual error possible.")
    if min(w, h) < 600:
        face.quality_notes.append("Low-resolution input — landmark precision is reduced.")
    return face
