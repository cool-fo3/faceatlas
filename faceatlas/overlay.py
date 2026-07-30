"""Annotated overlay + symmetry mirror composites (OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

from .landmarks import Face, L

C_AXIS = (200, 200, 200)
C_EYES = (80, 200, 255)
C_WIDTHS = (120, 220, 120)
C_VERT = (180, 140, 255)
C_TEXT = (240, 240, 240)


def _line(img, a, b, color, thickness=2):
    cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
             color, thickness, cv2.LINE_AA)


def draw_overlay(face: Face, image_path: str, out_path: str) -> str:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    # Rotate image by -roll around the landmark centroid so drawn geometry matches
    # the roll-corrected landmarks used by the metrics.
    center = tuple(face.raw_points.mean(axis=0))
    M = cv2.getRotationMatrix2D(center, face.roll_deg, 1.0)
    img = cv2.warpAffine(img, M, (face.width, face.height), flags=cv2.INTER_LANCZOS4)

    p = face.p
    # Midline
    _line(img, (face.midline_x, p("forehead_top")[1] - 40), (face.midline_x, p("menton")[1] + 40), C_AXIS, 1)
    # Vertical proportion lines
    for name in ("glabella", "subnasale", "menton"):
        y = p(name)[1]
        _line(img, (p("cheek_r")[0] - 30, y), (p("cheek_l")[0] + 30, y), C_VERT, 1)
    # Fifths verticals at eye level
    y0, y1 = p("glabella")[1], p("subnasale")[1]
    for name in ("cheek_r", "canthus_outer_r", "canthus_inner_r", "canthus_inner_l", "canthus_outer_l", "cheek_l"):
        x = p(name)[0]
        _line(img, (x, y0 - 30), (x, y1 - 60), C_EYES, 1)
    # Canthal tilt lines
    _line(img, p("canthus_inner_r"), p("canthus_outer_r"), C_EYES, 2)
    _line(img, p("canthus_inner_l"), p("canthus_outer_l"), C_EYES, 2)
    # Width lines: cheeks, jaw, nose, mouth
    _line(img, p("cheek_r"), p("cheek_l"), C_WIDTHS, 2)
    _line(img, p("gonion_r"), p("gonion_l"), C_WIDTHS, 2)
    _line(img, p("ala_r"), p("ala_l"), C_WIDTHS, 2)
    _line(img, p("mouth_r"), p("mouth_l"), C_WIDTHS, 2)

    cv2.imwrite(out_path, img)
    return out_path


def mirror_composites(face: Face, image_path: str, out_left: str, out_right: str) -> tuple[str, str]:
    """Rhodes-style left|left and right|right composites, cropped to the face."""
    img = cv2.imread(image_path)
    center = tuple(face.raw_points.mean(axis=0))
    M = cv2.getRotationMatrix2D(center, face.roll_deg, 1.0)
    img = cv2.warpAffine(img, M, (face.width, face.height), flags=cv2.INTER_LANCZOS4)

    mx = int(round(face.midline_x))
    xs, ys = face.points[:, 0], face.points[:, 1]
    pad_y = int((ys.max() - ys.min()) * 0.15)
    pad_x = int((xs.max() - xs.min()) * 0.10)
    top = max(0, int(ys.min()) - pad_y)
    bot = min(face.height, int(ys.max()) + pad_y)
    left_e = max(0, int(xs.min()) - pad_x)
    right_e = min(face.width, int(xs.max()) + pad_x)

    half_w = min(mx - left_e, right_e - mx)
    left_half = img[top:bot, mx - half_w:mx]
    right_half = img[top:bot, mx:mx + half_w]

    left_face = np.hstack([left_half, cv2.flip(left_half, 1)])
    right_face = np.hstack([cv2.flip(right_half, 1), right_half])
    cv2.imwrite(out_left, left_face)
    cv2.imwrite(out_right, right_face)
    return out_left, out_right
