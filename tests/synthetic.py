"""Build a synthetic, perfectly symmetric Face — no photo, no model, no ML.

Coordinates are hand-placed for every landmark faceatlas actually reads
(the L table, SYM_PAIRS, MIDLINE_IDX); the remaining mesh points sit on the
midline so they are symmetry-neutral. Proportions approximate a plain oval
face so every metric lands on a finite, sane value.
"""
from __future__ import annotations

import numpy as np

from faceatlas.landmarks import Face, L, MIDLINE_IDX, SYM_PAIRS

CX = 500.0  # midline x
W, H = 1000, 1200


def synthetic_face() -> Face:
    pts = np.tile(np.array([CX, 600.0]), (478, 1))

    def put(idx: int, dx: float, y: float):
        pts[idx] = [CX + dx, y]

    def pair(r_idx: int, l_idx: int, dx: float, y: float):
        put(r_idx, -dx, y)
        put(l_idx, +dx, y)

    # Midline profile top→bottom (x = CX for all MIDLINE_IDX by construction)
    ys = np.linspace(300, 860, len(MIDLINE_IDX))
    for idx, y in zip(MIDLINE_IDX, ys):
        put(idx, 0, y)
    put(L["forehead_top"], 0, 300)
    put(L["glabella"], 0, 430)
    put(L["nasion"], 0, 460)
    put(L["nose_tip"], 0, 580)
    put(L["subnasale"], 0, 620)
    put(L["lip_top"], 0, 680)
    put(L["lip_up_in"], 0, 700)
    put(L["lip_low_in"], 0, 710)
    put(L["lip_bot"], 0, 740)
    put(L["menton"], 0, 860)

    # Eyes: outer canthi ±150, inner ±55, iris ±100, lids
    pair(L["canthus_outer_r"], L["canthus_outer_l"], 150, 500)
    pair(L["canthus_inner_r"], L["canthus_inner_l"], 55, 505)
    pair(L["iris_r"], L["iris_l"], 100, 502)
    pair(L["eye_top_r"], L["eye_top_l"], 100, 492)
    pair(L["eye_bot_r"], L["eye_bot_l"], 100, 512)
    # Brows
    pair(L["brow_inner_r"], L["brow_inner_l"], 60, 455)
    pair(L["brow_outer_r"], L["brow_outer_l"], 155, 445)
    # Nose alae, mouth corners
    pair(L["ala_r"], L["ala_l"], 55, 600)
    pair(L["mouth_r"], L["mouth_l"], 85, 705)
    # Face oval: cheeks, gonia + extra SYM_PAIRS oval points
    pair(L["cheek_r"], L["cheek_l"], 210, 520)
    pair(L["gonion_r"], L["gonion_l"], 160, 760)
    pair(127, 356, 205, 560)
    pair(93, 323, 195, 620)
    pair(58, 288, 175, 700)
    pair(136, 365, 120, 800)

    return Face(points=pts, raw_points=pts.copy(), width=W, height=H,
                roll_deg=0.0, yaw_warning=False, quality_notes=[])
