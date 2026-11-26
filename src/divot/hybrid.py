# Author: Hoang Nhut Huynh
"""Hybrid node set: classical DoG centres (stable localisation) + G2 division head.

Diagnosis behind it (fold 0, 5 eval movies): with both endpoints of a GT edge
detected, Hungarian links DoG nodes correctly 87–96 % of the time but G2 nodes only
77–94 %; G2 positions jitter more between frames (p90 6–7 µm vs 3–4 µm). The G2
division head, however, is far better than the DoG heuristic. So: DoG decides
WHERE the cells are, G2 decides WHICH of them may divide.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def transfer_division(b_t: np.ndarray, b_zyx: np.ndarray, g_t: np.ndarray, g_zyx: np.ndarray, g_div: np.ndarray,
                      scale, radius_um: float = 4.0) -> np.ndarray:
    """Division probability for each DoG node = that of the nearest G2 peak of the same
    frame within ``radius_um`` (0 if none)."""
    scale = np.asarray(scale, float)
    out = np.zeros(len(b_t), dtype=np.float64)
    for f in np.unique(b_t):
        bi, gi = np.flatnonzero(b_t == f), np.flatnonzero(g_t == f)
        if len(gi) == 0:
            continue
        d, j = cKDTree(g_zyx[gi] * scale).query(b_zyx[bi] * scale)
        ok = d <= radius_um
        out[bi[ok]] = g_div[gi[j[ok]]]
    return out
