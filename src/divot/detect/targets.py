# Author: Hoang Nhut Huynh
"""Training targets for one frame, built for SPARSE ground truth.

Only ~0.2–20 % of cells are annotated, so an unannotated bright blob is NOT a
negative. The loss is therefore restricted to voxels whose label is known:

  * near an annotated centre (≤ r_known µm): the Gaussian target is reliable;
  * confident background: smoothed intensity below the movie's ``bg_thr``.

Everything else (bright, unannotated) gets mask 0 and contributes no gradient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class FrameTargets:
    heat: np.ndarray      # (Z,Y,X) float32, 1.0 exactly at each centre voxel
    mask: np.ndarray      # (Z,Y,X) float32 in {0,1}
    centers: np.ndarray   # (n,3) int voxel index of each GT centre
    offsets: np.ndarray   # (n,3) float sub-voxel offset (exact - centre)
    div: np.ndarray       # (n,) int8 division label (1 / 0 / -1 ignore)


def make_targets(
    shape: tuple[int, int, int],
    gt_zyx: np.ndarray,
    div: np.ndarray,
    image: np.ndarray | None,
    bg_thr: float | None,
    voxel_um: tuple[float, float, float],
    sigma_um: float = 2.0,
    r_known_um: float = 3.0,
) -> FrameTargets:
    shape = tuple(int(s) for s in shape)
    gt_zyx = np.asarray(gt_zyx, dtype=np.float64).reshape(-1, 3)
    inside = np.all((gt_zyx > -0.5) & (gt_zyx < np.array(shape) - 0.5), axis=1)
    gt_zyx, div = gt_zyx[inside], np.asarray(div)[inside]

    vox = np.asarray(voxel_um, dtype=np.float64)
    heat = np.zeros(shape, np.float32)
    known = np.zeros(shape, bool)
    centers = np.rint(gt_zyx).astype(np.int64)
    rad = np.ceil(np.maximum(3 * sigma_um, r_known_um) / vox).astype(int)
    for c in centers:
        lo, hi = np.maximum(c - rad, 0), np.minimum(c + rad + 1, shape)
        grids = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
        d2 = sum(((g - ci) * v) ** 2 for g, ci, v in zip(grids, c, vox))
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        heat[sl] = np.maximum(heat[sl], np.exp(-d2 / (2 * sigma_um**2)).astype(np.float32))
        known[sl] |= d2 <= r_known_um**2

    if image is not None and bg_thr is not None:
        known |= gaussian_filter(np.asarray(image, np.float32), 1.0) < bg_thr

    return FrameTargets(heat=heat, mask=known.astype(np.float32), centers=centers,
                        offsets=(gt_zyx - centers).astype(np.float32), div=div.astype(np.int8))
