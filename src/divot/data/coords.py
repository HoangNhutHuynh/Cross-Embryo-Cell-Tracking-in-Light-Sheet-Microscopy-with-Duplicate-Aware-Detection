# Author: Hoang Nhut Huynh
"""Coordinate conversions between voxel indices and physical micrometres.

Conventions (match the competition data):
- Spatial axis order is always (Z, Y, X).
- ``scale`` is the (Z, Y, X) voxel size in µm, e.g. (1.625, 0.40625, 0.40625).
- GEFF node coordinates (t, z, y, x) are stored in *voxel* units; all distance
  thresholds in the metric (7 µm matching radius) are in µm, so every distance
  computation must go through these helpers.
"""

from __future__ import annotations

import numpy as np

ArrayLike = "np.ndarray | list | tuple"


def voxel_to_um(coords_zyx: np.ndarray, scale: tuple[float, float, float]) -> np.ndarray:
    """Convert (..., 3) voxel coordinates (Z, Y, X) to µm."""
    coords_zyx = np.asarray(coords_zyx, dtype=np.float64)
    if coords_zyx.shape[-1] != 3:
        raise ValueError(f"expected last dim 3 (Z,Y,X), got {coords_zyx.shape}")
    return coords_zyx * np.asarray(scale, dtype=np.float64)


def um_to_voxel(coords_um: np.ndarray, scale: tuple[float, float, float]) -> np.ndarray:
    """Convert (..., 3) µm coordinates (Z, Y, X) to voxel units."""
    coords_um = np.asarray(coords_um, dtype=np.float64)
    if coords_um.shape[-1] != 3:
        raise ValueError(f"expected last dim 3 (Z,Y,X), got {coords_um.shape}")
    return coords_um / np.asarray(scale, dtype=np.float64)


def pairwise_displacement_um(
    src_zyx: np.ndarray,
    dst_zyx: np.ndarray,
    scale: tuple[float, float, float],
) -> np.ndarray:
    """Euclidean displacement in µm between matched rows of two (N, 3) voxel arrays."""
    d = voxel_to_um(dst_zyx, scale) - voxel_to_um(src_zyx, scale)
    return np.linalg.norm(d, axis=-1)
