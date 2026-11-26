# Author: Hoang Nhut Huynh
"""Post-hoc sub-voxel localisation: intensity-weighted mean shift in the FULL-resolution frame.

Tests the hypothesis behind direction A without retraining: if G2 finds the right
cells but places them off-centre (positions of matched detections jitter p90 6–7 µm
between frames vs 3–4 µm for DoG), re-centring each node on the nucleus' intensity
mass should recover the linking accuracy.
"""

from __future__ import annotations

import numpy as np


def refine_centroids(frame: np.ndarray, zyx: np.ndarray, scale, radius_um: float = 3.0,
                     iters: int = 2) -> np.ndarray:
    """Move each (z, y, x) voxel position to the background-subtracted intensity
    centroid inside an ellipsoid of ``radius_um`` (in µm, anisotropy-aware), iterated
    ``iters`` times (mean shift). Positions with no positive mass are left unchanged."""
    frame = np.asarray(frame, dtype=np.float32)
    scale = np.asarray(scale, float)
    shape = np.array(frame.shape)
    r_vox = np.maximum(np.ceil(radius_um / scale).astype(int), 1)
    out = np.asarray(zyx, float).copy()
    for _ in range(iters):
        for k, p in enumerate(out):
            c = np.rint(p).astype(int)
            lo, hi = np.maximum(c - r_vox, 0), np.minimum(c + r_vox + 1, shape)
            if np.any(hi <= lo):
                continue
            box = frame[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            g = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi, strict=True)], indexing="ij")
            inside = sum(((gi - pi) * s) ** 2 for gi, pi, s in zip(g, p, scale, strict=True)) <= radius_um**2
            w = np.clip(box - np.median(box), 0, None) * inside
            tot = w.sum()
            if tot > 0:
                out[k] = [float((gi * w).sum() / tot) for gi in g]
    return out


def merge_close_peaks(t: np.ndarray, zyx: np.ndarray, score: np.ndarray, scale,
                      radius_um: float) -> np.ndarray:
    """Greedy per-frame NMS in µm: visiting peaks by decreasing score, drop every peak
    closer than ``radius_um`` (anisotropy-aware) to one already kept. Returns a keep mask.

    Why: G2 places two peaks on one nucleus more often than DoG (4.8 % vs 1.3 % of nodes
    have a same-frame neighbour < 6 µm) and 36 % of its wrong links go to a peak within
    7 µm of the true target — the linker picks the wrong twin."""
    keep = np.ones(len(t), bool)
    if radius_um <= 0 or len(t) == 0:
        return keep
    from scipy.spatial import cKDTree

    um = np.asarray(zyx, float) * np.asarray(scale, float)
    for f in np.unique(t):
        idx = np.flatnonzero(t == f)
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(-score[idx], kind="stable")]
        tree = cKDTree(um[idx])
        alive = np.ones(len(idx), bool)
        for k in range(len(idx)):
            if alive[k]:
                nb = np.asarray(tree.query_ball_point(um[idx[k]], radius_um - 1e-9), int)
                alive[nb[nb > k]] = False
        keep[idx[~alive]] = False
    return keep


def median_nn_um(t: np.ndarray, zyx: np.ndarray, scale) -> float:
    """Median same-frame nearest-neighbour distance (µm) of a node set — the movie's own
    cell-spacing scale (44b6 ≈ 7.9 µm, 6bba ≈ 9.5–11.6 µm), used to make the merge radius
    transferable across embryos: r = α · median_nn. NaN if no frame has ≥ 2 nodes."""
    from scipy.spatial import cKDTree

    um = np.asarray(zyx, float) * np.asarray(scale, float)
    nn = []
    for f in np.unique(t):
        x = um[t == f]
        if len(x) >= 2:
            nn.append(cKDTree(x).query(x, k=2)[0][:, 1])
    return float(np.median(np.concatenate(nn))) if nn else float("nan")
