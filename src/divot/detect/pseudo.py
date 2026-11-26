# Author: Hoang Nhut Huynh
"""Pseudo-label selection for teacher→student self-training (G2b).

A teacher peak becomes a pseudo-positive when
  * its score > tau,
  * it is temporally supported: another teacher peak (score > tau) lies within
    ``temporal_um`` in frame t-1 or t+1 (isolated one-frame blips are dropped),
  * (labelled movies only) it is farther than ``gt_exclusion_um`` from every GT
    node of the same frame — those cells are already supervised.
Pseudo-positives never carry division labels.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from divot.detect.cache import MovieCache, full_to_ds
from divot.detect.infer import Detections


def select_pseudo(dets: Detections, scale_full, tau: float, temporal_um: float = 4.0,
                  gt_nodes: np.ndarray | None = None, gt_exclusion_um: float = 6.0) -> np.ndarray:
    """Boolean mask over ``dets`` of accepted pseudo-positives."""
    scale = np.asarray(scale_full, float)
    keep = dets.score > tau
    um = dets.zyx * scale
    trees = {t: cKDTree(um[keep & (dets.t == t)]) for t in np.unique(dets.t[keep])}
    ok = np.zeros(len(dets.t), bool)
    for i in np.flatnonzero(keep):
        t = int(dets.t[i])
        for nb in (t - 1, t + 1):
            if nb in trees and trees[nb].n and trees[nb].query(um[i], k=1)[0] <= temporal_um:
                ok[i] = True
                break
    if gt_nodes is not None and len(gt_nodes):
        for t in np.unique(dets.t[ok]):
            g = gt_nodes[gt_nodes[:, 0] == t, 1:] * scale
            if len(g) == 0:
                continue
            idx = np.flatnonzero(ok & (dets.t == t))
            d, _ = cKDTree(g).query(um[idx], k=1)
            ok[idx[d <= gt_exclusion_um]] = False
    return ok


def pseudo_background_threshold(cache: MovieCache, t: np.ndarray, zyx_ds: np.ndarray) -> float:
    """GT-free analogue of meta['bg_thr']: half the 10th percentile of smoothed
    intensity at pseudo-positive centres."""
    vals = []
    for f in np.unique(t)[:: max(1, len(np.unique(t)) // 20)]:
        sm = gaussian_filter(np.asarray(cache.vol[f], np.float32), 1.0)
        c = np.clip(np.rint(zyx_ds[t == f]).astype(int), 0, np.array(sm.shape) - 1)
        vals.append(sm[c[:, 0], c[:, 1], c[:, 2]])
    return float(0.5 * np.quantile(np.concatenate(vals), 0.10)) if vals else float("nan")


def to_pseudo_arrays(cache: MovieCache, dets: Detections, mask: np.ndarray) -> dict:
    t = dets.t[mask].astype(np.int32)
    zyx_ds = full_to_ds(dets.zyx[mask], tuple(cache.meta["ds"]))
    return {"t": t, "zyx_ds": zyx_ds, "score": dets.score[mask],
            "bg_thr": pseudo_background_threshold(cache, t, zyx_ds)}
