# Author: Hoang Nhut Huynh
"""B0 — classical tracking floor: DoG blob detection + Hungarian frame linking.

Purpose: a training-free, CPU-only sanity floor. Every learned method in the
paper must clear it. Deliberately NO motion prior (EDA showed ~2% of GT edges
move > 7 µm; the gap this leaves is part of the DivOT motivation).

Detection is split in two so threshold tuning is cheap:
  1. ``frame_candidates``: DoG + local maxima down to a low floor (expensive, cached)
  2. thresholding the cached candidate values (cheap, repeated during tuning)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class DetectParams:
    xy_bin: int = 2            # mean-bin Y,X before filtering (0.406 → 0.8125 µm)
    sigma_um: float = 1.5      # DoG inner sigma
    sigma_bg_um: float = 4.0   # DoG outer sigma
    min_dist_um: float = 3.0   # local-max neighbourhood half-width
    floor: float = 0.005       # lowest DoG value kept as a candidate
    ignore_pad: bool = False   # treat all-zero border planes (import zero-padding) as no data


def _fill_pad(vol: np.ndarray):
    """Edge-replicate all-zero border planes so the DoG sees no artificial step at the pad;
    returns the filled volume and the data box [(lo, hi)] per axis."""
    box = []
    for ax in range(3):
        nz = np.flatnonzero(vol.any(axis=tuple(a for a in range(3) if a != ax)))
        if len(nz) == 0:
            return vol, [(0, s) for s in vol.shape]
        box.append((int(nz[0]), int(nz[-1]) + 1))
    core = vol[tuple(slice(a, b) for a, b in box)]
    return np.pad(core, [(a, s - b) for (a, b), s in zip(box, vol.shape, strict=True)], mode="edge"), box


@dataclass(frozen=True)
class LinkParams:
    max_link_um: float = 7.0       # gate for t -> t+1 assignment
    divisions: bool = True
    div_link_um: float = 9.0       # max parent -> 2nd daughter distance
    div_sibling_um: float = 12.0   # max distance between the two daughters


def frame_candidates(vol: np.ndarray, scale_zyx: tuple[float, float, float], p: DetectParams):
    """Local-maximum candidates of one (Z, Y, X) frame.

    Returns (coords_vox (N,3) float in FULL-resolution voxel units, values (N,)).
    """
    vol = np.asarray(vol, dtype=np.float32)
    box = None
    if p.ignore_pad:
        vol, box = _fill_pad(vol)
    lo, hi = np.percentile(vol, (1.0, 99.8))
    vol = np.clip((vol - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    b = p.xy_bin
    if b > 1:
        z, y, x = vol.shape
        vol = vol[:, : y - y % b, : x - x % b].reshape(z, y // b, b, x // b, b).mean(axis=(2, 4))
    sc = np.array([scale_zyx[0], scale_zyx[1] * b, scale_zyx[2] * b])

    dog = gaussian_filter(vol, p.sigma_um / sc) - gaussian_filter(vol, p.sigma_bg_um / sc)
    size = 2 * np.maximum(np.round(p.min_dist_um / sc).astype(int), 1) + 1
    peaks = (dog == maximum_filter(dog, size=tuple(size))) & (dog > p.floor)
    idx = np.argwhere(peaks).astype(np.float64)
    values = dog[peaks].astype(np.float32)
    if b > 1:  # back to full-res voxel centres
        idx[:, 1:] = idx[:, 1:] * b + (b - 1) / 2.0
    if box is not None:  # peaks in the replicated pad are not data
        keep = np.all([(idx[:, a] >= lo_) & (idx[:, a] < hi_) for a, (lo_, hi_) in enumerate(box)], axis=0)
        idx, values = idx[keep], values[keep]
    return idx, values


def link_frames(prev_um: np.ndarray, curr_um: np.ndarray, p: LinkParams,
                can_divide: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Hungarian assignment prev -> curr with a distance gate, plus an optional
    nearest-parent division heuristic for unmatched current detections.

    ``can_divide`` (bool per prev node) restricts which parents may receive a
    second daughter — e.g. a learned division head (G2). None = any parent."""
    if len(prev_um) == 0 or len(curr_um) == 0:
        return []
    d = cdist(prev_um, curr_um)
    big = 1e6
    cost = np.where(d <= p.max_link_um, d, big)
    rows, cols = linear_sum_assignment(cost)
    keep = cost[rows, cols] < big
    pairs = list(zip(rows[keep].tolist(), cols[keep].tolist()))
    if not p.divisions:
        return pairs

    child_of = {i: j for i, j in pairs}
    matched_curr = {j for _, j in pairs}
    used_parent: set[int] = set()
    for j in np.argsort(d.min(axis=0)):
        if j in matched_curr:
            continue
        best, best_d = None, p.div_link_um
        for i, c in child_of.items():
            if i in used_parent or d[i, j] > best_d or (can_divide is not None and not can_divide[i]):
                continue
            if np.linalg.norm(curr_um[j] - curr_um[c]) <= p.div_sibling_um:
                best, best_d = i, d[i, j]
        if best is not None:
            pairs.append((best, int(j)))
            used_parent.add(best)
    return pairs


def track_from_candidates(
    cands: list[tuple],
    threshold: float,
    scale_zyx: tuple[float, float, float],
    lp: LinkParams,
    div_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Threshold cached per-frame candidates and link consecutive frames.

    ``cands[t]`` is (coords, scores) or (coords, scores, div_probs). With
    ``div_threshold`` set and div_probs present, only parents whose division
    probability exceeds it may divide.

    Returns nodes (N,4) t,z,y,x voxels and edges (E,2) row indices.
    """
    scale = np.asarray(scale_zyx)
    nodes, edges, offset, prev = [], [], 0, None
    for t, cand in enumerate(cands):
        coords, vals = cand[0], cand[1]
        keep = vals > threshold
        c = coords[keep]
        gate = cand[2][keep] > div_threshold if (div_threshold is not None and len(cand) > 2) else None
        cur = (offset, c, gate)
        if prev is not None:
            p_off, p_c, p_gate = prev
            for i, j in link_frames(p_c * scale, c * scale, lp, can_divide=p_gate):
                edges.append((p_off + i, offset + j))
        nodes.append(np.column_stack([np.full(len(c), t, dtype=np.float64), c]))
        offset += len(c)
        prev = cur
    nodes_arr = np.concatenate(nodes) if nodes else np.zeros((0, 4))
    return nodes_arr, np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def params_dict(dp: DetectParams, lp: LinkParams, threshold: float) -> dict:
    return {"detect": asdict(dp), "link": asdict(lp), "threshold": threshold}
