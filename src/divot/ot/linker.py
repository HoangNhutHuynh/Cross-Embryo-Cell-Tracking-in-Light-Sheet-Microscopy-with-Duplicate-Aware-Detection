# Author: Hoang Nhut Huynh
"""DivOT frame-by-frame linker (G3a–c: fixed cost, no learning yet).

For frames t → t+1:
  cost      C_ij = ‖x_i + α·v_i − y_j‖² / σ²   (µm; v_i = the cell's last displacement,
            a constant-velocity motion prior — EDA showed 2 % of GT moves exceed 7 µm)
            C_ij = +inf beyond ``gate_um`` (no mass can flow there)
  masses    a_i = 1 + p_div,i  (MASS-SPLITTING: a cell about to divide carries mass → 2)
            b_j = 1
  solve     KL-unbalanced Sinkhorn (tau): mass may be created/destroyed for cells that
            enter/leave the field of view or are missed by the detector
  round     ``round_plan``: ≤1 parent per target, ≤2 children only if p_div > div_threshold
Only pairs within the gate are materialised (sparse Sinkhorn, ~20× cheaper than dense).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from scipy.spatial import cKDTree

from divot.ot.rounding import round_plan
from divot.ot.sinkhorn import sinkhorn_log_sparse


@dataclass(frozen=True)
class OTParams:
    eps: float = 0.05            # entropic blur (in units of the normalised cost)
    tau: float = 10.0            # marginal relaxation; math.inf = balanced
    sigma_um: float = 5.0        # cost scale: a 5 µm miss costs 1
    gate_um: float = 12.0        # pairs farther than this (after motion prediction) get no mass
    velocity: float = 0.5        # α of the constant-velocity prior (0 = off)
    split: bool = True           # mass-splitting a_i = 1 + p_div
    div_threshold: float = 0.5   # only cells with p_div above this may take a 2nd child
    p_min: float = 0.2           # minimum plan mass for an edge
    p_min_div: float = 0.3       # minimum plan mass for a 2nd child (division)
    n_iter: int = 100

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tau"] = None if math.isinf(self.tau) else self.tau
        return d


def link_pair(prev_um: np.ndarray, prev_vel: np.ndarray, prev_div: np.ndarray, curr_um: np.ndarray,
              p: OTParams, extra_cost=None) -> list[tuple[int, int]]:
    """``extra_cost(rows, cols) -> (E,)`` is added to the geometric cost of each gated
    pair — the hook through which the learned cost (G3d) enters."""
    if len(prev_um) == 0 or len(curr_um) == 0:
        return []
    pred = prev_um + p.velocity * prev_vel
    nbrs = cKDTree(curr_um).query_ball_point(pred, r=p.gate_um)
    rows = np.repeat(np.arange(len(pred)), [len(x) for x in nbrs])
    cols = np.fromiter((j for x in nbrs for j in x), dtype=np.int64, count=len(rows))
    a = 1.0 + prev_div if p.split else np.ones(len(prev_um))
    P = np.zeros((len(prev_um), len(curr_um)))
    if len(rows):
        C = ((pred[rows] - curr_um[cols]) ** 2).sum(1) / p.sigma_um**2
        if extra_cost is not None:
            C = C + np.asarray(extra_cost(rows, cols), dtype=np.float64)
        vals = sinkhorn_log_sparse(torch.from_numpy(rows), torch.from_numpy(cols), torch.from_numpy(C),
                                   torch.from_numpy(a), torch.ones(len(curr_um), dtype=torch.float64),
                                   p.eps, p.tau, p.tau, n_iter=p.n_iter)
        P[rows, cols] = vals.numpy()
    # Divisions are permitted by the rounding gate in every variant (div_threshold > 1 disables
    # them); ``split`` only changes the masses — so the split/no-split ablation isolates mass-splitting.
    return round_plan(P, prev_div > p.div_threshold, p.p_min, p.p_min_div)


def track_ot(cands: list[tuple], threshold: float, scale_zyx, p: OTParams,
             extra_cost_fn=None) -> tuple[np.ndarray, np.ndarray]:
    """Same I/O as ``baselines.classical.track_from_candidates``: ``cands[t]`` =
    (coords_vox, scores[, div_probs]); returns nodes (N,4 t,z,y,x vox) and edges (E,2).

    ``extra_cost_fn(t, rows, cols)`` adds a cost to the gated pairs of t → t+1, with
    rows/cols indexing the KEPT nodes of frames t and t+1 (use threshold=-inf when the
    candidates are already the final node set, as in G3d)."""
    scale = np.asarray(scale_zyx, dtype=np.float64)
    nodes, edges = [], []
    offset = 0
    prev = None  # (offset, um, vel, div)
    for t, cand in enumerate(cands):
        keep = cand[1] > threshold
        coords = np.asarray(cand[0], dtype=np.float64)[keep]
        div = np.asarray(cand[2], dtype=np.float64)[keep] if len(cand) > 2 else np.zeros(len(coords))
        um = coords * scale
        vel = np.zeros_like(um)
        if prev is not None:
            p_off, p_um, p_vel, p_div = prev
            extra = (lambda r, c, _t=t - 1: extra_cost_fn(_t, r, c)) if extra_cost_fn is not None else None
            pairs = link_pair(p_um, p_vel, p_div, um, p, extra)
            n_children = np.bincount([i for i, _ in pairs], minlength=len(p_um)) if pairs else np.zeros(len(p_um))
            for i, j in pairs:
                edges.append((p_off + i, offset + j))
                if n_children[i] == 1:  # daughters start with no velocity (the split jump is not motion)
                    vel[j] = um[j] - p_um[i]
        nodes.append(np.column_stack([np.full(len(coords), t, dtype=np.float64), coords]))
        prev = (offset, um, vel, div)
        offset += len(coords)
    nodes_arr = np.concatenate(nodes) if nodes else np.zeros((0, 4))
    return nodes_arr, np.asarray(edges, dtype=np.int64).reshape(-1, 2)
