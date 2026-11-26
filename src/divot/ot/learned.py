# Author: Hoang Nhut Huynh
"""G3d — learned linking cost trained THROUGH the Sinkhorn solver.

Cost of a gated pair (i at t, j at t+1):
    C_ij = ‖Δ_ij‖² / σ²  +  g_θ(f_i, f_j, Δ_ij, |Δ_ij|, s_i, s_j, p_div,i)
f = U-Net decoder features sampled at the detections (G2 model, frozen).
g_θ is an MLP whose last layer is zero-initialised, so at step 0 the learned
linker IS the fixed-cost DivOT linker (+ a constant) — training can only move
away from that baseline if the data supports it.

Supervision is sparse (GT covers a few % of cells), but the transport problem at
training time contains ALL detections of the two frames; only entries in rows
(sources) / columns (targets) that are matched to annotated GT nodes enter the
loss. Train-time and test-time candidate sets are therefore identical — the
mismatch diagnosed as the cause of the host baseline (B1) collapse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from divot.detect.metrics import match
from divot.ot.sinkhorn import sinkhorn_log_sparse

N_GEOM = 7  # Δz, Δy, Δx (/σ), |Δ| (/σ), score_i, score_j, p_div,i


class EdgeCost(nn.Module):
    """``relative=True`` (default) feeds only pair-relative appearance — |f_i − f_j| and
    f_i ⊙ f_j — never the absolute features of either cell, so the cost cannot key on
    embryo-specific appearance (the first fold-0 run improved VAL on the training embryo
    by +0.03 but did not transfer to the other embryo)."""

    def __init__(self, feat_dim: int, hidden: int = 64, feat_mean=None, feat_std=None, relative: bool = True):
        super().__init__()
        self.relative = relative
        self.register_buffer("mu", torch.as_tensor(feat_mean if feat_mean is not None else np.zeros(feat_dim)).float())
        self.register_buffer("sd", torch.as_tensor(feat_std if feat_std is not None else np.ones(feat_dim)).float())
        n_in = (2 if relative else 3) * feat_dim + N_GEOM
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fi, fj, delta, si, sj, di):
        fi, fj = (fi - self.mu) / self.sd, (fj - self.mu) / self.sd
        geo = torch.cat([delta, delta.norm(dim=1, keepdim=True), si[:, None], sj[:, None], di[:, None]], 1)
        app = [(fi - fj).abs(), fi * fj] if self.relative else [fi, fj, (fi - fj).abs()]
        return self.net(torch.cat([*app, geo], 1))[:, 0]


@dataclass
class PairSample:
    """One frame pair t → t+1 with all detections and the sparse labels."""
    um_s: np.ndarray
    um_t: np.ndarray
    f_s: np.ndarray
    f_t: np.ndarray
    sc_s: np.ndarray
    sc_t: np.ndarray
    div_s: np.ndarray
    rows: np.ndarray       # gated candidate pairs
    cols: np.ndarray
    y: np.ndarray          # 1 if (rows, cols) is a GT edge (via matched detections)
    sup: np.ndarray        # bool: entry lies in a supervised row or column


def gated_pairs(um_s: np.ndarray, um_t: np.ndarray, gate_um: float) -> tuple[np.ndarray, np.ndarray]:
    if len(um_s) == 0 or len(um_t) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    nbrs = cKDTree(um_t).query_ball_point(um_s, r=gate_um)
    rows = np.repeat(np.arange(len(um_s)), [len(x) for x in nbrs]).astype(np.int64)
    cols = np.fromiter((j for x in nbrs for j in x), dtype=np.int64, count=len(rows))
    return rows, cols


def build_samples(nodes: dict, gt_nodes: np.ndarray, gt_edges: np.ndarray, scale, gate_um: float,
                  match_um: float = 7.0) -> tuple[list[PairSample], dict]:
    """Frame-pair samples for one movie.

    ``nodes``: dict(t, zyx (full-res vox), score, div, feat) of the selected detections.
    A source row is supervised when its matched GT node has ≥1 GT child and ALL its
    GT children are matched to detections (otherwise the right answer is unknown).
    A target column is supervised when its matched GT node has a matched GT parent.
    """
    scale = np.asarray(scale, float)
    t_all = nodes["t"].astype(int)
    um = nodes["zyx"] * scale
    gt_t = gt_nodes[:, 0].astype(int)
    # det index matched to each GT node (−1 if none)
    gt2det = np.full(len(gt_nodes), -1, np.int64)
    for t in np.unique(gt_t):
        g = np.flatnonzero(gt_t == t)
        d = np.flatnonzero(t_all == t)
        m = match(gt_nodes[g, 1:] * scale, um[d], match_um)
        gt2det[g[m >= 0]] = d[m[m >= 0]]
    children: dict[int, list[int]] = {}
    for s, d in gt_edges:
        children.setdefault(int(s), []).append(int(d))

    samples, stats = [], {"gt_edges_usable": 0, "gt_edges_unreachable": 0, "pairs": 0}
    T = int(t_all.max()) + 1 if len(t_all) else 0
    for t in range(T - 1):
        src, tgt = np.flatnonzero(t_all == t), np.flatnonzero(t_all == t + 1)
        rows, cols = gated_pairs(um[src], um[tgt], gate_um)
        if len(rows) == 0:
            continue
        loc_s = {int(g): i for i, g in enumerate(src)}
        loc_t = {int(g): j for j, g in enumerate(tgt)}
        pos, sup_r, sup_c = set(), set(), set()
        for gs in np.flatnonzero(gt_t == t):
            kids = children.get(int(gs), [])
            if not kids or gt2det[gs] < 0 or any(gt2det[k] < 0 for k in kids):
                continue
            i = loc_s[int(gt2det[gs])]
            sup_r.add(i)
            for k in kids:
                j = loc_t[int(gt2det[k])]
                pos.add((i, j))
                sup_c.add(j)
        if not sup_r:
            continue
        pair_set = set(zip(rows.tolist(), cols.tolist(), strict=True))
        stats["gt_edges_usable"] += len(pos & pair_set)
        stats["gt_edges_unreachable"] += len(pos - pair_set)
        y = np.array([(r, c) in pos for r, c in zip(rows, cols, strict=True)], np.float32)
        sup = np.isin(rows, list(sup_r)) | np.isin(cols, list(sup_c))
        samples.append(PairSample(um[src], um[tgt], nodes["feat"][src], nodes["feat"][tgt], nodes["score"][src],
                                  nodes["score"][tgt], nodes["div"][src], rows, cols, y, sup))
        stats["pairs"] += 1
    return samples, stats


def pair_cost(model: EdgeCost, s: PairSample | dict, rows, cols, sigma_um: float, device="cpu") -> torch.Tensor:
    """Learned residual cost g_θ for the given pairs (torch, on ``device``)."""
    get = (lambda k: getattr(s, k)) if isinstance(s, PairSample) else (lambda k: s[k])
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    delta = t((get("um_t")[cols] - get("um_s")[rows]) / sigma_um)
    return model(t(get("f_s")[rows]), t(get("f_t")[cols]), delta, t(get("sc_s")[rows]), t(get("sc_t")[cols]),
                 t(get("div_s")[rows]))


def sample_loss(model: EdgeCost, s: PairSample, eps: float, tau: float, sigma_um: float, split: bool,
                n_iter: int, device="cpu") -> torch.Tensor:
    rows, cols = torch.as_tensor(s.rows, device=device), torch.as_tensor(s.cols, device=device)
    geo = torch.as_tensor(((s.um_s[s.rows] - s.um_t[s.cols]) ** 2).sum(1) / sigma_um**2, device=device)
    C = geo + pair_cost(model, s, s.rows, s.cols, sigma_um, device).double()
    a = torch.as_tensor(1.0 + s.div_s if split else np.ones(len(s.um_s)), device=device)
    b = torch.ones(len(s.um_t), dtype=torch.float64, device=device)
    P = sinkhorn_log_sparse(rows, cols, C, a, b, eps, tau, tau, n_iter=n_iter, tol=0)
    sup = torch.as_tensor(s.sup, device=device)
    y = torch.as_tensor(s.y, device=device).double()
    return F.binary_cross_entropy(P[sup].clamp(1e-6, 1 - 1e-6), y[sup])


def make_extra_cost_fn(model: EdgeCost, frames: list[dict], sigma_um: float):
    """Inference hook for ``track_ot``: frames[t] = dict(um, feat, score, div) of the kept nodes."""
    model.eval()

    def fn(t: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        s = {"um_s": frames[t]["um"], "um_t": frames[t + 1]["um"], "f_s": frames[t]["feat"],
             "f_t": frames[t + 1]["feat"], "sc_s": frames[t]["score"], "sc_t": frames[t + 1]["score"],
             "div_s": frames[t]["div"]}
        with torch.no_grad():
            return pair_cost(model, s, rows, cols, sigma_um).double().numpy()

    return fn


def load_nodes(path, movie_norm: bool = True) -> dict:
    """Selected nodes of one movie. ``movie_norm`` standardises the features over the
    movie's own nodes (instance normalisation): an embryo-wide shift or rescaling of the
    U-Net features — the analogue of the score-scale shift handled by the count model —
    then cancels out."""
    d = np.load(path)
    f = d["feat"].astype(np.float32)
    if movie_norm and len(f):
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    return {k: d[k] for k in ("t", "zyx", "score", "div")} | {"feat": f}


def track_learned(nodes: dict, scale, model: EdgeCost, params) -> tuple[np.ndarray, np.ndarray]:
    """Link a movie's selected nodes with DivOT + learned cost (velocity prior off:
    the learned cost sees the displacement directly)."""
    from dataclasses import replace

    from divot.ot.linker import track_ot

    scale = np.asarray(scale, float)
    T = int(nodes["t"].max()) + 1 if len(nodes["t"]) else 0
    frames, cands = [], []
    for f in range(T):
        k = nodes["t"] == f
        frames.append({"um": nodes["zyx"][k] * scale, "feat": nodes["feat"][k], "score": nodes["score"][k],
                       "div": nodes["div"][k]})
        cands.append((nodes["zyx"][k], nodes["score"][k], nodes["div"][k]))
    fn = make_extra_cost_fn(model, frames, params.sigma_um)
    return track_ot(cands, -np.inf, scale, replace(params, velocity=0.0), extra_cost_fn=fn)


def load_edge_cost(path, device="cpu") -> tuple[EdgeCost, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = EdgeCost(cfg["feat_dim"], cfg["hidden"], relative=not cfg.get("absolute_features", False))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), cfg
