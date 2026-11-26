# Author: Hoang Nhut Huynh
"""Synthetic dividing-cell movies with DENSE ground truth (go/no-go test for mass-splitting).

Cells move with a persistent (AR(1)) velocity plus jitter, divide with a fixed
per-frame probability (daughters placed ± sep/2 along a random axis), and
disappear when they leave the box. Detections = true positions + noise; the
division probability given to the linker mimics a detector head: dividing
parents score high, others low, with a controllable error rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SynthMovie:
    frames: list[np.ndarray]       # per-frame (n_t, 3) detected positions, µm
    div_prob: list[np.ndarray]     # per-frame (n_t,) division probability given to the linker
    edges: set[tuple[int, int, int]]  # (t, i, j): node i at t → node j at t+1
    parents: set[tuple[int, int]]     # (t, i): node i at t divides between t and t+1


def simulate(n0: int = 150, T: int = 30, box=(60.0, 100.0, 100.0), speed: float = 2.0, persistence: float = 0.8,
             jitter: float = 0.7, div_rate: float = 0.02, sep: float = 6.0, det_noise: float = 0.5,
             div_auc_noise: float = 0.15, seed: int = 0) -> SynthMovie:
    rng = np.random.default_rng(seed)
    box = np.asarray(box)
    pos = rng.uniform(0, box, size=(n0, 3))
    vel = rng.normal(0, speed / np.sqrt(3), size=(n0, 3))
    frames, divp, edges, parents = [], [], set(), set()
    for t in range(T):
        n = len(pos)
        will_div = rng.random(n) < div_rate if t < T - 1 else np.zeros(n, bool)
        frames.append(pos + rng.normal(0, det_noise, pos.shape))
        p = np.where(will_div, rng.beta(8, 2, n), rng.beta(1, 12, n))
        flip = rng.random(n) < div_auc_noise  # detector mistakes
        p[flip] = rng.uniform(0, 1, flip.sum())
        divp.append(p)
        if t == T - 1:
            break
        new_pos, new_vel = [], []
        for i in range(n):
            v = persistence * vel[i] + (1 - persistence) * rng.normal(0, speed / np.sqrt(3), 3)
            x = pos[i] + v + rng.normal(0, jitter, 3)
            kids = [x]
            if will_div[i]:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                kids = [x + axis * sep / 2, x - axis * sep / 2]
                parents.add((t, i))
            for k in kids:
                if np.all(k >= 0) and np.all(k <= box):
                    edges.add((t, i, len(new_pos)))
                    new_pos.append(k)
                    new_vel.append(v)
        pos, vel = np.array(new_pos).reshape(-1, 3), np.array(new_vel).reshape(-1, 3)
    return SynthMovie(frames, divp, edges, parents)


def score_tracking(movie: SynthMovie, nodes: np.ndarray, edges: np.ndarray) -> dict:
    """Edge and division precision/recall/F1 against the dense synthetic GT.

    ``nodes``/``edges`` as returned by the linkers with threshold below every score,
    so node row r corresponds to (t, local index) in frame order.
    """
    t_of = nodes[:, 0].astype(int)
    local = np.zeros(len(nodes), int)
    for t in np.unique(t_of):
        idx = np.flatnonzero(t_of == t)
        local[idx] = np.arange(len(idx))
    pred = {(int(t_of[s]), int(local[s]), int(local[d])) for s, d in edges}
    out_deg: dict[tuple[int, int], int] = {}
    for t, i, _ in pred:
        out_deg[(t, i)] = out_deg.get((t, i), 0) + 1
    pred_par = {k for k, v in out_deg.items() if v >= 2}

    def prf(p: set, g: set) -> tuple[float, float, float]:
        tp = len(p & g)
        pr, rc = tp / max(len(p), 1), tp / max(len(g), 1)
        return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)

    e = prf(pred, movie.edges)
    d = prf(pred_par, movie.parents)
    return {"edge_P": e[0], "edge_R": e[1], "edge_F1": e[2], "div_P": d[0], "div_R": d[1], "div_F1": d[2],
            "n_div_true": len(movie.parents), "n_div_pred": len(pred_par)}
