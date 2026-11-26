# Author: Hoang Nhut Huynh
"""Detection metrics against sparse GT (all distances in µm)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from divot.detect.cache import MovieCache
from divot.detect.infer import Detections


def match(gt_um: np.ndarray, pred_um: np.ndarray, radius: float = 7.0) -> np.ndarray:
    """Optimal 1:1 matching within ``radius``; returns pred index per GT (-1 = unmatched)."""
    out = np.full(len(gt_um), -1, dtype=np.int64)
    if len(gt_um) == 0 or len(pred_um) == 0:
        return out
    d = cdist(gt_um, pred_um)
    cost = np.where(d <= radius, d, 1e6)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e6
    out[r[ok]] = c[ok]
    return out


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann–Whitney AUROC; NaN if one class is absent."""
    scores, labels = np.asarray(scores, float), np.asarray(labels).astype(bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def movie_detection_stats(cache: MovieCache, dets: Detections, thr: float, radius: float = 7.0) -> dict:
    """Counts for one movie: recall at ``thr``, recall@K (K = T_true / T per frame),
    predicted/estimated node ratio, and (score, label) pairs for division AUROC."""
    scale = np.asarray(cache.meta["scale_full"])
    t_true = cache.meta.get("T_true") or float("nan")
    k_frame = int(round(t_true / cache.T)) if t_true == t_true else 0
    n_gt = n_hit = n_hit_k = 0
    div_s, div_y = [], []
    for t in np.unique(cache.nodes[:, 0]).astype(int):
        g = cache.nodes[:, 0] == t
        gt_um = cache.nodes[g, 1:] * scale
        f = dets.t == t
        pz, ps, pdv = dets.zyx[f], dets.score[f], dets.div[f]
        keep = ps > thr
        m = match(gt_um, pz[keep] * scale, radius)
        n_gt += len(gt_um)
        n_hit += int((m >= 0).sum())
        if k_frame:
            top = np.argsort(-ps)[:k_frame]
            n_hit_k += int((match(gt_um, pz[top] * scale, radius) >= 0).sum())
        lab = cache.div[g]
        sel = (lab >= 0) & (m >= 0)
        div_s.append(pdv[keep][m[sel]])
        div_y.append(lab[sel])
    n_pred = int((dets.score > thr).sum())
    return {"movie": cache.name, "n_gt": n_gt, "n_hit": n_hit, "n_hit_at_k": n_hit_k,
            "n_pred": n_pred, "T_true": t_true,
            "recall": n_hit / max(n_gt, 1), "recall_at_k": n_hit_k / max(n_gt, 1),
            "count_ratio": n_pred / t_true if t_true == t_true and t_true > 0 else float("nan"),
            "_div_s": np.concatenate(div_s) if div_s else np.zeros(0),
            "_div_y": np.concatenate(div_y) if div_y else np.zeros(0)}


def summarise_detection(rows: list[dict]) -> dict:
    n_gt = sum(r["n_gt"] for r in rows)
    ds = np.concatenate([r["_div_s"] for r in rows]) if rows else np.zeros(0)
    dy = np.concatenate([r["_div_y"] for r in rows]) if rows else np.zeros(0)
    t_true = sum(r["T_true"] for r in rows if r["T_true"] == r["T_true"])
    return {"movies": len(rows), "n_gt": n_gt,
            "recall": sum(r["n_hit"] for r in rows) / max(n_gt, 1),
            "recall_at_k": sum(r["n_hit_at_k"] for r in rows) / max(n_gt, 1),
            "count_ratio": sum(r["n_pred"] for r in rows) / t_true if t_true else float("nan"),
            "div_auroc": auroc(ds, dy), "div_pos": int(dy.sum()), "div_neg": int((dy == 0).sum())}
