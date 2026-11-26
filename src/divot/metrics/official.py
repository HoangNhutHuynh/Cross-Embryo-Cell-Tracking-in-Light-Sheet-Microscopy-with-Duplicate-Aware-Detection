# Author: Hoang Nhut Huynh
"""Thin wrapper around the OFFICIAL competition metric (``tracking_cellmot``).

G0 rule: the metric is wrapped, never reimplemented — parity with Kaggle is by
construction. Final score per the spec:

    score = adjusted_edge_jaccard + 0.1 * division_jaccard

where edge/division TP/FP/FN are micro-averaged across movies and the adjusted
edge Jaccard is weight-averaged by sample size (see metrics.md of
royerlab/kaggle-cell-tracking-competition).
"""

from __future__ import annotations

from dataclasses import dataclass

from tracking_cellmot.metrics import (
    evaluate,
    node_recall,
    per_sample_metrics,
    summarise,
)

DIVISION_WEIGHT = 0.1
MAX_MATCH_DISTANCE_UM = 7.0


@dataclass
class PairResult:
    """Per-movie metric row (keys of ``tracking_cellmot.metrics.METRIC_COLUMNS``)."""

    name: str
    row: dict

    @property
    def edge_jaccard(self) -> float:
        return self.row["edge_jaccard"]

    @property
    def adj_edge_jaccard(self) -> float:
        return self.row["adj_edge_jaccard"]

    @property
    def division_jaccard(self) -> float:
        tp, fp, fn = (self.row[f"division_{k}"] for k in ("tp", "fp", "fn"))
        denom = tp + fp + fn
        return tp / denom if denom > 0 else float("nan")


def evaluate_pair(
    pred_graph,
    gt_graph,
    *,
    name: str,
    scale: tuple[float, float, float],
    n_total: float,
    max_distance: float = MAX_MATCH_DISTANCE_UM,
) -> PairResult:
    """Score one predicted graph against one GT graph.

    Parameters
    ----------
    pred_graph, gt_graph
        tracksdata graphs with node attrs (t, z, y, x) in voxel units.
        NOTE: matching attributes are written onto ``pred_graph`` in place
        (official behaviour) — pass a copy if you need it pristine.
    scale
        (Z, Y, X) voxel size in µm; converts voxel coords to physical distance
        for the 7 µm matching radius.
    n_total
        ``estimated_number_of_nodes`` (T_true) from the GT GEFF metadata.
    """
    er = evaluate(pred_graph, gt_graph, scale=scale, max_distance=max_distance)
    # Same guard as the host's scripts/evaluate.py: an empty prediction is never
    # matched, so node_recall would fail on the missing match attributes.
    if pred_graph.num_edges() > 0 and pred_graph.num_nodes() > 0:
        recall = node_recall(pred_graph, gt_graph)
    else:
        recall = 0.0
    return PairResult(name=name, row=per_sample_metrics(er, n_total=n_total, node_recall=recall))


def score_movies(results: list[PairResult]) -> dict:
    """Aggregate per-movie rows into the run-level score (official micro-averaging)."""
    return summarise([r.row for r in results])
