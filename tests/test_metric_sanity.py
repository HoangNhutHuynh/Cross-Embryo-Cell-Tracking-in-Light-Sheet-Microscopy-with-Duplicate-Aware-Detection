# Author: Hoang Nhut Huynh
"""Sanity checks of the wrapped OFFICIAL metric on synthetic lineages.

Scale is (1, 1, 1) so voxel units are µm and the 7 µm radius is explicit.
"""

import math

from divot.metrics.official import evaluate_pair, score_movies
from tests.conftest import build_graph

SCALE = (1.0, 1.0, 1.0)


def _pair(nodes, edges, pred_nodes=None, pred_edges=None):
    gt, _ = build_graph(nodes, edges)
    pred, _ = build_graph(pred_nodes or nodes, pred_edges or edges)
    return pred, gt


def test_perfect_prediction_scores_one(lineage_with_division):
    nodes, edges = lineage_with_division
    pred, gt = _pair(nodes, edges)
    # n_total == num GT nodes → no node-count penalty
    res = evaluate_pair(pred, gt, name="perfect", scale=SCALE, n_total=6.0)
    assert res.edge_jaccard == 1.0
    assert res.adj_edge_jaccard == 1.0
    assert res.row["division_tp"] == 1
    assert res.row["division_fn"] == 0
    summary = score_movies([res])
    assert math.isclose(summary["score"], 1.0 + 0.1 * 1.0, rel_tol=1e-9)


def test_missing_edge_lowers_jaccard(lineage_with_division):
    nodes, edges = lineage_with_division
    pred, gt = _pair(nodes, edges, pred_edges=edges[:-1])  # drop C1→E
    res = evaluate_pair(pred, gt, name="drop_edge", scale=SCALE, n_total=6.0)
    assert res.edge_jaccard == 4 / 5  # TP=4, FN=1, FP=0


def test_missed_division_counts_fn(lineage_with_division):
    nodes, edges = lineage_with_division
    # keep only the C1 branch: no fork in the prediction
    keep = [("A", "B"), ("B", "C1"), ("C1", "E")]
    pred_nodes = {k: v for k, v in nodes.items() if k in {"A", "B", "C1", "E"}}
    pred, gt = _pair(nodes, edges, pred_nodes=pred_nodes, pred_edges=keep)
    res = evaluate_pair(pred, gt, name="no_fork", scale=SCALE, n_total=6.0)
    assert res.row["division_tp"] == 0
    assert res.row["division_fn"] == 1


def test_node_count_penalty():
    """Overshooting n_total shrinks the adjusted Jaccard: J·(1 − 0.1·(T_pred−T_true)/T_true)."""
    nodes = {
        "A": {"t": 0, "z": 0.0, "y": 0.0, "x": 0.0},
        "B": {"t": 1, "z": 0.0, "y": 1.0, "x": 0.0},
    }
    edges = [("A", "B")]
    # prediction adds spurious far-away nodes (unmatched → not FPs, but counted in T_pred)
    pred_nodes = dict(nodes)
    for i in range(2):
        pred_nodes[f"junk{i}"] = {"t": 0, "z": 100.0 + i * 50, "y": 0.0, "x": 0.0}
    pred, gt = _pair(nodes, edges, pred_nodes=pred_nodes)
    res = evaluate_pair(pred, gt, name="penalty", scale=SCALE, n_total=2.0)
    assert res.edge_jaccard == 1.0
    expected = max(0.0, 1.0 * (1 - 0.1 * (4 - 2) / 2))
    assert math.isclose(res.adj_edge_jaccard, expected, rel_tol=1e-9)


def test_matching_radius_boundary():
    """A predicted node 8 µm away must NOT match (7 µm radius) → edge becomes FN."""
    nodes = {
        "A": {"t": 0, "z": 0.0, "y": 0.0, "x": 0.0},
        "B": {"t": 1, "z": 0.0, "y": 1.0, "x": 0.0},
    }
    edges = [("A", "B")]
    pred_nodes = {
        "A": {"t": 0, "z": 0.0, "y": 0.0, "x": 0.0},
        "B": {"t": 1, "z": 0.0, "y": 9.0, "x": 0.0},  # 8 µm from GT B
    }
    pred, gt = _pair(nodes, edges, pred_nodes=pred_nodes)
    res = evaluate_pair(pred, gt, name="radius", scale=SCALE, n_total=2.0)
    assert res.row["edge_tp"] == 0
    assert res.row["edge_fn"] == 1


def test_empty_prediction_scores_zero_not_crash(lineage_with_division):
    """Regression: an empty predicted graph must score 0 (host behaviour), not raise."""
    nodes, edges = lineage_with_division
    gt, _ = build_graph(nodes, edges)
    empty, _ = build_graph({}, [])
    res = evaluate_pair(empty, gt, name="empty", scale=SCALE, n_total=6.0)
    assert res.row["edge_tp"] == 0 and res.row["edge_fn"] == 5
    assert res.row["node_recall"] == 0.0


def test_nodes_but_no_edges_scores_zero_not_crash(lineage_with_division):
    nodes, edges = lineage_with_division
    gt, _ = build_graph(nodes, edges)
    pred, _ = build_graph(nodes, [])
    res = evaluate_pair(pred, gt, name="edgeless", scale=SCALE, n_total=6.0)
    assert res.row["edge_tp"] == 0 and res.row["node_recall"] == 0.0
