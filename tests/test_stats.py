# Author: Hoang Nhut Huynh
"""Paired bootstrap must reproduce the OFFICIAL aggregation on the full sample."""

import numpy as np

from divot.stats import MovieTable, paired_bootstrap, scores_weighted, split_seed


def _rows(rng, n):
    rows = []
    for i in range(n):
        tp, fp, fn = rng.integers(5, 60, 3)
        dtp, dfp, dfn = (rng.integers(0, 3, 3) if i % 3 == 0 else (0, 0, 0))
        adj = tp / (tp + fp + fn) * (1 - 0.1 * rng.uniform(-0.2, 0.2))
        rows.append({"movie": f"m{i}", "edge_tp": tp, "edge_fp": fp, "edge_fn": fn, "division_tp": dtp,
                     "division_fp": dfp, "division_fn": dfn, "num_pred_nodes": 100, "node_recall": 0.9,
                     "total_node_ratio": 0.0, "edge_jaccard": tp / (tp + fp + fn), "adj_edge_jaccard": adj})
    return rows


def _table(rows):
    a = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    return MovieTable([r["movie"] for r in rows], a("edge_tp") + a("edge_fp") + a("edge_fn"), a("adj_edge_jaccard"),
                      a("division_tp"), a("division_fp"), a("division_fn"))


def test_full_sample_equals_official_summarise():
    from tracking_cellmot.metrics import summarise

    rows = _rows(np.random.default_rng(0), 40)
    official = summarise([{k: v for k, v in r.items() if k != "movie"} for r in rows])["score"]
    ours = scores_weighted(_table(rows), np.ones((1, 40)))[0]
    assert abs(official - ours) < 1e-12


def test_metric_terms_match_official_summarise():
    from tracking_cellmot.metrics import summarise

    rows = _rows(np.random.default_rng(2), 30)
    off = summarise([{k: v for k, v in r.items() if k != "movie"} for r in rows])
    t, full = _table(rows), np.ones((1, 30))
    assert abs(scores_weighted(t, full, "edge")[0] - off["adj_edge_jaccard"]) < 1e-12
    assert abs(scores_weighted(t, full, "div")[0] - off["division_jaccard"]) < 1e-12


def test_paired_bootstrap_detects_clear_gain_and_identity():
    rng = np.random.default_rng(1)
    rows = _rows(rng, 60)
    better = [dict(r, adj_edge_jaccard=min(1.0, r["adj_edge_jaccard"] + 0.05)) for r in rows]
    r = paired_bootstrap([_table(better)], [_table(rows)], n_boot=2000)
    assert r["delta"] > 0.04 and r["ci_lo"] > 0 and r["p_two_sided"] < 0.01 and r["wins"] >= 55
    same = paired_bootstrap([_table(rows)], [_table(rows)], n_boot=500)
    assert abs(same["delta"]) < 1e-12 and same["ties"] == 60


def test_split_seed_shared():
    assert split_seed("hybrid_g2ctx0_rel_s2") == ("hybrid_g2ctx0_rel", 2)
