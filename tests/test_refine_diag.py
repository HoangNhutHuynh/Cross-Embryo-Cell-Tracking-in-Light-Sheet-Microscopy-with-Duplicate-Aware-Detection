# Author: Hoang Nhut Huynh
"""Direction A: mean-shift refinement and link diagnostics."""

import numpy as np

from divot.detect.refine import refine_centroids
from divot.diagnostics import link_diagnostics, summarise_diagnostics

SCALE = (1.625, 0.40625, 0.40625)


def _blob(shape, centre, sigma_um=2.0):
    g = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    d2 = sum(((gi - c) * s) ** 2 for gi, c, s in zip(g, centre, SCALE, strict=True))
    return np.exp(-d2 / (2 * sigma_um**2)).astype(np.float32)


def test_refine_recentres_on_blob():
    true = np.array([8.3, 30.6, 41.2])
    frame = _blob((16, 64, 64), true) + 0.01
    start = true + np.array([0.8, 3.0, -3.5])           # ~1.3 / 1.2 / 1.4 µm off per axis
    out = refine_centroids(frame, start[None], SCALE, radius_um=3.0, iters=3)[0]
    err_before = np.linalg.norm((start - true) * SCALE)
    err_after = np.linalg.norm((out - true) * SCALE)
    assert err_after < 0.3 * err_before


def test_link_diagnostics_perfect_and_jittered():
    gt_nodes = np.array([[t, 4.0, 10 + 4 * t, 10.0] for t in range(5)] + [[t, 4.0, 40.0, 10 + 4 * t] for t in range(5)])
    gt_edges = np.array([[i, i + 1] for i in range(4)] + [[i, i + 1] for i in range(5, 9)])
    d = link_diagnostics(gt_nodes[:, 0].astype(int), gt_nodes[:, 1:], gt_nodes, gt_edges, SCALE)
    s = summarise_diagnostics([d])
    assert s["linked_correct"] == 1.0 and s["jitter_p90"] < 1e-9 and s["node_recall"] == 1.0
    rng = np.random.default_rng(0)
    noisy = gt_nodes[:, 1:] + rng.normal(0, 2.0, (10, 3)) / np.array(SCALE)  # ~2 µm per axis
    s2 = summarise_diagnostics([link_diagnostics(gt_nodes[:, 0].astype(int), noisy, gt_nodes, gt_edges, SCALE)])
    assert s2["jitter_p50"] > 1.0


def test_merge_close_peaks_keeps_best_twin_only():
    from divot.detect.refine import merge_close_peaks

    # frame 0: twin peaks 2 µm apart (+ a far cell); frame 1: same twins, must be handled per frame
    zyx = np.array([[4, 20, 20], [4, 25, 20], [4, 60, 60], [4, 20, 20], [4, 25, 20]], float)
    t = np.array([0, 0, 0, 1, 1])
    score = np.array([0.6, 0.9, 0.5, 0.9, 0.6])
    keep = merge_close_peaks(t, zyx, score, SCALE, radius_um=5.0)
    assert keep.tolist() == [False, True, True, True, False]
    assert merge_close_peaks(t, zyx, score, SCALE, radius_um=0.0).all()
    assert merge_close_peaks(t, zyx, score, SCALE, radius_um=1.5).all()   # 2.03 µm apart → both kept


def test_select_on_val_smooth_ignores_isolated_spike():
    from divot.evaluation import select_on_val

    levels = [0.01, 0.02, 0.03, 0.06, 0.08]
    scores = [0.7224, 0.7234, 0.7226, 0.7240, 0.7197]          # hybrid_refined fold-0 shape
    grid = [{"threshold": lv, "div_gate": None, "score": s} for lv, s in zip(levels, scores, strict=True)]
    grid += [{"threshold": lv, "div_gate": 0.9, "score": s - 0.001} for lv, s in zip(levels, scores, strict=True)]
    assert select_on_val([dict(g) for g in grid], "threshold", levels, "max")["threshold"] == 0.06
    best = select_on_val([dict(g) for g in grid], "threshold", levels, "smooth")
    assert best["threshold"] == 0.03 and best["div_gate"] is None


def test_median_nn_um_on_grid():
    from divot.detect.refine import median_nn_um

    # 3×3 grid in y/x with 8 µm spacing (= 19.69 voxels of 0.40625 µm), two frames
    yy, xx = np.meshgrid(np.arange(3) * 8 / 0.40625, np.arange(3) * 8 / 0.40625, indexing="ij")
    pts = np.stack([np.full(9, 4.0), yy.ravel(), xx.ravel()], 1)
    zyx, t = np.vstack([pts, pts]), np.repeat([0, 1], 9)
    assert abs(median_nn_um(t, zyx, SCALE) - 8.0) < 1e-6
    assert np.isnan(median_nn_um(np.array([0]), pts[:1], SCALE))


def test_collect_seeds_split_seed():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("cs", Path(__file__).parents[1] / "scripts" / "collect_seeds.py")
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    assert cs.split_seed("hybrid_g2ctx0_rel_s2") == ("hybrid_g2ctx0_rel", 2)
    assert cs.split_seed("g2_ctx0_s1_hungarian_count") == ("g2_ctx0_hungarian_count", 1)
    assert cs.split_seed("hybrid_refined_s") == ("hybrid_refined_s", 0)        # not a seed token
    assert cs.split_seed("g2det_hungarian_count") == ("g2det_hungarian_count", 0)


def test_node_selection_abs_and_oracle(tmp_path):
    import json

    from divot.detect.infer import Detections
    from divot.detect.selection import NodeSelection

    run = tmp_path / "run"
    (run / "dets").mkdir(parents=True)
    cache = tmp_path / "cache" / "m"
    cache.mkdir(parents=True)
    (cache / "meta.json").write_text(json.dumps({"name": "m", "T_true": 3}))
    np.save(cache / "vol.npy", np.zeros((2, 4, 4, 4), np.float16))
    score = np.array([0.9, 0.8, 0.5, 0.2, 0.1])
    Detections(t=np.zeros(5), zyx=np.zeros((5, 3)), score=score, div=np.zeros(5)).save(run / "dets" / "m.npz")
    sel = NodeSelection(run, run / "dets", tmp_path / "cache", {"ratio": 1.0, "count_model": None})
    assert sel.thresholds(["m"], 0.15, "abs") == {"m": 0.15}
    th = sel.thresholds(["m"], 1.0, "oracle")["m"]
    assert (score > th).sum() == 3
