# Author: Hoang Nhut Huynh
"""G2b: count model, per-movie thresholds, pseudo-label selection, GT-free training movies."""

import numpy as np
import torch

from divot.detect.cache import load_movie_cache
from divot.detect.count import CountModel, otsu_threshold, per_movie_thresholds
from divot.detect.dataset import DetectionDataset
from divot.detect.infer import Detections, predict_movie
from divot.detect.pseudo import select_pseudo
from tests.test_detect import _blob_movie, _Oracle, _write_cache

SCALE = (1.0, 1.0, 1.0)


def test_count_model_recovers_linear_relation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = 0.8 * X[:, 0] - 0.3 * X[:, 2] + 2.0 + rng.normal(0, 0.01, 60)
    m = CountModel(alpha=0.1).fit(X, y)
    assert np.max(np.abs(m.predict_log(X) - y)) < 0.05
    assert m.loo_mae_log < 0.05
    assert set(m.to_dict()) >= {"w", "b", "mu", "sd", "loo_mae_log"}


def test_per_movie_thresholds_keep_requested_count():
    a = Detections(np.zeros(20, np.int32), np.zeros((20, 3)), np.linspace(0.01, 0.2, 20).astype(np.float32),
                   np.zeros(20, np.float32))
    b = Detections(np.zeros(20, np.int32), np.zeros((20, 3)), np.linspace(0.5, 1.0, 20).astype(np.float32),
                   np.zeros(20, np.float32))
    th = per_movie_thresholds({"a": a, "b": b}, {"a": 10.0, "b": 10.0}, ratio=1.0)
    # very different score scales, same count kept — the point of per-movie calibration
    assert (a.score > th["a"]).sum() == 10 and (b.score > th["b"]).sum() == 10


def test_otsu_matches_scikit_image():
    from skimage.filters import threshold_otsu  # installed with tracksdata

    v = np.concatenate([np.random.default_rng(0).normal(0.1, 0.02, 5000),
                        np.random.default_rng(1).normal(0.8, 0.05, 1000)])
    assert np.isclose(otsu_threshold(v), threshold_otsu(v, nbins=256))
    w = np.random.default_rng(2).gamma(2, 0.1, 20000)
    assert np.isclose(otsu_threshold(w), threshold_otsu(w, nbins=256))


def test_select_pseudo_rules():
    # t=0..2 track at (0,0,0) → supported; isolated blip at t=1 (50,50,50); weak peak; peak on GT
    t = np.array([0, 1, 2, 1, 1, 1, 2])
    zyx = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [50, 50, 50], [20, 20, 20], [80, 80, 80], [80, 81, 80]], float)
    score = np.array([0.9, 0.9, 0.9, 0.9, 0.2, 0.9, 0.9], np.float32)
    d = Detections(t.astype(np.int32), zyx, score, np.zeros(7, np.float32))
    gt = np.array([[1, 80, 80, 80], [2, 80, 81, 80]], float)
    ok = select_pseudo(d, SCALE, tau=0.5, temporal_um=4.0, gt_nodes=gt, gt_exclusion_um=6.0)
    assert ok.tolist() == [True, True, True, False, False, False, False]
    ok_no_gt = select_pseudo(d, SCALE, tau=0.5, temporal_um=4.0)
    assert ok_no_gt[5] and ok_no_gt[6]   # without GT the supported pair is kept


def test_unlabelled_movie_uses_only_pseudo(tmp_path):
    vol, nodes, edges = _blob_movie()
    d = _write_cache(tmp_path, vol, nodes, edges)
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    np.savez(pseudo / "movie.npz", t=np.array([0, 0]), zyx_ds=np.array([[5.0, 5.0, 5.0], [6.0, 7.0, 7.0]]),
             score=np.array([0.9, 0.9]), bg_thr=0.123)
    ds = DetectionDataset([d], 4, augment=False, gt_movies=set(), pseudo_dir=pseudo)
    c = load_movie_cache(d)
    zyx, div, bg = ds._frame_labels(0, c, 0)
    assert len(zyx) == 2 and np.all(div == -1) and bg == 0.123      # GT and GT-derived bg_thr never used
    assert ds.frames == [(0, 0)] and ds.div_frames == []
    ds_gt = DetectionDataset([d], 4, augment=False, gt_movies={"movie"}, pseudo_dir=pseudo)
    zyx2, _, bg2 = ds_gt._frame_labels(0, c, 0)
    assert len(zyx2) == 6 + 2 and bg2 == c.meta["bg_thr"]            # labelled movie: GT + pseudo


def test_predict_movie_takes_division_from_div_model(tmp_path):
    vol = np.zeros((1, 8, 8, 8))
    c = load_movie_cache(_write_cache(tmp_path, vol, np.array([[0, 3.0, 9.5, 21.5]]), np.zeros((0, 2), int)))

    class _Div(torch.nn.Module):
        def forward(self, x):
            return {"div": torch.full((x.shape[0], 1, *x.shape[2:]), 5.0)}

    det = predict_movie(_Oracle((3, 2, 5), (0, 0, 0)), c, torch.device("cpu"), amp=False, div_model=_Div())
    assert det.div[0] > 0.99


def test_count_features_invariant_to_score_rescaling(tmp_path):
    """The cross-embryo failure was a global score shift; peak-count features must not see it."""
    from divot.detect.count import REL_LEVELS, movie_features

    vol, nodes, edges = _blob_movie()
    c = load_movie_cache(_write_cache(tmp_path, vol, nodes, edges))
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 500).astype(np.float32)
    d1 = Detections(rng.integers(0, c.T, 500).astype(np.int32), np.zeros((500, 3)), s, np.zeros(500, np.float32))
    d2 = Detections(d1.t, d1.zyx, s * 0.3, d1.div)   # same ranking, scores scaled down
    np.testing.assert_allclose(movie_features(c, d1)[: len(REL_LEVELS)], movie_features(c, d2)[: len(REL_LEVELS)])
