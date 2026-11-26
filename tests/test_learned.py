# Author: Hoang Nhut Huynh
"""G3d: feature sampling, label construction, zero-init equivalence, learning through Sinkhorn."""

import numpy as np
import torch

from divot.detect.cache import ds_to_full, load_movie_cache
from divot.detect.infer import sample_features
from divot.ot.learned import EdgeCost, PairSample, build_samples, sample_loss, track_learned
from divot.ot.linker import OTParams, track_ot
from tests.test_detect import _write_cache

DS = (1, 4, 4)


class _CoordFeat(torch.nn.Module):
    """feat channels = (z, y, x) index of each voxel → sampling must return the coordinates."""
    stride = 1

    def forward(self, x):
        b, _, z, y, w = x.shape
        zz, yy, ww = torch.meshgrid(torch.arange(z), torch.arange(y), torch.arange(w), indexing="ij")
        f = torch.stack([zz, yy, ww]).float()[None].expand(b, -1, -1, -1, -1)
        return {"feat": f}


def test_sample_features_axis_order_and_interpolation(tmp_path):
    c = load_movie_cache(_write_cache(tmp_path, np.zeros((2, 8, 8, 8)), np.zeros((0, 4)), np.zeros((0, 2), int)))
    ds_pts = np.array([[1.5, 2.25, 6.0], [3.0, 0.0, 4.75], [6.5, 7.0, 0.5]])
    t = np.array([0, 1, 1])
    f = sample_features(_CoordFeat(), c, t, ds_to_full(ds_pts, DS), torch.device("cpu"), amp=False)
    np.testing.assert_allclose(f, ds_pts, atol=1e-5)


def test_build_samples_labels():
    # frame 0: det0 (GT parent), det1 (unannotated); frame 1: det0, det1 children of a division
    nodes = {"t": np.array([0, 0, 1, 1]), "zyx": np.array([[0, 0, 0], [0, 20, 0], [0, 2, 0], [0, -2, 0]], float),
             "score": np.ones(4), "div": np.array([0.9, 0.1, 0.0, 0.0]), "feat": np.zeros((4, 3), np.float32)}
    gt = np.array([[0, 0, 0.3, 0], [1, 0, 2, 0], [1, 0, -2, 0]], float)
    samples, st = build_samples(nodes, gt, np.array([[0, 1], [0, 2]]), (1, 1, 1), gate_um=10)
    assert len(samples) == 1 and st["gt_edges_usable"] == 2 and st["gt_edges_unreachable"] == 0
    s = samples[0]
    lab = {(r, c): (y, m) for r, c, y, m in zip(s.rows, s.cols, s.y, s.sup, strict=True)}
    assert lab[(0, 0)] == (1.0, True) and lab[(0, 1)] == (1.0, True)
    assert all(not m for (r, _), (_, m) in lab.items() if r == 1)   # the unannotated det is never supervised


def test_zero_init_equals_fixed_cost_divot():
    rng = np.random.default_rng(0)
    nodes = {"t": np.repeat(np.arange(4), 30), "zyx": rng.uniform(0, 60, (120, 3)), "score": rng.uniform(0.3, 1, 120),
             "div": rng.uniform(0, 1, 120), "feat": rng.normal(size=(120, 5)).astype(np.float32)}
    p = OTParams(velocity=0.0)
    _, e_learned = track_learned(nodes, (1, 1, 1), EdgeCost(5), p)
    cands = [(nodes["zyx"][nodes["t"] == f], nodes["score"][nodes["t"] == f], nodes["div"][nodes["t"] == f])
             for f in range(4)]
    _, e_fixed = track_ot(cands, -np.inf, (1, 1, 1), p)
    np.testing.assert_array_equal(e_learned, e_fixed)


def _crossing_sample(rng, fa, fb):
    """Geometry says A→B', B→A' (2 µm vs 4 µm) — only the features reveal the truth."""
    um_s = np.array([[0.0, 0, 0], [0, 6, 0]]) + rng.normal(0, 0.2, (2, 3))
    um_t = np.array([[0.0, 4, 0], [0, 2, 0]]) + rng.normal(0, 0.2, (2, 3))
    f_s = np.stack([fa, fb]) + rng.normal(0, 0.1, (2, 4))
    f_t = np.stack([fa, fb]) + rng.normal(0, 0.1, (2, 4))
    rows, cols = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    y = np.array([1, 0, 0, 1], np.float32)
    return PairSample(um_s, um_t, f_s.astype(np.float32), f_t.astype(np.float32), np.ones(2), np.ones(2),
                      np.zeros(2), rows, cols, y, np.ones(4, bool))


def test_learning_through_sinkhorn_fixes_geometric_mistakes():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    fa, fb = rng.normal(size=4) * 2, rng.normal(size=4) * 2
    model = EdgeCost(4, hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    def accuracy() -> float:
        ok = 0
        for _ in range(50):
            s = _crossing_sample(rng, fa, fb)
            nodes = {"t": np.array([0, 0, 1, 1]), "zyx": np.vstack([s.um_s, s.um_t]), "score": np.ones(4),
                     "div": np.zeros(4), "feat": np.vstack([s.f_s, s.f_t])}
            _, e = track_learned(nodes, (1, 1, 1), model, OTParams(velocity=0.0))
            ok += sorted(map(tuple, e.tolist())) == [(0, 2), (1, 3)]
        return ok / 50

    assert accuracy() < 0.2                       # zero-init = geometry → wrong
    for _ in range(150):
        loss = torch.stack([sample_loss(model, _crossing_sample(rng, fa, fb), 0.05, 10.0, 5.0, True, 50)
                            for _ in range(4)]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert accuracy() > 0.9                       # gradients through the unrolled Sinkhorn fixed it


def test_movie_norm_and_relative_features_cancel_embryo_shift(tmp_path):
    """An embryo-wide affine change of the U-Net features must not change the learned cost."""
    from divot.ot.learned import load_nodes, pair_cost

    rng = np.random.default_rng(1)
    f = rng.normal(size=(40, 6)).astype(np.float32)
    base = {"t": np.repeat([0, 1], 20), "zyx": rng.uniform(0, 30, (40, 3)), "score": np.ones(40), "div": np.zeros(40)}
    np.savez(tmp_path / "a.npz", feat=f, **base)
    np.savez(tmp_path / "b.npz", feat=f * 2.5 + 7.0, **base)   # same cells, shifted/rescaled appearance
    model = EdgeCost(6, hidden=16)
    torch.nn.init.normal_(model.net[-1].weight)                 # non-trivial cost
    rows, cols = np.arange(20), np.arange(20)
    costs = []
    for name in ("a", "b"):
        nd = load_nodes(tmp_path / f"{name}.npz")
        s = {"um_s": nd["zyx"][:20], "um_t": nd["zyx"][20:], "f_s": nd["feat"][:20], "f_t": nd["feat"][20:],
             "sc_s": np.ones(20), "sc_t": np.ones(20), "div_s": np.zeros(20)}
        costs.append(pair_cost(model, s, rows, cols, 5.0).detach().numpy())
    np.testing.assert_allclose(costs[0], costs[1], atol=1e-4)
