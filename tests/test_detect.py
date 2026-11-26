# Author: Hoang Nhut Huynh
"""G2 detector: coordinates, labels, targets, loss masking, model I/O, inference, overfit."""

import json

import numpy as np
import torch

from divot.detect.cache import block_mean, division_labels, ds_to_full, full_to_ds, load_movie_cache
from divot.detect.dataset import DetectionDataset, collate
from divot.detect.infer import Detections, calibrate_threshold, predict_movie
from divot.detect.losses import division_loss, masked_focal_loss
from divot.detect.metrics import auroc, movie_detection_stats
from divot.detect.model import UNet3D
from divot.detect.targets import make_targets

DS = (1, 4, 4)


# ---------------------------------------------------------------- coordinates & labels
def test_ds_roundtrip_and_block_centre():
    p = np.array([[3.0, 17.5, 101.25]])
    np.testing.assert_allclose(ds_to_full(full_to_ds(p, DS), DS), p)
    frame = np.zeros((2, 16, 16), np.float32)
    frame[1, 8:12, 4:8] = 1.0                         # one bright 4x4 block → ds voxel (1, 2, 1)
    b = block_mean(frame, DS)
    assert np.unravel_index(b.argmax(), b.shape) == (1, 2, 1)
    np.testing.assert_allclose(ds_to_full(np.array([[1, 2, 1]]), DS), [[1, 9.5, 5.5]])  # block centre


def test_division_labels():
    # A→B→(C1→E, C2→D)   and an independent chain X→Y→Z
    A, B, C1, C2, D, E, X, Y, Z = range(9)
    edges = np.array([[A, B], [B, C1], [B, C2], [C2, D], [C1, E], [X, Y], [Y, Z]])
    lab = division_labels(9, edges)
    assert lab[B] == 1
    assert lab[A] == -1 and lab[C1] == -1 and lab[C2] == -1   # ±1-frame tolerance → ambiguous
    assert lab[D] == -1 and lab[E] == -1 and lab[Z] == -1     # no successor → unknown
    assert lab[X] == 0 and lab[Y] == 0


# ---------------------------------------------------------------- targets & losses
def test_targets_mask_sparse_gt():
    img = np.zeros((16, 16, 16), np.float32)
    img[8, 4, 4] = img[8, 12, 12] = 50.0                 # two bright cells, only one annotated
    gt = np.array([[8.2, 4.0, 3.9]])
    tg = make_targets(img.shape, gt, np.array([0]), img, bg_thr=0.05, voxel_um=(1.625,) * 3)
    assert tg.heat[8, 4, 4] == 1.0 and tg.heat.max() == 1.0
    np.testing.assert_allclose(tg.offsets, [[0.2, 0.0, -0.1]], atol=1e-6)
    assert tg.mask[8, 4, 4] == 1                          # annotated centre: supervised
    assert tg.mask[8, 12, 12] == 0                        # bright but unannotated: IGNORED
    assert tg.mask[0, 0, 0] == 1                          # dark background: negative


def test_masked_focal_loss_ignores_masked_voxels():
    target = torch.zeros(1, 1, 8, 8, 8)
    target[0, 0, 4, 4, 4] = 1.0
    mask = torch.ones_like(target)
    mask[..., :2, :, :] = 0
    logits = torch.zeros_like(target, requires_grad=True)
    masked_focal_loss(logits, target, mask).backward()
    assert torch.all(logits.grad[..., :2, :, :] == 0)
    assert torch.any(logits.grad[..., 2:, :, :] != 0)


def test_division_loss_ignores_ambiguous():
    logits = torch.zeros(1, 1, 4, 4, 4, requires_grad=True)
    pts = torch.tensor([[0, 1, 1, 1], [0, 2, 2, 2]])
    assert division_loss(logits, pts, torch.tensor([-1, -1])).item() == 0.0
    division_loss(logits, pts, torch.tensor([1, -1])).backward()
    assert logits.grad[0, 0, 1, 1, 1] != 0 and logits.grad[0, 0, 2, 2, 2] == 0


# ---------------------------------------------------------------- model & inference
def test_unet_shapes():
    m = UNet3D(in_ch=3, widths=(4, 8, 16))
    o = m(torch.randn(2, 3, 16, 16, 16))
    assert o["heat"].shape == (2, 1, 16, 16, 16) and o["offset"].shape == (2, 3, 16, 16, 16)
    assert m.stride == 4


class _Oracle(torch.nn.Module):
    """Emits a heat peak at a fixed ds voxel with a fixed sub-voxel offset."""
    stride = 1

    def __init__(self, peak, off):
        super().__init__()
        self.peak, self.off = peak, off

    def forward(self, x):
        b, _, z, y, w = x.shape
        heat = torch.full((b, 1, z, y, w), -10.0)
        heat[:, 0, self.peak[0], self.peak[1], self.peak[2]] = 10.0
        off = torch.zeros(b, 3, z, y, w)
        off[:, :, self.peak[0], self.peak[1], self.peak[2]] = torch.tensor(self.off)
        return {"heat": heat, "offset": off, "div": torch.zeros(b, 1, z, y, w)}


def _write_cache(tmp_path, vol, nodes_full, edges, t_true=None, scale=(1.625, 0.40625, 0.40625)):
    d = tmp_path / "movie"
    d.mkdir()
    np.save(d / "vol.npy", vol.astype(np.float16))
    np.savez(d / "gt.npz", nodes=nodes_full, nodes_ds=full_to_ds(nodes_full[:, 1:], DS), edges=edges,
             div=division_labels(len(nodes_full), edges))
    meta = {"name": "movie", "ds": list(DS), "scale_full": list(scale),
            "scale_ds": [s * k for s, k in zip(scale, DS)], "T_true": t_true or len(nodes_full), "bg_thr": 0.05}
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def test_predict_movie_maps_to_full_resolution(tmp_path):
    vol = np.zeros((2, 8, 8, 8))
    nodes = np.array([[0, 3.0, 9.5, 21.5], [1, 3.0, 9.5, 21.5]])
    c = load_movie_cache(_write_cache(tmp_path, vol, nodes, np.array([[0, 1]])))
    det = predict_movie(_Oracle((3, 2, 5), (0.25, 0.5, -0.25)), c, torch.device("cpu"), amp=False)
    assert len(det.t) == 2
    np.testing.assert_allclose(det.zyx[0], [3.25, 2.5 * 4 + 1.5, 4.75 * 4 + 1.5])
    stats = movie_detection_stats(c, det, thr=0.5)
    assert stats["recall"] == 1.0 and stats["count_ratio"] == 1.0


def test_calibrate_threshold_hits_target_count():
    d = Detections(np.zeros(10, np.int32), np.zeros((10, 3)), np.linspace(0.1, 1.0, 10).astype(np.float32),
                   np.zeros(10, np.float32))
    assert (d.score > calibrate_threshold([d], [5.0], 1.0)).sum() == 5
    assert (d.score > calibrate_threshold([d], [50.0], 1.0)).sum() == 10   # more requested than available


def test_auroc():
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == 1.0
    assert auroc(np.array([0.1, 0.9]), np.array([1, 0])) == 0.0
    assert np.isnan(auroc(np.array([0.5]), np.array([1])))


# ---------------------------------------------------------------- end-to-end overfit
def _blob_movie(T=4, shape=(16, 32, 32), n=6, seed=0):
    rng = np.random.default_rng(seed)
    vol = np.zeros((T, *shape), np.float32)
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    pos = rng.uniform([3, 5, 5], np.array(shape) - [3, 5, 5], size=(n, 3))
    nodes = []
    for t in range(T):
        p = pos + rng.normal(0, 0.3, pos.shape)
        for q in p:
            vol[t] += np.exp(-((zz - q[0]) ** 2 + (yy - q[1]) ** 2 + (xx - q[2]) ** 2) / (2 * 1.2**2))
            nodes.append([t, *ds_to_full(q[None], DS)[0]])
    edges = np.array([[i, i + n] for i in range((T - 1) * n)])
    return vol, np.array(nodes), edges


def test_overfit_tiny_movie(tmp_path):
    """Pipeline sanity: dataset → targets → masked loss → model → inference → recall@K."""
    torch.manual_seed(0)
    vol, nodes, edges = _blob_movie()
    d = _write_cache(tmp_path, vol, nodes, edges)
    ds = DetectionDataset([d], n_samples=8, augment=True, div_frac=0.0)
    model = UNet3D(in_ch=3, widths=(8, 16))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(120):
        ds.seed = step
        b = collate([ds[i] for i in range(4)])
        o = model(b["img"])
        loss = masked_focal_loss(o["heat"], b["heat"], b["mask"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    c = load_movie_cache(d)
    stats = movie_detection_stats(c, predict_movie(model, c, torch.device("cpu"), amp=False), thr=0.3)
    assert stats["recall_at_k"] >= 0.9, stats
