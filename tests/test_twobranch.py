# Author: Hoang Nhut Huynh
"""Decoupled detector: localisation must not see t±1; cached inference == plain forward."""

import numpy as np
import torch

from divot.detect.dataset import DetectionDataset, collate
from divot.detect.infer import predict_movie
from divot.detect.losses import division_loss, masked_focal_loss
from divot.detect.model import TwoBranchUNet3D, UNet3D, build_detector
from tests.test_detect import _blob_movie, _write_cache


def test_localisation_ignores_neighbour_frames_division_does_not():
    torch.manual_seed(0)
    m = TwoBranchUNet3D(widths=(4, 8), div_widths=(8, 16)).eval()
    x = torch.randn(2, 3, 8, 16, 16)
    x2 = x.clone()
    x2[:, 0] += torch.randn_like(x2[:, 0])
    x2[:, 2] += torch.randn_like(x2[:, 2])
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert a["heat"].shape == (2, 1, 8, 16, 16) and a["offset"].shape == (2, 3, 8, 16, 16)
    assert torch.equal(a["heat"], b["heat"]) and torch.equal(a["offset"], b["offset"])
    assert not torch.allclose(a["div"], b["div"])


def test_div_detach_blocks_trunk_gradient():
    m = TwoBranchUNet3D(widths=(4, 8), div_widths=(8, 16), div_detach=True)
    m(torch.randn(1, 3, 8, 16, 16))["div"].sum().backward()
    assert all(p.grad is None or torch.all(p.grad == 0) for p in m.trunk.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in m.div_net.parameters())


def test_build_detector_backward_compatible():
    assert isinstance(build_detector({"context": 1, "widths": [4, 8]}), UNet3D)
    assert isinstance(build_detector({"context": 1, "widths": [4, 8], "arch": "twobranch"}), TwoBranchUNet3D)


class _Plain(torch.nn.Module):
    """Same weights, but hides per_frame_trunk → predict_movie uses the plain stacked forward."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.stride = m.stride

    def forward(self, x):
        return self.m(x)


def test_cached_inference_matches_plain_forward(tmp_path):
    torch.manual_seed(1)
    vol, nodes, edges = _blob_movie(T=7)
    from divot.detect.cache import load_movie_cache

    c = load_movie_cache(_write_cache(tmp_path, vol, nodes, edges))
    m = TwoBranchUNet3D(widths=(4, 8), div_widths=(8, 16))
    with torch.no_grad():                       # make the random heatmap peaky enough to have detections
        m.trunk.heat.bias.fill_(0.0)
    dev = torch.device("cpu")
    a = predict_movie(m, c, dev, batch=3, floor=0.0, amp=False)
    b = predict_movie(_Plain(m), c, dev, batch=3, floor=0.0, amp=False)
    assert len(a.t) > 0 and len(a.t) == len(b.t)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_allclose(a.zyx, b.zyx, atol=1e-4)
    np.testing.assert_allclose(a.score, b.score, atol=1e-5)
    np.testing.assert_allclose(a.div, b.div, atol=1e-5)


def test_twobranch_overfits_tiny_movie(tmp_path):
    from divot.detect.cache import load_movie_cache
    from divot.detect.metrics import movie_detection_stats

    torch.manual_seed(0)
    vol, nodes, edges = _blob_movie()
    d = _write_cache(tmp_path, vol, nodes, edges)
    ds = DetectionDataset([d], n_samples=8, augment=True, div_frac=0.0, context=1)
    model = TwoBranchUNet3D(widths=(8, 16), div_widths=(8, 16))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(120):
        ds.seed = step
        b = collate([ds[i] for i in range(4)])
        o = model(b["img"])
        loss = masked_focal_loss(o["heat"], b["heat"], b["mask"]) + division_loss(o["div"], b["pts"], b["div"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    c = load_movie_cache(d)
    stats = movie_detection_stats(c, predict_movie(model, c, torch.device("cpu"), amp=False), thr=0.3)
    assert stats["recall_at_k"] >= 0.9, stats


def test_division_head_runs_in_fp32_under_autocast():
    m = TwoBranchUNet3D(widths=(4, 8), div_widths=(8, 16))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        o = m(torch.randn(1, 3, 8, 16, 16))
    assert o["div"].dtype == torch.float32 and o["heat"].dtype == torch.bfloat16


def test_ensemble_of_identical_members_equals_member_and_cached_path(tmp_path):
    import copy

    from divot.detect.cache import load_movie_cache
    from divot.detect.model import EnsembleDetector

    torch.manual_seed(2)
    m = TwoBranchUNet3D(widths=(4, 8), div_widths=(8, 16)).eval()
    with torch.no_grad():
        m.trunk.heat.bias.fill_(0.0)
    ens = EnsembleDetector([m, copy.deepcopy(m)]).eval()
    x = torch.randn(1, 3, 8, 16, 16)
    with torch.no_grad():
        a, b = m(x), ens(x)
    torch.testing.assert_close(torch.sigmoid(a["heat"]), torch.sigmoid(b["heat"]), atol=1e-5, rtol=0)
    torch.testing.assert_close(a["offset"], b["offset"])
    assert ens.per_frame_trunk and ens.stride == m.stride
    vol, nodes, edges = _blob_movie(T=5)
    c = load_movie_cache(_write_cache(tmp_path, vol, nodes, edges))
    da = predict_movie(m, c, torch.device("cpu"), batch=2, floor=0.0, amp=False)
    db = predict_movie(ens, c, torch.device("cpu"), batch=2, floor=0.0, amp=False)
    np.testing.assert_allclose(da.score, db.score, atol=1e-5)
    np.testing.assert_allclose(da.zyx, db.zyx, atol=1e-4)


def test_ensemble_averages_probabilities():
    from divot.detect.model import EnsembleDetector

    class Const(torch.nn.Module):
        stride = 1

        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, x):
            z = torch.full((1, 1, 2, 2, 2), self.v)
            return {"heat": z, "offset": torch.zeros(1, 3, 2, 2, 2), "div": z, "feat": z}

    e = EnsembleDetector([Const(0.0), Const(10.0)])
    p = torch.sigmoid(e(torch.zeros(1))["heat"])
    assert torch.allclose(p, torch.full_like(p, (0.5 + torch.sigmoid(torch.tensor(10.0)).item()) / 2), atol=1e-4)
