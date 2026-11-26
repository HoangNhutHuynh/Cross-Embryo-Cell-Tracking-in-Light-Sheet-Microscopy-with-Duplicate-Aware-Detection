# Author: Hoang Nhut Huynh
"""Whole-movie inference: heatmap peaks → cell centres in FULL-resolution voxels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from divot.detect.cache import MovieCache, ds_to_full
from divot.detect.dataset import frame_stack


@dataclass
class Detections:
    t: np.ndarray        # (N,) int
    zyx: np.ndarray      # (N,3) full-res voxel coords
    score: np.ndarray    # (N,) heat probability
    div: np.ndarray      # (N,) division probability

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=self.t, zyx=self.zyx, score=self.score, div=self.div)

    @classmethod
    def load(cls, path: Path) -> "Detections":
        d = np.load(path)
        return cls(d["t"], d["zyx"], d["score"], d["div"])

    def above(self, thr: float) -> "Detections":
        k = self.score > thr
        return Detections(self.t[k], self.zyx[k], self.score[k], self.div[k])

    def frame_candidates(self, T: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Per-frame (coords, score, div) — the input format of the B0 linker."""
        return [(self.zyx[self.t == t], self.score[self.t == t], self.div[self.t == t]) for t in range(T)]


def _pad_to(x: torch.Tensor, m: int) -> tuple[torch.Tensor, tuple[int, int, int]]:
    z, y, w = x.shape[-3:]
    pz, py, pw = (-z) % m, (-y) % m, (-w) % m
    return F.pad(x, (0, pw, 0, py, 0, pz)), (z, y, w)


class _FrameFeatureCache:
    """Per-frame trunk features of a TwoBranchUNet3D, each frame computed ONCE per movie
    (consecutive t share frames), kept only while a later t can still need them."""

    def __init__(self, model, cache: MovieCache, device: torch.device, use_amp: bool):
        self.model, self.cache, self.device, self.use_amp = model, cache, device, use_amp
        self.feats: dict[int, torch.Tensor] = {}
        self.size = None

    def get(self, frames: list[int]) -> dict[int, torch.Tensor]:
        todo = [f for f in frames if f not in self.feats]
        if todo:
            x = torch.from_numpy(np.stack([np.asarray(self.cache.vol[f], np.float32)[None] for f in todo])).to(self.device)
            x, self.size = _pad_to(x, self.model.stride)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                f = self.model.frame_features(x)
            self.feats.update({fr: f[i:i + 1] for i, fr in enumerate(todo)})
        lo = min(frames)
        for fr in [fr for fr in self.feats if fr < lo]:
            del self.feats[fr]
        return self.feats


def _twobranch_outputs(model, fcache: _FrameFeatureCache, ts: list[int], T: int) -> dict[str, torch.Tensor]:
    nb = sorted({min(max(f, 0), T - 1) for t in ts for f in (t - 1, t, t + 1)})
    feats = fcache.get(nb)
    cat = lambda d: torch.cat([feats[min(max(t + d, 0), T - 1)] for t in ts])  # noqa: E731  (clamped like frame_stack)
    with torch.autocast(device_type=fcache.device.type, dtype=torch.float16, enabled=fcache.use_amp):
        return model.heads(cat(-1), cat(0), cat(1))


@torch.no_grad()
def predict_movie(model, cache: MovieCache, device: torch.device, context: int = 1, batch: int = 4,
                  floor: float = 0.02, nms_um: float = 3.0, amp: bool = True, div_model=None) -> Detections:
    """Peaks of ``model``'s heatmap. If ``div_model`` is given (e.g. the checkpoint
    selected on division AUROC), division probabilities come from it instead."""
    model.eval()
    if div_model is not None:
        div_model.eval()
    vox = float(np.mean(cache.meta["scale_ds"]))
    k = 2 * max(1, int(round(nms_um / vox))) + 1
    ds = tuple(cache.meta["ds"])
    out_t, out_c, out_s, out_d = [], [], [], []
    use_amp = amp and device.type == "cuda"
    two = getattr(model, "per_frame_trunk", False)
    fc = _FrameFeatureCache(model, cache, device, use_amp) if two else None
    fc_div = _FrameFeatureCache(div_model, cache, device, use_amp) \
        if (div_model is not None and getattr(div_model, "per_frame_trunk", False)) else None
    Z, Y, X = cache.vol.shape[1:]
    for t0 in range(0, cache.T, batch):
        ts = list(range(t0, min(t0 + batch, cache.T)))
        x = None
        if not two or (div_model is not None and fc_div is None):
            x = torch.from_numpy(np.stack([frame_stack(cache, t, context) for t in ts])).to(device)
            x, (Z, Y, X) = _pad_to(x, max(model.stride, getattr(div_model, "stride", 1)))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            o = _twobranch_outputs(model, fc, ts, cache.T) if two else model(x)
            if div_model is None:
                div_logits = o["div"]
            elif fc_div is not None:
                div_logits = _twobranch_outputs(div_model, fc_div, ts, cache.T)["div"]
            else:
                div_logits = div_model(x)["div"]
        heat = torch.sigmoid(o["heat"].float())[..., :Z, :Y, :X]
        off = o["offset"].float()[..., :Z, :Y, :X].clamp(-1, 1)
        div = torch.sigmoid(div_logits.float())[..., :Z, :Y, :X]
        peak = (heat == F.max_pool3d(heat, k, stride=1, padding=k // 2)) & (heat > floor)
        idx = torch.nonzero(peak[:, 0])                          # (P,4) b,z,y,x
        b, z, y, w = idx.unbind(1)
        sub = idx[:, 1:].float() + off[b, :, z, y, w]
        out_t.append(np.asarray(ts)[b.cpu().numpy()])
        out_c.append(ds_to_full(sub.cpu().numpy(), ds))
        out_s.append(heat[b, 0, z, y, w].cpu().numpy())
        out_d.append(div[b, 0, z, y, w].cpu().numpy())
    return Detections(np.concatenate(out_t).astype(np.int32), np.concatenate(out_c),
                      np.concatenate(out_s).astype(np.float32), np.concatenate(out_d).astype(np.float32))


def calibrate_threshold(dets: list[Detections], t_true: list[float], target_ratio: float = 1.0) -> float:
    """Score threshold so that total predicted nodes ≈ target_ratio · Σ T_true (on VAL movies)."""
    scores = np.sort(np.concatenate([d.score for d in dets]))[::-1]
    n = int(round(target_ratio * float(np.nansum(t_true))))
    if n <= 0 or len(scores) == 0:
        return 0.5
    if n >= len(scores):  # fewer candidates than requested: keep them all
        return float(scores[-1]) - 1e-6
    return float(scores[n - 1] + scores[n]) / 2  # strict '>' then keeps exactly n


@torch.no_grad()
def sample_features(model, cache: MovieCache, t: np.ndarray, zyx_full: np.ndarray, device: torch.device,
                    context: int = 1, batch: int = 4, amp: bool = True) -> np.ndarray:
    """Decoder features ``feat`` of ``model`` trilinearly sampled at full-res voxel
    positions (one row per node, nodes grouped by frame ``t``). Returns (N, F) float32."""
    from divot.detect.cache import full_to_ds

    model.eval()
    ds = tuple(cache.meta["ds"])
    zyx_ds = full_to_ds(np.asarray(zyx_full, float), ds)
    out = None
    frames = np.unique(t).astype(int)
    use_amp = amp and device.type == "cuda"
    for k in range(0, len(frames), batch):
        ts = frames[k:k + batch]
        x = torch.from_numpy(np.stack([frame_stack(cache, int(f), context) for f in ts])).to(device)
        x, (Z, Y, X) = _pad_to(x, model.stride)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            feat = model(x)["feat"].float()[..., :Z, :Y, :X]
        if out is None:
            out = np.zeros((len(t), feat.shape[1]), np.float32)
        size = torch.tensor([X - 1, Y - 1, Z - 1], dtype=torch.float32, device=device)
        for b, f in enumerate(ts):
            idx = np.flatnonzero(t == f)
            p = torch.from_numpy(zyx_ds[idx][:, ::-1].copy()).float().to(device)  # (x, y, z) for grid_sample
            grid = (2 * p / size - 1).view(1, 1, 1, -1, 3)
            v = F.grid_sample(feat[b:b + 1], grid, mode="bilinear", align_corners=True)  # trilinear on 5-D input
            out[idx] = v.view(feat.shape[1], -1).T.cpu().numpy()
    return out if out is not None else np.zeros((0, 0), np.float32)
