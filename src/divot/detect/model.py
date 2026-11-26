# Author: Hoang Nhut Huynh
"""UNet3D with three per-voxel heads.

Input : (B, C_in, Z, Y, X), C_in = number of frames in the temporal context
        (default t-1, t, t+1 → 3), all at the isotropic downsampled grid.
Output: dict(heat=(B,1,…) logits, offset=(B,3,…), div=(B,1,…) logits,
             feat=(B,F,…) decoder features — reused as embeddings in G3).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    g = min(8, cout)
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.LeakyReLU(0.1, inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.LeakyReLU(0.1, inplace=True),
    )


class UNet3D(nn.Module):
    def __init__(self, in_ch: int = 3, widths: tuple[int, ...] = (16, 32, 64, 128), heat_prior: float = 0.01):
        super().__init__()
        self.widths = tuple(widths)
        self.enc = nn.ModuleList()
        c = in_ch
        for w in widths:
            self.enc.append(_block(c, w))
            c = w
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for w_hi, w_lo in zip(widths[::-1][:-1], widths[::-1][1:]):
            self.up.append(nn.ConvTranspose3d(w_hi, w_lo, 2, stride=2))
            self.dec.append(_block(2 * w_lo, w_lo))
        f = widths[0]
        self.heat = nn.Conv3d(f, 1, 1)
        self.offset = nn.Conv3d(f, 3, 1)
        self.div = nn.Conv3d(f, 1, 1)
        # Focal-loss init (CenterNet): start with a low foreground probability.
        b = -torch.log(torch.tensor((1 - heat_prior) / heat_prior))
        nn.init.constant_(self.heat.bias, float(b))
        nn.init.constant_(self.div.bias, float(b))

    @property
    def stride(self) -> int:
        return 2 ** (len(self.widths) - 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = F.max_pool3d(x, 2)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        return {"heat": self.heat(x), "offset": self.offset(x), "div": self.div(x), "feat": x}


class TwoBranchUNet3D(nn.Module):
    """Decoupled detector: single-frame LOCALISATION, temporal DIVISION, one network.

    Motivation (direction A, 3 seeds × 2 folds): feeding t−1, t, t+1 as input channels
    helps the division head (eval AUROC 0.77 vs 0.45–0.66 single-frame) but HURTS
    localisation (more duplicate / drifting peaks; −0.035 official score on fold 0).
    Here a shared per-frame U-Net trunk sees ONE frame at a time, so the heat/offset
    heads can only use frame t; the division head fuses the trunk features of
    t−1, t, t+1 with a small U-Net of its own.

    Input : (B, 3, Z, Y, X) — the same t−1, t, t+1 stack as ``UNet3D(in_ch=3)``.
    Output: dict(heat, offset, div, feat) like ``UNet3D``; ``feat`` = trunk features of t.
    ``div_detach``: division gradients do not reach the trunk (pure two-stage ablation).
    The division U-Net always runs in fp32 (autocast off): under fp16 its fused 3-frame
    input overflowed and the division loss went NaN mid-training (fold 1, epoch 25).
    """

    per_frame_trunk = True

    def __init__(self, widths: tuple[int, ...] = (16, 32, 64, 128), div_widths: tuple[int, ...] = (32, 64),
                 heat_prior: float = 0.01, div_detach: bool = False):
        super().__init__()
        self.trunk = UNet3D(in_ch=1, widths=widths, heat_prior=heat_prior)
        self.trunk.div = nn.Identity()          # the trunk's own division head is unused
        f = widths[0]
        self.div_net = UNet3D(in_ch=3 * f, widths=div_widths, heat_prior=heat_prior)
        self.div_net.heat = nn.Identity()       # only its division head is used
        self.div_net.offset = nn.Identity()
        self.div_detach = div_detach
        self.widths = tuple(widths)

    @property
    def stride(self) -> int:
        return max(self.trunk.stride, self.div_net.stride)

    def frame_features(self, x1: torch.Tensor) -> torch.Tensor:
        """(N, 1, Z, Y, X) single frames → (N, F, Z, Y, X) trunk decoder features."""
        return self.trunk(x1)["feat"]

    def heads(self, f_prev: torch.Tensor, f_t: torch.Tensor, f_next: torch.Tensor) -> dict[str, torch.Tensor]:
        fused = torch.cat([f_prev, f_t, f_next], dim=1).float()
        if self.div_detach:
            fused = fused.detach()
        with torch.autocast(device_type=fused.device.type, enabled=False):
            div = self.div_net(fused)["div"]
        return {"heat": self.trunk.heat(f_t), "offset": self.trunk.offset(f_t), "div": div, "feat": f_t}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b, c = x.shape[:2]
        if c != 3:
            raise ValueError(f"TwoBranchUNet3D expects 3 input frames (t-1, t, t+1), got {c}")
        f = self.frame_features(x.reshape(b * c, 1, *x.shape[2:]))
        f = f.reshape(b, c, *f.shape[1:])
        return self.heads(f[:, 0], f[:, 1], f[:, 2])


def build_detector(cfg: dict) -> nn.Module:
    """Model from a run config (checkpoints written before 'arch' existed are plain UNet3D)."""
    widths = tuple(cfg["widths"])
    if cfg.get("arch", "unet") == "twobranch":
        return TwoBranchUNet3D(widths=widths, div_widths=tuple(cfg.get("div_widths", (32, 64))),
                               div_detach=bool(cfg.get("div_detach", False)))
    return UNet3D(in_ch=2 * cfg["context"] + 1, widths=widths)


def _prob_mean_logit(logits: list[torch.Tensor]) -> torch.Tensor:
    p = torch.stack([torch.sigmoid(x.float()) for x in logits]).mean(0)
    return torch.logit(p.clamp(1e-6, 1 - 1e-6))


class EnsembleDetector(nn.Module):
    """Average of several detectors (e.g. the 3 seeds): heat and division as the mean
    PROBABILITY (returned as its logit, so callers keep applying sigmoid), offsets as the
    mean. When every member is a TwoBranchUNet3D the ensemble is per-frame too, so the
    cached movie inference still computes each member's trunk once per frame."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        if not members:
            raise ValueError("empty ensemble")
        self.members = nn.ModuleList(members)
        self.per_frame_trunk = all(getattr(m, "per_frame_trunk", False) for m in members)
        self._feat_dims = [m.widths[0] for m in members] if self.per_frame_trunk else None

    @property
    def stride(self) -> int:
        return max(m.stride for m in self.members)

    @staticmethod
    def _combine(outs: list[dict]) -> dict[str, torch.Tensor]:
        return {"heat": _prob_mean_logit([o["heat"] for o in outs]),
                "offset": torch.stack([o["offset"].float() for o in outs]).mean(0),
                "div": _prob_mean_logit([o["div"] for o in outs]), "feat": outs[0]["feat"]}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._combine([m(x) for m in self.members])

    def frame_features(self, x1: torch.Tensor) -> torch.Tensor:
        return torch.cat([m.frame_features(x1) for m in self.members], dim=1)

    def heads(self, f_prev: torch.Tensor, f_t: torch.Tensor, f_next: torch.Tensor) -> dict[str, torch.Tensor]:
        sp = [torch.split(f, self._feat_dims, dim=1) for f in (f_prev, f_t, f_next)]
        return self._combine([m.heads(sp[0][i], sp[1][i], sp[2][i]) for i, m in enumerate(self.members)])
