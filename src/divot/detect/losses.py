# Author: Hoang Nhut Huynh
"""Losses for the sparse-GT detector.

Point supervision (offset, division) is passed as flat tensors with a batch
index column: ``points`` (P, 4) long = [b, z, y, x].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_focal_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                      alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet focal loss restricted to ``mask`` (unannotated bright voxels → 0).

    Normalised by the number of positive centres (≥ 1).
    """
    logits = logits.float()
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 0.999).float()
    neg = 1.0 - pos
    pos_loss = -torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = -torch.log(1 - p) * p**alpha * (1 - target) ** beta * neg
    n_pos = (pos * mask).sum().clamp(min=1.0)
    return ((pos_loss + neg_loss) * mask).sum() / n_pos


def _gather(t: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """t (B,C,Z,Y,X), points (P,4) → (P,C)."""
    b, z, y, x = points.unbind(1)
    return t[b, :, z, y, x]


def offset_loss(offset: torch.Tensor, points: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if len(points) == 0:
        return offset.sum() * 0.0
    return F.smooth_l1_loss(_gather(offset.float(), points), target, beta=0.5)


def division_loss(div_logits: torch.Tensor, points: torch.Tensor, labels: torch.Tensor,
                  pos_weight: float = 10.0) -> torch.Tensor:
    """BCE at annotated nodes only; labels −1 (ambiguous) are ignored."""
    keep = labels >= 0
    if keep.sum() == 0:
        return div_logits.sum() * 0.0
    logit = _gather(div_logits.float(), points[keep])[:, 0]
    y = labels[keep].float()
    w = torch.where(y > 0, torch.full_like(y, pos_weight), torch.ones_like(y))
    return F.binary_cross_entropy_with_logits(logit, y, weight=w)
