# Author: Hoang Nhut Huynh
"""Random (movie, frame) sampler for detector training.

Workers only receive cache PATHS (memmaps are opened lazily per process), so the
dataset is safe with Windows 'spawn' DataLoader workers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from divot.detect.cache import MovieCache, load_movie_cache
from divot.detect.targets import make_targets


def frame_stack(cache: MovieCache, t: int, context: int) -> np.ndarray:
    """(2*context+1, Z, Y, X) float32, frames clamped at the movie ends."""
    idx = np.clip(np.arange(t - context, t + context + 1), 0, cache.T - 1)
    return np.asarray(cache.vol[idx], dtype=np.float32)


def load_pseudo(pseudo_dir: Path | None, name: str):
    """Pseudo-labels of one movie: (t (N,), zyx_ds (N,3), bg_thr) or None."""
    if pseudo_dir is None or not (Path(pseudo_dir) / f"{name}.npz").exists():
        return None
    d = np.load(Path(pseudo_dir) / f"{name}.npz")
    return d["t"].astype(int), d["zyx_ds"], float(d["bg_thr"])


class DetectionDataset(Dataset):
    """``gt_movies``: names whose GT may be used (None = all). Movies outside it are
    trained ONLY from pseudo-labels (transductive self-training) — their GT, and the
    GT-derived ``bg_thr`` in their meta, are never read."""

    def __init__(self, cache_dirs: list[Path], n_samples: int, seed: int = 0, augment: bool = True,
                 context: int = 1, div_frac: float = 0.25, sigma_um: float = 2.0, r_known_um: float = 3.0,
                 gt_movies: set[str] | None = None, pseudo_dir: Path | None = None):
        self.paths = [str(p) for p in cache_dirs]
        self.names = [Path(p).name for p in cache_dirs]
        self.use_gt = [gt_movies is None or n in gt_movies for n in self.names]
        self.pseudo_dir = str(pseudo_dir) if pseudo_dir else None
        self.n_samples, self.seed, self.augment, self.context = n_samples, seed, augment, context
        self.div_frac, self.sigma_um, self.r_known_um = div_frac, sigma_um, r_known_um
        self.frames: list[tuple[int, int]] = []      # frames with ≥1 GT node
        self.div_frames: list[tuple[int, int]] = []  # frames with a dividing GT node
        for m, p in enumerate(self.paths):
            c = load_movie_cache(Path(p))
            t_all = c.nodes[:, 0].astype(int) if (self.use_gt[m] and c.nodes is not None) else np.zeros(0, int)
            ps = load_pseudo(self.pseudo_dir, self.names[m])
            t_ps = ps[0] if ps is not None else np.zeros(0, int)
            self.frames += [(m, int(t)) for t in np.unique(np.concatenate([t_all, t_ps]))]
            if len(t_all):
                self.div_frames += [(m, int(t)) for t in np.unique(t_all[c.div == 1])]
        if not self.frames:
            raise ValueError("no annotated frames in the given caches")
        self._open: dict[int, MovieCache] = {}
        self._pseudo: dict[int, tuple | None] = {}

    def __len__(self) -> int:
        return self.n_samples

    def _cache(self, m: int) -> MovieCache:
        if m not in self._open:
            self._open[m] = load_movie_cache(Path(self.paths[m]))
        return self._open[m]

    def _frame_labels(self, m: int, c: MovieCache, t: int):
        """(zyx_ds, div_labels, bg_thr) for frame t: GT (if allowed) + pseudo (div ignored)."""
        if m not in self._pseudo:
            self._pseudo[m] = load_pseudo(self.pseudo_dir, self.names[m])
        ps = self._pseudo[m]
        zyx, div = (c.frame_nodes(t) if self.use_gt[m] else (np.zeros((0, 3)), np.zeros(0, np.int8)))
        bg = c.meta.get("bg_thr") if self.use_gt[m] else None
        if ps is not None:
            k = ps[0] == t
            zyx = np.concatenate([zyx, ps[1][k]])
            div = np.concatenate([div, np.full(int(k.sum()), -1, np.int8)])
            bg = ps[2] if bg is None else bg
        return zyx, div, bg

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng([self.seed, i])
        pool = self.div_frames if (self.div_frames and rng.random() < self.div_frac) else self.frames
        m, t = pool[rng.integers(len(pool))]
        c = self._cache(m)
        img = frame_stack(c, t, self.context)                 # (C,Z,Y,X)
        gt, div, bg_thr = self._frame_labels(m, c, t)
        gt = np.array(gt, dtype=np.float64)
        shape = np.array(img.shape[1:])

        if self.augment:  # dihedral group on the (isotropic) grid: flips + Y/X transpose
            for ax in range(3):
                if rng.random() < 0.5:
                    img = np.flip(img, axis=ax + 1)
                    gt[:, ax] = shape[ax] - 1 - gt[:, ax]
            if rng.random() < 0.5:
                img = img.swapaxes(2, 3)
                gt[:, [1, 2]] = gt[:, [2, 1]]
                shape = shape[[0, 2, 1]]
        img = np.ascontiguousarray(img)

        tg = make_targets(tuple(shape), gt, div, img[self.context], bg_thr,
                          tuple(c.meta["scale_ds"]), self.sigma_um, self.r_known_um)

        if self.augment:  # intensity aug AFTER the background mask (which uses raw intensity)
            img = np.clip(img, 0, None) ** rng.uniform(0.7, 1.4) * rng.uniform(0.7, 1.3)
            img = img + rng.normal(0, rng.uniform(0, 0.03), img.shape)

        return {"img": torch.from_numpy(img.astype(np.float32)),
                "heat": torch.from_numpy(tg.heat[None]), "mask": torch.from_numpy(tg.mask[None]),
                "pts": torch.from_numpy(tg.centers), "off": torch.from_numpy(tg.offsets),
                "div": torch.from_numpy(tg.div.astype(np.int64))}


def collate(batch: list[dict]) -> dict:
    out = {k: torch.stack([b[k] for b in batch]) for k in ("img", "heat", "mask")}
    pts = [torch.cat([torch.full((len(b["pts"]), 1), i, dtype=torch.long), b["pts"]], 1) for i, b in enumerate(batch)]
    out["pts"] = torch.cat(pts) if pts else torch.zeros((0, 4), dtype=torch.long)
    out["off"] = torch.cat([b["off"] for b in batch])
    out["div"] = torch.cat([b["div"] for b in batch])
    return out
