# Author: Hoang Nhut Huynh
"""Downsampled training cache.

Each movie becomes a folder::

    <cache_root>/<name>/vol.npy    float16 (T, Z, Y/dy, X/dx), per-movie normalised
    <cache_root>/<name>/gt.npz     GT nodes/edges/division labels (train movies only)
    <cache_root>/<name>/meta.json  scales, percentiles, background threshold, T_true

Default downsampling (1, 4, 4) turns the (1.625, 0.406, 0.406) µm voxel into an
isotropic 1.625 µm voxel and a 64^3 frame — small enough for an 8 GB GPU, with
sub-voxel accuracy recovered by the offset head.

Normalisation is per MOVIE (percentiles over a frame subsample), not per frame:
per-frame percentiles were a suspected cause of B0's near-total detection
failures on a few movies, and they break temporal consistency.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr

from divot.data.datasets import MovieInfo, estimated_n_nodes, read_scale

DEFAULT_DS = (1, 4, 4)
P_LO, P_HI = 1.0, 99.8
CLIP_HI = 1.5  # keep some headroom above the 99.8th percentile


def full_to_ds(zyx: np.ndarray, ds: tuple[int, int, int]) -> np.ndarray:
    """Full-res voxel coords → downsampled voxel coords (block-mean centres)."""
    d = np.asarray(ds, dtype=np.float64)
    return (np.asarray(zyx, dtype=np.float64) - (d - 1) / 2) / d


def ds_to_full(zyx_ds: np.ndarray, ds: tuple[int, int, int]) -> np.ndarray:
    d = np.asarray(ds, dtype=np.float64)
    return np.asarray(zyx_ds, dtype=np.float64) * d + (d - 1) / 2


def block_mean(frame: np.ndarray, ds: tuple[int, int, int]) -> np.ndarray:
    dz, dy, dx = ds
    z, y, x = frame.shape
    f = frame[: z - z % dz, : y - y % dy, : x - x % dx].astype(np.float32)
    return f.reshape(z // dz, dz, y // dy, dy, x // dx, dx).mean(axis=(1, 3, 5))


def division_labels(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    """Per-node division label: 1 dividing parent, 0 known non-dividing, -1 ignore.

    Ignored: nodes with no annotated successor (track end vs annotation end is
    unknowable), and the parent's predecessor and daughters (the metric itself
    tolerates a fork ±1 frame, so those are ambiguous, not negatives).
    """
    lab = np.zeros(n_nodes, dtype=np.int8)
    if len(edges) == 0:
        lab[:] = -1
        return lab
    out_deg = np.bincount(edges[:, 0], minlength=n_nodes)
    lab[out_deg == 0] = -1
    parents = np.flatnonzero(out_deg >= 2)
    for p in parents:
        lab[edges[edges[:, 1] == p, 0]] = -1  # predecessor
        lab[edges[edges[:, 0] == p, 1]] = -1  # daughters
    lab[parents] = 1
    return lab


def _gt_arrays(movie: MovieInfo):
    """GT nodes (N,4 t,z,y,x full-res voxels) and edges (E,2 row indices)."""
    import tracksdata as td

    from divot.data.datasets import load_gt_graph

    g = load_gt_graph(movie)
    k = td.DEFAULT_ATTR_KEYS
    na = g.node_attrs(attr_keys=[k.NODE_ID, k.T, "z", "y", "x"]).sort(k.NODE_ID)
    ids = na[k.NODE_ID].to_numpy()
    nodes = na.select(k.T, "z", "y", "x").to_numpy().astype(np.float64)
    idx = {int(n): i for i, n in enumerate(ids)}
    ea = g.edge_attrs(attr_keys=[k.EDGE_SOURCE, k.EDGE_TARGET])
    edges = np.array([[idx[int(s)], idx[int(t)]] for s, t in zip(ea[k.EDGE_SOURCE], ea[k.EDGE_TARGET])],
                     dtype=np.int64).reshape(-1, 2)
    return nodes, edges


def build_movie_cache(movie: MovieInfo, cache_root: Path, ds=DEFAULT_DS, overwrite: bool = False) -> Path:
    out = Path(cache_root) / movie.name
    if (out / "meta.json").exists() and not overwrite:
        return out
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    arr = zarr.open_group(movie.zarr_path, mode="r")["0"]
    T = arr.shape[0]
    scale = read_scale(movie.zarr_path)
    first = block_mean(arr[0], ds)
    vol = np.lib.format.open_memmap(tmp / "vol.npy", mode="w+", dtype=np.float16, shape=(T, *first.shape))

    raw = np.empty((T, *first.shape), dtype=np.float32)
    raw[0] = first
    for t in range(1, T):
        raw[t] = block_mean(arr[t], ds)
    lo, hi = np.percentile(raw[:: max(1, T // 10)], (P_LO, P_HI))
    vol[:] = np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, CLIP_HI).astype(np.float16)
    vol.flush()

    meta = {
        "name": movie.name, "embryo": movie.embryo, "split": movie.split, "ds": list(ds),
        "shape_full": list(arr.shape), "shape_ds": list(vol.shape),
        "scale_full": list(scale), "scale_ds": [s * d for s, d in zip(scale, ds)],
        "p_lo": float(lo), "p_hi": float(hi), "T_true": estimated_n_nodes(movie), "bg_thr": None,
    }
    if movie.geff_path is not None:
        nodes, edges = _gt_arrays(movie)
        ds_zyx = full_to_ds(nodes[:, 1:], ds)
        div = division_labels(len(nodes), edges)
        np.savez(tmp / "gt.npz", nodes=nodes, nodes_ds=ds_zyx, edges=edges, div=div)
        if len(nodes):
            # Background threshold: half the 10th percentile of intensity at GT centres.
            # Voxels darker than this are confidently "no cell" → usable negatives.
            from scipy.ndimage import gaussian_filter

            vals = []
            for t in np.unique(nodes[:, 0]).astype(int):
                sm = gaussian_filter(vol[t].astype(np.float32), 1.0)
                c = np.clip(np.rint(ds_zyx[nodes[:, 0] == t]).astype(int), 0, np.array(sm.shape) - 1)
                vals.append(sm[c[:, 0], c[:, 1], c[:, 2]])
            meta["bg_thr"] = float(0.5 * np.quantile(np.concatenate(vals), 0.10))
    del vol
    import gc

    gc.collect()  # release the memmap handle before renaming the folder (Windows file locks)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out


@dataclass
class MovieCache:
    name: str
    meta: dict
    vol: np.ndarray            # memmap (T, Z, Y, X) float16
    nodes: np.ndarray | None   # (N,4) t,z,y,x full-res voxels
    nodes_ds: np.ndarray | None
    edges: np.ndarray | None
    div: np.ndarray | None

    @property
    def T(self) -> int:
        return self.vol.shape[0]

    def frame_nodes(self, t: int):
        """(ds_zyx, div_labels) of GT nodes in frame t."""
        if self.nodes is None:
            return np.zeros((0, 3)), np.zeros(0, np.int8)
        m = self.nodes[:, 0] == t
        return self.nodes_ds[m], self.div[m]


def load_movie_cache(path: Path) -> MovieCache:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    vol = np.load(path / "vol.npy", mmap_mode="r")
    gt = path / "gt.npz"
    if gt.exists():
        d = np.load(gt)
        return MovieCache(meta["name"], meta, vol, d["nodes"], d["nodes_ds"], d["edges"], d["div"])
    return MovieCache(meta["name"], meta, vol, None, None, None, None)
