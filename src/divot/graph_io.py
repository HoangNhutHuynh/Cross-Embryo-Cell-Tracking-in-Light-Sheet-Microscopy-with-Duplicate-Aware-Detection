# Author: Hoang Nhut Huynh
"""Build and save prediction graphs in the competition's GEFF format.

Node coordinates are stored in VOXEL units (t, z, y, x) — the official metric
multiplies by the zarr voxel scale before the 7 µm matching.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import polars as pl
import tracksdata as td


def build_graph(nodes_tzyx: np.ndarray, edges: np.ndarray) -> td.graph.InMemoryGraph:
    """Build a tracksdata graph.

    Parameters
    ----------
    nodes_tzyx
        (N, 4) array of t, z, y, x (voxels). Row index is the local node index.
    edges
        (E, 2) int array of (source_row, target_row) with t[target] == t[source] + 1.
    """
    nodes_tzyx = np.asarray(nodes_tzyx, dtype=np.float64).reshape(-1, 4)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    g = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        g.add_node_attr_key(key, pl.Float64, 0.0)
    if len(nodes_tzyx) == 0:
        return g
    ids = g.bulk_add_nodes([
        {"t": int(t), "z": float(z), "y": float(y), "x": float(x)} for t, z, y, x in nodes_tzyx
    ])
    if len(edges):
        if np.any(nodes_tzyx[edges[:, 1], 0] != nodes_tzyx[edges[:, 0], 0] + 1):
            raise ValueError("every edge must link t -> t+1")
        k = td.DEFAULT_ATTR_KEYS
        g.bulk_add_edges([{k.EDGE_SOURCE: ids[s], k.EDGE_TARGET: ids[d]} for s, d in edges])
    return g


def save_geff(graph: td.graph.BaseGraph, path: Path) -> Path:
    path = Path(path).with_suffix(".geff")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    graph.to_geff(path)
    return path


def load_geff(path: Path) -> td.graph.BaseGraph:
    result = td.graph.IndexedRXGraph.from_geff(Path(path))
    return result[0] if isinstance(result, tuple) else result
