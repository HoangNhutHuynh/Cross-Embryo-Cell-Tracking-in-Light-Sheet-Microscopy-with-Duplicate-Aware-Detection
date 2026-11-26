# Author: Hoang Nhut Huynh
"""Shared synthetic-graph builders for G0 tests (pattern follows the official
tests of royerlab/kaggle-cell-tracking-competition)."""

from __future__ import annotations

import copy

import polars as pl
import pytest
import tracksdata as td


def build_graph(nodes: dict[str, dict], edges: list[tuple[str, str]]):
    """Build an InMemoryGraph; returns (graph, name→node_id)."""
    g = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        g.add_node_attr_key(key, pl.Float64, 0.0)
    ids: dict[str, int] = {}
    for name, attrs in nodes.items():
        ids[name] = g.add_node(attrs=copy.deepcopy(attrs))
    for src, tgt in edges:
        g.add_edge(ids[src], ids[tgt], {})
    return g, ids


@pytest.fixture()
def lineage_with_division():
    """A → B → (C1 → E, C2 → D): one division at B, 6 nodes, 5 edges.

    Coordinates are in voxel units; with scale (1, 1, 1) they are also µm.
    """
    nodes = {
        "A":  {"t": 0, "z": 0.0, "y": 0.0, "x": 0.0},
        "B":  {"t": 1, "z": 0.0, "y": 1.0, "x": 0.0},
        "C1": {"t": 2, "z": 0.0, "y": 5.0, "x": 1.0},
        "C2": {"t": 2, "z": 0.0, "y": -4.0, "x": 0.0},
        "D":  {"t": 3, "z": 0.0, "y": -5.0, "x": 0.0},
        "E":  {"t": 3, "z": 0.0, "y": 6.0, "x": 1.0},
    }
    edges = [("A", "B"), ("B", "C1"), ("B", "C2"), ("C2", "D"), ("C1", "E")]
    return nodes, edges
