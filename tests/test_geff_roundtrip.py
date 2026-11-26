# Author: Hoang Nhut Huynh
"""GEFF round-trip: graph → .geff on disk → graph, nothing lost."""

import polars as pl
import tracksdata as td

from tests.conftest import build_graph


def _load(path):
    result = td.graph.IndexedRXGraph.from_geff(path)
    return result[0] if isinstance(result, tuple) else result


def test_geff_roundtrip(tmp_path, lineage_with_division):
    nodes, edges = lineage_with_division
    g, _ = build_graph(nodes, edges)

    out = tmp_path / "movie.geff"
    g.to_geff(out)  # same call tracking_cellmot.io.save_graph makes
    g2 = _load(out)

    assert g2.num_nodes() == g.num_nodes() == 6
    assert g2.num_edges() == g.num_edges() == 5

    k = td.DEFAULT_ATTR_KEYS
    cols = [k.T, "z", "y", "x"]

    def canon(graph) -> pl.DataFrame:
        return graph.node_attrs(attr_keys=cols).sort(cols)

    a, b = canon(g), canon(g2)
    for c in cols:
        assert a[c].to_list() == b[c].to_list(), f"column {c} changed in round-trip"

    # division structure survives: exactly one node with out-degree 2
    e2 = g2.edge_attrs(attr_keys=[k.EDGE_SOURCE, k.EDGE_TARGET])
    out_deg = e2.group_by(k.EDGE_SOURCE).len()
    assert (out_deg["len"] >= 2).sum() == 1
