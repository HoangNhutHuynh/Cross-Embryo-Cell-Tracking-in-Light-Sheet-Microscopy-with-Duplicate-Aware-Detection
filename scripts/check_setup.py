#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G0 smoke test: environment + dataset sanity in under a minute.

Usage:
    python scripts/check_setup.py --data-dir "C:/Hoang/Cell Tracking/biohub-cell-tracking-during-development"
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="folder containing train/ and test/")
    args = ap.parse_args()

    print("== 1. imports ==")
    import numpy, polars, scipy, zarr  # noqa: F401
    import tracksdata  # noqa: F401
    import geff  # noqa: F401
    from tracking_cellmot import metrics as _m  # noqa: F401

    print("   numpy", numpy.__version__, "| zarr", zarr.__version__, "| polars", polars.__version__)
    print("   tracksdata + geff + tracking_cellmot (official metric): OK")

    from divot.data import estimated_n_nodes, find_data_root, list_movies, load_gt_graph, read_image_shape, read_scale

    print("== 2. dataset ==")
    root = find_data_root(args.data_dir)
    train = list_movies(root, "train")
    test = list_movies(root, "test")
    by_embryo = Counter(m.embryo for m in train)
    print(f"   root: {root}")
    print(f"   train movies (zarr+geff pairs): {len(train)} | embryos: {dict(by_embryo)}")
    print(f"   test movies: {len(test)}")
    if not train:
        print("   !! no complete train movies yet (download in progress?)", file=sys.stderr)
        return 1

    print("== 3. one movie, metadata only ==")
    m = train[0]
    shape = read_image_shape(m.zarr_path)
    scale = read_scale(m.zarr_path)
    g = load_gt_graph(m)
    est = estimated_n_nodes(m)
    print(f"   {m.name}: shape (T,Z,Y,X)={shape}, scale (Z,Y,X)={scale} µm")
    print(f"   GT graph: {g.num_nodes()} nodes, {g.num_edges()} edges, estimated_number_of_nodes={est:.0f}")
    if est == est and est > 0:
        print(f"   GT sparsity ≈ {100.0 * g.num_nodes() / est:.2f}% of estimated true nodes")

    print("\nAll G0 setup checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
