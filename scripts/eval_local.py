#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Score predicted .geff graphs against ground truth with the OFFICIAL metric.

Mirrors scripts/evaluate.py of royerlab/kaggle-cell-tracking-competition, but
runs through divot's wrapper so every experiment in the project reports the
same numbers.

Usage:
    python scripts/eval_local.py --pred-dir out_geffs --gt-dir <data>/train
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tracksdata as td

from divot.data.datasets import read_scale
from divot.metrics.official import evaluate_pair, score_movies


def _load(geff_path: Path):
    result = td.graph.IndexedRXGraph.from_geff(geff_path)
    return result[0] if isinstance(result, tuple) else result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--max-distance", type=float, default=7.0)
    args = ap.parse_args()

    pred_dir, gt_dir = Path(args.pred_dir), Path(args.gt_dir)
    names = sorted(p.stem for p in pred_dir.glob("*.geff") if (gt_dir / f"{p.stem}.geff").exists())
    if not names:
        raise SystemExit("No overlapping .geff names between --pred-dir and --gt-dir.")

    from divot.data.datasets import DEFAULT_SCALE, MovieInfo, estimated_n_nodes

    from tqdm import tqdm

    results = []
    for name in tqdm(names, desc="eval", unit="movie", dynamic_ncols=True):
        zarr_path = gt_dir / f"{name}.zarr"
        scale = read_scale(zarr_path) if zarr_path.exists() else DEFAULT_SCALE
        movie = MovieInfo(name=name, split="train", zarr_path=zarr_path, geff_path=gt_dir / f"{name}.geff")
        res = evaluate_pair(
            _load(pred_dir / f"{name}.geff"),
            _load(movie.geff_path),
            name=name,
            scale=scale,
            n_total=estimated_n_nodes(movie),
            max_distance=args.max_distance,
        )
        r = res.row
        tqdm.write(
            f"{name}: edge_J={r['edge_jaccard']:.4f} adjJ={r['adj_edge_jaccard']:.4f} "
            f"div TP/FP/FN={r['division_tp']}/{r['division_fp']}/{r['division_fn']}"
        )
        results.append(res)

    summary = score_movies(results)
    print("\n== run-level (official aggregation) ==")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
