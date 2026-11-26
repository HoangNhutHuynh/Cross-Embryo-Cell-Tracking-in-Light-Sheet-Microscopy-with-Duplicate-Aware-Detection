#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G0 EDA: quantitative dataset report (no image voxels loaded).

Per train movie: GT node/edge/division counts, cells-per-frame, inter-frame
displacement in µm (vs the 7 µm matching radius), GT sparsity vs
``estimated_number_of_nodes``, shape and voxel scale. Aggregated per embryo.

Outputs (to --out-dir, default ./eda):
    eda_per_movie.csv   one row per movie
    eda_report.md       human-readable summary (future Table 1 of the paper)

Usage:
    python scripts/run_eda.py --data-dir "C:/Hoang/Cell Tracking/biohub-cell-tracking-during-development" [--limit 20]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

from divot.data import (
    estimated_n_nodes,
    find_data_root,
    list_movies,
    load_gt_graph,
    read_image_shape,
    read_scale,
)
from divot.data.coords import pairwise_displacement_um

MATCH_RADIUS_UM = 7.0


def _md_table(df: pl.DataFrame) -> str:
    """Render a polars frame as a Markdown table (no pandas/tabulate needed)."""
    cols = df.columns
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def _node_frame(graph) -> pl.DataFrame:
    """Node attrs (node_id, t, z, y, x) as a polars frame."""
    import tracksdata as td

    k = td.DEFAULT_ATTR_KEYS
    return graph.node_attrs(attr_keys=[k.NODE_ID, k.T, "z", "y", "x"]).rename({k.NODE_ID: "node_id", k.T: "t"})


def _edge_frame(graph) -> pl.DataFrame:
    """Edge attrs (source, target) as a polars frame."""
    import tracksdata as td

    k = td.DEFAULT_ATTR_KEYS
    return graph.edge_attrs(attr_keys=[k.EDGE_SOURCE, k.EDGE_TARGET]).rename(
        {k.EDGE_SOURCE: "source", k.EDGE_TARGET: "target"}
    )


def analyse_movie(movie) -> dict:
    t0 = time.time()
    shape = read_image_shape(movie.zarr_path)
    scale = read_scale(movie.zarr_path)
    g = load_gt_graph(movie)
    nodes = _node_frame(g)
    edges = _edge_frame(g)

    # divisions: GT nodes with >=2 outgoing edges
    out_deg = edges.group_by("source").len()
    n_div = int((out_deg["len"] >= 2).sum()) if len(out_deg) else 0

    # cells per frame (GT, sparse)
    per_t = nodes.group_by("t").len()["len"].to_numpy() if len(nodes) else np.array([0])

    # inter-frame displacement (µm) over GT edges
    coords = nodes.select("node_id", "z", "y", "x")
    e = (
        edges.join(coords.rename({c: f"s_{c}" for c in ("z", "y", "x")}), left_on="source", right_on="node_id")
        .join(coords.rename({c: f"t_{c}" for c in ("z", "y", "x")}), left_on="target", right_on="node_id")
    )
    if len(e):
        src = e.select("s_z", "s_y", "s_x").to_numpy()
        dst = e.select("t_z", "t_y", "t_x").to_numpy()
        disp = pairwise_displacement_um(src, dst, scale)
    else:
        disp = np.array([np.nan])

    est = estimated_n_nodes(movie)
    n_nodes = g.num_nodes()
    return {
        "movie": movie.name,
        "embryo": movie.embryo,
        "T": shape[0], "Z": shape[1], "Y": shape[2], "X": shape[3],
        "scale_z": scale[0], "scale_y": scale[1], "scale_x": scale[2],
        "gt_nodes": n_nodes,
        "gt_edges": g.num_edges(),
        "gt_divisions": n_div,
        "estimated_n_nodes": est,
        "gt_sparsity_pct": 100.0 * n_nodes / est if est == est and est > 0 else float("nan"),
        "cells_per_frame_mean": float(np.mean(per_t)),
        "cells_per_frame_max": int(np.max(per_t)),
        "disp_um_mean": float(np.nanmean(disp)),
        "disp_um_p50": float(np.nanpercentile(disp, 50)),
        "disp_um_p95": float(np.nanpercentile(disp, 95)),
        "disp_um_max": float(np.nanmax(disp)),
        "disp_frac_gt_half_radius": float(np.mean(disp > MATCH_RADIUS_UM / 2)),
        "disp_frac_gt_radius": float(np.mean(disp > MATCH_RADIUS_UM)),
        "eda_seconds": round(time.time() - t0, 2),
    }


def write_report(df: pl.DataFrame, out_dir: Path, n_total_listed: int) -> Path:
    agg_cols = [
        "gt_nodes", "gt_edges", "gt_divisions", "gt_sparsity_pct",
        "cells_per_frame_mean", "disp_um_mean", "disp_um_p95",
        "disp_frac_gt_half_radius", "disp_frac_gt_radius",
    ]
    by_embryo = df.group_by("embryo").agg(
        pl.len().alias("movies"),
        *[pl.col(c).mean().round(3).alias(c) for c in agg_cols],
    ).sort("embryo")

    lines = [
        "# EDA report — Biohub Cell Tracking During Development (G0)",
        "",
        f"Movies analysed: **{len(df)}** / {n_total_listed} listed "
        f"(movies with missing .geff — e.g. download in progress — were skipped).",
        "",
        "## Per-embryo summary",
        "",
        _md_table(by_embryo),
        "",
        "## Key numbers for DivOT design decisions",
        "",
        f"- **Matching radius check**: fraction of GT inter-frame displacements > 7 µm: "
        f"**{df['disp_frac_gt_radius'].mean():.4f}** "
        f"(> 3.5 µm: {df['disp_frac_gt_half_radius'].mean():.4f}). "
        "If the >7 µm fraction is non-negligible, a pure nearest-neighbour cost is unsafe "
        "and the OT cost needs a motion prior (roadmap G0 gate condition).",
        f"- **GT sparsity**: mean {df['gt_sparsity_pct'].mean():.2f}% of estimated true nodes "
        "(varies strongly by embryo — compare the per-embryo table).",
        f"- **Divisions**: total {int(df['gt_divisions'].sum())} across analysed movies; "
        f"movies with ≥1 division: {int((df['gt_divisions'] > 0).sum())}/{len(df)}.",
        f"- **Anisotropy**: median voxel scale (Z,Y,X) = "
        f"({df['scale_z'].median():.5g}, {df['scale_y'].median():.5g}, {df['scale_x'].median():.5g}) µm "
        f"→ Z/X ratio ≈ {df['scale_z'].median() / df['scale_x'].median():.2f}×.",
        f"- **Movie geometry**: T={int(df['T'].median())}, "
        f"(Z,Y,X)=({int(df['Z'].median())},{int(df['Y'].median())},{int(df['X'].median())}) median.",
        "",
        "## Flags",
        "",
    ]
    weird = df.filter(
        (pl.col("disp_frac_gt_radius") > 0.05) | (pl.col("disp_um_max") > 21.0) | (pl.col("gt_nodes") == 0)
    )
    if len(weird):
        lines.append("Movies needing a closer look (>5% edges beyond 7 µm, a jump > 3× radius, or empty GT):")
        lines.append("")
        lines.append(_md_table(weird.select("movie", "embryo", "gt_nodes", "gt_sparsity_pct", "disp_frac_gt_radius")))
    else:
        lines.append("No anomalous movies under the default flags.")
    report = out_dir / "eda_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="eda")
    ap.add_argument("--limit", type=int, default=None, help="analyse only the first N movies")
    ap.add_argument("--verbose", action="store_true", help="also print one line per movie")
    args = ap.parse_args()

    root = find_data_root(args.data_dir)
    movies = list_movies(root, "train")
    n_listed = len(movies)
    if args.limit:
        movies = movies[: args.limit]
    if not movies:
        print("No complete train movies found — is the download still running?", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    bar = tqdm(movies, desc="EDA", unit="movie", dynamic_ncols=True)
    for m in bar:
        bar.set_postfix_str(m.name)
        try:
            rows.append(analyse_movie(m))
        except Exception as exc:  # a movie mid-download shouldn't kill the sweep
            tqdm.write(f"{m.name}: FAILED ({exc})", file=sys.stderr)
            continue
        if args.verbose:
            r = rows[-1]
            tqdm.write(
                f"{m.name}: nodes={r['gt_nodes']} div={r['gt_divisions']} "
                f"disp_p95={r['disp_um_p95']:.2f}µm sparsity={r['gt_sparsity_pct']:.2f}%"
            )

    if not rows:
        print("Every movie failed to load.", file=sys.stderr)
        return 1

    df = pl.DataFrame(rows)
    csv_path = out_dir / "eda_per_movie.csv"
    df.write_csv(csv_path)
    report = write_report(df, out_dir, n_listed)
    print(f"\nWrote {csv_path} and {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
