# Author: Hoang Nhut Huynh
"""Shared evaluation + result writing, so every method reports identically."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from divot.data.datasets import DEFAULT_SCALE, MovieInfo, estimated_n_nodes, read_scale
from divot.graph_io import load_geff
from divot.metrics.official import evaluate_pair


def movie_info(name: str, gt_dir: Path) -> MovieInfo:
    gt_dir = Path(gt_dir)
    return MovieInfo(name=name, split="train", zarr_path=gt_dir / f"{name}.zarr", geff_path=gt_dir / f"{name}.geff")


def eval_graph(pred_graph, name: str, gt_dir: Path) -> dict:
    """Score one predicted graph; returns the official per-movie row + 'movie'."""
    m = movie_info(name, gt_dir)
    scale = read_scale(m.zarr_path) if m.zarr_path.exists() else DEFAULT_SCALE
    if pred_graph.num_nodes() == 0:
        # An empty .geff can lose its z/y/x schema on disk; rebuild it so the movie is
        # SCORED as all-FN rather than skipped (skipping would inflate the run score).
        from divot.graph_io import build_graph

        pred_graph = build_graph([], [])
    n_total = estimated_n_nodes(m)
    if math.isnan(n_total):
        # Sparse GT without a cell-count estimate (CTC import): T_true := N_pred makes the
        # adjustment neutral, i.e. adj_edge_jaccard = edge_jaccard. Every Biohub movie has an estimate.
        n_total = float(max(pred_graph.num_nodes(), 1))
    res = evaluate_pair(pred_graph, load_geff(m.geff_path), name=name, scale=scale, n_total=n_total)
    return {"movie": name, **res.row}


def eval_geff_dir(
    pred_dir: Path, names: list[str], gt_dir: Path, desc: str = "eval", skipped: list | None = None,
) -> list[dict]:
    """Score every predicted movie. Unreadable/missing predictions are skipped
    (as in the host's evaluate.py) and appended to ``skipped`` if given."""
    import logging
    import warnings

    from tqdm import tqdm

    # Empty/edgeless predictions are counted by the caller; silence the per-movie
    # "no matching nodes/edges" chatter so the progress bar stays readable.
    td_logger = logging.getLogger("tracksdata.utils._logging")
    prev_level = td_logger.level
    td_logger.setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message="Predicted graph has no edges or no nodes")

    rows = []
    bar = tqdm(names, desc=desc, unit="movie", dynamic_ncols=True)
    for name in bar:
        bar.set_postfix_str(name)
        p = Path(pred_dir) / f"{name}.geff"
        if not p.exists():
            tqdm.write(f"[eval] missing prediction for {name}")
            if skipped is not None:
                skipped.append({"movie": name, "reason": "missing"})
            continue
        try:
            rows.append(eval_graph(load_geff(p), name, gt_dir))
        except Exception as exc:  # one bad file must not kill a 128-movie evaluation
            tqdm.write(f"[eval] SKIP {name}: {type(exc).__name__}: {exc}")
            if skipped is not None:
                skipped.append({"movie": name, "reason": f"{type(exc).__name__}: {exc}"})
    td_logger.setLevel(prev_level)
    return rows


def score_movies_rows(rows: list[dict]) -> dict:
    """Run-level score with the official aggregation (rows from eval_graph)."""
    from tracking_cellmot.metrics import summarise

    return summarise([{k: v for k, v in r.items() if k != "movie"} for r in rows])


def write_results(out_dir: Path, rows: list[dict], summary: dict, meta: dict) -> Path:
    """Write per_movie.csv and summary.json (summary + meta) to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out_dir / "per_movie.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    clean = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in summary.items()}
    path = out_dir / "summary.json"
    path.write_text(json.dumps({**meta, "summary": clean}, indent=2), encoding="utf-8")
    return path


__all__ = ["eval_geff_dir", "eval_graph", "movie_info", "score_movies_rows", "write_results"]


def select_on_val(grid: list[dict], level_key: str, levels: list, mode: str = "smooth") -> dict:
    """Pick the best grid entry on VAL.

    ``mode="max"``: highest raw val score. ``mode="smooth"``: highest val score averaged
    with the adjacent ``levels`` (same other keys); robust when the val curve is flat and
    the raw arg-max is decided by noise (hybrid fold 0: 0.06 beat 0.03 by 0.0006 on val,
    then lost by 0.01 on eval). Entries get a ``score_smooth`` field."""
    finite = lambda s: s if s == s else -math.inf  # noqa: E731
    for g in grid:
        g["score_smooth"] = g["score"]
    if mode == "smooth":
        pos = {lv: i for i, lv in enumerate(levels)}
        others = lambda g: tuple(sorted((k, str(v)) for k, v in g.items()  # noqa: E731
                                        if k not in (level_key, "score", "score_smooth")))
        by_key = {(others(g), pos[g[level_key]]): g for g in grid}
        for g in grid:
            i = pos[g[level_key]]
            nb = [by_key[(others(g), j)]["score"] for j in (i - 1, i, i + 1) if (others(g), j) in by_key]
            vals = [finite(s) for s in nb]
            g["score_smooth"] = sum(vals) / len(vals)
    elif mode != "max":
        raise ValueError(mode)
    return max(grid, key=lambda g: (finite(g["score_smooth"]), finite(g["score"])))
