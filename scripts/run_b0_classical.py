#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G1 / B0: classical floor (DoG + Hungarian), CPU only, no training.

Per fold:
  1. compute & cache DoG candidates for the fold's val + eval movies
  2. tune the detection threshold on VAL (training embryo) only
  3. apply it to EVAL movies, save .geff predictions, score with the official metric

Usage (quick check, then full):
    python scripts/run_b0_classical.py --fold 0 --max-movies 5
    python scripts/run_b0_classical.py --fold 0 1 2 --workers 6
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zarr
from tqdm import tqdm

from divot.baselines.classical import DetectParams, LinkParams, frame_candidates, params_dict, track_from_candidates
from divot.data import find_data_root, read_scale
from divot.evaluation import eval_graph, score_movies_rows, write_results
from divot.graph_io import build_graph, save_geff
from divot.splits import load_folds

THRESHOLDS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16)


def _cache_candidates(args: tuple[str, str, str]) -> str:
    """Worker: DoG candidates for every frame of one movie → npz cache."""
    name, train_dir, cache_dir, ignore_pad = args
    out = Path(cache_dir) / f"{name}.npz"
    if out.exists():
        return name
    zpath = Path(train_dir) / f"{name}.zarr"
    scale = read_scale(zpath)
    arr = zarr.open_group(zpath, mode="r")["0"]
    dp = DetectParams(ignore_pad=ignore_pad)
    coords, vals, frame = [], [], []
    for t in range(arr.shape[0]):
        c, v = frame_candidates(arr[t], scale, dp)
        coords.append(c)
        vals.append(v)
        frame.append(np.full(len(v), t, dtype=np.int32))
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, coords=np.concatenate(coords), vals=np.concatenate(vals),
                        frame=np.concatenate(frame), T=arr.shape[0], scale=np.asarray(scale))
    tmp.replace(out)
    return name


def _load_cands(cache_dir: Path, name: str):
    d = np.load(cache_dir / f"{name}.npz")
    T, coords, vals, frame = int(d["T"]), d["coords"], d["vals"], d["frame"]
    per_t = [(coords[frame == t], vals[frame == t]) for t in range(T)]
    return per_t, tuple(d["scale"].tolist())


def _score_one(args: tuple[str, str, str, float, str | None]) -> dict:
    """Worker: threshold + link one movie, optionally save geff, return metric row."""
    name, train_dir, cache_dir, thr, geff_dir = args
    cands, scale = _load_cands(Path(cache_dir), name)
    nodes, edges = track_from_candidates(cands, thr, scale, LinkParams())
    g = build_graph(nodes, edges)
    if geff_dir:
        save_geff(build_graph(nodes, edges), Path(geff_dir) / name)  # evaluation mutates g
    return eval_graph(g, name, Path(train_dir))


def run_fold(fold: dict, train_dir: Path, out_root: Path, cache_dir: Path, workers: int, max_movies: int | None,
             ignore_pad: bool = False):
    val, ev = fold["val"], fold["eval"]
    if max_movies:
        val, ev = val[:max_movies], ev[:max_movies]
    t0 = time.time()
    print(f"\n=== fold {fold['split']} ({fold['name']}): val={len(val)} eval={len(ev)} ===")

    tag = f"fold {fold['split']}"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # 1) DoG candidates (slow, cached): one bar tick per movie
        todo = [(n, str(train_dir), str(cache_dir), ignore_pad) for n in sorted(set(val) | set(ev))]
        n_cached = sum((cache_dir / f"{n}.npz").exists() for n, *_ in todo)
        bar = tqdm(total=len(todo), initial=0, desc=f"[{tag}] 1/3 candidates", unit="movie", dynamic_ncols=True)
        bar.set_postfix_str(f"{n_cached} already cached")
        for _ in pool.map(_cache_candidates, todo):
            bar.update()
        bar.close()

        # 2) threshold tuning on VAL: one tick per (threshold, movie)
        tuning = []
        bar = tqdm(total=len(THRESHOLDS) * len(val), desc=f"[{tag}] 2/3 tune on val", unit="run", dynamic_ncols=True)
        for thr in THRESHOLDS:
            rows = []
            for r in pool.map(_score_one, [(n, str(train_dir), str(cache_dir), thr, None) for n in val]):
                rows.append(r)
                bar.update()
            s = score_movies_rows(rows)
            tuning.append({"threshold": thr, **{k: s[k] for k in ("score", "adj_edge_jaccard", "division_jaccard")}})
            best_so_far = max(t["score"] for t in tuning if t["score"] == t["score"]) if tuning else float("nan")
            bar.set_postfix(thr=thr, score=f"{s['score']:.4f}", best=f"{best_so_far:.4f}")
        bar.close()
        best = max(tuning, key=lambda r: -1 if r["score"] != r["score"] else r["score"])
        thr = best["threshold"]
        print(f"  selected threshold {thr} on VAL (score {best['score']:.4f})")

        # 3) apply to EVAL movies
        out_dir = out_root / f"fold_{fold['split']}"
        args = [(n, str(train_dir), str(cache_dir), thr, str(out_dir / "geffs")) for n in ev]
        rows = list(tqdm(pool.map(_score_one, args), total=len(args), desc=f"[{tag}] 3/3 eval",
                         unit="movie", dynamic_ncols=True))

    summary = score_movies_rows(rows)
    meta = {"method": "B0_classical_DoG_hungarian", "fold": fold["split"], "fold_name": fold["name"],
            "n_val": len(val), "n_eval": len(ev), "params": params_dict(DetectParams(ignore_pad=ignore_pad), LinkParams(), thr),
            "val_tuning": tuning, "seconds": round(time.time() - t0, 1)}
    path = write_results(out_dir, rows, summary, meta)
    print(f"  EVAL score={summary['score']:.4f} adjJ={summary['adj_edge_jaccard']:.4f} "
          f"divJ={summary['division_jaccard']} → {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--fold", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default="results/b0_classical")
    ap.add_argument("--cache-dir", default="cache/b0_candidates")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-movies", type=int, default=None, help="debug: cap val/eval movies per fold")
    ap.add_argument("--ignore-pad", action="store_true",
                    help="zero-padded imports (CTC CE --pad): no DoG peaks from the pad step, none inside the pad")
    args = ap.parse_args()

    train_dir = find_data_root(args.data_dir) / "train"
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    folds = {f["split"]: f for f in load_folds(Path(args.folds_file))}
    out_root = Path(args.out)
    if args.max_movies:
        out_root = out_root.with_name(out_root.name + "_debug")
    for k in args.fold:
        run_fold(folds[k], train_dir, out_root, cache_dir, args.workers, args.max_movies, args.ignore_pad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
