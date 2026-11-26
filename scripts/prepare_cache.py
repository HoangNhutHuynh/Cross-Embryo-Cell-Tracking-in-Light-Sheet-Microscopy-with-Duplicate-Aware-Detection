#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G2 step 0: build the downsampled training cache (CPU, run once).

~52 MB per movie at the default (1,4,4) downsampling → ~10 GB for all 199 train movies.

Usage:
    python scripts/prepare_cache.py --limit 2          # quick check
    python scripts/prepare_cache.py --workers 4        # all train movies
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from divot.data import find_data_root, list_movies
from divot.detect.cache import DEFAULT_DS, build_movie_cache


def _build(args):
    movie, root, ds, overwrite = args
    build_movie_cache(movie, Path(root), tuple(ds), overwrite)
    return movie.name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--cache-root", default="cache/ds144")
    ap.add_argument("--split", nargs="+", default=["train"], choices=["train", "test"])
    ap.add_argument("--ds", default=",".join(map(str, DEFAULT_DS)), help="Z,Y,X downsampling")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = find_data_root(args.data_dir)
    ds = [int(v) for v in args.ds.split(",")]
    movies = [m for s in args.split for m in list_movies(root, s)]
    if args.limit:
        movies = movies[: args.limit]
    Path(args.cache_root).mkdir(parents=True, exist_ok=True)
    done = sum((Path(args.cache_root) / m.name / "meta.json").exists() for m in movies)

    jobs = [(m, args.cache_root, ds, args.overwrite) for m in movies]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_build, j) for j in jobs]
        bar = tqdm(as_completed(futs), total=len(futs), desc="cache", unit="movie", dynamic_ncols=True)
        bar.set_postfix_str(f"{done} already cached")
        for f in bar:
            f.result()
    print(f"cache ready: {args.cache_root} ({len(movies)} movies, ds={ds})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
