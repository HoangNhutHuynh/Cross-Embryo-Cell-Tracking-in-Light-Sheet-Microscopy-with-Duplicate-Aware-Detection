#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Re-centre the B0 DoG candidate cache once (intensity mean shift, full-res frames),
so eval_hybrid.py can use refined DoG nodes without refining inside its tuning grid.

Writes <out-dir>/<movie>.npz in the SAME format as cache/b0_candidates (coords, vals,
frame, T, scale), keeping only candidates with vals > --min-thr (the lowest threshold
eval_hybrid tunes over). Movies: VAL + EVAL of the given folds.

Usage:
    python scripts/refine_candidates.py --fold 0 1
    python scripts/eval_hybrid.py --fold 0 --cand-dir cache/b0_candidates_refined --out results/hybrid_refined
    python scripts/eval_hybrid.py --fold 0 --cand-dir cache/b0_candidates_refined --run runs/g2_ctx0/fold_0 \
        --out results/hybrid_refined_ctx0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zarr
from tqdm import tqdm

from divot.data import find_data_root
from divot.detect.refine import refine_centroids
from divot.splits import load_folds


def _job(job: dict) -> str:
    out = Path(job["out"])
    if out.exists() and not job["overwrite"]:
        return "skip"
    c = np.load(job["cand"])
    keep = c["vals"] > job["min_thr"]
    t, zyx, vals = c["frame"][keep].astype(int), c["coords"][keep].astype(float), c["vals"][keep]
    scale = np.asarray(c["scale"], float)
    arr = zarr.open_group(job["zarr"], mode="r")["0"]
    new = zyx.copy()
    for f in np.unique(t):
        k = t == f
        new[k] = refine_centroids(arr[int(f)], zyx[k], scale, job["radius"])
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, coords=new, vals=vals, frame=c["frame"][keep], T=c["T"], scale=scale,
                        radius_um=job["radius"])
    tmp.replace(out)
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, nargs="+", required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--cand-dir", default="cache/b0_candidates")
    ap.add_argument("--out-dir", default="cache/b0_candidates_refined")
    ap.add_argument("--min-thr", type=float, default=0.01)
    ap.add_argument("--radius-um", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    folds = {f["split"]: f for f in load_folds(Path(args.folds_file))}
    names = sorted({n for k in args.fold for n in folds[k]["val"] + folds[k]["eval"]})
    train_dir = find_data_root(args.data_dir) / "train"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = Path(args.cand_dir)
    missing = [n for n in names if not (cand_dir / f"{n}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} movies missing from {cand_dir} (e.g. {missing[:2]}) — run run_b0_classical.py")
    jobs = [{"cand": str(cand_dir / f"{n}.npz"), "zarr": str(train_dir / f"{n}.zarr"), "out": str(out_dir / f"{n}.npz"),
             "min_thr": args.min_thr, "radius": args.radius_um, "overwrite": args.overwrite} for n in names]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res = list(tqdm(pool.map(_job, jobs), total=len(jobs), desc="refine DoG candidates", dynamic_ncols=True))
    print(f"{res.count('ok')} refined, {res.count('skip')} already present → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
