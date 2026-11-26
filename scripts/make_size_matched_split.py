#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Size-matched control for the specimen-shift claim (reviewer M2 / DA-2).

Fold 0 trains on 44b6 (64 movies, 17 843 annotated train nodes), fold 1 on 6bba
(115 movies, 103 230 nodes). Split 3 trains on a seeded subset of fold-1 TRAIN movies
(6bba) whose summed GT node count matches fold-0 TRAIN, validates on a subset of fold-1
VAL matched to fold-0 VAL, and evaluates on the unchanged fold-1 EVAL movies (44b6, 71).
The same eval movies as fold 1 make "full 6bba vs size-matched 6bba" a paired comparison.

The frozen splits/ directory is NOT touched: the three split files are copied to --out
with split 3 appended.

    python scripts/make_size_matched_split.py                       # → splits_sm/
    python scripts/make_size_matched_split.py --seed 1 --out splits_sm1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def node_count(cache: Path, movie: str) -> int:
    return int(len(np.load(cache / movie / "gt.npz")["nodes"]))


def closest_subset(names: list[str], n: dict[str, int], target: int, rng: random.Random, tries: int) -> list[str]:
    """Best prefix over `tries` random orders: the subset whose node sum is closest to target."""
    best, best_err = [], float("inf")
    for _ in range(tries):
        order = names[:]
        rng.shuffle(order)
        s = 0
        for i, m in enumerate(order):
            s += n[m]
            err = abs(s - target)
            if err < best_err:
                best, best_err = sorted(order[: i + 1]), err
            if s > target:
                break
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="splits_sm")
    ap.add_argument("--cache", default="cache/ds144")
    ap.add_argument("--source-fold", type=int, default=1, help="fold whose train/val/eval movies are subsampled")
    ap.add_argument("--target-fold", type=int, default=0, help="fold whose train/val node counts are matched")
    ap.add_argument("--new-split", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tries", type=int, default=2000)
    args = ap.parse_args()

    src_dir, out = Path(args.splits), Path(args.out)
    cache = Path(args.cache)
    full = json.loads((src_dir / "folds_full.json").read_text())
    by = {f["split"]: f for f in full}
    if args.new_split in by:
        raise SystemExit(f"split {args.new_split} already exists in {src_dir}/folds_full.json")
    src, tgt = by[args.source_fold], by[args.target_fold]
    n = {m: node_count(cache, m) for f in (src, tgt) for k in ("train", "val") for m in f[k]}
    rng = random.Random(args.seed)

    new = {"split": args.new_split, "name": f"{src['name'].split('->')[0]}(size-matched)->{src['name'].split('->')[1]}",
           "train": closest_subset(src["train"], n, sum(n[m] for m in tgt["train"]), rng, args.tries),
           "val": closest_subset(src["val"], n, sum(n[m] for m in tgt["val"]), rng, args.tries),
           "eval": list(src["eval"])}

    out.mkdir(parents=True, exist_ok=True)
    (out / "folds_full.json").write_text(json.dumps(full + [new], indent=1))
    for fn, test in (("train_folds.json", "val"), ("eval_folds.json", "eval")):
        rows = json.loads((src_dir / fn).read_text())
        rows.append({"split": args.new_split, "train": new["train"], "test": new[test]})
        (out / fn).write_text(json.dumps(rows, indent=1))

    info = {"seed": args.seed, "source_fold": args.source_fold, "target_fold": args.target_fold, "split": args.new_split}
    for k in ("train", "val"):
        info[k] = {"movies": len(new[k]), "nodes": sum(n[m] for m in new[k]),
                   "target_movies": len(tgt[k]), "target_nodes": sum(n[m] for m in tgt[k]),
                   "source_movies": len(src[k]), "source_nodes": sum(n[m] for m in src[k])}
    info["eval"] = {"movies": len(new["eval"])}
    (out / "size_matched_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    print(f"→ {out}/folds_full.json, train_folds.json, eval_folds.json (split {args.new_split} appended)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
