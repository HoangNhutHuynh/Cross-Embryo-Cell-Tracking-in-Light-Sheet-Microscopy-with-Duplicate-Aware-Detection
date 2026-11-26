#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Create the frozen G1 splits under ./splits (commit them; never regenerate silently).

Usage:
    python scripts/make_splits.py            # uses $DIVOT_DATA_DIR
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from divot.data import find_data_root, list_movies
from divot.splits import build_folds, write_split_files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="overwrite existing frozen splits")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if (out_dir / "folds_full.json").exists() and not args.force:
        raise SystemExit(f"{out_dir}/folds_full.json already exists — splits are frozen. Use --force to rebuild.")

    by_embryo: dict[str, list[str]] = defaultdict(list)
    for m in list_movies(find_data_root(args.data_dir), "train"):
        by_embryo[m.embryo].append(m.name)

    folds = build_folds(dict(by_embryo), seed=args.seed)
    for p in write_split_files(folds, out_dir):
        print("wrote", p)
    for f in folds:
        print(f"fold {f['split']} ({f['name']}): train={len(f['train'])} val={len(f['val'])} eval={len(f['eval'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
