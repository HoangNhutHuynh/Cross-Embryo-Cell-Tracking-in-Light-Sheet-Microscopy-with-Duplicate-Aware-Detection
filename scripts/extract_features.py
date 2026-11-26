#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G3d step 1: the final node set of every movie of a fold + U-Net features at each node.

Nodes = G2 permovie selection (identical to g2det_hungarian_count / g3_* rows).
Writes <out>/<movie>.npz with t, zyx (full-res vox), score, div, feat (float16), thr.

Usage:
    python scripts/extract_features.py --fold 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from divot.detect.cache import load_movie_cache
from divot.detect.infer import Detections, sample_features
from divot.detect.model import build_detector
from divot.detect.selection import NodeSelection
from divot.splits import load_folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--run", default=None, help="G2 detector run, default runs/g2_det/fold_<k>")
    ap.add_argument("--det-report", default="det_report_count.json")
    ap.add_argument("--out", default=None, help="default runs/g3d/fold_<k>/nodes")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    run = Path(args.run or f"runs/g2_det/fold_{args.fold}")
    sel = NodeSelection.from_run(run, args.det_report)
    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    names = fold["train"] + fold["val"] + fold["eval"]
    out = Path(args.out or f"runs/g3d/fold_{args.fold}/nodes")
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_detector(cfg).to(device)
    model.load_state_dict(ck["model"])

    todo = [n for n in names if args.overwrite or not (out / f"{n}.npz").exists()]
    thr = sel.thresholds(todo) if todo else {}
    for n in tqdm(todo, desc="features", unit="movie", dynamic_ncols=True):
        c = load_movie_cache(sel.cache_root / n)
        d = Detections.load(sel.det_path(n)).above(thr[n])
        feat = sample_features(model, c, d.t, d.zyx, device, context=cfg["context"])
        np.savez_compressed(out / f"{n}.npz", t=d.t, zyx=d.zyx, score=d.score, div=d.div,
                            feat=feat.astype(np.float16), thr=thr[n])
    print(f"{len(names)} movies → {out} ({len(todo)} new)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
