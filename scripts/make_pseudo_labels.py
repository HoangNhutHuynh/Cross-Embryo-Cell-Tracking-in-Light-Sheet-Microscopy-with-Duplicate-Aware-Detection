#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G2b: teacher pseudo-labels for self-training.

Default: pseudo-label the fold's TRAIN movies (standard self-training — more
positives from the cells the sparse GT leaves unannotated).

--transductive also pseudo-labels the fold's EVAL movies WITHOUT reading their GT
(unsupervised domain adaptation to the unseen embryo). Report such runs as
transductive in the paper; they are written to a separate folder.

Usage:
    python scripts/make_pseudo_labels.py --fold 0
    python scripts/make_pseudo_labels.py --fold 0 --transductive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from divot.detect.cache import load_movie_cache
from divot.detect.infer import predict_movie
from divot.detect.model import build_detector
from divot.detect.pseudo import select_pseudo, to_pseudo_arrays
from divot.splits import load_folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--run", default=None, help="teacher run, default runs/g2_det/fold_<k>")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--tau", type=float, default=0.5, help="teacher score threshold")
    ap.add_argument("--temporal-um", type=float, default=4.0)
    ap.add_argument("--gt-exclusion-um", type=float, default=6.0)
    ap.add_argument("--transductive", action="store_true")
    args = ap.parse_args()

    run = Path(args.run or f"runs/g2_det/fold_{args.fold}")
    ck = torch.load(run / args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(cfg).to(device)
    model.load_state_dict(ck["model"])

    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    jobs = [(n, True) for n in fold["train"]] + ([(n, False) for n in fold["eval"]] if args.transductive else [])
    out = run / f"pseudo_tau{args.tau:g}{'_transductive' if args.transductive else ''}"
    out.mkdir(parents=True, exist_ok=True)

    stats = []
    bar = tqdm(jobs, desc="pseudo-label", unit="movie", dynamic_ncols=True)
    for name, labelled in bar:
        c = load_movie_cache(Path(cfg["cache_root"]) / name)
        dets = predict_movie(model, c, device, context=cfg["context"], amp=device.type == "cuda", floor=args.tau)
        mask = select_pseudo(dets, c.meta["scale_full"], args.tau, args.temporal_um,
                             gt_nodes=c.nodes if labelled else None, gt_exclusion_um=args.gt_exclusion_um)
        arr = to_pseudo_arrays(c, dets, mask)
        np.savez_compressed(out / f"{name}.npz", **arr)
        n_gt = len(c.nodes) if (labelled and c.nodes is not None) else 0
        stats.append({"movie": name, "labelled": labelled, "pseudo": int(mask.sum()), "gt": n_gt,
                      "pseudo_per_frame": float(mask.sum() / c.T), "bg_thr": arr["bg_thr"]})
        bar.set_postfix(pseudo=stats[-1]["pseudo"], gt=n_gt)
    (out / "stats.json").write_text(json.dumps({"args": vars(args), "movies": stats}, indent=1))
    tot_p, tot_g = sum(s["pseudo"] for s in stats), sum(s["gt"] for s in stats)
    print(f"{len(stats)} movies → {out} | pseudo {tot_p:,} vs GT {tot_g:,} nodes "
          f"(×{tot_p / max(tot_g, 1):.1f}) | then: train_detector.py --fold {args.fold} --pseudo-dir \"{out}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
