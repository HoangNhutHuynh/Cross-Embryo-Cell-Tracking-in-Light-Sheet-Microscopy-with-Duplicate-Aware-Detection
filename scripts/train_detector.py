#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G2: train the sparse-GT 3D U-Net detector on one fold.

Model selection uses VAL movies of the training embryo only (frozen splits);
the selection metric is recall@K, K = T_true per frame — threshold-free, so it
is not biased by the node-count calibration done later in eval_detector.py.

Usage:
    python scripts/train_detector.py --fold 0 --epochs 2 --samples-per-epoch 64   # smoke test
    python scripts/train_detector.py --fold 0                                      # full run
    python scripts/train_detector.py --fold 0 --resume                             # continue after Ctrl+C
    python scripts/train_detector.py --fold 0 --pseudo-dir runs/g2_det/fold_0/pseudo_tau0.5   # G2b student
    python scripts/train_detector.py --fold 0 --arch twobranch --out runs/g2_2b             # decoupled detector

Two checkpoints are kept: best.pt (val recall@K, used for heat/offset) and
best_div.pt (val division AUROC — the division head overfits early because
division events are scarce, so it gets its own early-stopping point).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from divot.detect.cache import load_movie_cache
from divot.detect.dataset import DetectionDataset, collate
from divot.detect.infer import predict_movie
from divot.detect.losses import division_loss, masked_focal_loss, offset_loss
from divot.detect.metrics import movie_detection_stats, summarise_detection
from divot.detect.model import build_detector
from divot.splits import load_folds

VAL_THR = 0.3  # fixed threshold for the logged val recall (selection uses recall@K)


def build_model(cfg: dict):
    return build_detector(cfg)


def _release_gpu(device) -> None:
    # Training and full-frame validation allocate differently shaped blocks; on large volumes the cached
    # blocks of both no longer fit in VRAM and Windows silently spills to shared memory (~30x slower).
    if device.type == "cuda":
        torch.cuda.empty_cache()


def validate(model, caches, device, context, amp) -> dict:
    _release_gpu(device)
    rows = [movie_detection_stats(c, predict_movie(model, c, device, context=context, amp=amp), VAL_THR)
            for c in tqdm(caches, desc="  val", unit="movie", leave=False, dynamic_ncols=True)]
    _release_gpu(device)
    return summarise_detection(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--cache-root", default="cache/ds144")
    ap.add_argument("--out", default="runs/g2_det")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples-per-epoch", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--widths", default="16,32,64,128")
    ap.add_argument("--context", type=int, default=1, help="frames on each side of t as input channels")
    ap.add_argument("--arch", choices=["unet", "twobranch"], default="unet",
                    help="twobranch: per-frame trunk → localisation from t only, division from t-1,t,t+1")
    ap.add_argument("--div-widths", default="32,64", help="twobranch: widths of the division U-Net")
    ap.add_argument("--div-detach", action="store_true", help="twobranch: stop division gradients at the trunk")
    ap.add_argument("--off-weight", type=float, default=1.0)
    ap.add_argument("--div-weight", type=float, default=1.0)
    ap.add_argument("--div-frac", type=float, default=0.25, help="fraction of samples drawn from division frames")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-val-movies", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop once val recall@K has not improved for this many epochs (0 = train all epochs)")
    ap.add_argument("--pseudo-dir", default=None, help="teacher pseudo-labels (make_pseudo_labels.py)")
    args = ap.parse_args()

    if args.arch == "twobranch" and args.context != 1:
        print(f"note: --arch twobranch uses frames t-1, t, t+1 → --context set to 1 (was {args.context})")
        args.context = 1
    transductive = False
    if args.pseudo_dir:
        st = json.loads((Path(args.pseudo_dir) / "stats.json").read_text())
        transductive = bool(st["args"].get("transductive"))
        if args.out == "runs/g2_det":  # keep students apart from the teacher
            args.out = "runs/g2_det_pl" + ("_transductive" if transductive else "")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no CUDA — running on CPU (fine for a smoke test only).")
    else:
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    amp = (not args.no_amp) and device.type == "cuda"

    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    root = Path(args.cache_root)
    missing = [n for n in fold["train"] + fold["val"] if not (root / n / "meta.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} movies missing from {root} (e.g. {missing[:3]}). Run prepare_cache.py first.")
    train_dirs = [root / n for n in fold["train"]]
    if transductive:  # unlabelled target-embryo movies, trained from pseudo-labels only (GT never read)
        train_dirs += [root / n for n in fold["eval"] if (Path(args.pseudo_dir) / f"{n}.npz").exists()]
    val_caches = [load_movie_cache(root / n) for n in fold["val"][: args.max_val_movies]]

    run = Path(args.out) / f"fold_{args.fold}"
    run.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "widths": [int(w) for w in args.widths.split(",")],
           "div_widths": [int(w) for w in args.div_widths.split(",")],
           "cache_root": str(root), "ds": val_caches[0].meta["ds"]}
    (run / "config.json").write_text(json.dumps(cfg, indent=1))

    model = build_model(cfg).to(device)
    print(f"{args.arch} params: {sum(p.numel() for p in model.parameters()):,} | fold {args.fold} ({fold['name']}) "
          f"| train {len(train_dirs)} movies, val {len(val_caches)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(args.samples_per_epoch / args.batch_size)
    total, warm = args.epochs * steps_per_epoch, steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best, best_div, best_epoch = 0, -1.0, -1.0, 0
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_div = ck["epoch"] + 1, ck["best"], ck.get("best_div", -1.0)
        print(f"resumed from epoch {ck['epoch']} (best recall@K {best:.4f})")
        if (run / "train_log.csv").exists():                # epoch of the current best.pt
            with open(run / "train_log.csv", newline="") as fh:
                rk = [(float(r["recall_at_k"]), int(r["epoch"])) for r in csv.DictReader(fh)]
            top = max(r for r, _ in rk)
            best_epoch = min(e for r, e in rk if r == top)

    log_path = run / "train_log.csv"
    if args.patience and start and start - best_epoch >= args.patience:     # resumed past the stopping point
        msg = f"early stop after epoch {start}: no val recall@K gain since epoch {best_epoch}"
        print(msg)
        (run / "early_stop.txt").write_text(msg + "\n")
        start = args.epochs
    for epoch in range(start, args.epochs):
        t0 = time.time()
        ds = DetectionDataset(train_dirs, args.samples_per_epoch, seed=args.seed * 100_003 + epoch,
                              context=args.context, div_frac=args.div_frac,
                              gt_movies=set(fold["train"]), pseudo_dir=args.pseudo_dir)
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate,
                            pin_memory=device.type == "cuda", drop_last=True)
        model.train()
        sums, n_ok, n_skip = np.zeros(4), 0, 0
        bar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", unit="batch", dynamic_ncols=True)
        for n, b in enumerate(bar, 1):
            img = b["img"].to(device, non_blocking=True)
            heat, mask = b["heat"].to(device), b["mask"].to(device)
            pts, off, div = b["pts"].to(device), b["off"].to(device), b["div"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                o = model(img)
            l_heat = masked_focal_loss(o["heat"], heat, mask)
            l_off = offset_loss(o["offset"], pts, off)
            l_div = division_loss(o["div"], pts, div)
            loss = l_heat + args.off_weight * l_off + args.div_weight * l_div
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):          # never step on a non-finite loss (logged as 'skipped')
                n_skip += 1
                sched.step()                      # keep the LR schedule on time
                bar.set_postfix(skipped=n_skip)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += [loss.item(), l_heat.item(), l_off.item(), l_div.item()]
            n_ok += 1
            m = sums / n_ok
            bar.set_postfix(loss=f"{m[0]:.3f}", heat=f"{m[1]:.3f}", off=f"{m[2]:.3f}", div=f"{m[3]:.3f}",
                            lr=f"{sched.get_last_lr()[0]:.1e}", skipped=n_skip)
        if n_ok == 0:
            raise SystemExit(f"epoch {epoch + 1}: every batch had a non-finite loss — stopping (weights unchanged)")
        if n_skip:
            print(f"WARNING: epoch {epoch + 1}: skipped {n_skip}/{n} batches with non-finite loss")

        v = validate(model, val_caches, device, args.context, amp)
        improved = v["recall_at_k"] > best
        if improved:
            best_epoch = epoch + 1
        best = max(best, v["recall_at_k"])
        div_ok = v["div_pos"] > 0 and v["div_auroc"] == v["div_auroc"]
        div_improved = div_ok and v["div_auroc"] > best_div
        if div_improved:
            best_div = v["div_auroc"]
        print(f"epoch {epoch + 1}: val recall@K={v['recall_at_k']:.4f} recall@{VAL_THR}={v['recall']:.4f} "
              f"count_ratio@{VAL_THR}={v['count_ratio']:.2f} div_AUROC={v['div_auroc']:.3f} "
              f"(+{v['div_pos']}/-{v['div_neg']}) {'*best*' if improved else ''}{' *best_div*' if div_improved else ''} "
              f"[{time.time() - t0:.0f}s]")
        state = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "best": best, "best_div": best_div,
                 "val": v}
        if improved:
            torch.save(state, run / "best.pt")
        if div_improved:
            torch.save(state, run / "best_div.pt")
        torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()},
                   run / "last.pt")
        row = {"epoch": epoch + 1, "loss": m[0], "heat": m[1], "off": m[2], "div": m[3],
               **{k: v[k] for k in ("recall_at_k", "recall", "count_ratio", "div_auroc")}, "sec": time.time() - t0,
               "skipped": n_skip}
        new = not log_path.exists()
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if args.patience and epoch + 1 - best_epoch >= args.patience:
            msg = f"early stop after epoch {epoch + 1}: no val recall@K gain since epoch {best_epoch}"
            print(msg)
            (run / "early_stop.txt").write_text(msg + "\n")
            break
    print(f"done. best val recall@K = {best:.4f} → {run / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
