#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G3d: train the learned DivOT cost end-to-end THROUGH the unrolled Sinkhorn.

Needs runs/g3d/fold_k/nodes (extract_features.py). Train movies supply the sparse
GT edges; model selection uses the OFFICIAL score of linking the VAL movies.

Usage:
    python scripts/train_linker.py --fold 0 --epochs 2 --pairs-per-epoch 64     # smoke test
    python scripts/train_linker.py --fold 0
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
from tqdm import tqdm

from divot.data import find_data_root
from divot.detect.cache import load_movie_cache
from divot.evaluation import eval_graph, score_movies_rows
from divot.graph_io import build_graph
from divot.ot.learned import EdgeCost, build_samples, load_nodes, sample_loss, track_learned
from divot.ot.linker import OTParams
from divot.splits import load_folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--run", default=None, help="G2 detector run (for cache_root), default runs/g2_det/fold_<k>")
    ap.add_argument("--nodes", default=None, help="default runs/g3d/fold_<k>/nodes")
    ap.add_argument("--out", default=None, help="default runs/g3d/fold_<k>")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--pairs-per-epoch", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--eps", type=float, default=0.02, help="G3 fixed-cost tuning chose 0.02 on fold 0")
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--gate-um", type=float, default=7.0, help="G3 fixed-cost tuning chose 7 µm on fold 0")
    ap.add_argument("--sigma-um", type=float, default=5.0)
    ap.add_argument("--n-iter", type=int, default=100, help="unrolled Sinkhorn iterations during training")
    ap.add_argument("--absolute-features", action="store_true", help="also feed raw f_i, f_j (v1 behaviour)")
    ap.add_argument("--no-movie-norm", action="store_true", help="disable per-movie feature standardisation")
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--max-val-movies", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run = Path(args.run or f"runs/g2_det/fold_{args.fold}")
    cache_root = Path(json.loads((run / "config.json").read_text())["cache_root"])
    nodes_dir = Path(args.nodes or f"runs/g3d/fold_{args.fold}/nodes")
    out = Path(args.out or f"runs/g3d/fold_{args.fold}")
    out.mkdir(parents=True, exist_ok=True)
    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    train_dir = find_data_root(args.data_dir) / "train"

    # ---- training samples (sparse GT of the TRAIN movies) ----------------------------
    samples, totals = [], {"gt_edges_usable": 0, "gt_edges_unreachable": 0, "pairs": 0}
    feats = []
    for n in tqdm(fold["train"], desc="build samples", unit="movie", dynamic_ncols=True):
        c, nd = load_movie_cache(cache_root / n), load_nodes(nodes_dir / f"{n}.npz", not args.no_movie_norm)
        s, st = build_samples(nd, c.nodes, c.edges, c.meta["scale_full"], args.gate_um)
        samples += s
        feats.append(nd["feat"])
        for k in totals:
            totals[k] += st[k]
    if not samples:
        raise SystemExit("no supervised frame pairs — check the nodes dir and GT")
    allf = np.concatenate(feats)
    print(f"{len(samples)} supervised frame pairs | GT edges usable {totals['gt_edges_usable']:,}, "
          f"outside the {args.gate_um} µm gate {totals['gt_edges_unreachable']:,}")

    cfg = {**vars(args), "feat_dim": int(allf.shape[1]), "cache_root": str(cache_root), "nodes": str(nodes_dir)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    model = EdgeCost(allf.shape[1], args.hidden, allf.mean(0), allf.std(0) + 1e-6, relative=not args.absolute_features)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    params = OTParams(eps=args.eps, tau=args.tau, sigma_um=args.sigma_um, gate_um=args.gate_um,
                      split=not args.no_split, p_min=0.1, div_threshold=0.7, p_min_div=0.2)

    val_names = fold["val"][: args.max_val_movies]
    val_nodes = {n: load_nodes(nodes_dir / f"{n}.npz", not args.no_movie_norm) for n in val_names}
    val_scale = {n: load_movie_cache(cache_root / n).meta["scale_full"] for n in val_names}

    def val_score() -> float:
        rows = []
        for n in tqdm(val_names, desc="  val link", unit="movie", leave=False, dynamic_ncols=True):
            nodes, edges = track_learned(val_nodes[n], val_scale[n], model, params)
            rows.append(eval_graph(build_graph(nodes, edges), n, train_dir))
        return score_movies_rows(rows)["score"]

    best = val_score()
    print(f"epoch 0 (= fixed-cost DivOT, zero-init residual): val score {best:.4f}")
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": 0, "val_score": best}, out / "best.pt")
    log = out / "train_log.csv"
    with open(log, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "loss", "val_score", "sec"])
        csv.writer(fh).writerow([0, "", best, 0])

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.choice(len(samples), size=args.pairs_per_epoch, replace=len(samples) < args.pairs_per_epoch)
        losses, skipped = [], 0
        bar = tqdm(range(0, len(order), args.batch), desc=f"epoch {epoch}/{args.epochs}", dynamic_ncols=True)
        for k in bar:
            loss = torch.stack([sample_loss(model, samples[i], args.eps, args.tau, args.sigma_um, not args.no_split,
                                            args.n_iter) for i in order[k:k + args.batch]]).mean()
            opt.zero_grad()
            if torch.isfinite(loss):
                loss.backward()
            grads_ok = torch.isfinite(loss) and all(
                p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            if not grads_ok:  # never let one bad batch poison the weights
                skipped += 1
                bar.set_postfix(loss=f"{np.mean(losses) if losses else float('nan'):.4f}", skipped=skipped)
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            bar.set_postfix(loss=f"{np.mean(losses):.4f}", skipped=skipped)
        if skipped:
            print(f"  warning: {skipped} batches skipped (non-finite loss/gradients) in epoch {epoch}")
        if not losses:
            raise SystemExit("every batch was non-finite — try --eps 0.05")
        vs = float("nan")
        if epoch % args.val_every == 0 or epoch == args.epochs:
            vs = val_score()
            improved = vs > best
            print(f"epoch {epoch}: loss {np.mean(losses):.4f} | val score {vs:.4f} {'*best*' if improved else ''}")
            if improved:
                best = vs
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_score": vs}, out / "best.pt")
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "opt": opt.state_dict()}, out / "last.pt")
        with open(log, "a", newline="") as fh:
            csv.writer(fh).writerow([epoch, np.mean(losses), "" if math.isnan(vs) else vs, round(time.time() - t0, 1)])
    print(f"done. best val score {best:.4f} → {out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
