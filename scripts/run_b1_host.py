#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G1 / B1: official host baseline (TemporalUNet3D + node transformer), GPU.

Runs the host's own train/predict scripts UNCHANGED from a clone of
royerlab/kaggle-cell-tracking-competition, but with divot's frozen splits:
  - training & checkpoint selection on  splits/train_folds.json  (test = VAL of the training embryo)
  - prediction on                       splits/eval_folds.json   (test = held-out EVAL movies)
so the host's "best checkpoint" is never selected on evaluation movies.
Scores are then computed with divot's evaluation path and written to results/b1_host/.

Usage:
    python scripts/run_b1_host.py --repo ..\\third_party\\kaggle-cell-tracking-competition --fold 0 --max-iters 50   # smoke test
    python scripts/run_b1_host.py --repo ..\\third_party\\kaggle-cell-tracking-competition --fold 0 1 --epochs 3
"""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
import time
from pathlib import Path

from divot.data import find_data_root
from divot.evaluation import eval_geff_dir, score_movies_rows, write_results
from divot.splits import load_folds


def _run(cmd: list[str], cwd: Path, env: dict) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            f"torch {torch.__version__} has no CUDA (cuda.is_available() is False). The host baseline needs a GPU.\n"
            "Install a CUDA build, e.g.:\n"
            "  python -m pip uninstall -y torch\n"
            "  python -m pip install torch --index-url https://download.pytorch.org/whl/cu130"
        )
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="clone of royerlab/kaggle-cell-tracking-competition")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--fold", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--method", default="divot_b1_host")
    ap.add_argument("--epochs", type=int, default=3, help="3 = what the released host baseline used")
    ap.add_argument("--max-iters", type=int, default=None, help="cap iterations per epoch (smoke test)")
    ap.add_argument("--batch-size", type=int, default=4, help="host default 16 will not fit in 8 GB")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--use-ilp", action="store_true", help="host ILP linking (needs a working ilpy solver)")
    ap.add_argument("--skip-train", action="store_true", help="reuse trained weights, re-run predict + eval")
    ap.add_argument("--eval-only", action="store_true", help="reuse saved predictions, only score them (no GPU)")
    ap.add_argument("--out", default="results/b1_host")
    args = ap.parse_args()

    if not args.eval_only:  # fail fast: the host training loop calls torch.cuda.synchronize() unconditionally
        _require_cuda()

    repo = Path(args.repo).resolve()
    if not (repo / "scripts" / "train_unet_transformer.py").exists():
        raise SystemExit(f"{repo} is not a clone of the host repo (scripts/train_unet_transformer.py missing).")
    train_dir = (find_data_root(args.data_dir) / "train").resolve()
    splits_dir = Path(args.splits_dir).resolve()
    folds = {f["split"]: f for f in load_folds(splits_dir / "folds_full.json")}

    env = dict(os.environ, CELLMOT_DATA_DIR=str(train_dir), PYTHONUTF8="1")
    py = sys.executable
    user = os.environ.get("USER", os.environ.get("USERNAME", getpass.getuser()))

    for k in args.fold:
        t0 = time.time()
        fold = folds[k]
        if not (args.skip_train or args.eval_only):
            cmd = [py, "scripts/train_unet_transformer.py", "--method", args.method,
                   "--data-dir", str(train_dir), "--splits", str(splits_dir / "train_folds.json"),
                   "--split", str(k), "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                   "--num-workers", str(args.num_workers), "--single-gpu"]
            if args.max_iters:
                cmd += ["--max-iters", str(args.max_iters)]
            _run(cmd, repo, env)

        if not args.eval_only:
            cmd = [py, "scripts/predict_unet_transformer.py", "--method", args.method,
                   "--data-dir", str(train_dir), "--splits", str(splits_dir / "eval_folds.json"), "--split", str(k)]
            if args.use_ilp:
                cmd.append("--use-ilp")
            _run(cmd, repo, env)

        pred_dir = repo / "predictions" / user / args.method / f"split_{k}"
        skipped: list[dict] = []
        rows = eval_geff_dir(pred_dir, fold["eval"], train_dir, desc=f"[fold {k}] eval", skipped=skipped)
        n_empty = sum(1 for r in rows if r["num_pred_nodes"] == 0 or r["edge_tp"] + r["edge_fp"] == 0)
        summary = score_movies_rows(rows)
        meta = {"method": "B1_host_TemporalUNet3D_transformer", "fold": k, "fold_name": fold["name"],
                "n_eval": len(fold["eval"]), "n_scored": len(rows), "n_empty_or_edgeless": n_empty,
                "skipped": skipped, "epochs": args.epochs,
                "max_iters": args.max_iters, "batch_size": args.batch_size, "use_ilp": args.use_ilp,
                "seed": None,  # host CLI exposes no seed → runs are not bit-reproducible
                "pred_dir": str(pred_dir), "seconds": round(time.time() - t0, 1)}
        out = Path(args.out + ("_debug" if args.max_iters else ""))  # smoke runs stay out of RESULTS.md
        path = write_results(out / f"fold_{k}", rows, summary, meta)
        print(f"\nfold {k} EVAL score={summary['score']:.4f} adjJ={summary['adj_edge_jaccard']:.4f} "
              f"| scored {len(rows)}/{len(fold['eval'])}, empty/edgeless {n_empty}, skipped {len(skipped)} → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
