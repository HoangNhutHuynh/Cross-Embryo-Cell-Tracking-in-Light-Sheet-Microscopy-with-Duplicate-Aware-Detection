#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G3: swap the LINKER, keep the G2 detections fixed.

Uses the exact nodes chosen by ``eval_detector.py --count-mode permovie`` (same
detections, same per-movie count model and ratio from det_report_count.json), so
any score difference is due to linking alone.

  --linker hungarian   B0 Hungarian + division gate (sanity: reproduces g2det_hungarian_count)
  --linker divot       DivOT unbalanced-OT linker; hyper-parameters tuned on VAL by
                       coordinate search (3 stages), then applied once to EVAL
  --no-split / --no-motion   ablations of mass-splitting / the constant-velocity prior
  --learned runs/g3d/fold_k/best.pt   DivOT with the LEARNED cost (G3d); same nodes, read
                       from the features dir; only the rounding thresholds are tuned on VAL

Outputs results/g3_<variant>/fold_k/ (summary.json with params + val search log).

Usage:
    python scripts/eval_linker.py --fold 0 --linker hungarian
    python scripts/eval_linker.py --fold 0
    python scripts/eval_linker.py --fold 0 --no-split
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from divot.baselines.classical import LinkParams, track_from_candidates
from divot.data import find_data_root
from divot.detect.cache import load_movie_cache
from divot.detect.infer import Detections
from divot.detect.selection import NodeSelection
from divot.evaluation import eval_graph, score_movies_rows, write_results
from divot.graph_io import build_graph, save_geff
from divot.ot.learned import load_edge_cost, load_nodes, track_learned
from divot.ot.linker import OTParams, track_ot
from divot.splits import load_folds

LEARNED_STAGES = [  # the cost (eps, tau, gate, sigma) is fixed by training; tune only the rounding
    {"p_min": (0.05, 0.1, 0.2, 0.3)},
    {"div_threshold": (0.5, 0.7, 0.9), "p_min_div": (0.2, 0.3, 0.5)},
]
STAGES = [  # coordinate search on VAL; each stage keeps the best values of the previous ones
    {"eps": (0.02, 0.05, 0.1), "gate_um": (7.0, 10.0, 14.0)},
    {"velocity": (0.0, 0.5, 1.0), "p_min": (0.1, 0.2, 0.3)},
    {"div_threshold": (0.5, 0.7, 0.9), "p_min_div": (0.2, 0.3, 0.5)},
]


def _init_worker():
    import torch

    torch.set_num_threads(1)


_MODELS: dict = {}


def _run_movie(job: tuple) -> dict:
    cache_dir, det_path, thr, linker, params, train_dir, geff_dir = job
    c = load_movie_cache(Path(cache_dir))
    scale = tuple(c.meta["scale_full"])
    if linker.startswith("learned:"):
        ck = linker.split(":", 1)[1]
        if ck not in _MODELS:
            _MODELS[ck] = load_edge_cost(ck)
        model, lcfg = _MODELS[ck]
        p = {**params, "tau": math.inf if params.get("tau") is None else params["tau"]}
        nodes, edges = track_learned(load_nodes(det_path, not lcfg.get("no_movie_norm", False)), scale, model,
                                     OTParams(**p))
        if geff_dir:
            save_geff(build_graph(nodes, edges), Path(geff_dir) / c.name)
        return eval_graph(build_graph(nodes, edges), c.name, Path(train_dir))
    cands = Detections.load(det_path).frame_candidates(c.T)
    if linker == "hungarian":
        nodes, edges = track_from_candidates(cands, thr, scale, LinkParams(), div_threshold=params["div_gate"])
    else:
        p = {**params, "tau": math.inf if params.get("tau") is None else params["tau"]}
        nodes, edges = track_ot(cands, thr, scale, OTParams(**p))
    if geff_dir:
        save_geff(build_graph(nodes, edges), Path(geff_dir) / c.name)
    return eval_graph(build_graph(nodes, edges), c.name, Path(train_dir))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--run", default=None, help="G2 detector run, default runs/g2_det/fold_<k>")
    ap.add_argument("--det-report", default="det_report_count.json")
    ap.add_argument("--linker", choices=["divot", "hungarian"], default="divot")
    ap.add_argument("--no-split", action="store_true", help="ablation: masses a_i = 1")
    ap.add_argument("--no-motion", action="store_true", help="ablation: velocity prior off")
    ap.add_argument("--params", default=None, help="JSON of OTParams to use instead of tuning on val")
    ap.add_argument("--learned", default=None, help="G3d EdgeCost checkpoint (train_linker.py best.pt)")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run or f"runs/g2_det/fold_{args.fold}")
    sel = NodeSelection.from_run(run, args.det_report)  # the SAME nodes as eval_detector permovie
    rep, cache_root = sel.report, sel.cache_root
    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    train_dir = find_data_root(args.data_dir) / "train"

    if args.learned:
        lcfg = load_edge_cost(args.learned)[1]
        linker_id, nodes_dir = f"learned:{Path(args.learned).resolve()}", Path(lcfg["nodes"])
        thr = {n: -np.inf for n in fold["val"] + fold["eval"]}  # nodes files are already the selection
        path_of = lambda n: nodes_dir / f"{n}.npz"  # noqa: E731
        variant = "divot_learned" + ("_nosplit" if lcfg.get("no_split") else "")
    else:
        linker_id = args.linker
        thr = sel.thresholds(fold["val"] + fold["eval"])
        path_of = sel.det_path
        variant = "hungarian_ref" if args.linker == "hungarian" else \
            "divot" + ("_nosplit" if args.no_split else "") + ("_nomotion" if args.no_motion else "")

    def jobs(names, params, geff_dir=None):
        return [(str(cache_root / n), str(path_of(n)), thr[n], linker_id, params, str(train_dir),
                 str(geff_dir) if geff_dir else None) for n in names]

    out_dir = Path(args.out or f"results/g3_{variant}") / f"fold_{args.fold}"
    t0 = time.time()
    search = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        def val_score(params) -> float:
            rows = list(pool.map(_run_movie, jobs(fold["val"], params)))
            return score_movies_rows(rows)["score"]

        stages = STAGES
        if args.params:
            best = json.loads(Path(args.params).read_text())
        elif args.learned:
            best = OTParams(eps=lcfg["eps"], tau=lcfg["tau"], sigma_um=lcfg["sigma_um"], gate_um=lcfg["gate_um"],
                            split=not lcfg.get("no_split", False), velocity=0.0).as_dict()
            stages = LEARNED_STAGES
        elif args.linker == "hungarian":
            best = {"div_gate": rep["div_gate"]}
            stages = []
        else:
            best = OTParams(split=not args.no_split, velocity=0.0 if args.no_motion else OTParams().velocity).as_dict()
        if not args.params:
            for si, stage in enumerate(stages, 1):
                keys = list(stage)
                if args.no_motion and "velocity" in stage:
                    stage = {**stage, "velocity": (0.0,)}
                grid = [dict(zip(keys, v, strict=True)) for v in itertools.product(*stage.values())]
                results = []
                for g in tqdm(grid, desc=f"[fold {args.fold}] tune stage {si}/{len(stages)}", dynamic_ncols=True):
                    cand = {**best, **{k: float(v) for k, v in g.items()}}
                    s = val_score(cand)
                    results.append((s, cand))
                    search.append({"stage": si, **{k: cand[k] for k in keys}, "val_score": s})
                best = max(results, key=lambda r: -math.inf if r[0] != r[0] else r[0])[1]
                print(f"  stage {si}: " + ", ".join(f"{k}={best[k]}" for k in keys) + f" → val {max(r[0] for r in results):.4f}")

        rows = list(tqdm(pool.map(_run_movie, jobs(fold["eval"], best, out_dir / "geffs")), total=len(fold["eval"]),
                         desc=f"[fold {args.fold}] eval", dynamic_ncols=True))
    summary = score_movies_rows(rows)
    meta = {"method": f"G3_{variant}", "fold": args.fold, "fold_name": fold["name"], "n_eval": len(rows),
            "detector_run": str(run), "det_report": args.det_report, "count_ratio": rep["ratio"],
            "learned_checkpoint": args.learned,
            "params": {k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in best.items()},
            "val_search": search, "seconds": round(time.time() - t0, 1)}
    path = write_results(out_dir, rows, summary, meta)
    print(f"EVAL score={summary['score']:.4f} adjJ={summary['adj_edge_jaccard']:.4f} edgeJ={summary['edge_jaccard']:.4f} "
          f"divJ={summary['division_jaccard']} → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
