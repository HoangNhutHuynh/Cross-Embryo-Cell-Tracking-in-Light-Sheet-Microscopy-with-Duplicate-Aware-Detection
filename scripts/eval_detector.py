#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""G2/G2b evaluation: detector quality + end-to-end score with the B0 Hungarian linker.

1. predict movies with best.pt (division probs from best_div.pt when present)
2. choose how many nodes to keep per movie (--count-mode):
     global    one score threshold calibrated on VAL to ratio·ΣT_true          (G2)
     permovie  per-movie threshold keeping ratio·Ĉ peaks, Ĉ from a count model
               fitted on the fold's TRAIN movies (no T_true needed at test)   (G2b)
     oracle    per-movie threshold from the TRUE T_true — ANALYSIS upper bound only
3. tune (ratio, division gate) on VAL only, by official score
4. report detector metrics and score EVAL with the official metric

Outputs: <run>/det_report[_<mode>].json and results/<out><suffix>/fold_k/

Usage:
    python scripts/eval_detector.py --fold 0                          # global (G2)
    python scripts/eval_detector.py --fold 0 --count-mode permovie    # G2b
    python scripts/eval_detector.py --fold 0 --count-mode oracle      # analysis upper bound
    # seed ensemble: --run is the NEW (output) run dir; members' best.pt / best_div.pt are averaged
    python scripts/eval_detector.py --fold 0 --count-mode permovie --run runs/g2_2b_ens/fold_0 \
        --ensemble runs/g2_2b/fold_0 runs/g2_2b_s1/fold_0 runs/g2_2b_s2/fold_0
    # one checkpoint for localisation AND division (no best_div.pt): --div-ckpt none
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from divot.baselines.classical import LinkParams, track_from_candidates
from divot.data import find_data_root
from divot.detect.cache import load_movie_cache
from divot.detect.count import CountModel, movie_features, per_movie_thresholds
from divot.detect.infer import Detections, calibrate_threshold, predict_movie
from divot.detect.metrics import movie_detection_stats, summarise_detection
from divot.detect.model import EnsembleDetector, build_detector
from divot.evaluation import eval_graph, score_movies_rows, write_results
from divot.graph_io import build_graph, save_geff
from divot.splits import load_folds

RATIOS = (0.8, 0.9, 1.0, 1.1, 1.2)
DIV_GATES = (None, 0.3, 0.5, 0.7, 0.9)  # None = B0 heuristic ungated
SUFFIX = {"global": "", "permovie": "_count", "oracle": "_oraclecount"}


def _load_model(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = build_detector(cfg).to(device)
    m.load_state_dict(ck["model"])
    return m, cfg, ck


def _link_and_score(cache, dets, thr, div_gate, train_dir, geff_dir=None) -> dict:
    nodes, edges = track_from_candidates(dets.frame_candidates(cache.T), thr, tuple(cache.meta["scale_full"]),
                                         LinkParams(), div_threshold=div_gate)
    if geff_dir is not None:
        save_geff(build_graph(nodes, edges), Path(geff_dir) / cache.name)
    return eval_graph(build_graph(nodes, edges), cache.name, train_dir)


def _count_error(counts: dict, caches) -> dict:
    lr = np.array([math.log(counts[c.name] / c.meta["T_true"]) for c in caches])
    return {"median_abs_log_ratio": float(np.median(np.abs(lr))), "mean_log_ratio": float(lr.mean()),
            "total_ratio": float(sum(counts[c.name] for c in caches) / sum(c.meta["T_true"] for c in caches))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--run", default=None, help="default runs/g2_det/fold_<k>")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--div-ckpt", default="best_div.pt",
                    help="used for division probs if it exists in --run ('none': take division from --ckpt)")
    ap.add_argument("--ensemble", nargs="+", default=None,
                    help="member run dirs to average (their --ckpt / --div-ckpt); --run is then the output dir")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None,
                    help="default results/<run name>_hungarian, e.g. runs/g2_det_v1 → results/g2det_v1_hungarian")
    ap.add_argument("--tie-eps", type=float, default=0.005,
                    help="among val configs within eps of the best score, prefer the LARGER count ratio")
    ap.add_argument("--count-mode", choices=list(SUFFIX), default="global")
    ap.add_argument("--overwrite-dets", action="store_true")
    ap.add_argument("--floor", type=float, default=0.005, help="lowest peak score kept (room for count calibration)")
    ap.add_argument("--ratio", type=float, default=None,
                    help="ANALYSIS ONLY: fix the count ratio instead of tuning it on val (writes to a _ratio<R> dir)")
    args = ap.parse_args()

    run = Path(args.run or f"runs/g2_det/fold_{args.fold}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    div_model, div_tag = None, ""
    use_div = args.div_ckpt.lower() != "none"
    if args.ensemble:
        members = [Path(m) for m in args.ensemble]
        loaded = [_load_model(m / args.ckpt, device) for m in members]
        model, cfg = EnsembleDetector([m for m, _, _ in loaded]).to(device), loaded[0][1]
        if any(c["context"] != cfg["context"] or c.get("arch", "unet") != cfg.get("arch", "unet") for _, c, _ in loaded):
            raise SystemExit("ensemble members must share arch and context")
        print(f"heat/offset: ensemble of {len(members)} × {args.ckpt}: " +
              ", ".join(f"{m} (ep {ck['epoch'] + 1})" for m, (_, _, ck) in zip(members, loaded, strict=True)))
        if use_div and all((m / args.div_ckpt).exists() for m in members):
            div_model = EnsembleDetector([_load_model(m / args.div_ckpt, device)[0] for m in members]).to(device)
            div_tag = "_divbest"
            print(f"division:    ensemble of {len(members)} × {args.div_ckpt}")
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps({**cfg, "out": str(run.parent), "ensemble_of": [str(m) for m in members],
                                                     "ckpt": args.ckpt, "div_ckpt": args.div_ckpt}, indent=1))
    else:
        if not use_div and (run / "best_div.pt").exists():
            raise SystemExit(f"{run} has best_div.pt: '--div-ckpt none' here would overwrite its det reports — "
                             "copy best.pt + config.json to a new run dir and evaluate that instead")
        model, cfg, ck = _load_model(run / args.ckpt, device)
        print(f"heat/offset: {run / args.ckpt} (epoch {ck['epoch'] + 1}, val recall@K {ck['best']:.4f})")
        if use_div and (run / args.div_ckpt).exists():
            div_model, _, dck = _load_model(run / args.div_ckpt, device)
            div_tag = "_divbest"
            print(f"division:    {run / args.div_ckpt} (epoch {dck['epoch'] + 1}, "
                  f"val div AUROC {dck.get('best_div', float('nan')):.3f})")

    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    root = Path(cfg["cache_root"])
    train_dir = find_data_root(args.data_dir) / "train"
    val = [load_movie_cache(root / n) for n in fold["val"]]
    ev = [load_movie_cache(root / n) for n in fold["eval"]]
    tr = [load_movie_cache(root / n) for n in fold["train"]] if args.count_mode == "permovie" else []

    det_dir = run / f"dets_floor{args.floor:g}{div_tag}"
    dets: dict[str, Detections] = {}
    for c in tqdm(tr + val + ev, desc="predict", unit="movie", dynamic_ncols=True):
        p = det_dir / f"{c.name}.npz"
        if p.exists() and not args.overwrite_dets:
            dets[c.name] = Detections.load(p)
        else:
            dets[c.name] = predict_movie(model, c, device, context=cfg["context"], amp=device.type == "cuda",
                                         floor=args.floor, div_model=div_model)
            dets[c.name].save(p)

    # --- how many nodes per movie --------------------------------------------------------
    report: dict = {"count_mode": args.count_mode}
    if args.count_mode == "permovie":
        X = np.stack([movie_features(c, dets[c.name]) for c in tr])
        y = np.log([c.meta["T_true"] / c.T for c in tr])
        cm = CountModel().fit(X, y)
        counts = {c.name: float(np.exp(cm.predict_log(movie_features(c, dets[c.name])))[0] * c.T) for c in val + ev}
        report["count_model"] = cm.to_dict()
        report["count_error"] = {"val": _count_error(counts, val), "eval": _count_error(counts, ev)}
        print(f"count model (train LOO MAE log={cm.loo_mae_log:.3f}) | "
              f"VAL {report['count_error']['val']} | EVAL {report['count_error']['eval']}")
    elif args.count_mode == "oracle":
        counts = {c.name: c.meta["T_true"] for c in val + ev}

    def thresholds(ratio: float, caches) -> dict[str, float]:
        if args.count_mode == "global":
            thr = calibrate_threshold([dets[c.name] for c in val], [c.meta["T_true"] for c in val], ratio)
            return {c.name: thr for c in caches}
        return per_movie_thresholds(dets, {c.name: counts[c.name] for c in caches}, ratio)

    # --- tune (ratio, division gate) on VAL by official score ---------------------------
    grid = []
    for ratio, gate in tqdm(list(itertools.product((args.ratio,) if args.ratio else RATIOS, DIV_GATES)),
                            desc="tune on val", dynamic_ncols=True):
        th = thresholds(ratio, val)
        s = score_movies_rows([_link_and_score(c, dets[c.name], th[c.name], gate, train_dir) for c in val])
        grid.append({"ratio": ratio, "div_gate": gate, "score": s["score"]})
    # The metric is asymmetric: a missed cell costs its edges (FN), an extra node only adds a
    # 0.1-weighted count penalty. Val curves over the ratio are flat (val is the training
    # embryo), so near-ties are broken toward the larger ratio instead of by noise.
    top = max(g["score"] for g in grid if g["score"] == g["score"])
    near = [g for g in grid if g["score"] == g["score"] and g["score"] >= top - args.tie_eps]
    best = max(near, key=lambda g: (g["ratio"], g["score"]))
    ratio, gate = best["ratio"], best["div_gate"]
    print(f"selected on VAL: count ratio {ratio}, division gate {gate} → val score {best['score']:.4f} "
          f"(best {top:.4f}, tie-eps {args.tie_eps})")

    # --- detector report ----------------------------------------------------------------
    th_all = {**thresholds(ratio, val), **thresholds(ratio, ev)}
    for name, caches in (("val", val), ("eval", ev)):
        report[name] = summarise_detection([movie_detection_stats(c, dets[c.name], th_all[c.name]) for c in caches])
        r = report[name]
        print(f"[{name}] recall@7µm={r['recall']:.4f} recall@K={r['recall_at_k']:.4f} "
              f"count_ratio={r['count_ratio']:.3f} div_AUROC={r['div_auroc']:.3f} (+{r['div_pos']}/-{r['div_neg']})")
    suffix = SUFFIX[args.count_mode] + (f"_ratio{args.ratio:g}" if args.ratio else "")
    report.update({"ratio": ratio, "div_gate": gate, "val_grid": grid, "checkpoint": str(run / args.ckpt),
                   "div_checkpoint": str(run / args.div_ckpt) if div_model is not None else None,
                   "ensemble_of": args.ensemble})
    (run / f"det_report{suffix}.json").write_text(json.dumps(report, indent=1, default=float))

    # --- end-to-end on EVAL -------------------------------------------------------------
    out_base = args.out or f"results/{run.parent.name.replace('g2_det', 'g2det')}_hungarian"
    out_dir = Path(out_base + suffix) / f"fold_{args.fold}"
    rows = [_link_and_score(c, dets[c.name], th_all[c.name], gate, train_dir, geff_dir=out_dir / "geffs")
            for c in tqdm(ev, desc="link+score eval", unit="movie", dynamic_ncols=True)]
    summary = score_movies_rows(rows)
    meta = {"method": f"G2_UNet3D_detector+B0_hungarian[{args.count_mode}]", "fold": args.fold,
            "fold_name": fold["name"], "n_eval": len(ev), "count_ratio_target": ratio, "div_gate": gate,
            "detector": report["eval"], "count_error": report.get("count_error"), "val_grid": grid,
            "checkpoint": report["checkpoint"], "div_checkpoint": report["div_checkpoint"]}
    path = write_results(out_dir, rows, summary, json.loads(json.dumps(meta, default=float)))
    print(f"EVAL score={summary['score']:.4f} adjJ={summary['adj_edge_jaccard']:.4f} "
          f"divJ={summary['division_jaccard']} → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
