#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Hybrid pipeline: a node set + G2 division probabilities, Hungarian (or DivOT) linking.

Node sources (--nodes):
  dog   B0 DoG candidates (--cand-dir; use cache/b0_candidates_refined for re-centred
        nodes, see refine_candidates.py). Tuned level = DoG threshold.
  g2    G2 peaks of --node-run (per-movie count selection of eval_detector --count-mode
        permovie), optionally re-centred (--refine, done once per movie), then per-frame
        NMS at radius r (merge_close_peaks). Tuned level = merge radius r (µm), or with
        --merge-mode relative the factor α in r = α · (movie's median same-frame
        nearest-neighbour distance), which transfers across embryos of different density.
        --ratios r1 r2 …: also tune the node-count ratio (peaks kept ≈ ratio · Ĉ, Ĉ from the
        count model) INSIDE this pipeline. eval_detector tunes it for G2 without merging, which
        penalises surplus peaks; merging removes them here, so the best ratio is larger.
        Default: the ratio of --node-run's det_report_count.json (no tuning).
        --count-source abs: no count model — one absolute score threshold τ for all movies,
        τ ∈ --ratios (default 0.05 0.1 0.15 0.2 0.3) tuned on VAL. --count-source oracle:
        ratio · T_true peaks per movie (ANALYSIS ONLY: uses the hidden node count).
Division probability of every node = that of the nearest peak (≤ 4 µm, same frame) of
--run, so a single-frame localiser (ctx0) can be paired with a temporal division head.

Tuned on VAL (official score): level × division gate (incl. 'no divisions'); selection
uses the val score smoothed over adjacent levels (--select smooth, default) because the
val curves are flat. Then applied once to EVAL.

  --linker hungarian   B0 Hungarian linker, divisions allowed only where p_div > gate
  --linker divot       fixed-cost DivOT (G3 fold-0 tuned values) with mass-splitting a=1+p_div
  --no-div             ablation: divisions disabled

Usage:
    python scripts/eval_hybrid.py --fold 0
    python scripts/eval_hybrid.py --fold 0 --cand-dir cache/b0_candidates_refined --out results/hybrid_refined_s
    python scripts/eval_hybrid.py --fold 0 --nodes g2 --node-run runs/g2_ctx0/fold_0 --refine --out results/hybrid_g2ctx0
    python scripts/eval_hybrid.py --fold 0 --nodes g2 --node-run runs/g2_ctx0/fold_0 --refine --merge-mode relative \
        --out results/hybrid_g2ctx0_rel
    python scripts/eval_hybrid.py --fold 1 --nodes g2 --node-run runs/g2_ctx0/fold_1 --refine --merge-mode relative \
        --ratios 1.0 1.1 1.2 1.3 --out results/hybrid_g2ctx0_relr
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from divot.baselines.classical import LinkParams, track_from_candidates
from divot.data import find_data_root
from divot.detect.infer import Detections
from divot.detect.refine import median_nn_um, merge_close_peaks, refine_centroids
from divot.detect.selection import NodeSelection
from divot.evaluation import eval_graph, score_movies_rows, select_on_val, write_results
from divot.graph_io import build_graph, save_geff
from divot.hybrid import transfer_division
from divot.ot.linker import OTParams, track_ot
from divot.splits import load_folds

THRESHOLDS = (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08)     # --nodes dog
MERGE_RADII = (0.0, 5.0, 6.0, 7.0, 8.0, 9.0)                    # --nodes g2, absolute (µm)
MERGE_ALPHAS = (0.0, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)   # --nodes g2, relative
GATES = (None, 0.5, 0.7, 0.9)          # None = no divisions at all
DIVOT = {"eps": 0.02, "tau": 10.0, "sigma_um": 5.0, "gate_um": 7.0, "velocity": 0.0, "split": True, "p_min": 0.1,
         "p_min_div": 0.2}


def _init_worker():
    import torch

    torch.set_num_threads(1)


def _prep_g2(job: dict) -> str:
    """G2 nodes of one movie above the LOWEST candidate threshold (largest ratio), optionally
    re-centred (each node independently, so every smaller ratio is an exact subset) → npz
    (t, zyx, score, T, scale, thr[i], nn_med[i]) with one threshold / median-NN per ratio."""
    from divot.detect.cache import load_movie_cache

    c = load_movie_cache(Path(job["cache_dir"]))
    scale = np.asarray(c.meta["scale_full"], float)
    thrs = np.asarray(job["thrs"], float)
    d = Detections.load(job["det_path"]).above(float(thrs.min()))
    t, zyx = d.t.astype(int), d.zyx.astype(float)
    if job["refine"]:
        import zarr

        arr = zarr.open_group(job["zarr_path"], mode="r")["0"]
        zyx = zyx.copy()
        for f in np.unique(t):
            k = t == f
            zyx[k] = refine_centroids(arr[int(f)], zyx[k], scale, job["radius"])
    nn_med = [median_nn_um(t[d.score > th], zyx[d.score > th], scale) for th in thrs]
    np.savez_compressed(job["out"], t=t, zyx=zyx, score=d.score, T=c.T, scale=scale, thr=thrs, nn_med=np.asarray(nn_med))
    return job["out"]


def _nodes(job: dict):
    """(t, zyx, score, scale, T) of the node set at tuning level job['level']."""
    if job["nodes"] == "dog":
        c = np.load(job["node_path"])
        keep = c["vals"] > job["level"]
        return (c["frame"][keep].astype(int), c["coords"][keep], c["vals"][keep], np.asarray(c["scale"], float),
                int(c["T"]))
    c = np.load(job["node_path"])
    i = job["ratio_idx"]
    sel = c["score"] > c["thr"][i]
    t, zyx, score, scale = c["t"][sel].astype(int), c["zyx"][sel], c["score"][sel], np.asarray(c["scale"], float)
    radius = job["level"] * float(c["nn_med"][i]) if job["merge_mode"] == "relative" else job["level"]
    keep = merge_close_peaks(t, zyx, score, scale, radius if radius == radius else 0.0)
    return t[keep], zyx[keep], score[keep], scale, int(c["T"])


def _run(job: dict) -> dict:
    bt, bz, bs, scale, T = _nodes(job)
    gate = job["gate"]
    if gate is None:
        div = np.zeros(len(bt))
    else:
        g = Detections.load(job["div_path"])
        div = transfer_division(bt, bz, g.t, g.zyx, g.div, scale)
    cands = [(bz[bt == f], bs[bt == f], div[bt == f]) for f in range(T)]
    scale = tuple(scale)
    if job["linker"] == "divot":
        p = OTParams(**DIVOT, div_threshold=gate if gate is not None else 2.0)
        nodes, edges = track_ot(cands, -np.inf, scale, p)
    else:
        nodes, edges = track_from_candidates(cands, -np.inf, scale, LinkParams(divisions=gate is not None),
                                             div_threshold=gate)
    if job["geff_dir"]:
        save_geff(build_graph(nodes, edges), Path(job["geff_dir"]) / job["name"])
    return eval_graph(build_graph(nodes, edges), job["name"], Path(job["train_dir"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--nodes", choices=["dog", "g2"], default="dog")
    ap.add_argument("--run", default=None, help="G2 run for DIVISION probs, default runs/g2_det/fold_<k>")
    ap.add_argument("--node-run", default=None, help="--nodes g2: G2 run for NODES, default = --run")
    ap.add_argument("--refine", action="store_true", help="--nodes g2: re-centre nodes (mean shift) before merging")
    ap.add_argument("--radius-um", type=float, default=3.0, help="mean-shift radius for --refine")
    ap.add_argument("--count-source", choices=["model", "oracle", "abs"], default="model",
                    help="--nodes g2: how many peaks to keep (see docstring); oracle = analysis only")
    ap.add_argument("--ratios", type=float, nargs="+", default=None,
                    help="--nodes g2: node-count ratios to tune on VAL (default: the det report's ratio)")
    ap.add_argument("--merge-mode", choices=["absolute", "relative"], default="absolute",
                    help="--nodes g2: tune the merge radius in µm, or as α × the movie's median NN distance")
    ap.add_argument("--cand-dir", default="cache/b0_candidates")
    ap.add_argument("--linker", choices=["hungarian", "divot"], default="hungarian")
    ap.add_argument("--no-div", action="store_true")
    ap.add_argument("--select", choices=["smooth", "max"], default="smooth")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    div_run = Path(args.run or f"runs/g2_det/fold_{args.fold}")
    div_sel = NodeSelection.from_run(div_run)
    train_dir = find_data_root(args.data_dir) / "train"
    names = fold["val"] + fold["eval"]
    gates = (None,) if args.no_div else GATES
    variant = f"hybrid_{args.linker}" + ("_g2nodes" if args.nodes == "g2" else "") \
        + ("_rel" if args.nodes == "g2" and args.merge_mode == "relative" else "") + ("_nodiv" if args.no_div else "")
    out_dir = Path(args.out or f"results/{variant}") / f"fold_{args.fold}"
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        if args.nodes == "dog":
            cand_dir = Path(args.cand_dir)
            missing = [n for n in names if not (cand_dir / f"{n}.npz").exists()]
            if missing:
                raise SystemExit(f"{len(missing)} movies missing from {cand_dir} (e.g. {missing[:2]}) — "
                                 "run run_b0_classical.py / refine_candidates.py")
            node_path = {n: str(cand_dir / f"{n}.npz") for n in names}
            levels, level_key, node_src = THRESHOLDS, "threshold", str(cand_dir)
        else:
            node_sel = NodeSelection.from_run(Path(args.node_run)) if args.node_run else div_sel
            default = {"model": [float(node_sel.report["ratio"])], "oracle": [1.0, 1.1, 1.2, 1.3],
                       "abs": [0.05, 0.1, 0.15, 0.2, 0.3]}[args.count_source]
            ratios = list(args.ratios) if args.ratios else default
            thr = {r: node_sel.thresholds(names, r, args.count_source) for r in ratios}
            node_dir = out_dir / "nodes"
            node_dir.mkdir(parents=True, exist_ok=True)
            prep = [{"cache_dir": str(node_sel.cache_root / n), "det_path": str(node_sel.det_path(n)),
                     "thrs": [thr[r][n] for r in ratios],
                     "refine": args.refine, "radius": args.radius_um, "zarr_path": str(train_dir / f"{n}.zarr"),
                     "out": str(node_dir / f"{n}.npz")} for n in names]
            list(tqdm(pool.map(_prep_g2, prep), total=len(prep), dynamic_ncols=True,
                      desc=f"[fold {args.fold}] G2 nodes{' + refine' if args.refine else ''}"))
            node_path = {n: str(node_dir / f"{n}.npz") for n in names}
            levels, level_key = (MERGE_ALPHAS, "merge_alpha") if args.merge_mode == "relative" \
                else (MERGE_RADII, "merge_um")
            node_src = str(node_sel.det_dir)

        if args.nodes == "dog":
            ratios = [None]

        def jobs(split, ratio, level, gate, geff_dir=None):
            return [{"name": n, "nodes": args.nodes, "node_path": node_path[n], "level": level, "gate": gate,
                     "ratio_idx": ratios.index(ratio),
                     "div_path": str(div_sel.det_path(n)), "merge_mode": args.merge_mode,
                     "linker": args.linker, "train_dir": str(train_dir),
                     "geff_dir": str(geff_dir) if geff_dir else None} for n in fold[split]]

        grid = []
        for ratio, level, gate in tqdm(list(itertools.product(ratios, levels, gates)),
                                       desc=f"[fold {args.fold}] tune on val", dynamic_ncols=True):
            s = score_movies_rows(list(pool.map(_run, jobs("val", ratio, level, gate))))
            grid.append({"count_ratio": ratio, level_key: level, "div_gate": gate, "score": s["score"]})
        best = select_on_val(grid, level_key, list(levels), args.select)
        print(f"selected on VAL ({args.select}): count ratio {best['count_ratio']}, {level_key} {best[level_key]}, "
              f"division gate {best['div_gate']} → val {best['score']:.4f} (smoothed {best['score_smooth']:.4f})")
        rows = list(tqdm(pool.map(_run, jobs("eval", best["count_ratio"], best[level_key], best["div_gate"],
                                             out_dir / "geffs")),
                         total=len(fold["eval"]), desc=f"[fold {args.fold}] eval", dynamic_ncols=True))
    summary = score_movies_rows(rows)
    if args.nodes == "g2":
        bi = ratios.index(best["count_ratio"])
        nn = {n: float(np.load(node_path[n])["nn_med"][bi]) for n in names}
        lv = best[level_key]
        radii = {n: (lv * nn[n] if args.merge_mode == "relative" else lv) for n in fold["eval"]}
        print(f"eval merge radius (µm): median {np.median(list(radii.values())):.2f}, "
              f"range {min(radii.values()):.2f}–{max(radii.values()):.2f}")
    meta = {"method": f"HYBRID_{args.nodes}_nodes{'(refined)' if args.refine else ''}+G2_division"
                      f"[{args.linker}{', no-div' if args.no_div else ''}]",
            "fold": args.fold, "fold_name": fold["name"], "n_eval": len(rows), "nodes": args.nodes,
            "node_source": node_src, "level_key": level_key, level_key: best[level_key],
            "merge_mode": args.merge_mode if args.nodes == "g2" else None, "count_ratio": best["count_ratio"],
            "ratios_tuned": ratios if args.nodes == "g2" else None,
            "count_source": args.count_source if args.nodes == "g2" else None,
            "threshold": best.get("threshold"), "div_gate": best["div_gate"], "select": args.select,
            "divot_params": DIVOT if args.linker == "divot" else None, "division_source": str(div_sel.det_dir),
            "nn_med_um": nn if args.nodes == "g2" else None, "val_grid": grid,
            "seconds": round(time.time() - t0, 1)}
    path = write_results(out_dir, rows, summary, json.loads(json.dumps(meta, default=str)))
    print(f"EVAL score={summary['score']:.4f} adjJ={summary['adj_edge_jaccard']:.4f} edgeJ={summary['edge_jaccard']:.4f} "
          f"divJ={summary['division_jaccard']} → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
