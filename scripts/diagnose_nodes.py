#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Direction A bench: how LINKABLE is a node set? (no divisions, B0 Hungarian linker)

Sources (any subset):
  g2           nodes selected by eval_detector --count-mode permovie for --g2-run
  g2_refined   the same nodes re-centred by intensity mean shift (full-res frame)
  dog          B0 DoG candidates above --dog-thr
  dog_refined  DoG nodes re-centred the same way
--merge-um r1 r2 …  additionally runs every source after per-frame NMS at radius r (µm,
                    keeps the higher-scoring peak). For *_refined sources the nodes are
                    re-centred FIRST, then merged — the order of eval_hybrid: mean shift
                    pulls twin peaks of one nucleus onto the same centroid, so merging
                    afterwards removes them more reliably;
                    rows are labelled e.g. "g2@m5". 0 = no merging.
--merge-relative    treat the --merge-um values as factors α: r = α × the movie's median
                    same-frame NN distance of that node set (after re-centring for
                    *_refined; rows "g2@a0.75").

Per source: node recall, localisation error p50/p90, pair jitter p50/p90, fraction of
both-detected GT edges linked correctly / to another node / to nothing, and the
OFFICIAL score (adj. edge Jaccard; no divisions) — all on the fold's EVAL movies.

Usage:
    python scripts/diagnose_nodes.py --fold 0
    python scripts/diagnose_nodes.py --fold 0 --g2-run runs/g2_ctx0/fold_0 --sources g2 g2_refined --tag ctx0
    python scripts/diagnose_nodes.py --fold 0 --sources g2 g2_refined --merge-um 0 4 5 6 --tag merge
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zarr
from tqdm import tqdm

from divot.data import find_data_root
from divot.detect.cache import load_movie_cache
from divot.detect.infer import Detections
from divot.detect.refine import median_nn_um, merge_close_peaks, refine_centroids
from divot.detect.selection import NodeSelection
from divot.diagnostics import link_diagnostics, summarise_diagnostics
from divot.graph_io import build_graph
from divot.metrics.official import evaluate_pair
from divot.splits import load_folds

SOURCES = ("g2", "g2_refined", "dog", "dog_refined")


def _refine(t, zyx, zarr_path, scale, radius):
    arr = zarr.open_group(zarr_path, mode="r")["0"]
    out = zyx.copy()
    for f in np.unique(t):
        k = t == f
        out[k] = refine_centroids(arr[int(f)], zyx[k], scale, radius)
    return out


def _job(job: dict) -> dict:
    c = load_movie_cache(Path(job["cache_dir"]))
    scale = tuple(c.meta["scale_full"])
    gt_graph = lambda: build_graph(c.nodes, c.edges)  # noqa: E731  (evaluation mutates graphs)
    nodesets = {}
    if any(s.startswith("g2") for s in job["sources"]):
        d = Detections.load(job["det_path"]).above(job["g2_thr"])
        nodesets["g2"] = (d.t.astype(int), d.zyx, d.score)
    if any(s.startswith("dog") for s in job["sources"]):
        cd = np.load(job["cand_path"])
        k = cd["vals"] > job["dog_thr"]
        nodesets["dog"] = (cd["frame"][k].astype(int), cd["coords"][k], cd["vals"][k])
    for base in {s.replace("_refined", "") for s in job["sources"] if s.endswith("_refined")}:
        t, zyx, score = nodesets[base]
        nodesets[base + "_refined"] = (t, _refine(t, zyx, job["zarr_path"], scale, job["radius"]), score)
    out = {"movie": c.name}
    for r in job["merges"]:
        for s in job["sources"]:
            t, zyx, score = nodesets[s]
            radius = r * median_nn_um(t, zyx, scale) if job["relative"] else r
            keep = merge_close_peaks(t, zyx, score, scale, radius if radius == radius else 0.0)
            t, zyx = t[keep], zyx[keep]
            diag = link_diagnostics(t, zyx, c.nodes, c.edges, scale)
            res = evaluate_pair(build_graph(diag.pop("nodes"), diag.pop("edges")), gt_graph(), name=c.name,
                                scale=scale, n_total=c.meta["T_true"])
            diag["merge_radius_um"] = radius
            out[_label(s, r, job["relative"])] = {"diag": diag, "row": res.row}
    return out


def _label(source: str, merge: float, relative: bool = False) -> str:
    return source if merge <= 0 else f"{source}@{'a' if relative else 'm'}{merge:g}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--split", choices=["eval", "val"], default="eval")
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--g2-run", default=None, help="default runs/g2_det/fold_<k>")
    ap.add_argument("--dog-thr", type=float, default=None, help="default: threshold chosen by eval_hybrid, else 0.04")
    ap.add_argument("--cand-dir", default="cache/b0_candidates")
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    ap.add_argument("--radius-um", type=float, default=3.0, help="mean-shift radius for *_refined")
    ap.add_argument("--merge-um", type=float, nargs="+", default=[0.0], help="per-frame NMS radii (0 = none)")
    ap.add_argument("--merge-relative", action="store_true", help="--merge-um values are α × median NN distance")
    ap.add_argument("--max-movies", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--tag", default="default")
    args = ap.parse_args()

    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    names = fold[args.split][: args.max_movies]
    train_dir = find_data_root(args.data_dir) / "train"
    sel = NodeSelection.from_run(Path(args.g2_run or f"runs/g2_det/fold_{args.fold}"))
    g2_thr = sel.thresholds(names) if any(s.startswith("g2") for s in args.sources) else {}
    dog_thr = args.dog_thr
    if dog_thr is None:
        p = Path(f"results/hybrid_hungarian/fold_{args.fold}/summary.json")
        dog_thr = json.loads(p.read_text())["threshold"] if p.exists() else 0.04
    jobs = [{"cache_dir": str(sel.cache_root / n), "det_path": str(sel.det_path(n)), "g2_thr": g2_thr.get(n),
             "cand_path": str(Path(args.cand_dir) / f"{n}.npz"), "dog_thr": dog_thr,
             "zarr_path": str(train_dir / f"{n}.zarr"), "sources": args.sources, "radius": args.radius_um,
             "merges": args.merge_um, "relative": args.merge_relative}
            for n in names]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res = list(tqdm(pool.map(_job, jobs), total=len(jobs), desc=f"[fold {args.fold}] diagnose", dynamic_ncols=True))

    from tracking_cellmot.metrics import summarise

    report = {"fold": args.fold, "split": args.split, "g2_run": str(sel.run), "dog_thr": dog_thr,
              "radius_um": args.radius_um, "merge_um": args.merge_um,
              "merge_relative": args.merge_relative, "sources": {}}
    hdr = f"{'source':16s} {'nodes/fr':>8s} {'recall':>7s} {'loc p50/p90':>12s} {'jitter p50/p90':>15s} " \
          f"{'linked ok':>9s} {'→other':>7s} {'→none':>6s} {'score':>7s}"
    print(hdr)
    for s in [_label(s, r, args.merge_relative) for r in args.merge_um for s in args.sources]:
        d = summarise_diagnostics([r[s]["diag"] for r in res])
        off = summarise([r[s]["row"] for r in res])
        report["sources"][s] = {"diagnostics": d, "official": off}
        print(f"{s:16s} {d['nodes_per_frame']:8.0f} {d['node_recall']:7.3f} {d['loc_err_p50']:5.2f}/{d['loc_err_p90']:5.2f}"
              f"      {d['jitter_p50']:5.2f}/{d['jitter_p90']:5.2f}   {d['linked_correct']:9.3f} {d['src_to_other']:7.3f} "
              f"{d['src_no_child']:6.3f} {off['score']:7.4f}  r≈{d['merge_radius_median']:.2f}µm")
    out = Path("results/diagnostics") / f"{args.tag}_fold{args.fold}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float))
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
