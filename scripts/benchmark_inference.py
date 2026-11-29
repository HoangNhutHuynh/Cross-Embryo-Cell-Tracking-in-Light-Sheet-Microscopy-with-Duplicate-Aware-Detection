#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Inference cost of the detector configurations → results/BENCHMARK_fold<k>.md (+ .json).

Configurations (all at the deployed precision: fp16 autocast on CUDA):
  pair          G2 ctx0 best.pt (nodes, 1-frame input) + G2 3-frame best_div.pt (division)
  twobranch     TwoBranchUNet3D best.pt (nodes) + best_div.pt (division) — as evaluated
  twobranch_1ck TwoBranchUNet3D best.pt only (nodes AND division from one checkpoint)
  ensemble3     mean of the 3 seeds' twobranch best.pt + best_div.pt
  ensemble3_1ck mean of the 3 seeds' twobranch best.pt only (Proposed + ens. in the paper)
Per configuration: parameters (all checkpoints used), detector wall time per movie
(mean ± std over --movies EVAL movies after one warm-up movie; CUDA-synchronised) and
peak GPU memory. --post also times the shared post-processing (re-centring from the
full-resolution zarr, adaptive merging, Hungarian linking) once per movie.

Usage:
    python scripts/benchmark_inference.py --fold 0
    python scripts/benchmark_inference.py --fold 0 --movies 5 --post
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from divot.detect.cache import load_movie_cache
from divot.detect.infer import predict_movie
from divot.detect.model import EnsembleDetector, build_detector
from divot.splits import load_folds


def _load(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_detector(ck["cfg"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["cfg"]


def _n_params(models) -> int:
    return int(sum(p.numel() for m in models for p in m.parameters()))


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _configs(args, k: int, device) -> dict:
    r = lambda name: Path(args.runs_root) / name / f"fold_{k}"  # noqa: E731
    cfgs = {}
    if "pair" in args.configs:
        loc, cl = _load(r(args.ctx0_run) / "best.pt", device)
        div, cd = _load(r(args.det_run) / "best_div.pt", device)
        cfgs["pair"] = {"passes": [(loc, None, cl["context"]), (div, None, cd["context"])], "models": [loc, div]}
    if "twobranch" in args.configs or "twobranch_1ck" in args.configs:
        loc, c = _load(r(args.twobranch_run) / "best.pt", device)
        if "twobranch" in args.configs:
            div, _ = _load(r(args.twobranch_run) / "best_div.pt", device)
            cfgs["twobranch"] = {"passes": [(loc, div, c["context"])], "models": [loc, div]}
        if "twobranch_1ck" in args.configs:
            cfgs["twobranch_1ck"] = {"passes": [(loc, None, c["context"])], "models": [loc]}
    if "ensemble3" in args.configs:
        names = [args.twobranch_run] + [f"{args.twobranch_run}_s{s}" for s in (1, 2)]
        locs = [_load(r(n) / "best.pt", device)[0] for n in names]
        divs = [_load(r(n) / "best_div.pt", device)[0] for n in names]
        cfgs["ensemble3"] = {"passes": [(EnsembleDetector(locs).eval(), EnsembleDetector(divs).eval(), 1)],
                             "models": locs + divs}
    if "ensemble3_1ck" in args.configs:   # the paper's Proposed + ens.: 3 seeds' best.pt, division from the same checkpoint
        names = [args.twobranch_run] + [f"{args.twobranch_run}_s{s}" for s in (1, 2)]
        locs = [_load(r(n) / "best.pt", device)[0] for n in names]
        cfgs["ensemble3_1ck"] = {"passes": [(EnsembleDetector(locs).eval(), None, 1)], "models": locs}
    return cfgs


def _run_passes(passes, cache, device):
    out = None
    for model, div_model, context in passes:
        d = predict_movie(model, cache, device, context=context, amp=device.type == "cuda", div_model=div_model)
        out = out or d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--movies", type=int, default=3, help="timed EVAL movies (after 1 warm-up)")
    ap.add_argument("--configs", nargs="+", default=["pair", "twobranch", "twobranch_1ck", "ensemble3"])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--ctx0-run", default="g2_ctx0")
    ap.add_argument("--det-run", default="g2_det")
    ap.add_argument("--twobranch-run", default="g2_2b")
    ap.add_argument("--post", action="store_true", help="also time re-centring + merging + linking")
    ap.add_argument("--out", default=None, help="output stem, default results/BENCHMARK_fold<k>")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold = {f["split"]: f for f in load_folds(Path(args.folds_file))}[args.fold]
    cache_root = Path(json.loads((Path(args.runs_root) / args.twobranch_run / f"fold_{args.fold}" / "config.json")
                                 .read_text())["cache_root"])
    names = fold["eval"][: args.movies + 1]
    caches = [load_movie_cache(cache_root / n) for n in names]
    for c in caches:
        np.asarray(c.vol)            # page the memory-mapped volumes in before timing
    timed = caches[1:] or caches[:1]  # a 1-movie split times the warm-up movie itself
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"device: {gpu} | fold {args.fold} | warm-up {names[0]} + {len(timed)} timed movies "
          f"(T={timed[0].T}, ds volume {tuple(caches[0].vol.shape[1:])})")

    rows, last_dets = [], None
    with torch.no_grad():
        for name, cfg in _configs(args, args.fold, device).items():
            _run_passes(cfg["passes"], caches[0], device)          # warm-up (cuDNN autotune, allocator)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = []
            for c in timed:
                _sync(device)
                t0 = time.perf_counter()
                d = _run_passes(cfg["passes"], c, device)
                _sync(device)
                times.append(time.perf_counter() - t0)
                if name == "twobranch":
                    last_dets = (c, d)
            mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
            n_ckpt = len(cfg["models"])
            row = {"config": name, "checkpoints": n_ckpt, "params_M": _n_params(cfg["models"]) / 1e6,
                   "sec_per_movie": float(np.mean(times)), "sec_std": float(np.std(times)),
                   "ms_per_frame": float(np.mean(times)) / timed[0].T * 1e3, "peak_gpu_MiB": mem}
            rows.append(row)
            print(f"{name:14s} ckpts {n_ckpt} params {row['params_M']:.2f} M | {row['sec_per_movie']:.2f} ± "
                  f"{row['sec_std']:.2f} s/movie ({row['ms_per_frame']:.0f} ms/frame) | peak {mem:.0f} MiB")
            del cfg
            if device.type == "cuda":
                torch.cuda.empty_cache()

    post = None
    if args.post and last_dets is not None:
        import zarr

        from divot.baselines.classical import LinkParams, track_from_candidates
        from divot.data import find_data_root
        from divot.detect.refine import median_nn_um, merge_close_peaks, refine_centroids

        c, d = last_dets
        scale = np.asarray(c.meta["scale_full"], float)
        keep = d.score > np.quantile(d.score, 0.5)
        t, zyx, sc = d.t[keep].astype(int), d.zyx[keep].astype(float), d.score[keep]
        arr = zarr.open_group(find_data_root(args.data_dir) / "train" / f"{c.name}.zarr", mode="r")["0"]
        t0 = time.perf_counter()
        for f in np.unique(t):
            k = t == f
            zyx[k] = refine_centroids(arr[int(f)], zyx[k], scale, 3.0)
        t1 = time.perf_counter()
        km = merge_close_peaks(t, zyx, sc, scale, 0.65 * median_nn_um(t, zyx, scale))
        t2 = time.perf_counter()
        cands = [(zyx[km][t[km] == f], sc[km][t[km] == f]) for f in range(c.T)]
        track_from_candidates(cands, -np.inf, tuple(scale), LinkParams(divisions=False))
        t3 = time.perf_counter()
        post = {"movie": c.name, "nodes": int(km.sum()), "refine_s": t1 - t0, "merge_s": t2 - t1, "link_s": t3 - t2}
        print(f"post-processing ({c.name}, {post['nodes']} nodes): re-centre {post['refine_s']:.1f} s, "
              f"merge {post['merge_s']:.2f} s, link {post['link_s']:.1f} s")

    out = Path(args.out) if args.out else Path("results") / f"BENCHMARK_fold{args.fold}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"device": gpu, "fold": args.fold, "movies": [c.name for c in timed],
                                                     "rows": rows, "post": post}, indent=1))
    lines = [f"# Inference cost — fold {args.fold}, {gpu}", "",
             f"Detector only, per movie (T = {timed[0].T} frames), mean ± std over {len(timed)} EVAL movies.", "",
             "| configuration | checkpoints | params (M) | s / movie | ms / frame | peak GPU (MiB) |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['config']} | {r['checkpoints']} | {r['params_M']:.2f} | {r['sec_per_movie']:.2f} ± {r['sec_std']:.2f} "
              f"| {r['ms_per_frame']:.0f} | {r['peak_gpu_MiB']:.0f} |" for r in rows]
    if post:
        lines += ["", f"Post-processing ({post['nodes']} nodes): re-centring {post['refine_s']:.1f} s, "
                      f"merging {post['merge_s']:.2f} s, linking {post['link_s']:.1f} s."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
