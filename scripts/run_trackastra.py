#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Trackastra (pretrained 'ctc' model, 2-D + 3-D) as an alternative LINKER on the proposed node set.

The comparison keeps every node of the proposed system (re-centred, merged) and replaces only the
division-gated Hungarian linker. Trackastra needs instance masks, so each node is painted as a ball
in the downsampled detector cache (isotropic 1.625 um), radius = --radius-frac x the movie's median
same-frame nearest-neighbour distance, and overlapping balls are split by nearest node (Voronoi).

Three stages, because Trackastra runs in its own environment:
  export  (divot env)       nodes of --source + cache volume -> <work>/fold_<k>/<movie>.npz
  track   (trackastra env)  Trackastra on every npz, modes greedy / greedy_nodiv -> <movie>.<mode>.npz
  eval    (divot env)       same nodes + Trackastra edges -> GEFF -> official score -> results/trackastra_<mode>

    python scripts\\run_trackastra.py export --fold 0 --max-movies 2        # smoke test
    C:\\Hoang\\trackastra_env\\Scripts\\python.exe scripts\\run_trackastra.py track --fold 0
    python scripts\\run_trackastra.py eval --fold 0
Every stage skips movies whose output exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WORK = Path("cache") / "trackastra"   # + --tag, so a radius-sensitivity run gets its own cache and results


def _eval_names(folds_file: str, fold: int, max_movies: int | None) -> list[str]:
    folds = {f["split"]: f for f in json.loads(Path(folds_file).read_text())}
    names = folds[fold]["eval"]
    return names[:max_movies] if max_movies else names


# ----------------------------------------------------------------------------------------- export
def _graph_arrays(path: Path):
    """GEFF -> (nodes (N,4) t,z,y,x full-res voxels, edges (E,2) row indices)."""
    from divot.graph_io import load_geff

    g = load_geff(path)
    na = g.node_attrs()
    if na.height == 0:
        return np.zeros((0, 4)), np.zeros((0, 2), int)
    ids = na["node_id"].to_numpy()
    nodes = np.stack([na["t"].to_numpy(), na["z"].to_numpy(), na["y"].to_numpy(), na["x"].to_numpy()], 1).astype(float)
    ea = g.edge_attrs()
    if ea.height == 0:
        return nodes, np.zeros((0, 2), int)
    row = {int(i): k for k, i in enumerate(ids)}
    edges = np.array([[row[int(s)], row[int(d)]] for s, d in zip(ea["source_id"].to_numpy(), ea["target_id"].to_numpy())],
                     int)
    return nodes, edges


def export(args) -> None:
    from scipy.ndimage import distance_transform_edt

    from divot.detect.cache import load_movie_cache

    run_cfg = json.loads((Path(args.cache_run) / f"fold_{args.fold}" / "config.json").read_text())
    cache_root = Path(run_cfg["cache_root"])
    out = WORK / f"fold_{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    lost_total = n_total = 0
    for name in _eval_names(args.folds_file, args.fold, args.max_movies):
        dst = out / f"{name}.npz"
        if dst.exists():
            continue
        nodes, _ = _graph_arrays(Path(args.source) / f"fold_{args.fold}" / "geffs" / f"{name}.geff")
        c = load_movie_cache(cache_root / name)
        ds = np.asarray(c.meta["ds"], float)
        vox_um = np.asarray(c.meta["scale_ds"], float)
        T, shape = c.T, np.array(c.vol.shape[1:])
        t = nodes[:, 0].astype(int)
        zyx_ds = nodes[:, 1:] / ds
        # radius from the movie's own spacing (median same-frame NN distance of the node set)
        nn = []
        for f in np.unique(t):
            p = zyx_ds[t == f] * vox_um
            if len(p) > 1:
                d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
                np.fill_diagonal(d, np.inf)
                nn.append(d.min(1))
        r_um = args.radius_frac * float(np.median(np.concatenate(nn))) if nn else 3.0
        r_vox = r_um / float(vox_um.mean())
        masks = np.zeros((T, *shape), np.int32)
        label = np.zeros(len(nodes), np.int32)          # mask label of each node (0 = lost)
        for f in range(T):
            idx = np.flatnonzero(t == f)
            if len(idx) == 0:
                continue
            v = np.clip(np.rint(zyx_ds[idx]).astype(int), 0, shape - 1)
            seeds = np.zeros(shape, np.int32)
            seeds[v[:, 0], v[:, 1], v[:, 2]] = np.arange(1, len(idx) + 1)   # later duplicates overwrite earlier
            dist, ind = distance_transform_edt(seeds == 0, return_indices=True)
            lab = seeds[ind[0], ind[1], ind[2]]
            lab[dist > r_vox] = 0
            masks[f] = lab
            present = np.unique(lab[lab > 0])
            keep = np.isin(np.arange(1, len(idx) + 1), present)
            label[idx[keep]] = np.arange(1, len(idx) + 1)[keep]
        lost = int((label == 0).sum())
        lost_total += lost
        n_total += len(nodes)
        # the volume itself stays in the detector cache (vol.npy); only its path is stored
        np.savez_compressed(dst, vol_path=str(Path(cache_root / name / "vol.npy").resolve()), masks=masks, t=t,
                            label=label, nodes=nodes, r_um=r_um)
        print(f"[export] {name}: {len(nodes)} nodes, ball radius {r_um:.2f} um, {lost} nodes without a mask")
    if n_total:
        print(f"[export] fold {args.fold}: {lost_total} of {n_total} nodes lost to voxel collisions")


# ------------------------------------------------------------------------------------------ track
def track(args) -> None:
    import torch
    from trackastra.model import Trackastra

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Trackastra.from_pretrained(args.model, device=device)
    src = WORK / f"fold_{args.fold}"
    files = sorted(p for p in src.glob("*.npz") if p.name.count(".") == 1)
    if args.max_movies:
        files = files[: args.max_movies]
    for p in files:
        d = None
        for mode in args.modes:
            dst = p.with_name(f"{p.stem}.{mode}.npz")
            if dst.exists():
                continue
            d = d if d is not None else np.load(p)
            imgs = d["imgs"] if "imgs" in d.files else np.load(str(d["vol_path"]), mmap_mode="r").astype(np.float32)
            res = model.track(imgs, d["masks"], mode=mode)
            G = res[0] if isinstance(res, tuple) else res
            key = {}
            for n, a in G.nodes(data=True):
                tt = a.get("time", a.get("t"))
                lab = a.get("label")
                if tt is None or lab is None:
                    raise KeyError(f"unexpected Trackastra node attributes {sorted(a)}")
                key[n] = (int(tt), int(lab))
            row = {(int(tt), int(lb)): i for i, (tt, lb) in enumerate(zip(d["t"], d["label"])) if lb > 0}
            edges = [(row[key[s]], row[key[e]]) for s, e in G.edges() if key[s] in row and key[e] in row]
            np.savez_compressed(dst, edges=np.asarray(edges, np.int64).reshape(-1, 2))
            print(f"[track] {p.stem} {mode}: {len(edges)} edges")


# ------------------------------------------------------------------------------------------- eval
def evaluate(args) -> None:
    from divot.data import find_data_root
    from divot.evaluation import eval_graph, score_movies_rows, write_results
    from divot.graph_io import build_graph, save_geff

    train_dir = find_data_root(args.data_dir) / "train"
    names = _eval_names(args.folds_file, args.fold, args.max_movies)
    if args.tag:  # sensitivity runs cover only the exported movies
        names = [n for n in names if (WORK / f"fold_{args.fold}" / f"{n}.npz").exists()]
    for mode in args.modes:
        out = Path("results") / f"trackastra{args.tag}_{mode}" / f"fold_{args.fold}"
        rows = []
        for name in names:
            p = WORK / f"fold_{args.fold}" / f"{name}.npz"
            e = WORK / f"fold_{args.fold}" / f"{name}.{mode}.npz"
            if not e.exists():
                print(f"[eval] missing {e}, movie skipped")
                continue
            nodes = np.load(p)["nodes"]
            edges = np.load(e)["edges"]
            ok = nodes[edges[:, 1], 0] == nodes[edges[:, 0], 0] + 1 if len(edges) else np.zeros(0, bool)
            if (~ok).any():
                print(f"[eval] {name}: dropped {(~ok).sum()} edges that skip frames")
            g = build_graph(nodes, edges[ok])
            save_geff(g, out / "geffs" / name)
            rows.append(eval_graph(g, name, train_dir))
        if not rows:
            continue
        summary = score_movies_rows(rows)
        meta = {"method": f"TRACKASTRA_{args.model}_{mode} on {args.source} nodes", "fold": args.fold,
                "n_eval": len(rows), "model": args.model, "mode": mode, "source": args.source,
                "radius_frac": args.radius_frac}
        write_results(out, rows, summary, meta)
        print(f"[eval] fold {args.fold} {mode}: score {summary['score']:.4f} on {len(rows)} movies -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["export", "track", "eval"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds-file", default="splits/folds_full.json")
    ap.add_argument("--source", default="results/hybrid_2b_1ck_ens_abs", help="hybrid result dir whose GEFF nodes are linked")
    ap.add_argument("--cache-run", default="runs/g2_2b_1ck_ens", help="run dir whose config.json names the cache root")
    ap.add_argument("--radius-frac", type=float, default=0.4)
    ap.add_argument("--model", default="ctc")
    ap.add_argument("--modes", nargs="+", default=["greedy", "greedy_nodiv"])
    ap.add_argument("--max-movies", type=int, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--tag", default="", help="suffix for cache/trackastra<tag> and results/trackastra<tag>_<mode>")
    args = ap.parse_args()
    global WORK
    WORK = Path("cache") / f"trackastra{args.tag}"
    {"export": export, "track": track, "eval": evaluate}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
