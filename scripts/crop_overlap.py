#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Do movies of one embryo overlap in space/time? (reviewer M3: bootstrap-unit independence)

Movies are crops of one recording per embryo, and the zarr metadata carry no crop origin.
Overlap is therefore detected from the annotations: a nucleus annotated in two overlapping
crops has the same integer-voxel displacement sequence in both, shifted by one constant
(dt, dz, dy, dx). Every window of --window consecutive single-child edges is hashed by its
displacement sequence (near-static windows, total path < --min-path-um, are dropped since
they repeat by chance); windows shared by two movies vote for an offset, and a movie pair is a
candidate when one offset collects >= --min-votes windows from >= --min-tracks tracks.
Candidates are then confirmed on the images: the cached volumes (vol.npy, (1,4,4) grid) of the
two movies, aligned by the offset, must correlate with Pearson r >= --min-corr over the shared
region. Annotation matching finds only overlaps that contain an annotated track, so it is a
lower bound on the true overlap.

Output (default splits/crop_overlap.json): overlapping pairs with their offset and votes,
and a cluster id per movie (connected components) for significance_cluster.py.

    python scripts/crop_overlap.py
    python scripts/crop_overlap.py --window 4 --min-votes 3     # sensitivity check
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_movie(d: Path):
    g = np.load(d / "gt.npz")
    meta = json.loads((d / "meta.json").read_text())
    return np.rint(g["nodes"]).astype(np.int64), g["edges"].astype(np.int64), meta


def windows(nodes: np.ndarray, edges: np.ndarray, L: int, scale: np.ndarray, min_path: float):
    """Yield (key, track_id, start_node) for every run of L consecutive 1-frame, single-child edges."""
    kids = defaultdict(list)
    for a, b in edges:
        if nodes[b, 0] == nodes[a, 0] + 1:
            kids[int(a)].append(int(b))
    nxt = {a: c[0] for a, c in kids.items() if len(c) == 1}          # divisions break chains
    has_parent = set(nxt.values())
    starts = [a for a in nxt if a not in has_parent]                  # chain heads
    for tid, h in enumerate(starts):
        chain = [h]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        if len(chain) < L + 1:
            continue
        p = nodes[chain, 1:]
        d = np.diff(p, axis=0)                                        # (len-1, 3) integer voxels
        step_um = np.linalg.norm(d * scale, axis=1)
        for i in range(len(d) - L + 1):
            if step_um[i:i + L].sum() < min_path:
                continue
            yield tuple(d[i:i + L].ravel().tolist()), tid, chain[i]


def image_corr(cache: Path, a: str, b: str, off: tuple, ds=(1, 4, 4), n_frames: int = 5) -> tuple[float, int]:
    """Pearson r of the two cached volumes over their shared region; A(t, z, y, x) = B(t - dt, ...)."""
    A = np.load(cache / a / "vol.npy", mmap_mode="r")
    B = np.load(cache / b / "vol.npy", mmap_mode="r")
    o = [off[0]] + [int(round(v / s)) for v, s in zip(off[1:], ds)]
    sa, sb = [], []
    for v, n in zip(o, A.shape):
        sa.append(slice(max(0, v), n + min(0, v)))
        sb.append(slice(max(0, -v), n - max(0, v)))
    a_, b_ = A[tuple(sa)], B[tuple(sb)]
    if a_.size < 1000:
        return np.nan, int(a_.size)
    t = np.unique(np.linspace(0, a_.shape[0] - 1, n_frames).astype(int))
    x, y = np.asarray(a_[t], np.float64).ravel(), np.asarray(b_[t], np.float64).ravel()
    return float(np.corrcoef(x, y)[0, 1]), int(a_.size)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/ds144")
    ap.add_argument("--out", default="splits/crop_overlap.json")
    ap.add_argument("--window", type=int, default=4, help="edges per hashed window")
    ap.add_argument("--min-path-um", type=float, default=2.0, help="drop windows with less total motion")
    ap.add_argument("--min-votes", type=int, default=2, help="windows agreeing on one offset")
    ap.add_argument("--min-tracks", type=int, default=1, help="distinct tracks behind those windows")
    ap.add_argument("--min-corr", type=float, default=0.9, help="image confirmation threshold (Pearson r)")
    ap.add_argument("--no-images", action="store_true", help="skip the image confirmation")
    ap.add_argument("--max-bucket", type=int, default=50, help="skip keys shared by more windows than this")
    args = ap.parse_args()

    movies = sorted(p.parent for p in Path(args.cache).glob("*/gt.npz"))
    index: dict[str, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))   # embryo → key → [(movie, tid, t, z, y, x)]
    embryo_of, n_win = {}, Counter()
    for d in movies:
        nodes, edges, meta = load_movie(d)
        scale = np.asarray(meta.get("scale_full", [1.625, 0.40625, 0.40625])[-3:], float)
        m, e = d.name, meta["embryo"]
        embryo_of[m] = e
        for key, tid, s in windows(nodes, edges, args.window, scale, args.min_path_um):
            index[e][key].append((m, tid, *nodes[s].tolist()))
            n_win[m] += 1

    votes: dict[tuple, Counter] = defaultdict(Counter)          # (A, B) → offset → n windows
    tracks: dict[tuple, set] = defaultdict(set)                 # (A, B, offset) → {(tidA, tidB)}
    for e, idx in index.items():
        for key, occ in idx.items():
            if len(occ) < 2 or len(occ) > args.max_bucket:
                continue
            for i in range(len(occ)):
                for j in range(i + 1, len(occ)):
                    a, b = occ[i], occ[j]
                    if a[0] == b[0]:
                        continue
                    if a[0] > b[0]:
                        a, b = b, a
                    off = tuple(int(x) for x in np.subtract(a[2:], b[2:]))      # (dt, dz, dy, dx): A − B
                    votes[(a[0], b[0])][off] += 1
                    tracks[(a[0], b[0], off)].add((a[1], b[1]))

    pairs, rejected = [], []
    for (a, b), c in votes.items():
        off, v = c.most_common(1)[0]
        nt = len({ta for ta, _ in tracks[(a, b, off)]})
        if v >= args.min_votes and nt >= args.min_tracks:
            second = c.most_common(2)[1][1] if len(c) > 1 else 0
            r, n_vox = (np.nan, 0) if args.no_images else image_corr(Path(args.cache), a, b, off)
            row = {"a": a, "b": b, "embryo": embryo_of[a], "offset_tzyx": list(off), "votes": v, "tracks": nt,
                   "second_best_votes": second, "image_r": None if np.isnan(r) else round(r, 4), "shared_voxels": n_vox}
            (pairs if args.no_images or r >= args.min_corr else rejected).append(row)
    pairs.sort(key=lambda r: (r["embryo"], -r["votes"]))

    parent = {m: m for m in embryo_of}                          # union-find → clusters
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in pairs:
        parent[find(r["a"])] = find(r["b"])
    roots = sorted({find(m) for m in embryo_of})
    cid = {r: i for i, r in enumerate(roots)}
    cluster = {m: cid[find(m)] for m in sorted(embryo_of)}

    summary = {}
    for e in sorted(set(embryo_of.values())):
        ms = [m for m in embryo_of if embryo_of[m] == e]
        sizes = Counter(cluster[m] for m in ms)
        summary[e] = {"movies": len(ms), "overlapping_pairs": sum(r["embryo"] == e for r in pairs),
                      "movies_in_some_pair": len({x for r in pairs if r["embryo"] == e for x in (r["a"], r["b"])}),
                      "clusters": len(sizes), "largest_cluster": max(sizes.values())}
    out = {"params": vars(args), "summary": summary, "pairs": pairs, "rejected_candidates": rejected, "cluster": cluster}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"{len(pairs)} confirmed pairs, {len(rejected)} candidates rejected on the images")
    for r in pairs[:10]:
        print(f"  {r['a']} ~ {r['b']}  offset(t,z,y,x)={r['offset_tzyx']}  votes={r['votes']} tracks={r['tracks']} "
              f"(2nd best {r['second_best_votes']}) image r={r['image_r']}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
