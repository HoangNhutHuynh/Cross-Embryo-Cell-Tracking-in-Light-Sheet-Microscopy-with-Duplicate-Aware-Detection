#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Cluster bootstrap: significance.py with overlapping crops resampled together (reviewer M3).

Movies that share annotated nuclei (splits/crop_overlap.json, from crop_overlap.py) are not
independent units. Here the resampling unit is the cluster: each replicate draws clusters with
replacement, and every movie of a drawn cluster enters with that multiplicity. Movies without
a cluster entry are singletons, so with no overlap this reduces to the movie bootstrap.
The official score is recomputed per replicate (divot.stats.scores_weighted); multi-seed
methods are the mean of their seeds. Holm correction is applied over the per-fold rows.

    python scripts/significance_cluster.py --method hybrid_2b_1ck_ens_rel
    python scripts/significance_cluster.py --method hybrid_2b_1ck_ens_rel --metric div
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from divot.stats import MovieTable, paired_bootstrap, scores_weighted, split_seed

DEFAULT_BASELINES = ["b0_classical", "b1_host", "hybrid_refined_s", "hybrid_2b_1ck_rel"]


def load_runs(root: Path):
    runs = defaultdict(lambda: defaultdict(dict))
    for p in sorted(root.glob("*/fold_*/per_movie.csv")):
        if p.parent.parent.name.endswith("_debug"):
            continue
        method, seed = split_seed(p.parent.parent.name)
        runs[method][int(p.parent.name.split("_")[1])][seed] = p
    return runs


def cluster_counts(movies: list[str], cluster: dict[str, int], n_boot: int, seed: int) -> tuple[np.ndarray, int]:
    """B × M multiplicities: clusters drawn with replacement, movies inherit their cluster's count."""
    labels = [cluster.get(m, f"_single_{m}") for m in movies]
    uniq = sorted(set(labels), key=str)
    col = np.array([uniq.index(c) for c in labels])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    cc = np.zeros((n_boot, len(uniq)))
    np.add.at(cc, (np.repeat(np.arange(n_boot), len(uniq)), draw.ravel()), 1.0)
    return cc[:, col], len(uniq)


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--overlap", default="splits/crop_overlap.json")
    ap.add_argument("--method", default="hybrid_2b_1ck_ens_rel")
    ap.add_argument("--baselines", nargs="+", default=DEFAULT_BASELINES)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--metric", choices=("score", "edge", "div"), default="score")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.results)
    runs = load_runs(root)
    if args.method not in runs:
        raise SystemExit(f"no per_movie.csv for {args.method} under {root}")
    cluster = json.loads(Path(args.overlap).read_text())["cluster"]
    tables = lambda m, k: [MovieTable.from_csv(p) for _, p in sorted(runs[m].get(k, {}).items())]  # noqa: E731

    rows = []
    for base in args.baselines:
        if base not in runs:
            print(f"skip {base}: not found")
            continue
        for k in args.folds:
            ta, tb = tables(args.method, k), tables(base, k)
            if not ta or not tb:
                continue
            movies = sorted(set.intersection(*[set(t.movies) for t in ta + tb]))
            ta, tb = [t.subset(movies) for t in ta], [t.subset(movies) for t in tb]
            full = np.ones((1, len(movies)))
            obs = (np.mean([scores_weighted(t, full, args.metric)[0] for t in ta])
                   - np.mean([scores_weighted(t, full, args.metric)[0] for t in tb]))
            counts, n_cl = cluster_counts(movies, cluster, args.n_boot, args.seed + k)
            d = (np.mean([scores_weighted(t, counts, args.metric) for t in ta], axis=0)
                 - np.mean([scores_weighted(t, counts, args.metric) for t in tb], axis=0))
            n_ok = np.sum(~np.isnan(d))
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (n_ok + 1), (np.sum(d >= 0) + 1) / (n_ok + 1)))
            pm = paired_bootstrap(ta, tb, args.n_boot, args.seed + k, args.metric)   # movie-level, for contrast
            rows.append(dict(base=base, fold=k, movies=len(movies), clusters=n_cl, delta=float(obs),
                             lo=float(lo), hi=float(hi), p=float(p), p_movie=pm["p_two_sided"],
                             ci_movie=(pm["ci_lo"], pm["ci_hi"])))
    for r, ph in zip(rows, holm([r["p"] for r in rows]) if rows else []):
        r["p_holm"] = ph

    name = {"score": "official score", "edge": "adj. edge Jaccard", "div": "division Jaccard"}[args.metric]
    head = ["baseline", "fold", "movies", "clusters", f"Δ {args.metric}", "95 % CI (cluster)", "p (cluster)",
            "p Holm", "95 % CI (movie)", "p (movie)"]
    lines = [f"# Cluster-bootstrap significance — `{args.method}` vs baselines", "",
             f"{name}; resampling unit = connected component of overlapping crops ({args.overlap}), "
             f"B = {args.n_boot}; Holm over the {len(rows)} rows. Movie-level bootstrap shown for contrast.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append(f"| {r['base']} | {r['fold']} | {r['movies']} | {r['clusters']} | {r['delta']:+.4f} "
                     f"| [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['p_holm']:.4f} "
                     f"| [{r['ci_movie'][0]:+.4f}, {r['ci_movie'][1]:+.4f}] | {r['p_movie']:.4f} |")
    sfx = "" if args.metric == "score" else f"_{args.metric}"
    out = Path(args.out) if args.out else root / f"SIGNIFICANCE_CLUSTER_{args.method}{sfx}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
