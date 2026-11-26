#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Paired movie-level significance of a method vs baselines → results/SIGNIFICANCE_<method>.md.

For every fold: paired bootstrap over movies (same resample for both methods, official
score recomputed on each resample; multi-seed methods = mean of their seeds), giving
Δ, 95 % CI and a two-sided p; plus a Wilcoxon signed-rank test on seed-averaged
per-movie scores and win/tie/loss counts. "mean of folds" bootstraps each fold
independently and averages Δ over folds 0 and 1 (the embryo-disjoint ones).

Usage:
    python scripts/significance.py
    python scripts/significance.py --method hybrid_g2ctx0_rel --baselines b1_host b0_classical
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from divot.stats import MovieTable, paired_bootstrap, split_seed

DEFAULT_BASELINES = ["b0_classical", "b1_host", "hybrid_refined_s", "hybrid_hungarian", "g2det_hungarian_count",
                     "g2_ctx0_hungarian_count", "hybrid_g2ctx0_relr"]


def load_runs(root: Path) -> dict[str, dict[int, dict[int, Path]]]:
    runs: dict[str, dict[int, dict[int, Path]]] = defaultdict(lambda: defaultdict(dict))
    for p in sorted(root.glob("*/fold_*/per_movie.csv")):
        if p.parent.parent.name.endswith("_debug"):
            continue
        method, seed = split_seed(p.parent.parent.name)
        runs[method][int(p.parent.name.split("_")[1])][seed] = p
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--method", default="hybrid_g2ctx0_rel")
    ap.add_argument("--baselines", nargs="+", default=DEFAULT_BASELINES)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metric", choices=["score", "edge", "div"], default="score",
                    help="official score, or one term: edge = adj. edge Jaccard, div = division Jaccard")
    ap.add_argument("--out", default=None, help="default results/SIGNIFICANCE_<method>[_<metric>].md")
    args = ap.parse_args()
    root = Path(args.results)
    runs = load_runs(root)
    if args.method not in runs:
        raise SystemExit(f"no per_movie.csv for {args.method} under {root}")

    def tables(method, fold):
        return [MovieTable.from_csv(p) for _, p in sorted(runs[method].get(fold, {}).items())]

    name = {"score": "official score", "edge": "adj. edge Jaccard", "div": "division Jaccard"}[args.metric]
    head = ["baseline", "fold", "movies", "method (seeds)", "baseline (seeds)", f"Δ {args.metric}", "95 % CI", "p (bootstrap)",
            "p (Wilcoxon)", "W/T/L movies"]
    lines = [f"# Paired significance — `{args.method}` vs baselines", "",
             f"Paired bootstrap over movies (B = {args.n_boot}), {name} recomputed per resample; "
             "multi-seed runs averaged over seeds. Wilcoxon on seed-averaged per-movie scores.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for base in args.baselines:
        if base not in runs:
            print(f"skip {base}: not found")
            continue
        boots = []
        for k in args.folds:
            ta, tb = tables(args.method, k), tables(base, k)
            if not ta or not tb:
                continue
            r = paired_bootstrap(ta, tb, args.n_boot, args.seed + k, args.metric)
            boots.append(r)
            lines.append(f"| {base} | {k} | {r['n_movies']} | {r['score_a']:.4f} ({len(ta)}) | {r['score_b']:.4f} ({len(tb)}) "
                         f"| {r['delta']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_two_sided']:.4f} "
                         f"| {r['wilcoxon_p']:.2g} | {r['wins']}/{r['ties']}/{r['losses']} |")
        if len(boots) == len(args.folds) and len(boots) > 1:
            d = np.mean([b["_boot_delta"] for b in boots], axis=0)
            obs = float(np.mean([b["delta"] for b in boots]))
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
            lines.append(f"| {base} | mean of folds | — | — | — | **{obs:+.4f}** | [{lo:+.4f}, {hi:+.4f}] | {p:.4f} | — | — |")
    sfx = "" if args.metric == "score" else f"_{args.metric}"
    out = Path(args.out) if args.out else root / f"SIGNIFICANCE_{args.method}{sfx}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
