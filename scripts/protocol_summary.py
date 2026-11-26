#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Summary of the protocol checks → results/PROTOCOL_CHECKS.md (reviewer M1, M2, DA-1, M6).

1. B1 replicates per fold (0, 1, 2): each run's official score, mean ± std.
2. Every method on fold 2 (random split), seeds listed.
3. Size-matched control: the same method trained on all of 6bba (fold 1, results/) and on the
   node-matched 6bba subset (split 3, results_sm/), both evaluated on the same 71 44b6 movies;
   paired movie bootstrap of size-matched − full.

    python scripts/protocol_summary.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from divot.stats import MovieTable, paired_bootstrap, scores_weighted, split_seed


def load_runs(root: Path):
    runs = defaultdict(lambda: defaultdict(dict))
    for p in sorted(root.glob("*/fold_*/per_movie.csv")):
        if not p.parent.parent.name.endswith("_debug"):
            m, s = split_seed(p.parent.parent.name)
            runs[m][int(p.parent.name.split("_")[1])][s] = MovieTable.from_csv(p)
    return runs


def score(t: MovieTable) -> float:
    return float(scores_weighted(t, np.ones((1, len(t.movies))))[0])


def fmt(xs: list[float]) -> str:
    return f"{xs[0]:.4f}" if len(xs) == 1 else f"{np.mean(xs):.4f} ± {np.std(xs, ddof=1):.4f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--results-sm", default="results_sm")
    ap.add_argument("--sm-info", default="splits_sm/size_matched_info.json")
    ap.add_argument("--full-fold", type=int, default=1)
    ap.add_argument("--sm-fold", type=int, default=3)
    ap.add_argument("--methods", nargs="+", default=["b1_host", "b1_host_ep9", "b0_classical", "hybrid_2b_1ck_rel", "hybrid_2b_1ck_ens_rel"])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    R, S = load_runs(Path(args.results)), load_runs(Path(args.results_sm))

    L = ["# Protocol checks", "", "## 1. B1 replicates", "",
         "| fold | runs | scores | mean ± std |", "|---|---|---|---|"]
    for k in (0, 1, 2):
        runs = R.get("b1_host", {}).get(k, {})
        if runs:
            sc = [score(t) for _, t in sorted(runs.items())]
            L.append(f"| {k} | {len(sc)} | {', '.join(f'{x:.4f}' for x in sc)} | {fmt(sc)} |")

    L += ["", "## 2. Random split (fold 2)", "", "| method | seeds | score |", "|---|---|---|"]
    for m in sorted(R):
        runs = R[m].get(2, {})
        if runs:
            L.append(f"| {m} | {len(runs)} | {fmt([score(t) for _, t in sorted(runs.items())])} |")

    L += ["", "## 3. Size-matched control (same eval movies)", ""]
    if Path(args.sm_info).exists():
        info = json.loads(Path(args.sm_info).read_text())
        L += [f"Train: {info['train']['movies']} movies / {info['train']['nodes']} nodes "
              f"(target {info['train']['target_movies']} / {info['train']['target_nodes']}; "
              f"full {info['train']['source_movies']} / {info['train']['source_nodes']}). "
              f"Val: {info['val']['movies']} / {info['val']['nodes']} nodes.", ""]
    L += ["| method | full (seeds) | size-matched (seeds) | Δ sm − full | 95 % CI | p |", "|---|---|---|---|---|---|"]
    for m in args.methods:
        a = [t for _, t in sorted(S.get(m, {}).get(args.sm_fold, {}).items())]
        full = "b1_host" if m.startswith("b1_host") else m          # ep9 rerun is compared with the 3-epoch full-data B1
        b = [t for _, t in sorted(R.get(full, {}).get(args.full_fold, {}).items())]
        if not a or not b:
            L.append(f"| {m} | {len(b)} | {len(a)} | — | — | — |")
            continue
        r = paired_bootstrap(a, b, args.n_boot, 0)
        L.append(f"| {m} | {r['score_b']:.4f} ({len(b)}) | {r['score_a']:.4f} ({len(a)}) | {r['delta']:+.4f} "
                 f"| [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['p_two_sided']:.4f} |")
    out = Path(args.out) if args.out else Path(args.results) / "PROTOCOL_CHECKS.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
