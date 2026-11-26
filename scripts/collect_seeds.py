#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Mean ± std over seeds → results/SEEDS.md (the main-table numbers of the paper).

A results folder belongs to seed k if its name contains "_s<k>" as a whole token
(hybrid_g2ctx0_rel_s1, g2_ctx0_s2_hungarian_count); without such a token it is seed 0.
Methods are grouped by the name with that token removed. Only methods with ≥ --min-seeds
seeds are listed. The "mean of folds" column averages the two embryo-disjoint folds
(0, 1) per seed first, then reports mean ± std across seeds.

Usage:
    python scripts/collect_seeds.py
    python scripts/collect_seeds.py --min-seeds 1      # also single-seed methods
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED_RE = re.compile(r"_s(\d+)(?=_|$)")
METRICS = ("score", "adj_edge_jaccard", "division_jaccard", "node_recall")


def split_seed(name: str) -> tuple[str, int]:
    m = SEED_RE.search(name)
    return (name, 0) if m is None else (name[: m.start()] + name[m.end():], int(m.group(1)))


def _ms(v: list[float], nd: int = 4) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{np.mean(v):.{nd}f} ± {np.std(v, ddof=1):.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--min-seeds", type=int, default=2)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1], help="folds averaged in 'mean of folds'")
    args = ap.parse_args()
    root = Path(args.results)

    data: dict[str, dict[int, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))   # method → fold → seed
    for p in sorted(root.glob("*/fold_*/summary.json")):
        name = p.parent.parent.name
        if name.endswith("_debug"):
            continue
        method, seed = split_seed(name)
        d = json.loads(p.read_text(encoding="utf-8"))
        data[method][int(d["fold"])][seed] = d["summary"]

    head = ["method", "seeds"] + [f"fold {k} score" for k in args.folds] + \
        ["mean of folds"] + [f"fold {k} div J" for k in args.folds]
    lines = ["# Main table — mean ± std over seeds (official metric, embryo-disjoint folds)", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for method in sorted(data):
        seeds = sorted(set.intersection(*[set(data[method].get(k, {})) for k in args.folds]))
        any_seeds = sorted({s for k in data[method] for s in data[method][k]})
        if len(any_seeds) < args.min_seeds:
            continue
        per_fold = [_ms([data[method].get(k, {}).get(s, {}).get("score") for s in any_seeds]) for k in args.folds]
        mean_folds = _ms([float(np.mean([data[method][k][s]["score"] for k in args.folds])) for s in seeds])
        divj = [_ms([data[method].get(k, {}).get(s, {}).get("division_jaccard") for s in any_seeds], 3)
                for k in args.folds]
        lines.append("| " + " | ".join([method, ",".join(map(str, any_seeds))] + per_fold + [mean_folds] + divj) + " |")
    lines += ["", "Per-seed detail:", "", "| method | fold | seed | " + " | ".join(METRICS) + " |",
              "|" + "---|" * (3 + len(METRICS))]
    for method in sorted(data):
        if len({s for k in data[method] for s in data[method][k]}) < args.min_seeds:
            continue
        for k in sorted(data[method]):
            for s in sorted(data[method][k]):
                r = data[method][k][s]
                lines.append(f"| {method} | {k} | {s} | " + " | ".join(
                    "—" if r.get(m) is None else f"{r[m]:.4f}" for m in METRICS) + " |")
    out = root / "SEEDS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
