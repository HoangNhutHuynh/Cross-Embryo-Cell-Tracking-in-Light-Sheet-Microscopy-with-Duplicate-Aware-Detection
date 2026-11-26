#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Collect results/*/fold_*/summary.json into one Markdown table (results/RESULTS.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _f(v, nd=4):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--include-debug", action="store_true", help="also list *_debug runs (--max-movies)")
    args = ap.parse_args()
    root = Path(args.results)

    rows = []
    for p in sorted(root.glob("*/fold_*/summary.json")):
        if p.parent.parent.name.endswith("_debug") and not args.include_debug:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["summary"]
        rows.append([p.parent.parent.name, f"{d['fold']} ({d.get('fold_name', '')})", str(s.get("n")),
                     _f(s.get("score")), _f(s.get("adj_edge_jaccard")), _f(s.get("edge_jaccard")),
                     _f(s.get("division_jaccard")),
                     f"{s.get('division_tp')}/{s.get('division_fp')}/{s.get('division_fn')}",
                     _f(s.get("node_recall"), 3)])
    if not rows:
        raise SystemExit(f"no summary.json under {root}")

    head = ["method", "fold", "movies", "score", "adj edge J", "edge J", "div J", "div TP/FP/FN", "node recall"]
    lines = ["# G1 baseline results (official metric, frozen embryo-disjoint splits)", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    out = root / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
