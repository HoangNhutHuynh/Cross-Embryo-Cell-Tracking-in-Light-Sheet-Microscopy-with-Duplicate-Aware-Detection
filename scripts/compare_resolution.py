#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Resolution check on CE: does 4x in-plane downsampling recover the nuclei that 8x misses?

Compares two CTC work dirs that share data and folds (default CE4 = 1,4,4 vs CE = 1,8,8),
seed 0 of the single-checkpoint system, chunk by chunk. Run from the ctc_work directory:

    cd "C:\\Hoang\\Cell Tracking\\ctc_work"
    python ..\\divot\\scripts\\compare_resolution.py --folds 1

Prints and writes CE4/results/RESOLUTION.md: per chunk the annotated nuclei per frame, node
recall of the raw detector and of the full system, adjusted edge Jaccard of both resolutions
and of B0, then paired bootstraps (all chunks, and the densest chunks) of the full system.
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from divot.stats import MovieTable, paired_bootstrap  # noqa: E402

RAW, FULL, B0 = "g2_2b_1ck_hungarian_count", "hybrid_2b_1ck_rel", "b0_classical"


def rows(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["movie"]: r for r in csv.DictReader(fh)}


def nuclei_per_frame(work: Path, movie: str) -> float:
    cache = Path(min(glob.glob(str(work / "cache" / "ds*"))))
    nodes = np.load(cache / movie / "gt.npz")["nodes"]
    return len(nodes) / (int(nodes[:, 0].max()) + 1) if len(nodes) else 0.0


def boot(a: Path, b: Path, movies: list[str], metric: str) -> str:
    ta, tb = MovieTable.from_csv(a).subset(movies), MovieTable.from_csv(b).subset(movies)
    r = paired_bootstrap([ta], [tb], metric=metric)
    return (f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], p={r['p_two_sided']:.3g}, "
            f"W/T/L {r['wins']}/{r['ties']}/{r['losses']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="CE4", help="work dir of the finer resolution")
    ap.add_argument("--b", default="CE", help="work dir of the reference resolution")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--dense", type=int, default=2, help="number of densest chunks in the dense subset")
    args = ap.parse_args()
    A, B = Path(args.a), Path(args.b)

    out = [f"# Resolution check: {args.a} vs {args.b} (seed 0, single checkpoint)\n"]
    for k in args.folds:
        f = lambda w, m: w / "results" / m / f"fold_{k}" / "per_movie.csv"  # noqa: E731
        need = [f(A, RAW), f(A, FULL), f(B, RAW), f(B, FULL), f(B, B0)]
        missing = [str(p) for p in need if not p.exists()]
        if missing:
            print(f"fold {k}: missing {missing}")
            continue
        ra, fa, rb, fb, b0 = (rows(p) for p in need)
        movies = sorted(fa, key=lambda m: m)
        dens = {m: nuclei_per_frame(B, m) for m in movies}
        out += [f"\n## Fold {k}\n",
                "| chunk | nuclei/frame | recall raw 8x | recall raw 4x | recall full 8x | recall full 4x | "
                "adj J 8x | adj J 4x | adj J B0 |",
                "|---|---|---|---|---|---|---|---|---|"]
        for m in movies:
            g = lambda d, c: float(d[m][c])  # noqa: E731
            out.append(f"| {m} | {dens[m]:.0f} | {g(rb, 'node_recall'):.3f} | {g(ra, 'node_recall'):.3f} | "
                       f"{g(fb, 'node_recall'):.3f} | {g(fa, 'node_recall'):.3f} | {g(fb, 'adj_edge_jaccard'):.3f} | "
                       f"{g(fa, 'adj_edge_jaccard'):.3f} | {g(b0, 'adj_edge_jaccard'):.3f} |")
        dense = sorted(movies, key=lambda m: -dens[m])[: args.dense]
        out += ["", f"Densest chunks: {', '.join(dense)}", ""]
        for label, subset in (("all chunks", movies), (f"{args.dense} densest chunks", dense)):
            out.append(f"- {label}, 4x minus 8x: score {boot(f(A, FULL), f(B, FULL), subset, 'score')}; "
                       f"adj J {boot(f(A, FULL), f(B, FULL), subset, 'edge')}")
            out.append(f"- {label}, 4x minus B0: adj J {boot(f(A, FULL), f(B, B0), subset, 'edge')}")
    text = "\n".join(out) + "\n"
    print(text)
    (A / "results").mkdir(parents=True, exist_ok=True)
    (A / "results" / "RESOLUTION.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
