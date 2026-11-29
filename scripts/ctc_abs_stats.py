#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""CE statistics for the absolute-threshold configuration (CPU, reads per_movie.csv only).

Paired movie (chunk) bootstrap, B resamples, of the fold-level official aggregation
(adjusted edge Jaccard weighted by each movie's edge count, division Jaccard from pooled counts,
score = adj + 0.1 * div); multi-seed runs are averaged over seeds inside every resample.
Writes <ctc_work>/CE4/results/RESOLUTION_abs.md:
  - CE ensemble vs B0 and CE 4x ensemble vs B0 (score, adjusted edge Jaccard)
  - CE 4x vs CE (resolution control): single checkpoints (seed mean) and ensemble
Run from the divot directory:  python scripts/ctc_abs_stats.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def rows(path: Path) -> dict[str, dict]:
    return {r["movie"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def arrays(runs: list[dict], names: list[str]) -> dict[str, np.ndarray]:
    """(seeds, movies) arrays of the quantities the official aggregation needs."""
    f = lambda k: np.array([[float(r[n][k]) for n in names] for r in runs])  # noqa: E731
    return {"adj": f("adj_edge_jaccard"), "w": f("edge_tp") + f("edge_fp") + f("edge_fn"),
            "tp": f("division_tp"), "fp": f("division_fp"), "fn": f("division_fn")}


def metric(a: dict, idx: np.ndarray, which: str) -> float:
    w, adj = a["w"][:, idx], a["adj"][:, idx]
    j = (w * adj).sum(1) / w.sum(1)
    if which == "edge":
        return float(j.mean())
    tp, fp, fn = (a[k][:, idx].sum(1) for k in ("tp", "fp", "fn"))
    den = tp + fp + fn
    d = np.where(den > 0, tp / np.where(den > 0, den, 1), 0.0)
    return float((j + 0.1 * d).mean())


def paired(a: dict, b: dict, which: str, n_boot: int, seed: int) -> tuple[float, float, float, float]:
    n = a["adj"].shape[1]
    full = np.arange(n)
    delta = metric(a, full, which) - metric(b, full, which)
    rng = np.random.default_rng(seed)
    boots = np.array([metric(a, i, which) - metric(b, i, which) for i in rng.integers(0, n, (n_boot, n))])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = min(1.0, 2 * min(((boots <= 0).sum() + 1) / (n_boot + 1), ((boots >= 0).sum() + 1) / (n_boot + 1)))
    return delta, float(lo), float(hi), p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctc-work", default="../ctc_work")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.ctc_work)
    one = lambda ds, m, k: [rows(root / ds / "results" / f"{m}{s}" / f"fold_{k}" / "per_movie.csv")  # noqa: E731
                            for s in ("", "_s1", "_s2")]
    single = lambda ds, m, k: [rows(root / ds / "results" / m / f"fold_{k}" / "per_movie.csv")]  # noqa: E731
    out = ["# CE statistics, absolute-threshold configuration", "",
           f"Paired chunk bootstrap (B = {args.n_boot}), official aggregation recomputed per resample; "
           "seed runs averaged inside each resample.", "",
           "| comparison | fold | chunks | metric | Δ | 95 % CI | p |", "|---|---|---|---|---|---|---|"]
    for k in (0, 1):
        names = sorted(rows(root / "CE" / "results" / "b0_classical" / f"fold_{k}" / "per_movie.csv"))
        comps = [
            ("CE ens vs B0", single("CE", "hybrid_2b_1ck_ens_abs", k), single("CE", "b0_classical", k)),
            ("CE4 ens vs B0", single("CE4", "hybrid_2b_1ck_ens_abs", k), single("CE4", "b0_classical", k)),
            ("CE4 vs CE, single checkpoints (seed mean)", one("CE4", "hybrid_2b_1ck_abs", k), one("CE", "hybrid_2b_1ck_abs", k)),
            ("CE4 vs CE, ensemble", single("CE4", "hybrid_2b_1ck_ens_abs", k), single("CE", "hybrid_2b_1ck_ens_abs", k)),
        ]
        for label, ra, rb in comps:
            a, b = arrays(ra, names), arrays(rb, names)
            for which in ("score", "edge"):
                d, lo, hi, p = paired(a, b, which, args.n_boot, args.seed)
                out.append(f"| {label} | {k} | {len(names)} | {which} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.4f} |")
    dst = root / "CE4" / "results" / "RESOLUTION_abs.md"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
