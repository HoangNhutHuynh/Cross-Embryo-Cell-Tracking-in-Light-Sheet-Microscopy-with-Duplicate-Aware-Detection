# Author: Hoang Nhut Huynh
"""Paired, movie-level significance for the official (micro-aggregated) score.

The official score is NOT a mean of per-movie scores: adj. edge Jaccard is a
w-weighted mean (w_i = edge TP+FP+FN) and division Jaccard is micro-averaged.
The paired bootstrap therefore resamples MOVIES (same resample for every method)
and recomputes the run-level score exactly as tracking_cellmot.metrics.summarise
does. Methods with several seeds enter as the mean of their per-seed scores on
each resample (variance from both movies and seeds' disagreement on them).
"""

from __future__ import annotations

import csv
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED_RE = re.compile(r"_s(\d+)(?=_|$)")
DIV_WEIGHT = 0.1


def split_seed(name: str) -> tuple[str, int]:
    m = SEED_RE.search(name)
    return (name, 0) if m is None else (name[: m.start()] + name[m.end():], int(m.group(1)))


@dataclass
class MovieTable:
    """Per-movie count arrays of ONE run, aligned to ``movies``."""
    movies: list[str]
    w: np.ndarray            # edge TP+FP+FN
    adj: np.ndarray          # per-movie adjusted edge Jaccard (NaN → weight 0)
    dtp: np.ndarray
    dfp: np.ndarray
    dfn: np.ndarray

    @classmethod
    def from_csv(cls, path: Path) -> "MovieTable":
        with open(path, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["edge_tp"] not in ("", "nan", "NaN")]
        f = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan", "NaN") else np.nan for r in rows])  # noqa: E731
        return cls([r["movie"] for r in rows], f("edge_tp") + f("edge_fp") + f("edge_fn"), f("adj_edge_jaccard"),
                   f("division_tp"), f("division_fp"), f("division_fn"))

    def subset(self, movies: list[str]) -> "MovieTable":
        idx = [self.movies.index(m) for m in movies]
        return MovieTable(list(movies), self.w[idx], self.adj[idx], self.dtp[idx], self.dfp[idx], self.dfn[idx])


METRICS = ("score", "edge", "div")


def scores_weighted(t: MovieTable, counts: np.ndarray, metric: str = "score") -> np.ndarray:
    """Run-level metric for each row of ``counts`` (B × M multiplicities): the official score,
    or one of its two terms (``edge``: adj. edge Jaccard, ``div``: division Jaccard, NaN without events)."""
    ok = ~np.isnan(t.adj)
    ww = np.where(ok, t.w, 0.0)
    aa = np.where(ok, t.adj, 0.0)
    den = counts @ ww
    adj = np.divide(counts @ (ww * aa), den, out=np.full(len(counts), np.nan), where=den > 0)
    tp, tot = counts @ t.dtp, counts @ (t.dtp + t.dfp + t.dfn)
    divj = np.divide(tp, tot, out=np.zeros(len(counts)), where=tot > 0)
    if metric == "edge":
        return adj
    if metric == "div":
        return np.where(tot > 0, divj, np.nan)
    return np.where(tot > 0, adj + DIV_WEIGHT * divj, adj)


def per_movie_score(t: MovieTable, metric: str = "score") -> np.ndarray:
    """Per-movie analogue of the metric (division term only where the movie has divisions)."""
    tot = t.dtp + t.dfp + t.dfn
    divj = np.divide(t.dtp, tot, out=np.zeros_like(tot), where=tot > 0)
    if metric == "edge":
        return t.adj
    if metric == "div":
        return np.where(tot > 0, divj, np.nan)
    return t.adj + DIV_WEIGHT * divj


def resample_counts(n_movies: int, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_movies, size=(n_boot, n_movies))
    counts = np.zeros((n_boot, n_movies))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_movies), idx.ravel()), 1.0)
    return counts


def paired_bootstrap(a: list[MovieTable], b: list[MovieTable], n_boot: int = 10000, seed: int = 0,
                     metric: str = "score") -> dict:
    """Δ = mean-over-seeds metric(a) − mean-over-seeds metric(b), paired over movies."""
    movies = sorted(set.intersection(*[set(t.movies) for t in a + b]))
    a = [t.subset(movies) for t in a]
    b = [t.subset(movies) for t in b]
    full = np.ones((1, len(movies)))
    obs_a = float(np.mean([scores_weighted(t, full, metric)[0] for t in a]))
    obs_b = float(np.mean([scores_weighted(t, full, metric)[0] for t in b]))
    counts = resample_counts(len(movies), n_boot, seed)
    da = np.mean([scores_weighted(t, counts, metric) for t in a], axis=0)
    db = np.mean([scores_weighted(t, counts, metric) for t in b], axis=0)
    d = da - db
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    p_le0 = float((np.sum(d <= 0) + 1) / (np.sum(~np.isnan(d)) + 1))
    p_ge0 = float((np.sum(d >= 0) + 1) / (np.sum(~np.isnan(d)) + 1))
    # per-movie paired view (seed-averaged per-movie scores)
    with warnings.catch_warnings():                # div: movies without any division event are all-NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        sa = np.nanmean([per_movie_score(t, metric) for t in a], axis=0)
        sb = np.nanmean([per_movie_score(t, metric) for t in b], axis=0)
    ok = ~np.isnan(sa) & ~np.isnan(sb)
    diff = sa[ok] - sb[ok]
    try:
        from scipy.stats import wilcoxon

        p_w = float(wilcoxon(diff, zero_method="zsplit").pvalue) if np.any(diff != 0) else 1.0
    except Exception:  # noqa: BLE001  (scipy missing or degenerate input)
        p_w = math.nan
    return {"n_movies": len(movies), "score_a": obs_a, "score_b": obs_b, "delta": obs_a - obs_b,
            "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": min(1.0, 2 * min(p_le0, p_ge0)),
            "p_a_not_better": p_le0, "wilcoxon_p": p_w, "wins": int(np.sum(diff > 1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)), "losses": int(np.sum(diff < -1e-12)),
            "_boot_delta": d}
