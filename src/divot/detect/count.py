# Author: Hoang Nhut Huynh
"""Per-movie cell-count estimation (G2b).

Why: the detector RANKS cells well across embryos (recall@K stable) but its
score scale does not transfer — a threshold chosen on the training embryo kept
only 75 % of the nodes on the other embryo and recall fell to 0.65. The hidden
test set provides no T_true, so the count must come from the image itself.

Model: ridge regression, fitted on the TRAINING movies of a fold only,
    log(cells per frame) ~ [log peak counts above RELATIVE score levels q·s_ref,
                            Otsu foreground fraction, mean intensity, Otsu level]
s_ref is the movie's own 99th-percentile peak score, so the peak-count features
are invariant to a global rescaling of scores — exactly the shift seen across
embryos. Absolute score levels are deliberately NOT used: a regressor fitted on
the training embryo would learn that embryo's calibration. The image features
are score-free proxies for how much nuclear material is present.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from divot.detect.cache import MovieCache
from divot.detect.infer import Detections, calibrate_threshold

REL_LEVELS = (0.05, 0.1, 0.2, 0.4)
FEATURE_NAMES = [f"log_npeak_per_frame@{q}*s99" for q in REL_LEVELS] + ["log_fg_fraction", "mean_intensity",
                                                                        "otsu_level"]


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(values, bins=bins)
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    mu = np.cumsum(p * mids)
    w1 = 1 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * w0 - mu) ** 2 / (w0 * w1)
    return float(mids[np.nanargmax(between[:-1])])


def movie_features(cache: MovieCache, dets: Detections) -> np.ndarray:
    T = cache.T
    s_ref = float(np.quantile(dets.score, 0.99)) if len(dets.score) else 1.0
    feats = [np.log1p((dets.score > q * s_ref).sum() / T) for q in REL_LEVELS]
    sub = np.asarray(cache.vol[:: max(1, T // 10)], dtype=np.float32)
    thr = otsu_threshold(sub.ravel()[::5])
    feats += [np.log((sub > thr).mean() + 1e-6), float(sub.mean()), float(thr)]
    return np.asarray(feats, dtype=np.float64)


@dataclass
class CountModel:
    """Ridge on standardised features → log(cells per frame)."""

    alpha: float = 1.0
    mu: np.ndarray = field(default=None)
    sd: np.ndarray = field(default=None)
    w: np.ndarray = field(default=None)
    b: float = 0.0
    loo_mae_log: float = float("nan")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CountModel":
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        self.b = float(y.mean())
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (y - self.b))
        # closed-form leave-one-out residuals (hat matrix of the centred ridge)
        H = Z @ np.linalg.solve(A, Z.T) + 1.0 / len(y)
        resid = (y - self.predict_log(X)) / np.clip(1 - np.diag(H), 1e-6, None)
        self.loo_mae_log = float(np.mean(np.abs(resid)))
        return self

    def predict_log(self, X: np.ndarray) -> np.ndarray:
        return ((np.atleast_2d(X) - self.mu) / self.sd) @ self.w + self.b

    @classmethod
    def from_dict(cls, d: dict) -> "CountModel":
        return cls(alpha=d["alpha"], mu=np.asarray(d["mu"]), sd=np.asarray(d["sd"]), w=np.asarray(d["w"]),
                   b=float(d["b"]), loo_mae_log=d.get("loo_mae_log", float("nan")))

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "mu": self.mu.tolist(), "sd": self.sd.tolist(), "w": self.w.tolist(),
                "b": self.b, "loo_mae_log": self.loo_mae_log, "features": FEATURE_NAMES}


def per_movie_thresholds(dets: dict[str, Detections], counts: dict[str, float], ratio: float) -> dict[str, float]:
    """Score threshold per movie keeping ≈ ratio · count[movie] peaks."""
    return {n: calibrate_threshold([dets[n]], [counts[n]], ratio) for n in counts}
