# Author: Hoang Nhut Huynh
"""The node set every linker is evaluated on (G3+).

Reproduces exactly the nodes of ``eval_detector.py --count-mode permovie``: the
detector run's cached detections, thresholded per movie so that ≈ ratio · Ĉ peaks
remain, Ĉ from the count model stored in det_report_count.json. Sharing this one
function keeps Hungarian, fixed-cost DivOT and learned DivOT on identical nodes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from divot.detect.cache import load_movie_cache
from divot.detect.count import CountModel, movie_features, per_movie_thresholds
from divot.detect.infer import Detections


@dataclass
class NodeSelection:
    run: Path
    det_dir: Path
    cache_root: Path
    report: dict

    @classmethod
    def from_run(cls, run: Path, det_report: str = "det_report_count.json") -> "NodeSelection":
        run = Path(run)
        rep = json.loads((run / det_report).read_text())
        if rep.get("count_mode") != "permovie":
            raise SystemExit(f"{run / det_report} is not a permovie report — run eval_detector --count-mode permovie")
        det_dir = run / ("dets_floor0.005_divbest" if rep.get("div_checkpoint") else "dets_floor0.005")
        cache_root = Path(json.loads((run / "config.json").read_text())["cache_root"])
        return cls(run, det_dir, cache_root, rep)

    def det_path(self, name: str) -> Path:
        return self.det_dir / f"{name}.npz"

    def thresholds(self, names: list[str], ratio: float | None = None, source: str = "model") -> dict[str, float]:
        """Per-movie score threshold.

        source="model"  : keep ≈ ratio · Ĉ peaks, Ĉ from the count model (ratio: the report's by default)
        source="oracle" : keep ≈ ratio · T_true peaks — ANALYSIS ONLY (uses the hidden node count)
        source="abs"    : a fixed absolute score threshold τ = ratio, the same for every movie
                          (Ĉ = #peaks above τ needs no regression, so it cannot shrink toward the
                          training embryo's density the way the count model does)
        """
        if source == "abs":
            if ratio is None:
                raise ValueError("source='abs' needs the threshold τ as `ratio`")
            return {n: float(ratio) for n in names}
        dets = {n: Detections.load(self.det_path(n)) for n in names}
        counts = {}
        cm = CountModel.from_dict(self.report["count_model"]) if source == "model" else None
        for n in names:
            c = load_movie_cache(self.cache_root / n)
            if source == "oracle":
                counts[n] = float(c.meta["T_true"])
            elif source == "model":
                counts[n] = float(np.exp(cm.predict_log(movie_features(c, dets[n])))[0] * c.T)
                if not np.isfinite(counts[n]):     # count model trained without T_true (sparse GT, no estimate)
                    raise ValueError(f"{n}: count model gives {counts[n]}; use --count-source abs")
            else:
                raise ValueError(source)
        return per_movie_thresholds(dets, counts, self.report["ratio"] if ratio is None else ratio)
