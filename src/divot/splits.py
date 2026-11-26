# Author: Hoang Nhut Huynh
"""Frozen evaluation splits for G1+ (embryo-disjoint by construction).

Two JSON files are written, both in the format the official host scripts read
(``[{"split": k, "train": [...], "test": [...]}, ...]``):

- ``train_folds.json``: ``test`` = a small VALIDATION subset carved out of the
  training embryo(s). Used for checkpoint/threshold selection only.
- ``eval_folds.json``: same ``train``; ``test`` = the held-out EVALUATION movies.

Keeping validation and evaluation separate avoids the selection-on-test bias of
the host script, which picks ``edge_predictor_best.pth`` on its ``test`` list.

Folds
-----
0  cross-embryo: train 44b6 → evaluate 6bba
1  cross-embryo: train 6bba → evaluate 44b6
2  IID reference: random movie split over both embryos (80/10/10)

Fold 2 exists only to measure the IID-vs-cross-embryo generalisation gap.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

FOLD_NAMES = {0: "44b6->6bba", 1: "6bba->44b6", 2: "iid"}


def _carve_val(names: list[str], frac: float, rng: random.Random) -> tuple[list[str], list[str]]:
    names = sorted(names)
    rng.shuffle(names)
    n_val = max(1, round(len(names) * frac))
    return sorted(names[n_val:]), sorted(names[:n_val])


def build_folds(movies_by_embryo: dict[str, list[str]], seed: int = 0, val_frac: float = 0.1) -> list[dict]:
    """Return fold dicts with keys split, name, train, val, eval."""
    embryos = sorted(movies_by_embryo)
    if len(embryos) != 2:
        raise ValueError(f"expected exactly 2 training embryos, got {embryos}")
    rng = random.Random(seed)
    folds = []
    for k, (src, dst) in enumerate([(embryos[0], embryos[1]), (embryos[1], embryos[0])]):
        train, val = _carve_val(movies_by_embryo[src], val_frac, rng)
        folds.append({"split": k, "name": f"{src}->{dst}", "train": train, "val": val,
                      "eval": sorted(movies_by_embryo[dst])})

    everything = sorted(n for v in movies_by_embryo.values() for n in v)
    rng.shuffle(everything)
    n10 = max(1, round(0.1 * len(everything)))
    folds.append({"split": 2, "name": FOLD_NAMES[2], "train": sorted(everything[2 * n10:]),
                  "val": sorted(everything[:n10]), "eval": sorted(everything[n10:2 * n10])})
    return folds


def write_split_files(folds: list[dict], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_folds = [{"split": f["split"], "train": f["train"], "test": f["val"]} for f in folds]
    eval_folds = [{"split": f["split"], "train": f["train"], "test": f["eval"]} for f in folds]
    paths = (out_dir / "train_folds.json", out_dir / "eval_folds.json", out_dir / "folds_full.json")
    paths[0].write_text(json.dumps(train_folds, indent=1))
    paths[1].write_text(json.dumps(eval_folds, indent=1))
    paths[2].write_text(json.dumps(folds, indent=1))
    return paths


def load_folds(path: Path) -> list[dict]:
    """Load ``folds_full.json`` (keys: split, name, train, val, eval)."""
    return json.loads(Path(path).read_text())
