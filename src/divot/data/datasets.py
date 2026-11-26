# Author: Hoang Nhut Huynh
"""Dataset discovery and lightweight metadata access for the Biohub competition data.

Layout expected (as downloaded from Kaggle):

    <data_root>/
        train/<embryo>_<id>.zarr    # OME-Zarr image, axes (T, Z, Y, X)
        train/<embryo>_<id>.geff    # sparse ground-truth lineage graph
        test/<embryo>_<id>.zarr     # images only
        sample_submission.csv

Nothing here loads image voxels: shapes and scales come from zarr metadata only,
so every function is cheap enough for a full-dataset EDA sweep.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import zarr

DEFAULT_SCALE: tuple[float, float, float] = (1.625, 0.40625, 0.40625)  # (Z, Y, X) µm
ENV_DATA_DIR = "DIVOT_DATA_DIR"


@dataclass(frozen=True)
class MovieInfo:
    """One movie: paired .zarr image and (train only) .geff ground truth."""

    name: str  # e.g. "44b6_0113de3b"
    split: str  # "train" | "test"
    zarr_path: Path
    geff_path: Path | None  # None for test movies

    @property
    def embryo(self) -> str:
        """Embryo/population id — the prefix before '_' (e.g. '44b6')."""
        return self.name.split("_", 1)[0]


DEFAULT_DATA_FOLDER = "biohub-cell-tracking-during-development"


def find_data_root(cli_arg: str | None = None) -> Path:
    """Resolve the dataset root: CLI argument, then $DIVOT_DATA_DIR, then the
    Kaggle download folder sitting next to the divot repo
    (``<parent>/biohub-cell-tracking-during-development``).

    The root is the folder that directly contains ``train/`` and ``test/``.
    """
    candidate = cli_arg or os.environ.get(ENV_DATA_DIR)
    if not candidate:
        sibling = Path(__file__).resolve().parents[4] / DEFAULT_DATA_FOLDER
        if (sibling / "train").is_dir():
            candidate = str(sibling)
    if not candidate:
        raise FileNotFoundError(
            f"Dataset root not given. Pass --data-dir or set {ENV_DATA_DIR} "
            "to the folder containing train/ and test/."
        )
    root = Path(candidate)
    if not (root / "train").is_dir():
        raise FileNotFoundError(f"{root} does not contain a train/ folder.")
    return root


def list_movies(data_root: Path, split: str = "train") -> list[MovieInfo]:
    """List movies in a split, sorted by name. Train movies missing their .geff
    (e.g. an interrupted download) are skipped with a note on stderr."""
    import sys

    split_dir = Path(data_root) / split
    movies: list[MovieInfo] = []
    for zarr_path in sorted(split_dir.glob("*.zarr")):
        name = zarr_path.stem
        geff_path: Path | None = zarr_path.with_suffix(".geff")
        if split == "train":
            if not geff_path.is_dir():
                print(f"[divot] skipping {name}: missing .geff", file=sys.stderr)
                continue
        else:
            geff_path = None
        movies.append(MovieInfo(name=name, split=split, zarr_path=zarr_path, geff_path=geff_path))
    return movies


def read_image_shape(zarr_path: Path) -> tuple[int, int, int, int]:
    """(T, Z, Y, X) shape from zarr metadata, without loading voxels."""
    group = zarr.open_group(zarr_path, mode="r")
    return tuple(group["0"].shape)  # type: ignore[return-value]


def read_scale(zarr_path: Path) -> tuple[float, float, float]:
    """(Z, Y, X) voxel size in µm from OME-NGFF attrs; DEFAULT_SCALE if absent.

    Mirrors ``tracking_cellmot.io._parse_scale`` so EDA numbers and the official
    metric use identical physical units.
    """
    attrs = dict(zarr.open_group(zarr_path, mode="r").attrs)
    if "multiscales" in attrs:
        transform = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]
        if transform.get("type") != "scale":
            raise ValueError(f"Transform type is not 'scale': {transform}")
        return tuple(transform["scale"][-3:])  # type: ignore[return-value]
    return DEFAULT_SCALE


def load_gt_graph(movie: MovieInfo):
    """Load the ground-truth lineage graph as a tracksdata graph."""
    import tracksdata as td

    if movie.geff_path is None:
        raise ValueError(f"{movie.name} has no ground-truth .geff (split={movie.split}).")
    result = td.graph.IndexedRXGraph.from_geff(movie.geff_path)
    return result[0] if isinstance(result, tuple) else result


def estimated_n_nodes(movie: MovieInfo) -> float:
    """``estimated_number_of_nodes`` from the GEFF metadata (NaN if absent).

    This is the ``T_true`` of the adjusted edge Jaccard, and the denominator of
    the GT-sparsity estimate in the EDA.
    """
    from geff import GeffMetadata

    if movie.geff_path is None:
        return float("nan")
    try:
        meta = GeffMetadata.read(movie.geff_path)
    except Exception:
        return float("nan")
    val = (meta.extra or {}).get("estimated_number_of_nodes")
    return float(val) if val is not None else float("nan")
