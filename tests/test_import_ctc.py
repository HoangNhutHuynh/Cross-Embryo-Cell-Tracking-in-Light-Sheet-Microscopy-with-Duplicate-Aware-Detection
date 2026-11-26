# Author: Hoang Nhut Huynh
"""import_ctc: synthetic CTC zip (LZW TIFFs, man_track, one division) -> Kaggle layout."""

import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")

REPO = Path(__file__).resolve().parents[1]
Z, Y, X = 8, 60, 90


def _zip(path: Path) -> None:
    zz, yy, xx = np.ogrid[:Z, :Y, :X]
    with zipfile.ZipFile(path, "w") as zf:
        for seq in ("01", "02"):
            zf.writestr(f"Fluo-N3DH-CE/{seq}_GT/TRA/man_track.txt", "1 0 2 0\n2 3 5 1\n3 3 5 1\n4 0 5 0")
            for t in range(6):
                img = np.zeros((Z, Y, X), np.uint8)
                m = np.zeros((Z, Y, X), np.uint16)
                cells = {4: (4, 10, 70 - t)}
                cells.update({1: (4, 30, 20 + t)} if t < 3 else {2: (4, 25, 24 + t), 3: (4, 36, 24 + t)})
                for lab, (cz, cy, cx) in cells.items():
                    ball = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 <= 4
                    m[ball], img[ball] = lab, 200
                for name, arr in ((f"{seq}/t{t:03d}.tif", img), (f"{seq}_GT/TRA/man_track{t:03d}.tif", m)):
                    b = io.BytesIO()
                    tifffile.imwrite(b, arr, compression="lzw")
                    zf.writestr(f"Fluo-N3DH-CE/{name}", b.getvalue())


def test_import_roundtrip(tmp_path):
    from divot.data import estimated_n_nodes, list_movies, load_gt_graph
    from divot.evaluation import eval_graph, score_movies_rows
    from divot.graph_io import load_geff

    _zip(tmp_path / "ce.zip")
    out = tmp_path / "CE"
    subprocess.run([sys.executable, str(REPO / "scripts" / "import_ctc.py"), "--zip", str(tmp_path / "ce.zip"),
                    "--out", str(out), "--prefix", "ce", "--tile", "90", "--pad", "--multiple", "32",
                    "--dense", "--min-nodes", "1"], check=True)
    movies = list_movies(out, "train")
    assert [m.embryo for m in movies] == ["ce01", "ce02"]
    g = load_gt_graph(movies[0])
    assert (g.num_nodes(), g.num_edges()) == (15, 13)          # 3 + 3 + 3x3 nodes; 2+2 links + 2 daughters + 5
    assert estimated_n_nodes(movies[0]) == 15.0                  # --dense
    import zarr

    a = zarr.open_group(movies[0].zarr_path, mode="r")["0"]
    df = g.node_attrs(attr_keys=["t", "y", "x"]).filter(g.node_attrs(attr_keys=["t"])["t"] == 0).sort("x")
    y, x = int(df["y"][0]), int(df["x"][0])                       # padded 60x90 -> 96x96: offset (18, 3)
    assert a[0][4, y, x] == 200
    rows = [eval_graph(load_geff(m.geff_path), m.name, out / "train") for m in movies]
    s = score_movies_rows(rows)
    assert s["adj_edge_jaccard"] == pytest.approx(1.0) and s["division_jaccard"] == pytest.approx(1.0)
