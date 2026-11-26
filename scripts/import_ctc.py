#!/usr/bin/env python
# Author: Hoang Nhut Huynh
"""Convert a Cell Tracking Challenge 3-D training zip into the Biohub/Kaggle layout,
so every divot script runs on it unchanged (point DIVOT_DATA_DIR at --out).

    <out>/train/<prefix><seq>_<tile>.zarr   OME-Zarr (T, Z, Y, X), native voxels, scale in attrs
    <out>/train/<prefix><seq>_<tile>.geff   GT lineage from the TRA markers + man_track.txt

Each CTC sequence (01, 02) is a different specimen and becomes one "embryo", so
make_splits.py builds the same specimen-disjoint folds as on Biohub (01->02, 02->01).
Sequences are cut into square XY tiles (and optionally time chunks) to obtain several
movies per specimen for the bootstrap over movies.

GT nodes = centroids of the TRA marker labels in every annotated frame; edges = same
label at t -> t+1, plus parent end -> daughter start (divisions). Tracks leaving a tile
or chunk are cut, as in the Biohub crops.

Distances: every divot threshold is in µm (7 µm match, 3 µm re-centring, ...). For a
dataset whose cells are much smaller than in Biohub, --target-nn rescales the voxel size
by one global factor k so the median same-frame GT nearest-neighbour distance equals the
target; k is printed and stored in the zarr attrs ("divot_um_factor").

--dense: GT annotates every cell, so estimated_number_of_nodes = GT node count. Without
it (sparse GT) no estimate is written and the metric falls back to the plain edge
Jaccard (see divot.evaluation.eval_graph).

Usage:
    python scripts/import_ctc.py --zip "..\\Fluo-N3DL-DRO.zip" --out ..\\ctc\\DRO --prefix dro --tile 256 --z-range 8:120
    python scripts/import_ctc.py --zip "..\\Fluo-N3DH-CE.zip"  --out ..\\ctc\\CE  --prefix ce --tile 712 --pad --chunk 20 --dense --target-nn 9
Needs: tifffile, imagecodecs (LZW-compressed CTC TIFFs).
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# voxel size (Z, Y, X) in µm, from the CTC dataset descriptions
CTC_SCALE = {
    "Fluo-N3DL-DRO": (2.03, 0.406, 0.406),
    "Fluo-N3DH-CE": (1.0, 0.09, 0.09),
    "Fluo-N3DL-TRIC": (1.0, 0.38, 0.38),
}


def read_tif(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    import tifffile

    return tifffile.imread(io.BytesIO(zf.read(name)))


def read_lineage(zf, root, seq):
    """man_track.txt rows (label, begin, end, parent) and the annotated frame list."""
    a = np.loadtxt(zf.open(f"{root}/{seq}_GT/TRA/man_track.txt"), dtype=int).reshape(-1, 4)
    frames = sorted(int(m.group(1)) for n in zf.namelist()
                    if (m := re.search(rf"{seq}_GT/TRA/man_track(\d+)\.tif$", n)))
    return a, frames


def marker_centroids(zf, root, seq, frames, z0):
    """{t: (labels, zyx)} centroids of every TRA marker, z shifted by the crop origin."""
    out = {}
    for t in frames:
        m = read_tif(zf, f"{root}/{seq}_GT/TRA/man_track{t:03d}.tif")
        labs = np.unique(m)
        labs = labs[labs > 0]
        zyx = np.array(ndi.center_of_mass(np.ones_like(m), m, labs), float).reshape(-1, 3)
        zyx[:, 0] -= z0
        out[t] = (labs.astype(int), zyx)
    return out


def lineage_edges(cents, lineage, frames):
    """Global node table (t, z, y, x, label) and edge list (src_row, dst_row)."""
    rows, index = [], {}
    for t in frames:
        for lab, p in zip(*cents[t], strict=True):
            index[(t, int(lab))] = len(rows)
            rows.append((t, *p))
    edges = [(index[(t, lab)], index[(t + 1, lab)]) for (t, lab) in index if (t + 1, lab) in index]
    for lab, beg, _, par in lineage:                       # parent's last frame -> daughter's first
        if par > 0:
            pend = int(lineage[lineage[:, 0] == par, 2][0])
            if beg == pend + 1 and (pend, par) in index and (beg, lab) in index:
                edges.append((index[(pend, par)], index[(beg, lab)]))
    return np.array(rows, float).reshape(-1, 4), np.array(edges, int).reshape(-1, 2)


def nn_dists_um(nodes, scale):
    """Same-frame nearest-neighbour distances (µm) of one sequence."""
    d = [np.zeros(0)]
    for t in np.unique(nodes[:, 0]):
        p = nodes[nodes[:, 0] == t, 1:] * scale
        if len(p) > 1:
            d.append(cKDTree(p).query(p, k=2)[0][:, 1])
    return np.concatenate(d)


def tiles(shape_yx, tile, pad):
    """Square XY tiles (y0, x0) centred in the frame; with pad, one tile covering the padded frame."""
    if pad:
        return [(0, 0)]
    ny, nx = shape_yx[0] // tile, shape_yx[1] // tile
    oy, ox = (shape_yx[0] - ny * tile) // 2, (shape_yx[1] - nx * tile) // 2
    return [(oy + i * tile, ox + j * tile) for i in range(ny) for j in range(nx)]


def create_movie(out_dir, name, shape, dtype, nodes, edges, scale, dense, attrs_extra):
    """Empty OME-Zarr (filled frame by frame) + GT geff. nodes (t, z, y, x) in this movie's voxels."""
    import zarr
    from geff import GeffMetadata

    from divot.graph_io import build_graph, save_geff

    zpath = out_dir / f"{name}.zarr"
    if zpath.exists():
        shutil.rmtree(zpath)
    g = zarr.open_group(zpath, mode="w")
    arr = g.create_array("0", shape=shape, chunks=(1, *shape[1:]), dtype=dtype)
    g.attrs["multiscales"] = [{
        "version": "0.5", "name": "0",
        "axes": [{"name": "T", "type": "time"}] + [{"name": a, "type": "space", "unit": "micrometer"} for a in "ZYX"],
        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, *scale]}]}],
    }]
    g.attrs.update(attrs_extra)

    gpath = save_geff(build_graph(nodes, edges), out_dir / f"{name}.geff")
    meta = GeffMetadata.read(gpath)
    meta.extra = {"estimated_number_of_nodes": float(len(nodes))} if dense else {}
    meta.write(gpath)
    return arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True, help="dataset root; movies go to <out>/train")
    ap.add_argument("--prefix", required=True, help="embryo prefix, e.g. dro -> dro01_*, dro02_*")
    ap.add_argument("--seqs", nargs="+", default=["01", "02"])
    ap.add_argument("--tile", type=int, default=256, help="square XY tile side (native voxels)")
    ap.add_argument("--pad", action="store_true", help="zero-pad the frame to ONE square tile (side rounded up to --multiple)")
    ap.add_argument("--multiple", type=int, default=32,
                    help="tile side and z extent must be multiples of this: ds_xy x 8 (U-Net stride); 32 for ds 4, 64 for ds 8")
    ap.add_argument("--z-range", default=None, help="z crop 'a:b' (native slices)")
    ap.add_argument("--chunk", type=int, default=0, help="frames per movie (0 = whole sequence)")
    ap.add_argument("--dense", action="store_true", help="GT annotates every cell")
    ap.add_argument("--target-nn", type=float, default=None, help="rescale µm so median GT NN = this")
    ap.add_argument("--min-nodes", type=int, default=20, help="drop movies with fewer GT nodes")
    args = ap.parse_args()
    if not args.pad and args.tile % args.multiple:
        raise SystemExit(f"--tile {args.tile} is not a multiple of --multiple {args.multiple}")

    zf = zipfile.ZipFile(args.zip)
    root = zf.namelist()[0].split("/")[0]
    scale = np.array(CTC_SCALE[root], float)
    z0, z1 = (int(v) for v in args.z_range.split(":")) if args.z_range else (0, None)
    out_dir = Path(args.out) / "train"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seq = {}
    for seq in args.seqs:                                  # pass 1: GT only (markers are small)
        lineage, frames = read_lineage(zf, root, seq)
        cents = marker_centroids(zf, root, seq, frames, z0)
        per_seq[seq] = (frames, *lineage_edges(cents, lineage, frames))
        n, e = per_seq[seq][1], per_seq[seq][2]
        n_div = int((np.bincount(e[:, 0], minlength=len(n)) == 2).sum()) if len(e) else 0
        print(f"{root}/{seq}: {len(frames)} annotated frames, {len(n)} nodes, {len(e)} edges, {n_div} divisions")

    k = 1.0
    if args.target_nn:
        nn = float(np.median(np.concatenate([nn_dists_um(v[1], scale) for v in per_seq.values()])))
        k = args.target_nn / nn
        print(f"median GT NN {nn:.2f} µm -> um factor k = {k:.3f}")
    scale_out = tuple(float(s) for s in scale * k)

    for seq, (frames, nodes, edges) in per_seq.items():
        img0 = read_tif(zf, f"{root}/{seq}/t{frames[0]:03d}.tif")[z0:z1]
        # sequences may have fewer slices than the crop (CE 02: 31): zero-pad z at the end to the crop
        # extent, or up to a multiple of 8 (ds_z = 1, U-Net stride 8)
        nz = (z1 - z0) if z1 else -(-img0.shape[0] // 8) * 8
        if nz % 8:
            raise SystemExit(f"--z-range extent {nz} is not a multiple of 8")
        pz = nz - img0.shape[0]
        if args.pad:
            side = -(-max(args.tile, *img0.shape[1:]) // args.multiple) * args.multiple
            py, px = (side - img0.shape[1]) // 2, (side - img0.shape[2]) // 2
            nodes = nodes + [0, 0, py, px]
            shape_yx = (side, side)
        else:
            py = px = 0
            shape_yx = img0.shape[1:]
        tile = shape_yx[0] if args.pad else args.tile
        chunk = args.chunk or len(frames)
        movies = {}                                        # name -> (t range, y0, x0)
        for c0 in range(0, len(frames) - 1, chunk):
            fr = frames[c0:c0 + chunk]
            if len(fr) < 2:
                continue
            for y0, x0 in tiles(shape_yx, tile, args.pad):
                tag = f"y{y0}x{x0}" + (f"t{fr[0]:03d}" if args.chunk else "")
                movies[f"{args.prefix}{seq}_{tag}"] = (fr, y0, x0)

        # GT per movie (nodes outside the z crop are dropped)
        keep, arrs = {}, {}
        for name, (fr, y0, x0) in movies.items():
            inside = (np.isin(nodes[:, 0], fr) & (nodes[:, 1] >= 0) & (nodes[:, 1] < nz)
                      & (nodes[:, 2] >= y0) & (nodes[:, 2] < y0 + tile)
                      & (nodes[:, 3] >= x0) & (nodes[:, 3] < x0 + tile))
            if inside.sum() < args.min_nodes:
                continue
            rows = np.flatnonzero(inside)
            remap = -np.ones(len(nodes), int)
            remap[rows] = np.arange(len(rows))
            e = remap[edges[(remap[edges[:, 0]] >= 0) & (remap[edges[:, 1]] >= 0)]]
            nd = nodes[rows] - [fr[0], 0, y0, x0]
            keep[name] = movies[name]
            arrs[name] = create_movie(out_dir, name, (len(fr), nz, tile, tile), img0.dtype, nd, e, scale_out,
                                      args.dense, {"divot_um_factor": k, "ctc_source": f"{root}/{seq}"})
            print(f"  {name}: T={len(fr)} GT nodes={len(nd)} edges={len(e)}")
        print(f"{seq}: {len(keep)}/{len(movies)} movies kept (>= {args.min_nodes} GT nodes)")

        # images: stream frame by frame (one full frame in memory), slice into every kept movie
        for t in sorted({t for fr, _, _ in keep.values() for t in fr}):
            img = read_tif(zf, f"{root}/{seq}/t{t:03d}.tif")[z0:z1]
            if pz:
                img = np.pad(img, ((0, pz), (0, 0), (0, 0)))
            if args.pad:
                img = np.pad(img, ((0, 0), (py, shape_yx[0] - img.shape[1] - py),
                                   (px, shape_yx[1] - img.shape[2] - px)))
            for name, (fr, y0, x0) in keep.items():
                if t in fr:
                    arrs[name][fr.index(t)] = img[:, y0:y0 + tile, x0:x0 + tile]
    (Path(args.out) / "IMPORT_OK").write_text("done\n")      # run_ctc.ps1 re-imports until this exists
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
