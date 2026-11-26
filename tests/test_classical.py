# Author: Hoang Nhut Huynh
"""B0 classical tracker on synthetic volumes with known lineage."""

import numpy as np

from divot.baselines.classical import DetectParams, LinkParams, frame_candidates, link_frames, track_from_candidates
from divot.graph_io import build_graph
from divot.metrics.official import evaluate_pair

SCALE = (1.625, 0.40625, 0.40625)
SHAPE = (24, 128, 128)


def _blob_volume(centres_vox, shape=SHAPE, radius_um=2.5):
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    vol = np.zeros(shape, np.float32)
    for z, y, x in centres_vox:
        d2 = ((zz - z) * SCALE[0]) ** 2 + ((yy - y) * SCALE[1]) ** 2 + ((xx - x) * SCALE[2]) ** 2
        vol += np.exp(-d2 / (2 * radius_um**2))
    return vol + np.random.default_rng(0).normal(0, 0.01, shape).astype(np.float32)


def test_detects_isolated_blobs():
    centres = [(8, 30, 30), (12, 90, 40), (16, 60, 100)]
    coords, vals = frame_candidates(_blob_volume(centres), SCALE, DetectParams())
    strong = coords[vals > 0.05]
    assert len(strong) == 3
    for c in centres:
        d_um = np.min(np.linalg.norm((strong - np.array(c)) * SCALE, axis=1))
        assert d_um < 1.5


def test_link_gate_and_division():
    prev = np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 50.0]])
    curr = np.array([[0.0, 3.0, 0.0], [0.0, -4.0, 0.0], [50.0, 70.0, 50.0]])  # div at 0; 2nd cell jumps 20 µm
    pairs = set(link_frames(prev, curr, LinkParams()))
    assert (0, 0) in pairs and (0, 1) in pairs       # division recovered
    assert all(i != 1 for i, _ in pairs)             # 20 µm jump gated out (no motion prior in B0)
    assert set(link_frames(prev, curr, LinkParams(divisions=False))) == {(0, 0)}


def test_end_to_end_division_scores_perfect():
    """Track a dividing cell through 4 frames; official metric must give 1 + 0.1."""
    traj = [[(12, 64, 64)], [(12, 64, 66)], [(12, 52, 68), (12, 78, 68)], [(12, 50, 70), (12, 80, 70)]]
    cands = [frame_candidates(_blob_volume(c), SCALE, DetectParams()) for c in traj]
    nodes, edges = track_from_candidates(cands, 0.05, SCALE, LinkParams())
    assert len(nodes) == 6 and len(edges) == 5

    gt_nodes = np.array([[t, *c] for t, cs in enumerate(traj) for c in cs], float)
    gt_edges = np.array([[0, 1], [1, 2], [1, 3], [2, 4], [3, 5]])
    res = evaluate_pair(build_graph(nodes, edges), build_graph(gt_nodes, gt_edges),
                        name="syn", scale=SCALE, n_total=6.0)
    assert res.edge_jaccard == 1.0
    assert res.row["division_tp"] == 1 and res.row["division_fp"] == 0


def test_ignore_pad_drops_pad_step_peaks():
    """CTC CE import zero-pads the frame: the DoG must not fire on the pad step, the cells must survive."""
    centres = [(12, 60, 60), (12, 60, 70)]
    vol = _blob_volume(centres, shape=(24, 120, 120)) + 0.3          # bright background, like a real frame
    padded = np.pad(vol, ((0, 0), (20, 28), (16, 24)))              # zero pad as in import_ctc --pad
    shift = np.array([0, 20, 16])
    c0, v0 = frame_candidates(padded, SCALE, DetectParams())
    c1, v1 = frame_candidates(padded, SCALE, DetectParams(ignore_pad=True))
    inside = lambda c: (c[:, 1] >= 20) & (c[:, 1] < 140) & (c[:, 2] >= 16) & (c[:, 2] < 136)  # noqa: E731
    near_step = lambda c: (np.minimum(np.abs(c[:, 1] - 20), np.abs(c[:, 1] - 139)) < 6) | \
                          (np.minimum(np.abs(c[:, 2] - 16), np.abs(c[:, 2] - 135)) < 6)       # noqa: E731
    assert (near_step(c0) & (v0 > 0.05)).any()                     # the artefact exists without the flag
    assert inside(c1).all()
    assert not (near_step(c1) & (v1 > 0.05)).any()
    strong = c1[v1 > 0.05]
    for c in centres:
        assert np.min(np.linalg.norm((strong - (np.array(c) + shift)) * SCALE, axis=1)) < 1.5
