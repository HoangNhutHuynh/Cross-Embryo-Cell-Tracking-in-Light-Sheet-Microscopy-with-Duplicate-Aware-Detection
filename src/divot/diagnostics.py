# Author: Hoang Nhut Huynh
"""Node-set diagnostics for direction A: is a node set good to LINK, not just to detect?

For each GT edge s→d whose endpoints are both matched (≤ 7 µm, optimal per frame)
to nodes a→b, after linking the node set with the B0 Hungarian linker:
  correct         a→b is a predicted edge
  src_to_other    a is linked, but to another node
  src_no_child    a has no child
  jitter          ‖(x_b − x_a) − (g_d − g_s)‖  — displacement error of the pair, µm
  loc_err         ‖x_a − g_s‖ for every matched node, µm
The paper's localisation-stability quantity is jitter (p90).
"""

from __future__ import annotations

import numpy as np

from divot.baselines.classical import LinkParams, track_from_candidates
from divot.detect.metrics import match


def link_diagnostics(t: np.ndarray, zyx: np.ndarray, gt_nodes: np.ndarray, gt_edges: np.ndarray, scale,
                     radius_um: float = 7.0) -> dict:
    scale = np.asarray(scale, float)
    T = int(max(t.max() if len(t) else 0, gt_nodes[:, 0].max())) + 1
    cands = [(zyx[t == f], np.ones(int((t == f).sum()))) for f in range(T)]
    nodes, edges = track_from_candidates(cands, -np.inf, tuple(scale), LinkParams(divisions=False))
    um, pt = nodes[:, 1:] * scale, nodes[:, 0].astype(int)
    gum, gt_t = gt_nodes[:, 1:] * scale, gt_nodes[:, 0].astype(int)
    g2p = np.full(len(gt_nodes), -1)
    for f in np.unique(gt_t):
        gi, pi = np.flatnonzero(gt_t == f), np.flatnonzero(pt == f)
        m = match(gum[gi], um[pi], radius_um)
        g2p[gi[m >= 0]] = pi[m[m >= 0]]
    child = {int(s): int(d) for s, d in edges}
    out = {"n_nodes": len(nodes), "n_frames": T, "gt_nodes": len(gt_nodes), "gt_matched": int((g2p >= 0).sum()),
           "pairs": 0, "correct": 0, "src_to_other": 0, "src_no_child": 0}
    jit = []
    for s, d in gt_edges:
        a, b = g2p[s], g2p[d]
        if a < 0 or b < 0:
            continue
        out["pairs"] += 1
        jit.append(np.linalg.norm((um[b] - um[a]) - (gum[d] - gum[s])))
        if child.get(int(a)) == b:
            out["correct"] += 1
        elif int(a) in child:
            out["src_to_other"] += 1
        else:
            out["src_no_child"] += 1
    m = g2p >= 0
    out["jitter"] = np.asarray(jit)
    out["loc_err"] = np.linalg.norm(um[g2p[m]] - gum[m], axis=1) if m.any() else np.zeros(0)
    out["nodes"], out["edges"] = nodes, edges
    return out


def summarise_diagnostics(rows: list[dict]) -> dict:
    pairs = sum(r["pairs"] for r in rows)
    jit = np.concatenate([r["jitter"] for r in rows]) if rows else np.zeros(0)
    loc = np.concatenate([r["loc_err"] for r in rows]) if rows else np.zeros(0)
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")  # noqa: E731
    return {"movies": len(rows), "nodes_per_frame": sum(r["n_nodes"] for r in rows) / max(sum(r["n_frames"] for r in rows), 1),
            "node_recall": sum(r["gt_matched"] for r in rows) / max(sum(r["gt_nodes"] for r in rows), 1),
            "pairs": pairs, "linked_correct": sum(r["correct"] for r in rows) / max(pairs, 1),
            "src_to_other": sum(r["src_to_other"] for r in rows) / max(pairs, 1),
            "src_no_child": sum(r["src_no_child"] for r in rows) / max(pairs, 1),
            "jitter_p50": q(jit, 50), "jitter_p90": q(jit, 90), "loc_err_p50": q(loc, 50), "loc_err_p90": q(loc, 90),
            "merge_radius_median": q(np.array([r.get("merge_radius_um", 0.0) for r in rows], float), 50)}
