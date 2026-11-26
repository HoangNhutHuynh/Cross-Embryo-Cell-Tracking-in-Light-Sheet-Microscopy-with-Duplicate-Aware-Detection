# Author: Hoang Nhut Huynh
"""G3 OT core: Sinkhorn (vs POT), sparse == dense, rounding constraints, mass-splitting."""

import math

import numpy as np
import pytest
import torch

from divot.ot.linker import OTParams, link_pair, track_ot
from divot.ot.rounding import round_plan
from divot.ot.sinkhorn import sinkhorn_log, sinkhorn_log_sparse
from divot.ot.synthetic import score_tracking, simulate


def _problem(n=7, m=9, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 1, (n, 2)), rng.uniform(0, 1, (m, 2))
    M = ((x[:, None] - y[None]) ** 2).sum(-1)
    return M, rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, m)


def test_sinkhorn_matches_pot():
    ot = pytest.importorskip("ot")
    M, a, b = _problem()
    ab, bb = a / a.sum(), b / b.sum()
    ref = ot.sinkhorn(ab, bb, M, 0.05, numItermax=10000, stopThr=1e-12)
    P = sinkhorn_log(torch.tensor(M), torch.tensor(ab), torch.tensor(bb), 0.05, n_iter=10000, tol=1e-13)
    np.testing.assert_allclose(P.numpy(), ref, atol=1e-10)
    for reg_m in (0.5, 5.0):
        ref = ot.unbalanced.sinkhorn_unbalanced(a, b, M, 0.05, reg_m, reg_type="entropy", numItermax=20000,
                                                stopThr=1e-13)
        P = sinkhorn_log(torch.tensor(M), torch.tensor(a), torch.tensor(b), 0.05, reg_m, reg_m, n_iter=20000, tol=1e-14)
        np.testing.assert_allclose(P.numpy(), ref, atol=1e-10)


def test_sparse_equals_dense_with_gate():
    M, a, b = _problem(12, 10, seed=1)
    C = torch.tensor(M)
    C[C > 0.3] = math.inf
    dense = sinkhorn_log(C, torch.tensor(a), torch.tensor(b), 0.05, 2.0, 2.0, n_iter=500, tol=0)
    r, c = torch.nonzero(torch.isfinite(C), as_tuple=True)
    vals = sinkhorn_log_sparse(r, c, C[r, c], torch.tensor(a), torch.tensor(b), 0.05, 2.0, 2.0, n_iter=500, tol=0)
    np.testing.assert_allclose(vals.numpy(), dense[r, c].numpy(), atol=1e-12)
    assert torch.all(dense[~torch.isfinite(C)] == 0)


def test_empty_rows_do_not_produce_nan():
    C = torch.tensor([[0.1, math.inf], [math.inf, math.inf]], dtype=torch.float64)  # row 1 has no candidate
    P = sinkhorn_log(C, torch.ones(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64), 0.05, 1.0, 1.0)
    assert torch.isfinite(P).all() and P[1].sum() == 0


def test_sparse_sinkhorn_is_differentiable():
    M, a, b = _problem(5, 5, seed=2)
    C = torch.tensor(M, requires_grad=True)
    r, c = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
    vals = sinkhorn_log_sparse(r.ravel(), c.ravel(), C.ravel(), torch.tensor(a), torch.tensor(b), 0.1, 1.0, 1.0,
                               n_iter=50, tol=0)
    (vals * torch.arange(25.0, dtype=torch.float64)).sum().backward()
    assert C.grad is not None and torch.isfinite(C.grad).all() and C.grad.abs().sum() > 0


def test_round_plan_constraints():
    rng = np.random.default_rng(0)
    P = rng.uniform(0, 1, (6, 8))
    can = np.array([1, 0, 1, 0, 0, 0], bool)
    pairs = round_plan(P, can, p_min=0.2, p_min_div=0.3)
    parents = [j for _, j in pairs]
    assert len(parents) == len(set(parents))                       # ≤ 1 parent per target
    kids = np.bincount([i for i, _ in pairs], minlength=6)
    assert np.all(kids[~can] <= 1) and np.all(kids <= 2)           # ≤ 2 only where allowed
    assert all(P[i, j] >= 0.2 for i, j in pairs)


def test_mass_splitting_makes_the_division():
    parent = np.array([[0.0, 0.0, 0.0]])
    daughters = np.array([[0.0, 3.0, 0.0], [0.0, -3.0, 0.0]])
    p_div = np.array([0.9])
    assert sorted(link_pair(parent, np.zeros((1, 3)), p_div, daughters, OTParams(split=True))) == [(0, 0), (0, 1)]
    # the mechanism: a parent carrying mass 1+p sends more mass to EACH daughter than a mass-1 parent
    C = torch.tensor(((parent[:, None] - daughters[None]) ** 2).sum(-1) / 25.0)
    b = torch.ones(2, dtype=torch.float64)
    P_split = sinkhorn_log(C, torch.tensor([1.9], dtype=torch.float64), b, 0.05, 10.0, 10.0)
    P_plain = sinkhorn_log(C, torch.tensor([1.0], dtype=torch.float64), b, 0.05, 10.0, 10.0)
    assert torch.all(P_split > P_plain + 0.2)


def test_track_ot_on_clean_synthetic_movie():
    mv = simulate(n0=60, T=10, speed=2.0, div_rate=0.03, seed=3)
    cands = [(f, np.ones(len(f)), p) for f, p in zip(mv.frames, mv.div_prob, strict=True)]
    nodes, edges = track_ot(cands, -1, (1.0, 1.0, 1.0), OTParams())
    s = score_tracking(mv, nodes, edges)
    assert s["edge_F1"] > 0.97, s


def test_transfer_division_nearest_within_radius():
    from divot.hybrid import transfer_division

    b_t = np.array([0, 0, 1])
    b = np.array([[0.0, 0, 0], [0, 50, 0], [0, 0, 0]])
    g_t = np.array([0, 0, 1])
    g = np.array([[0.0, 1, 0], [0, 30, 0], [0, 10, 0]])
    p = transfer_division(b_t, b, g_t, g, np.array([0.9, 0.8, 0.7]), (1, 1, 1), radius_um=4.0)
    np.testing.assert_allclose(p, [0.9, 0.0, 0.0])   # 1 µm → copied; 20 µm and 10 µm → too far
