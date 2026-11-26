# Author: Hoang Nhut Huynh
"""Transport plan → hard lineage edges.

One assignment problem per frame pair (Hungarian on −log P):
  rows    = one slot per source cell, plus a SECOND slot for cells allowed to divide
  columns = target cells, plus one 'no-child' column per row
Constraints this guarantees: every target has ≤ 1 parent; every source has ≤ 1
child, or ≤ 2 if ``can_divide``. A first child needs plan mass ≥ p_min, a second
child ≥ p_min_div (each slot's 'no-child' column costs −log of its own minimum), so a
division must be supported by the plan itself — which mass-splitting makes possible.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e9


def round_plan(P: np.ndarray, can_divide: np.ndarray | None = None, p_min: float = 0.2,
               p_min_div: float = 0.3) -> list[tuple[int, int]]:
    P = np.asarray(P, dtype=np.float64)
    n, m = P.shape
    if n == 0 or m == 0:
        return []
    with np.errstate(divide="ignore"):
        cost = -np.log(P)
    first = np.where(P < p_min, _BIG, cost)
    rows_src, blocks, none_cost = np.arange(n), [first], [np.full(n, -np.log(p_min))]
    if can_divide is not None and np.any(can_divide):
        second = np.flatnonzero(can_divide)
        blocks.append(np.where(P[second] < p_min_div, _BIG, cost[second]))
        rows_src = np.concatenate([rows_src, second])
        none_cost.append(np.full(len(second), -np.log(p_min_div)))
    cost = np.vstack(blocks)
    r = len(rows_src)
    none_col = np.full((r, r), _BIG)
    np.fill_diagonal(none_col, np.concatenate(none_cost))
    rr, cc = linear_sum_assignment(np.hstack([cost, none_col]))
    keep = (cc < m) & (np.hstack([cost, none_col])[rr, cc] < _BIG)
    return sorted({(int(rows_src[i]), int(j)) for i, j in zip(rr[keep], cc[keep], strict=True)})
