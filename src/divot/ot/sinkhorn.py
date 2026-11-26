# Author: Hoang Nhut Huynh
"""Log-domain Sinkhorn for balanced and KL-unbalanced entropic OT.

Solves  min_P <C,P> + eps·KL(P | 1) + tau_a·KL(P1 | a) + tau_b·KL(Pᵀ1 | b)
(tau = inf → hard marginal = balanced OT), Chizat et al. 2018, with the scaling
updates in log space so that small eps and infinite (gated) costs are safe:

    log u = fa · (log a − LSE_j(−C_ij/eps + log v_j)),   fa = tau_a / (tau_a + eps)
    log v = fb · (log b − LSE_i(−C_ij/eps + log u_i)),   fb = tau_b / (tau_b + eps)
    P_ij  = exp(log u_i − C_ij/eps + log v_j)

Pure torch, so gradients flow through the unrolled iterations (G3d). Gated pairs
are passed as C = +inf and contribute exactly zero mass. Matches POT's
``sinkhorn`` / ``sinkhorn_unbalanced(reg_type="entropy")`` (see tests).
"""

from __future__ import annotations

import math

import torch

_NEG = -1e4  # stand-in for log(0) of an empty row/column (keeps the iterations NaN-free)


def _lse(x: torch.Tensor, dim: int) -> torch.Tensor:
    out = torch.logsumexp(x, dim=dim)
    return torch.where(torch.isfinite(out), out, torch.full_like(out, _NEG))


def sinkhorn_log(C: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float,
                 tau_a: float = math.inf, tau_b: float = math.inf,
                 n_iter: int = 200, tol: float = 1e-6) -> torch.Tensor:
    """Transport plan P (n, m). ``C`` may contain +inf for forbidden pairs."""
    n, m = C.shape
    if n == 0 or m == 0:
        return C.new_zeros((n, m))
    fa = 1.0 if math.isinf(tau_a) else tau_a / (tau_a + eps)
    fb = 1.0 if math.isinf(tau_b) else tau_b / (tau_b + eps)
    logK = -C / eps                                   # -inf where gated
    log_a, log_b = torch.log(a), torch.log(b)
    log_u = torch.zeros(n, dtype=C.dtype, device=C.device)
    log_v = torch.zeros(m, dtype=C.dtype, device=C.device)
    for _ in range(n_iter):
        prev = log_u
        log_u = fa * (log_a - _lse(logK + log_v[None, :], 1))
        log_v = fb * (log_b - _lse(logK + log_u[:, None], 0))
        if tol and torch.max(torch.abs(log_u - prev)) < tol:
            break
    return torch.exp(log_u[:, None] + logK + log_v[None, :])


def _seg_lse(x: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    """log-sum-exp of x grouped by segment id (empty segments → _NEG)."""
    with torch.no_grad():  # stabiliser only: lse = m + log Σ exp(x − m) has the same gradient for any m
        mx = torch.full((n,), -torch.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, seg, x, "amax")
    mx_safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    s = torch.zeros(n, dtype=x.dtype, device=x.device).index_add_(0, seg, torch.exp(x - mx_safe[seg]))
    ok = s > 0
    out = mx_safe + torch.log(torch.where(ok, s, torch.ones_like(s)))  # no log(0) → no NaN in backward
    return torch.where(ok, out, torch.full_like(out, _NEG))


def sinkhorn_log_sparse(rows: torch.Tensor, cols: torch.Tensor, C: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                        eps: float, tau_a: float = math.inf, tau_b: float = math.inf,
                        n_iter: int = 200, tol: float = 1e-6) -> torch.Tensor:
    """Same problem as ``sinkhorn_log`` restricted to the listed (row, col) pairs —
    every other pair is +inf (gated). Cost O(#pairs) per iteration instead of O(n·m):
    with a distance gate each cell has only ~10 candidates, ~20× fewer than dense.
    Returns the plan value of each listed pair."""
    n, m = len(a), len(b)
    if len(rows) == 0:
        return C.new_zeros(0)
    fa = 1.0 if math.isinf(tau_a) else tau_a / (tau_a + eps)
    fb = 1.0 if math.isinf(tau_b) else tau_b / (tau_b + eps)
    logK = -C / eps
    log_a, log_b = torch.log(a), torch.log(b)
    log_u = torch.zeros(n, dtype=C.dtype, device=C.device)
    log_v = torch.zeros(m, dtype=C.dtype, device=C.device)
    for _ in range(n_iter):
        prev = log_u
        log_u = fa * (log_a - _seg_lse(logK + log_v[cols], rows, n))
        log_v = fb * (log_b - _seg_lse(logK + log_u[rows], cols, m))
        if tol and torch.max(torch.abs(log_u - prev)) < tol:
            break
    return torch.exp(log_u[rows] + logK + log_v[cols])
