# Author: Hoang Nhut Huynh
"""G3 — DivOT linking: entropic (unbalanced) optimal transport between frames.

  sinkhorn  log-domain Sinkhorn, balanced or KL-unbalanced, differentiable (torch)
  rounding  transport plan → hard edges (≤1 parent, ≤1 child or ≤2 for dividing cells)
  linker    frame-by-frame DivOT tracker: motion-predicted cost + mass-splitting
"""
