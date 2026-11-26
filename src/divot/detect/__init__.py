# Author: Hoang Nhut Huynh
"""G2 — learned cell-centre detector (3D U-Net, sparse-GT masked CenterNet loss).

Module map:
  cache    downsampled, per-movie-normalised volumes + GT arrays on disk
  targets  heatmap / offset / division targets and the sparse-GT loss mask
  model    UNet3D with heat, offset and division heads
  losses   masked focal, offset L1, division BCE
  dataset  random (movie, frame) sampler with dihedral + intensity augmentation
  infer    whole-movie inference → peaks in full-resolution voxel coordinates
  metrics  recall@7µm, recall@K (K = T_true), division AUROC
"""
