# Cell tracking in unseen embryos

Embryo-disjoint evaluation and division-gated linking for light-sheet microscopy.

Author: Hoang Nhut Huynh

Code for cell tracking on embryos that were not seen during training, developed on the
Kaggle benchmark *Cell Tracking During Development* of the Chan Zuckerberg Biohub
(zebrafish, light-sheet, 3-D + time) and checked on two Cell Tracking Challenge datasets
(Fluo-N3DL-DRO, Fluo-N3DH-CE).

The repository contains:

- **Embryo-disjoint evaluation protocol.** Folds train on one embryo and evaluate on the
  other, in both directions, with validation always cut from the training embryo. The
  protocol includes several training runs per learned baseline, a size-matched control
  for annotation count, and a cluster bootstrap that resamples overlapping movies
  together.
- **Two-branch 3-D detector.** A shared per-frame U-Net trunk feeds two branches. The
  localization head reads frame *t* only. The division branch reads the features of
  *t*−1, *t* and *t*+1.
- **Geometric post-processing.** Intensity mean-shift re-centering restores sub-voxel
  position. Duplicate peaks are merged within a per-movie radius
  *r* = α · median same-frame nearest-neighbor distance.
- **Division-gated Hungarian linking.** A track may split only where the division
  probability of the mother exceeds a gate tuned on validation.
- **Operating point.** One absolute detection threshold, tuned on the validation movies
  of the training embryo, is the default. A per-movie count model that sets the threshold
  from predicted cell counts is kept as an alternative; it fails with 19 training movies.
- **Baselines.** B0 is the classical difference-of-Gaussians + Hungarian pipeline. B1 is
  the benchmark's reference tracker, retrained per fold. DoG re-centered applies the same
  re-centering and gated linking to classical detections. Trackastra (pretrained `ctc`
  model) can replace the gated linker on the same nodes (`scripts/run_trackastra.py`).

Figure-generation scripts for the manuscript are not part of this repository.

## Installation

Python 3.11–3.13 and git are required. PyTorch with CUDA is needed for the detector and
for B1. All experiments ran on a single 8 GB consumer GPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Two dependencies install from GitHub. The first is `tracksdata`. The second is
`tracking-cellmot`, the official competition metric, which this code wraps rather than
reimplements.

## Data

1. Download the Kaggle dataset *Cell Tracking During Development* (the folder with
   `train/` and `test/`) and point the code to it:

   ```powershell
   $env:DIVOT_DATA_DIR = "<path>\biohub-cell-tracking-during-development"
   python scripts\check_setup.py       # reads shape, scale and ground truth of one movie
   pytest -q                           # unit tests on synthetic graphs, no data needed
   ```

2. Optional: for the Cell Tracking Challenge experiments, place `Fluo-N3DL-DRO.zip` and
   `Fluo-N3DH-CE.zip` in the parent folder of this repository and install
   `pip install tifffile imagecodecs`.

## Splits

The frozen splits are included:

| Folder | Contents |
|---|---|
| `splits/` | fold 0 = 44b6 → 6bba, fold 1 = 6bba → 44b6, fold 2 = random split; `crop_overlap.json` lists the overlapping 44b6 crops |
| `splits_sm/` | split 3, the size-matched control: 19 movies of 6bba with as many annotated nodes as the fold-0 training set, evaluated on the 44b6 movies |

To regenerate them:

```powershell
python scripts\make_splits.py
python scripts\crop_overlap.py
python scripts\make_size_matched_split.py
```

## Running the pipeline

All outputs go to `cache/`, `runs/` and `results/` inside the repository. Every
PowerShell driver skips steps whose outputs already exist, and an interrupted training
resumes.

```powershell
# 0) Downsampled cache, factor (1,4,4) -> 1.625 um isotropic voxels (once)
python scripts\prepare_cache.py --workers 4

# 1) Baselines
python scripts\run_b0_classical.py --fold 0 1 2 --workers 4
git clone https://github.com/royerlab/kaggle-cell-tracking-competition ..\third_party\kaggle-cell-tracking-competition
python scripts\run_b1_host.py --repo ..\third_party\kaggle-cell-tracking-competition --fold 0 1 --epochs 3

# 2) Two-branch detector, three seeds per fold
python scripts\train_detector.py --fold 0 --seed 0 --context 1 --arch twobranch --out runs\g2_2b
python scripts\train_detector.py --fold 0 --seed 1 --context 1 --arch twobranch --out runs\g2_2b_s1
python scripts\train_detector.py --fold 0 --seed 2 --context 1 --arch twobranch --out runs\g2_2b_s2
#    (repeat with --fold 1)

# 3) Detections of each single checkpoint and of the three-seed ensemble
#    (copy runs\g2_2b[_s<k>]\fold_<f>\{best.pt,config.json} to runs\g2_2b_1ck[_s<k>]\fold_<f> first;
#     --count-mode permovie also stores the count-model inputs, the absolute threshold is chosen in step 4)
python scripts\eval_detector.py --fold 0 --count-mode permovie --run runs\g2_2b_1ck\fold_0
python scripts\eval_detector.py --fold 0 --count-mode permovie --run runs\g2_2b_1ck_ens\fold_0 `
    --div-ckpt none --ensemble runs\g2_2b_1ck\fold_0 runs\g2_2b_1ck_s1\fold_0 runs\g2_2b_1ck_s2\fold_0

# 4) Re-centering + relative merge + division-gated linking, absolute threshold (default)
python scripts\eval_hybrid.py --fold 0 --nodes g2 --run runs\g2_2b_1ck_ens\fold_0 --node-run runs\g2_2b_1ck_ens\fold_0 `
    --refine --merge-mode relative --count-source abs --out results\hybrid_2b_1ck_ens_abs
#    count-model operating point instead: drop --count-source abs and use --out results\hybrid_2b_1ck_ens_rel
#    all seeds, folds 0-3 and the statistics in one go:  scripts\run_abs_switch.ps1
#    DoG re-centered baseline (division probabilities from the 3-frame detector runs\g2_det):
python scripts\train_detector.py --fold 0 --seed 0      # 3-frame single-task U-Net -> runs\g2_det (also used in the ablations)
python scripts\refine_candidates.py --fold 0 1
python scripts\eval_hybrid.py --fold 0 --cand-dir cache\b0_candidates_refined --out results\hybrid_refined_s

# 5) Tables and paired statistics
python scripts\collect_results.py      # -> results\RESULTS.md
python scripts\collect_seeds.py        # -> results\SEEDS.md
python scripts\significance.py --method hybrid_2b_1ck_ens_abs --baselines b1_host b0_classical hybrid_refined_s hybrid_2b_1ck_abs
python scripts\significance_cluster.py --method hybrid_2b_1ck_ens_abs --baselines b1_host b0_classical hybrid_refined_s hybrid_2b_1ck_abs
#    overlap-aware cluster bootstrap (fold 1). One overlap group holds 23 of the 71 fold-1 movies,
#    so its percentile intervals are skewed; report them next to the movie-level ones.

# 6) Trackastra as linker on the same nodes (Trackastra needs its own environment)
python scripts\run_trackastra.py export --fold 0 --radius-frac 0.4 --tag _r04
<trackastra-env>\python.exe scripts\run_trackastra.py track --fold 0 --tag _r04
python scripts\run_trackastra.py eval --fold 0 --radius-frac 0.4 --tag _r04
python scripts\significance.py --method hybrid_2b_1ck_ens_abs --baselines trackastra_r04_greedy trackastra_r04_greedy_nodiv
#    add --max-movies 10 for a radius scan; the paper uses 0.4 on fold 0 and 1.5 on fold 1
```

### Drivers

| Script | What it runs |
|---|---|
| `scripts\run_seeds.ps1 -TwoBranch` | Detector training and hybrid evaluation for several seeds |
| `scripts\run_abs_switch.ps1` | Absolute-threshold evaluation of every seed and ensemble on folds 0–3 and the CTC data, then all paired and cluster statistics |
| `scripts\run_ensemble.ps1` | Seed ensembles, single-checkpoint variants and the inference benchmark (`BENCHMARK_fold<k>.md`) |
| `scripts\run_protocol_checks.ps1` | Crop overlap and cluster bootstrap, B1 replicates on folds 0–2, the random split, and the size-matched control (`-B1Epochs 9`); writes `results\PROTOCOL_CHECKS.md` |
| `scripts\run_ctc.ps1 -Dataset DRO\|CE\|CE4` | The same pipeline on the Cell Tracking Challenge data, in a separate work folder `..\ctc_work\<Dataset>`. `CE4` is the 4× in-plane resolution control, analyzed with `scripts\compare_resolution.py` (count model) and `scripts\ctc_abs_stats.py` (absolute threshold) |

Run each `.ps1` with `powershell -ExecutionPolicy Bypass -File <script>`.

### Exploratory components

These components are not part of the final pipeline but are kept for reproducibility of
the ablations:

| Component | Files |
|---|---|
| Unbalanced optimal-transport linker with Sinkhorn iterations | `src/divot/ot/`, `scripts/eval_linker.py`, `scripts/train_linker.py`, `scripts/extract_features.py`, `scripts/synthetic_go_nogo.py` |
| Pseudo-label self-training | `scripts/make_pseudo_labels.py`, `src/divot/detect/pseudo.py` |
| Node-set diagnostics | `scripts/diagnose_nodes.py`, `scripts/refine_candidates.py` |

## Evaluation metric

`scripts\eval_local.py --pred-dir <geff predictions> --gt-dir $env:DIVOT_DATA_DIR\train`
scores predictions with the official metric, S = J_adj + 0.1 · J_div, with a 7 µm
matching radius and micro-averaging over movies.

## Layout

```
src/divot/
  data/        dataset listing, zarr metadata, GEFF IO, voxel <-> um coordinates
  detect/      two-branch U-Net, masked focal loss, targets, inference, count model;
               refine.py: mean-shift re-centering and relative-radius merge
  baselines/   difference-of-Gaussians detection and Hungarian linking with the optional division gate
  hybrid.py    transfer of division probabilities to the linked nodes
  metrics/     wrapper of the official competition metric
  stats.py     paired movie bootstrap (cluster bootstrap and Holm correction in scripts/significance_cluster.py)
  splits.py    embryo-disjoint folds
  ot/          exploratory optimal-transport linker
scripts/       training, evaluation, baselines, statistics, CTC import and drivers
tests/         pytest unit tests on synthetic data
splits/, splits_sm/   frozen folds
```

## Citation

If you use this code, please cite the accompanying manuscript (in preparation; the
reference will be added on publication).
