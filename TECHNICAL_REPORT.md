# Technical report — Island 1 R4.0: direct 3D ink detection baseline

**Package:** `vesuvius-progress-2026-island1-r4`, public release on GitHub
(release v1.0.0, 2026-12-16) prepared for the December 2026 Progress Prizes.
Not yet submitted to the official prize form. **R4.1 is not reported here.**

## 1. Problem and scope

The task is to assign an ink probability to labeled 3D voxels directly from a
small CT cube, without a surface segmentation or rendered 2D image at inference.
The model input view is 96³ voxels at 2.399 µm spacing (0.230 mm); evaluation
tiles are 128³ voxels (0.307 mm), well inside the 2.5 mm cube limit. The task is
**not** OCR or legibility: the metrics score ink labels at sparse 3D points.

All experiments use PHerc1667 only. The frozen split places `PHerc0139` in a
separate holdout partition which was **never evaluated or opened**; the holdout
evaluator was not called. `PHerc. Paris. 4` was **never accessed** (publication
reservation until 2027-06-25). The split enforces a strict zero-Paris4 policy.

## 2. Data and governance

| Partition | Rows | Points | Use in R4.0 |
| :--- | ---: | ---: | :--- |
| `train_seed` (PHerc1667) | 5,081 | 776,978 | Training only |
| `train_grown` (PHerc1667) | 6,076 | 103,618,928 | Reserved for R4.1; **not used by R4.0** |
| `validation` (PHerc1667) | 1,119 | 158,385 | Internal validation only |
| `holdout_test` (PHerc0139) | not touched | not touched | Never evaluated/opened |

Training labels are seed scribbles, `grown=False`. The internal validation is
seed-only and never enters the optimizer or normalization, as asserted by the
split report. Validation has 63,249 positive and 95,136 negative labeled points.

Frozen hashes enforced by `split_guard.py`:

- split JSON SHA-256: `5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f`
- split core SHA-256: `5e055c9a1b9342a14f63fbbefd13fb5a4c96d16bd66b0e5ddbe1b19a7b3af748`
- source labels SHA-256: `098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35`
- PHerc1667-only derived labels SHA-256: `388329f10a2607f3582b36129022e09dcee4bab776401d5e5aa40d62b83bcb4c`

Public volume URL (not redistributed; recorded in `results/r4_0_config.json`):
`https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr`.

## 3. Model and training

- Architecture: native `stos` 3D residual U-Net (`net=residual`, widths
  `(16, 32, 64, 128, 160, 160)`, residual blocks `(1, 3, 4, 6, 6, 6)`, strided
  stem, spacing-conditioned FiLM normalization, field width 48, field stride 4,
  prototypes ink head, no attention, no gradient checkpointing).
- Parameters: **25,576,416** (EMA teacher state, 319 tensors; verified).
- Input: 96³ CT view + validity mask; intra-view CT standardization and physical
  spacing 2.399 µm. No global scroll mean/std is fitted, and no segmentation is
  used at inference.
- Training: PHerc1667 seed-only, 2,000 updates, batch size 4, AdamW-family
  optimizer with `lr=3e-4`, `beta2=0.99`, `weight_decay=0.04`, EMA teacher
  momentum 0.994, augmentation on, `workers=0`.
- Seeds: 13, 27, 42. R4.1 (seed + grown, pre-registered) is not complete at
  this snapshot and is not included in any number below.

R4.0 checkpoints were saved every 250 updates; the reported weights are the final
EMA teachers at update 2,000. They were exported to compact inference-only files
and verified **bitwise equal** (319/319 tensors; max abs diff 0.0) to the original
teacher state dicts; the seed-13 forward output on a deterministic synthetic
96³ input was also identical (max abs diff 0.0).

## 4. Validation protocol

- Partition: frozen PHerc1667 internal validation, seed-only.
- Evaluation: all 1,891 tiles at patch side 128 voxels = 0.307072 mm; each crop
  goes through `CroppedVolumeView` so parent reads stay strictly inside the crop;
  every labeled point in each tile is scored (158,385/158,385 finite points).
- Metrics: average precision (AP), best F0.5, F0.5 at fixed threshold 0.5, and
  the corresponding threshold. `best_f0_5` selects the threshold on the same
  validation points, so it is optimistic; `F0.5@0.5` is reported as a fixed
  operating point.
- Uncertainty: spatial block bootstrap with blocks of 1,043 voxels
  (2.502 mm, ≥ 2.5 mm), 229 blocks, 1,000 draws, seed 13. The intervals are
  **per-seed marginal** 95 % intervals, not a paired between-model test and not
  a 95 % CI for the 3-seed mean.
- Maximum allowed crop: 1,042 voxels = 2.499758 mm at 2.399 µm; the evaluated
  patch 128 is far below this limit.

## 5. Results

### 5.1 Primary internal validation (real R4.0 results)

| Seed | AP | AP 95 % CI | Best F0.5 | Best F0.5 95 % CI | F0.5@0.5 | Threshold | Effective train s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 0.456487 | [0.389303; 0.520625] | 0.482388 | [0.420971; 0.541514] | 0.481800 | 0.516942 | 5,171.989 |
| 27 | 0.484628 | [0.413442; 0.552465] | 0.510761 | [0.446518; 0.567182] | 0.499095 | 0.536913 | 3,908.746 |
| 42 | 0.477180 | [0.411915; 0.536872] | 0.501067 | [0.438977; 0.555640] | 0.498152 | 0.519924 | 3,866.792 |
| **Mean ± sample std** | **0.472765 ± 0.014581** | — | **0.498072 ± 0.014422** | — | **0.493016 ± 0.009724** | **0.524593 ± 0.010773** | **4,315.842 ± 741.741** |

All 3 seeds reached status `R4_VALIDATION_PASS` / `EVAL_PASS` with 1,891/1,891
tiles, 158,385/158,385 finite points, and 1,000/1,000 finite bootstrap draws.
Effective training time is the sum of `total_seconds` over 2,000 audited updates
per seed (no resumes detected). The stored `training_seconds=0.0` is a
validation-only final-session reporting artifact and is explicitly documented in
`results/r4_0_training_diagnostics.json`.

### 5.2 Secondary top-ink patch-size sensitivity

Using the same 32 tiles selected by top ink prevalence on a 256-vox grid and the
same fixed tiles across patch sizes (14,996 points per evaluation, 3 seeds):

| Patch side | AP mean ± std | Best F0.5 mean ± std |
|---:|---:|---:|
| 256 vox (0.614 mm) | 0.977549 ± 0.001654 | 0.981644 ± 0.000242 |
| 512 vox (1.228 mm) | 0.977098 ± 0.001283 | 0.981788 ± 0.000170 |

This secondary diagnostic is heavily biased upward by high-prevalence tile
selection and has only 32 tiles. It is **not comparable** to the primary
all-1,891-tile result and is **not holdout**. It must not be quoted as the model's
general validation score.

### 5.3 R4.1 pre-registered follow-up

The R4.1 protocol adds frozen grown PHerc1667 rows to training and pre-registers
a paired spatial block-bootstrap comparison on the same validation points. At
this release snapshot R4.1 is still running; **no R4.1 score, gain or verdict is
claimed**. `results/r4_1_status.json` records this explicitly.

## 6. Reproducibility

Offline checks (no scans, no GPU):

```bash
python repro/verify_release.py
python repro/smoke_weights_cpu.py --weights-dir weights
python repro/build_figures.py
```

Weight smoke test environment: Python 3.14.4, PyTorch 2.11.0 (CPU), NumPy 2.4.4,
Windows; synthetic input shape 1×96×96×96 with invalid padding, deterministic seed
13. Tested by the package author; all 3 seeds loaded strictly and produced finite
[1, 48, 24, 24, 24] feature fields. Source-equivalence mode additionally verified
all 319 tensors per seed against the private full checkpoints and seed-13 forward
equality; recorded in `results/weights_verification.json`.

Full data-dependent training/evaluation entry points and source layout are in
`code/experiments/island1/README_REPRODUCTION.md`. Raw CT scans, label files,
coordinates and per-point predictions are not redistributed; users obtain public
Vesuvius Challenge data separately under its terms. Because the split JSON and
labels come from that governed data, the package ships their SHA-256 hashes and
asserts them fail-closed.

## 7. Known limitations and negative results

See `LIMITATIONS_AND_NEGATIVES.md`. Summary: internal validation only (one scroll,
no holdout, no cross-scroll); sparse-point AP/F0.5 is not readable-text evidence;
best F0.5 threshold is selected in-sample; top-ink sensitivity is inflated and
not primary; R4.1 not reported; only three seeds; full retraining is not exercised
by the offline checks; dataset terms restrict redistribution; no prize outcome is
guaranteed or claimed.

## 8. Licensing

Original code, documentation, aggregate results and exported model weights:
**MIT** (following public Vesuvius Challenge model release practice, where
model weights are MIT while underlying CT data stay CC BY-NC 4.0). Underlying
Vesuvius Challenge data are not redistributed and remain CC BY-NC 4.0 with
citation. Vendored `stos` modules remain under their upstream terms. See
`LICENSE` and `THIRD_PARTY_NOTICES.md`.
