# Technical report — Island 1 R4.0: direct 3D ink detection baseline

**Package:** `vesuvius-progress-2026-island1-r4`. Public releases on GitHub:
v1.0.0 weights and v1.0.1 post-v1.0.0 additions with identical R4.0 weights
(2026-12-16). **v1.1.0 is published (2026-12-21 UTC)** and adds R4.2 successful
internal follow-up + weights, the R4.1 partial 2/3 exploratory status, and the
pre-registered PHerc0841 external evaluation (decision **NOT_ESTABLISHED**).
Six weight assets are attached to release v1.1.0. The official prize form is
submitted manually by the author.

## 1. Problem and scope

The task is to assign an ink probability to labeled 3D voxels directly from a
small CT cube, without a surface segmentation or rendered 2D image at inference.
The model input view is 96³ voxels at 2.399 µm spacing (0.230 mm); evaluation
tiles are 128³ voxels (0.307 mm), far inside the 2.5 mm maximum crop of the
separate 3D Ink Detection Prize. The task is **not** OCR or legibility: the
metrics score ink labels at sparse 3D points.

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
- Seeds: 13, 27, 42. R4.1 (seed + grown) is only 2/3 complete (seeds 13/27;
  seed 42 not launched) and is reported strictly as exploratory only (`LIM-18`).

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
- For comparison, the separate 3D Ink Detection Prize caps inference crops at
  1,042 voxels = 2.499758 mm at 2.399 µm; the evaluated patch 128 is far below
  this limit. This limit belongs to that separate prize, not to the Progress
  Prizes described here.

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

### 5.3 Single-tile qualitative example (illustrative only; published in v1.0.1)

`repro/qualitative_example.py` runs the exported seed-13 teacher on CPU for one
deterministic mixed-label tile of PHerc1667 validation (median-size candidate
with at least 30 points per class: 195 labeled points, 90 ink / 105 background;
patch 128 vox = 0.307 mm). On this single tile: AP 0.9488, F0.5@0.5 0.8714, best
F0.5 0.8953 at threshold 0.4532; mean predicted probability is 0.5311 for ink and
0.1252 for background. `results/r4_0_qualitative_example.json` and
`results/figures/qualitative_example.svg` contain aggregate counts, binned
probabilities, class means and metrics only. No CT crop, labels, coordinates,
per-point scores or prediction maps are published; the optional `--out-panel`
SVG is local-only. The tile is selected by a deterministic rule, not by outcome;
it is illustrative, not a performance estimate, not cross-scroll and not
holdout.

### 5.4 Post-v1.0.0 follow-up: 3-seed ensemble and category diagnostic (published in v1.0.1)

After the public `v1.0.0` release, `repro/eval_ensemble_validation.py` scored the
three exported teacher weights separately on the same 1,891 tiles / 158,385
points and averaged their probabilities (no TTA). Single-seed re-scoring
reproduces the published metrics within 4×10⁻⁵ (thresholds within 0.0016); the
weights were already checked bitwise equal to their source checkpoints, so this
small difference is GPU numerical variation. Bootstrap setting is unchanged
(1,043-vox blocks, 229 blocks, 1,000 draws, seed 13), with paired bootstrap
draws for ensemble-minus-seed deltas.

| Model | AP | Best F0.5 | F0.5@0.5 | Best threshold |
|---|---:|---:|---:|---:|
| Seed 13 | 0.4565 | 0.4824 | 0.4818 | 0.5171 |
| Seed 27 | 0.4846 | 0.5108 | 0.4991 | 0.5369 |
| Seed 42 | 0.4772 | 0.5011 | 0.4981 | 0.5199 |
| Single-seed mean ± sample std | 0.4728 ± 0.0146 | 0.4981 ± 0.0144 | 0.4930 ± 0.0097 | 0.5246 ± 0.0108 |
| **3-seed ensemble** | **0.4777** [0.4081; 0.5397] | **0.5015** [0.4388; 0.5564] | **0.4971** [0.4332; 0.5552] | 0.5290 |

The ensemble is above the single-seed mean and significantly above seed 13
(paired ΔAP +0.0207 [0.0070; 0.0342]; Δbest F0.5 +0.0170 [0.0068; 0.0274]), but
**below the best single seed 27** on AP (paired ΔAP −0.0067 [−0.0280; +0.0134],
P(Δ≤0)=0.725) and best F0.5 (Δ −0.0090 [−0.0170; −0.0009]). **No ensemble gain
is claimed.** Aggregate category means reveal weak separation of ink from
papyrus negatives: ink 0.5295 (63,249 points), `no_ink` 0.4959 (86,781), `verso`
0.5041 (1,712), `verso_fibre` 0.5151 (4,539), `air` 0.0478 (2,104); raw
probabilities are not calibrated. JSON: `results/r4_0_ensemble_validation.json`;
figure: `results/figures/ensemble_summary.svg`. This follow-up is published in
release v1.0.1; the weights are unchanged from v1.0.0.

### 5.5 Post-v1.0.0 negative follow-up: cheap improvement tests (published in v1.0.1)

After the ensemble evaluation, four low-cost ideas were tested on the same frozen
PHerc1667 validation (1,891 tiles / 158,385 points) with paired spatial block
bootstrap (1,043-vox blocks, 229 blocks, 1,000 draws, seed 13) against the
released weights. Scripts, caches and fine-tuned checkpoints stay outside the
package; only aggregate results are in
`results/r4_0_cheap_improvement_tests.json`. **No variant was adopted and no
weight, headline metric or R4.1/R4.0 file was changed.**

- **Mirror TTA along x (3 seeds, average of original and x-mirrored
  probabilities):** ensemble ΔAP +0.00381 [−0.00642; +0.01319], Δbest F0.5
  +0.00094 [−0.00350; +0.00604], ΔF0.5@0.5 +0.00091 [−0.00212; +0.00397];
  seed 13/27/42 ΔAP +0.00758 / +0.00701 / −0.00208; only seed 13 F0.5@0.5 is
  positive (+0.00517 [0.00108; +0.00851]). Rejected: gains are not consistent
  across seeds and ensemble intervals include zero. A single mirrored pass alone
  changes predictions (seed 13/27 AP up ~+0.008–0.010, seed 42 AP −0.0099;
  ensemble best F0.5 −0.00035); the two-pass average is the relevant TTA score.
- **Larger context `view_side` 128 vs 96 (seed 13 only, unchanged weights):**
  AP 0.4533 vs 0.4565 (Δ −0.00319 [−0.01036; +0.00532]); best F0.5 0.4833 vs
  0.4824 (Δ +0.00089 [−0.00408; +0.00485]); F0.5@0.5 0.4824 vs 0.4818
  (Δ +0.00066 [−0.00338; +0.00460]); 2.37× view compute (815 s for 1,891
  tiles). Rejected; not extended to seeds 27/42.
- **Label smoothing and Dice+BCE in matched 100-update fine-tunes from public
  seed 13** (batch 4, lr 1.5e-4, frozen seed-only train split 5,081 rows /
  776,978 points, identical batches/augmentations verified):

| Model (seed 13 fine-tune, 100 updates) | AP | Best F0.5 | F0.5@0.5 | ΔAP vs public seed 13 [95 % CI] |
|---|---:|---:|---:|---:|
| Public seed 13 (baseline) | 0.4565 | 0.4824 | 0.4818 | — |
| Control (weighted BCE) | 0.4697 | 0.4875 | 0.4863 | +0.0132 [0.0024; 0.0238] |
| Label smoothing 0.1 | 0.4695 | 0.4873 | 0.4861 | +0.0130 [0.0023; 0.0234] |
| 0.5 BCE + 0.5 soft Dice | 0.4702 | 0.4881 | 0.4865 | +0.0137 [0.0027; 0.0247] |

Against matched control: label smoothing ΔAP −0.00024 [−0.00041; −0.00005];
Dice+BCE ΔAP +0.00052 [−0.00006; +0.00104], Δbest F0.5 +0.00054 [0.00000;
+0.00107], ΔF0.5@0.5 +0.00017 [−0.00273; +0.00311]. The AP gain vs the public
seed is shared with the control fine-tune (single seed; F0.5 intervals include
zero); the loss changes add negligible or no robust improvement. Rejected;
single-seed short-schedule results cannot exclude larger effects from longer
training. Loss values are not comparable between control BCE and Dice+BCE
because the objectives differ.

A matched follow-up repeated the control and Dice+BCE fine-tunes on base seeds
27 and 42 (same 100-update schedule, same frozen train split, data seed 13).
Dice-vs-control ΔAP is +0.00034 [−0.00014; +0.00083] on seed 27 and +0.00035
[−0.00044; +0.00113] on seed 42; seed 27 F0.5@0.5 is lower (−0.00266 [−0.00484;
−0.00052]) and seed 42 F0.5@0.5 is −0.00020 [−0.00186; +0.00157]. Control-vs-base
ΔAP is +0.00097 [−0.00687; +0.00793] on seed 27 and +0.00745 [+0.00002;
+0.01505] on seed 42; best F0.5 intervals include zero on both, and
fixed-threshold F0.5@0.5 is positive only on seed 27 (+0.00604 [+0.00166;
+0.01045]) while seed 42 includes zero (+0.00353 [−0.00077; +0.00763]). The
fine-tune gain is inconsistent across seeds and the loss change is negligible;
no fine-tuned weights or loss change are adopted.

### 5.6 Post-v1.0.0 negative follow-up: surface 3D→2D depth-aggregated variant (published in v1.0.1)

A surface 3D→2D variant was prepared and tested on the same frozen PHerc1667
validation (1,891 tiles / 158,385 points) with paired spatial block bootstrap
(1,043-vox blocks, 229 blocks, 1,000 draws, seed 13). Scripts, caches, dense
maps and 2D checkpoints stay outside the package; only aggregate results are in
`results/r4_0_surface3d2d_variant.json`. **The variant was rejected and no
weight, headline metric or R4.1/R4.0 file was changed.**

- **Projection and depth aggregation:** each 128³ CT tile is projected onto a
  local tangent plane (normal from the smoothed CT structure tensor) on an
  80×80 grid at 3-voxel spacing; 97 depth samples at 1-voxel step are taken
  along the normal. The papyrus surface is detected as the maximum of the
  depth-smoothed CT along each ray (fallback to centre depth when no papyrus
  signal), and CT is aggregated in a ±3-voxel slab into 7 channels: surface CT,
  slab mean/std/max/min, relative depth and found flag.
- **Dense pseudo-labels:** for training tiles, the public R4.0 3-seed teacher
  probabilities are computed densely on the same 128³ tile and averaged over
  ±2 voxels around the detected surface on the same 2D grid. Validation
  inference uses CT projection only (no teacher, no validation labels).
- **Training:** 320 safe train seed-only tiles (126 mixed + 97 top-ink + 97
  top-negative; no validation tile or 26-neighbour tile used) from the frozen
  5,081-row / 776,978-point train split. Three small 2D U-Nets (880,297
  parameters, base 24, 7 input channels, 80 epochs, batch 8, AdamW lr 1e-3
  cosine, BCE on soft dense targets, flips/rotations/shift) were trained from
  scratch with seeds 13/27/42; no validation labels were used for training or
  model selection.
- **Validation:** 1,862/1,891 tiles had a detected surface (mean found fraction
  0.345); 0/158,385 points fell outside the grid. The 3-model surface ensemble
  scored AP 0.3984, best F0.5 0.4580, F0.5@0.5 0.4535 versus R4.0 3-seed
  ensemble 0.4777 / 0.5015 / 0.4971. Paired ΔAP −0.0796 [−0.1161; −0.0461],
  Δbest F0.5 −0.0436 [−0.0692; −0.0198], ΔF0.5@0.5 −0.0437 [−0.0654; −0.0234].
  Single seeds 13/27/42 AP are 0.3988 / 0.3987 / 0.3980; versus best R4.0 single
  seed 27 the ensemble ΔAP is −0.0863 [−0.1259; −0.0506]. The ensemble AP
  (0.3984) is at validation prevalence (63,249/158,385 = 0.3993) and F0.5@0.5
  (0.4535) is at the all-positive baseline (≈0.4539): near no-skill on these
  labeled points. Local diagnostics showed that the dense 2D maps fit teacher
  targets on sampled tiles, consistent with point-level projection/sampling
  losing ranking signal. Rejected: clearly
  below R4.0 on every metric and seed. Limits: fixed grid/projection, 320
  tiles, small 2D U-Net from scratch and dense teacher targets; other
  architectures, more tiles or auxiliary sparse train-point labels were not
  tested.

### 5.7 R4.1 partial follow-up (exploratory only)

The R4.1 protocol adds frozen grown PHerc1667 rows to training. Only seeds 13
and 27 completed; seed 42 was not launched. Per-seed AP is 0.4742 (seed 13) and
0.5160 (seed 27), with marginal CIs [0.4032; 0.5424] and [0.4422; 0.5817]. The
2-seed exploratory mean is AP 0.4951 ± 0.0296, best F0.5 0.5094 ± 0.0062,
F0.5@0.5 0.5074 ± 0.0076. **No 3-seed promotion rule can be executed, no paired
bootstrap promotion comparison is claimed, and no R4.1 weights are published.**
`results/r4_1_status.json` and `results/r4_1_partial_summary.json` record this.

### 5.8 R4.2 pre-registered 3-seed fine-tune (v1.1.0)

R4.2 fine-tunes from same-seed R4.0 teacher checkpoints for 8,000 updates
(batch 4, `max_queries` 8,192, view 128³, linear warmup 320 updates then cosine
cooldown to 0.05×lr, auxiliary 5-class head weight 0.3 outside `stos`) on the
unchanged frozen PHerc1667 seed-only split. Validation uses the same 1,891
tiles / 158,385 points (63,249 ink / 95,136 background), patch 128 vox. All
three seeds reached `EVAL_PASS`.

| Seed | AP (95 % CI) | Best F0.5 (95 % CI) | F0.5@0.5 | Best threshold | ΔAP vs R4.0 same seed |
|---:|---:|---:|---:|---:|---:|
| 13 | 0.5545 [0.4815; 0.6166] | 0.5389 [0.4807; 0.5912] | 0.5294 | 0.5711 | +0.0980 |
| 27 | 0.5456 [0.4724; 0.6125] | 0.5361 [0.4773; 0.5894] | 0.5295 | 0.5460 | +0.0609 |
| 42 | 0.5433 [0.4745; 0.6052] | 0.5315 [0.4770; 0.5839] | 0.5281 | 0.5512 | +0.0661 |
| **Mean ± sample std** | **0.5478 ± 0.0059** | **0.5355 ± 0.0037** | **0.5290 ± 0.0008** | — | **+0.0750 ± 0.0201** |

The pre-registered success criterion — mean AP ≥ 0.5000 and mean ΔAP vs R4.0
(0.4728) ≥ +0.0200 — is met. Three R4.2 teacher weights were exported
(102,414,092 bytes each; 319/319 tensors bitwise equal to source; all six weights
pass the synthetic CPU forward smoke test and the seed-13 forward output of each
model version is compared to the source; SHA-256 in `weights/README.md` and
`results/weights_verification.json`). These results remain internal single-scroll
validation (`LIM-19`). The secondary arm B was not launched and is not reported.

### 5.9 Clean zero-shot PHerc0841 external evaluation (pre-registered)

PHerc0841 (3 public segments, 9 label-only windows selected before any model
score, 588,976 supervised points, prevalence 0.2733, CT 2.403 µm) was scored
zero-shot by the three R4.0 baselines and three R4.2 candidates, with no training
or threshold/window tuning on external data. Fixed threshold 0.5; 1,000 paired
spatial block-bootstrap draws (seed 13, 1 mm blocks = 417 vox, 132 blocks).

| Model (pooled) | AP | AUROC | F0.5@0.5 | Best F0.5 (diag.) | ECE foreground |
|---|---:|---:|---:|---:|---:|
| R4.0 baseline ensemble | 0.2790 | 0.4982 | 0.2699 | 0.3201 | 0.1892 |
| R4.2 candidate ensemble | 0.3025 | 0.5118 | 0.2752 | 0.3198 | 0.1752 |
| Δ (R4.2 − R4.0) | +0.0235 [0.0081; 0.0401] | +0.0136 [−0.0006; +0.0278] | +0.0053 [−0.0199; +0.0295] | −0.0003 | −0.0139 |

Per-segment AP (R4.0 → R4.2): `w00` 0.2099 → 0.2169, `ag144` 0.3660 → 0.4199,
`ag174` 0.2454 → 0.2494 (3/3 positive ΔAP point estimates). Candidate seeds AP:
0.2953 / 0.2963 / 0.3046; baseline seeds 0.2798 / 0.2782 / 0.2736; negative
control shuffled AP 0.2735, AUROC 0.5002. Four of five pre-registered criteria
pass, but the pooled ΔAUROC 95 % CI lower bound is −0.0006 (not > 0). Decision:
**NOT_ESTABLISHED**; no external gain is claimed, only descriptive metrics.
R4.0 was near chance on PHerc0841 (`LIM-20`); even a hypothetical `SUPPORTED`
would not prove absolute external usefulness. Aggregate-only JSON:
`results/external_eval_pherc0841.json`; figure:
`results/figures/external_eval_summary.svg`.

### 5.10 R4.0 PHerc0841 diagnostics and 2D fragments fallback

R4.0 PHerc0841 diagnostics: 18.5 % of scores < 0.05 with near-prior positive rate
(27.4 %), seed pairwise Pearson correlations 0.90–0.94, label→point median step
3.96–4.003 vox vs expected 4.0, cache alignment bit-exact, negative control
AUROC 0.4996. No cache/alignment/spacing defect detected; CT orientation /
preparation and the “air response” hypothesis remain untested risks
(`results/external_eval_pherc0841_r4_0_diagnostics.json`). The 2D fragments
fallback (2 fragments, 18 windows, 294,912 points) is diagnostic only: v1
logistic model AP 0.3783 / AUROC 0.6248 / F0.5@0.5 0.3646, v2 label-free
recalibrated AP 0.3783 / AUROC 0.6248 / F0.5@0.5 0.3119 / ECE 0.1324; not
comparable to 3D CT and not a substitute for PHerc0841 (`LIM-21`).

## 6. Reproducibility

Offline checks (no scans, no GPU):

```bash
python repro/verify_release.py
python repro/smoke_weights_cpu.py --weights-dir weights
python repro/build_figures.py
```

Weight smoke test environment: Python 3.14.4, PyTorch 2.11.0 (CPU), NumPy 2.4.4,
Windows; synthetic input with invalid padding, deterministic seed 13. Tested by
the package author; all six weights loaded strictly and produced finite feature
fields: R4.0 (96³ input) outputs `[1, 48, 24, 24, 24]` and R4.2 (128³ input)
outputs `[1, 48, 32, 32, 32]`, with 319 tensors each. Source-equivalence mode
additionally verified all 319 tensors per weight against the private full
checkpoints and seed-13 forward equality for each model version; recorded in
`results/weights_verification.json`.

Full data-dependent training/evaluation entry points and source layout are in
`code/experiments/island1/README_REPRODUCTION.md`. Raw CT scans, label files,
coordinates and per-point predictions are not redistributed; users obtain public
Vesuvius Challenge data separately under its terms. Because the split JSON and
labels come from that governed data, the package ships their SHA-256 hashes and
asserts them fail-closed. The single-tile qualitative example can be reproduced
on CPU with `repro/qualitative_example.py` using the public PHerc1667 volume,
the frozen split/labels hashes and the exported seed-13 teacher weights. The
local 3-seed ensemble scoring needs the full data stack, the public PHerc1667
volume and the governed frozen split/labels; CPU analysis needs the score caches
plus the governed frozen split/labels (read-only via `split_guard`, for hash
verification and the aggregate category diagnostic), with no volume or GPU:

```bash
# GPU scoring; caches stay outside the package
python repro/eval_ensemble_validation.py --score --device cuda --batch-size 8 \
  --weights-dir weights --scores-dir <local>/ensemble_eval/val_scores \
  --cache-dir <local>/ensemble_eval/cache_val

# CPU analysis -> results/r4_0_ensemble_validation.json
python repro/eval_ensemble_validation.py \
  --scores-dir <local>/ensemble_eval/val_scores \
  --out-json results/r4_0_ensemble_validation.json
```

The cheap-improvement tests (`LIM-16`) and the surface 3D→2D variant (`LIM-17`)
used experimental scripts and caches outside the package; only their
aggregate-only JSON files are included. They require the public PHerc1667
volume, the governed split/labels and GPU/CPU experiment scripts that are not
part of the public release.

See `code/experiments/island1/README_REPRODUCTION.md` for the governed split,
labels and labels-volume layout; the script enforces the same hashes and
PHerc1667-only guards.

## 7. Known limitations and negative results

See `LIMITATIONS_AND_NEGATIVES.md`. Summary: internal validation only (one scroll,
no holdout, no cross-scroll); sparse-point AP/F0.5 is not readable-text evidence;
best F0.5 threshold is selected in-sample; top-ink sensitivity is inflated and
not primary; the single-tile qualitative example is illustrative only; the local
3-seed ensemble is incremental over the single-seed mean but below the best
single seed 27, so no ensemble gain is claimed; category means show weak ink vs
papyrus-negative separation and no calibration claim; post-v1.0.0 cheap
improvement tests of mirror TTA, label smoothing, Dice+BCE and larger view
context were negative or negligible and nothing was adopted (`LIM-16`); the
post-v1.0.0 surface 3D→2D depth-aggregated variant was clearly negative and
rejected (`LIM-17`); the public `stos` checkpoint saw PHerc1667 validation
labels, so no clean comparison to it is claimed; R4.1 is partial 2/3 only
(`LIM-18`); R4.2 meets its pre-registered internal criterion (`LIM-19`) but the
PHerc0841 external decision is `NOT_ESTABLISHED` (`LIM-20`); the 2D fragments
fallback is diagnostic only (`LIM-21`); only three seeds per arm; full retraining
is not exercised by the offline checks; dataset terms restrict redistribution;
no readable-text or prize outcome is guaranteed or claimed (`LIM-22`).

## 8. Licensing

Original code, documentation, aggregate results and exported model weights:
**MIT** (following public Vesuvius Challenge model release practice, where
model weights are MIT while underlying CT data stay CC BY-NC 4.0). Underlying
Vesuvius Challenge data are not redistributed and remain CC BY-NC 4.0 with
citation. Vendored `stos` modules remain under their upstream terms. See
`LICENSE` and `THIRD_PARTY_NOTICES.md`.
