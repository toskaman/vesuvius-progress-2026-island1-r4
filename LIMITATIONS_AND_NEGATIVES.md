# Limitations and non-claims — Island 1 R4.0 package

These limits are part of the contribution and must be quoted with any result.

> **Version note:** `LIM-13` to `LIM-17` and the post-`v1.0.0` follow-ups
> (qualitative example, 3-seed ensemble, cheap-improvement tests and surface
> 3D→2D variant) were published in release `v1.0.1`; the exported R4.0 weights
> and headline metrics are unchanged from `v1.0.0` (`b86fd26`). `LIM-18` to
> `LIM-22` cover **v1.1.0**, published 2026-12-21 UTC: R4.1 partial status,
> R4.2 pre-registered internal success, the PHerc0841 zero-shot external decision
> `NOT_ESTABLISHED`, the 2D fragments diagnostic fallback, and non-claims.
> v1.1.0 is published; no readable-text or prize-outcome claim is made.

- **LIM-01 — Internal validation only.** Every score is on the frozen
  **PHerc1667 internal validation** split. It is **not a holdout**, **not
  cross-scroll**, and **not** an independent test set. `PHerc0139` was not
  evaluated or opened; its holdout gate was not called. No `PHerc. Paris. 4`
  data was accessed (embargo until 2027-06-25).
- **LIM-02 — No readable-text claim.** Average precision and F0.5 measure ink
  labels at sparse 3D points. The package does not demonstrate legible letters,
  sentences, columns, reading, or any milestone/prize threshold. No text is
  generated or transcribed.
- **LIM-03 — Optimistic F0.5 threshold.** `best_f0_5` chooses its threshold on
  the same validation points. The fixed-threshold `F0.5@0.5` is reported
  separately (0.4818 / 0.4991 / 0.4982 per seed) and should be preferred when a
  pre-committed threshold is needed. No out-of-fold spatial calibration is
  included in this release.
- **LIM-04 — Marginal, not paired, intervals.** Per-seed 95 % CIs come from a
  spatial block bootstrap (1,043-vox blocks, 229 blocks, 1,000 draws, seed 13).
  They are marginal intervals per seed, not a paired model difference and not a
  95 % CI of the 3-seed mean. The paired R4.1-vs-R4.0 bootstrap requires R4.1
  scores and is not reported here.
- **LIM-05 — Secondary sensitivity is inflated.** The 32-tile top-ink patch-size
  sensitivity uses tiles selected for high ink prevalence on a 256-vox grid
  (`top_ink_on_256_tile_grid_v1`). Its AP ~0.977 is **not comparable** with the
  primary all-1,891-tile patch-128 result and is **not holdout**; it is a
  diagnostic only.
- **LIM-06 — Seed-only baseline; R4.1 partial and not claimed.** R4.0 uses only
  PHerc1667 seed scribbles (5,081 rows / 776,978 points) and does not use grown
  rows. The pre-registered R4.1 seed+grown follow-up was still running at the
  v1.0.1 snapshot; v1.1.0 reports only the partial 2-of-3 seeds exploratory
  aggregate (`LIM-18`), with no R4.1 weight, improvement or promotion claim.
- **LIM-07 — Small sample and single model family.** Three seeds, one scroll,
  one architecture family (`stos` residual 25.58 M parameters), 2,000 updates,
  patch 128 primary evaluation. The post-v1.0.0 follow-up evaluates a
  3-seed mean-probability ensemble without TTA; it is incremental over the
  single-seed mean but below the best single seed (`LIM-13`). Cheap local tests
  of mirror TTA, label smoothing, Dice+BCE and a larger view context were
  negative or negligible and are not adopted (`LIM-16`); a local surface 3D→2D
  depth-aggregated variant trained on dense R4.0 pseudo-labels was also clearly
  negative (`LIM-17`). No multi-scroll training or clean external SOTA
  comparison is included (`LIM-15`).
  Generalization to other scrolls or imaging conditions is untested.
- **LIM-08 — Sparse-point prevalence.** Validation has 63,249 positive and
  95,136 negative labeled points in 1,891 tiles; these are curated scribble
  points, not a uniform sample of all voxels in the volume. Scores may not
  reflect full-volume false-positive rates or the prevalence encountered on new
  surfaces.
- **LIM-09 — Reporting artifact for training time.** The source `r4_metrics.json`
  stores `training_seconds=0.0` because the final session was validation-only.
  Effective training time is reconstructed as the sum of `total_seconds` across
  2,000 audited updates per seed (5,171.989 / 3,908.746 / 3,866.792 s). The
  original metrics file was not rewritten.
- **LIM-10 — Data terms, redistribution and reproducibility.** Raw CT scans,
  labels, coordinates, per-point scores and per-tile prediction maps are **not**
  redistributed; the user must obtain public Vesuvius Challenge data under its
  terms (data CC BY-NC 4.0 / no redistribution without written approval).
  Original code, documentation, aggregate results and exported weights are MIT
  (consistent with official Vesuvius Challenge model releases); MIT does not
  relicense the underlying data. Full
  retraining/re-evaluation was not executed inside this offline public package;
  it was validated in the private worktree. Exported weights and synthetic CPU
  forward were verified bit-exact against the private source checkpoints.
- **LIM-11 — Contest outcome.** Passing offline checks and reporting real
  internal metrics does not imply a Progress Prize. Award decisions belong to
  Scroll Prize, Inc. and its review teams.
- **LIM-12 — Single-tile qualitative example is illustrative only.** The
  qualitative figure uses one deterministic mixed-label PHerc1667 validation
  tile (195 labeled points: 90 ink / 105 background), selected by rule rather
  than by outcome. It is not a performance estimate, not representative, not
  holdout and not a readable-text claim. Only aggregate counts, metrics, binned
  probabilities and class means are published; no CT crop, labels, coordinates,
  per-point scores or prediction maps are redistributed. The optional local
  panel (`--out-panel`) contains derived data and must never be redistributed.
- **LIM-13 — The 3-seed ensemble is incremental only (local follow-up).** On the
  same 1,891-tile / 158,385-point validation, the mean-probability ensemble of
  the three released teacher weights scores AP 0.4777 (95 % marginal block-
  bootstrap CI 0.4081–0.5397), best F0.5 0.5015 and F0.5@0.5 0.4971, versus a
  single-seed mean AP 0.4728 ± 0.0146 and best single seed 27 AP 0.4846, best
  F0.5 0.5108, F0.5@0.5 0.4991. Paired bootstrap ΔAP(ensemble − seed 27) =
  −0.0067 [−0.0280; +0.0134] (P(Δ≤0) = 0.725) and Δbest F0.5 = −0.0090
  [−0.0170; −0.0009]; it improves significantly over seed 13 but **does not
  beat the best single seed**. No ensemble gain is claimed. Re-scoring the
  exported weights reproduces published single-seed metrics within 4×10⁻⁵
  (thresholds within 0.0016) because of small GPU numerical differences; the
  exported weights remain bitwise identical to the source checkpoints.
- **LIM-14 — Weak separation from papyrus negatives; no calibration claim.**
  Aggregate validation category means for the ensemble: ink 0.5295 (63,249
  points), `no_ink` 0.4959 (86,781), `verso` 0.5041 (1,712), `verso_fibre`
  0.5151 (4,539), `air` 0.0478 (2,104). Ink overlaps strongly with `no_ink` and
  `verso_fibre`; probabilities are not calibrated, and F0.5@0.5 ≈ 0.497 reflects
  both missed ink and many false positives. This is a concrete target for future
  work, not a readable-text or full-volume false-positive claim.
- **LIM-15 — No clean public external baseline comparison.** The public
  `scrollprize/stos` checkpoint was trained on six scrolls using the public
  `stos_ink_labels.parquet`; all 687 validation scribble IDs of PHerc1667 are
  present in that published label set, and PHerc1667 is listed among its
  training scrolls. Evaluating it on this validation partition would be
  contaminated, so no clean external SOTA comparison is claimed. A clean
  comparison needs a different evaluation split/agreement (for example written
  agreement on a separate holdout, not opened here); `PHerc0139` was not opened.
- **LIM-16 — Cheap improvement tests were negative and nothing was adopted
  (post-v1.0.0 follow-up).** On the same frozen PHerc1667 validation (1,891 tiles /
  158,385 points), four low-cost ideas were tested with paired spatial block
  bootstrap (1,043-vox blocks, 229 blocks, 1,000 draws, seed 13) against the
  public weights; aggregate-only results are in
  `results/r4_0_cheap_improvement_tests.json` (scripts, caches and fine-tuned
  checkpoints stay outside the package):
  - **Mirror TTA along x (3 seeds, average of normal and mirrored
    probabilities):** ensemble ΔAP +0.0038 [−0.0064; +0.0132], Δbest F0.5
    +0.0009 [−0.0035; +0.0060], ΔF0.5@0.5 +0.0009 [−0.0021; +0.0040]; seed 42
    AP −0.0021; only seed 13 F0.5@0.5 is positive (+0.0052 [0.0011; 0.0085]).
    Rejected: intervals include zero and gains are not consistent across seeds.
  - **Larger inference context (`view_side` 128 vs 96, seed 13 only):** ΔAP
    −0.0032 [−0.0104; +0.0053], Δbest F0.5 +0.0009 [−0.0041; +0.0049],
    ΔF0.5@0.5 +0.0007 [−0.0034; +0.0046]; 2.37× view compute. Rejected; not
    extended to other seeds.
  - **Short fine-tunes from public seed 13 (100 updates, batch 4, lr 1.5e-4,
    frozen seed-only train split 5,081 rows / 776,978 points, identical batch
    schedule):** versus public seed 13, AP / best F0.5 / F0.5@0.5 are control
    0.4697 / 0.4875 / 0.4863 (+0.0132 AP [0.0024; 0.0238]), label smoothing 0.1
    0.4695 / 0.4873 / 0.4861 (+0.0130 AP [0.0023; 0.0234]), and 0.5 BCE +
    0.5 soft Dice 0.4702 / 0.4881 / 0.4865 (+0.0137 AP [0.0027; 0.0247]).
    Against the matched control, label smoothing is slightly lower on AP
    (−0.00024 [−0.00041; −0.00005]); Dice+BCE adds only +0.00052 AP
    [−0.00006; +0.00104] and +0.00017 F0.5@0.5 [−0.00273; +0.00311]. The large
    gain is shared by the control fine-tune itself (single seed; F0.5 intervals
    include zero), not by the loss changes; no fine-tuned weights or loss change
    are adopted. A matched follow-up on seeds 27 and 42 (control and Dice+BCE
    only) gave Dice-vs-control ΔAP +0.00034 [−0.00014; +0.00083] (seed 27) and
    +0.00035 [−0.00044; +0.00113] (seed 42), with seed 27 F0.5@0.5 lower
    (−0.00266 [−0.00484; −0.00052]); control-vs-base ΔAP +0.00097
    [−0.00687; +0.00793] (seed 27) and +0.00745 [+0.00002; +0.01505] (seed 42),
    best F0.5 intervals include zero on both; fixed-threshold F0.5@0.5 is
    positive only on seed 27 (+0.00604 [+0.00166; +0.01045]) while seed 42
    includes zero (+0.00353 [−0.00077; +0.00763]). The fine-tune gain is
    inconsistent across seeds and the loss change is negligible; still nothing
    adopted. Short-schedule results across three seeds do not exclude larger
    effects from longer training.
  No public weight, headline metric or R4.0/R4.1 file was changed;
  `PHerc0139`, the holdout and `PHerc. Paris. 4` were not accessed.
- **LIM-17 — Surface 3D→2D depth-aggregated variant was clearly negative
  (post-v1.0.0 follow-up).** On the same frozen PHerc1667 validation (1,891 tiles /
  158,385 points), a surface variant was prepared and tested: each 128³ CT tile
  is projected onto a local tangent plane (normal from the smoothed CT
  structure tensor), an 80×80 grid at 3-voxel spacing samples 97 depth steps,
  the papyrus surface is detected along each ray, and CT is aggregated in a
  ±3-voxel slab into 7 channels. Dense pseudo-labels for training tiles are the
  public R4.0 3-seed teacher probabilities averaged over ±2 voxels around the
  detected surface on the same grid. Three small 2D U-Nets (880,297 parameters,
  80 epochs, BCE on soft dense targets) were trained from scratch on 320 safe
  train seed-only tiles (126 mixed + 97 top-ink + 97 top-negative; no validation
  tile or 26-neighbour tile used); validation inference uses CT projection only.
  On validation, 1,862/1,891 tiles had a detected surface (mean found fraction
  0.345) and 0/158,385 points fell outside the grid. The 3-model surface
  ensemble scored AP 0.3984, best F0.5 0.4580, F0.5@0.5 0.4535 versus R4.0
  3-seed ensemble 0.4777 / 0.5015 / 0.4971; paired spatial block bootstrap
  (1,043-vox blocks, 229 blocks, 1,000 draws, seed 13) gives ΔAP −0.0796
  [−0.1161; −0.0461], Δbest F0.5 −0.0436 [−0.0692; −0.0198], ΔF0.5@0.5 −0.0437
  [−0.0654; −0.0234]. Single seeds 13/27/42 AP are 0.3988 / 0.3987 / 0.3980;
  versus best R4.0 single seed 27 the ensemble ΔAP is −0.0863
  [−0.1259; −0.0506]. The ensemble AP (0.3984) is at the validation prevalence
  (63,249/158,385 = 0.3993) and F0.5@0.5 (0.4535) is at the all-positive
  baseline (≈0.4539): on these labeled points the variant is near no-skill.
  Local diagnostics showed that the dense 2D maps fit teacher targets on
  sampled tiles, consistent with point-level projection/sampling losing ranking
  signal. Rejected: clearly below R4.0 on every metric and seed;
  no weights or headline metrics changed. Aggregate-only JSON:
  `results/r4_0_surface3d2d_variant.json`; scripts, caches, dense maps and 2D
  checkpoints stay outside the package. Limits: fixed grid/projection, 320
  tiles, small 2D U-Net from scratch and dense teacher targets; other
  architectures, more tiles or auxiliary sparse train-point labels were not
  tested.
- **LIM-18 — R4.1 is an incomplete follow-up (2 of 3 seeds), exploratory only.**
  Only seeds 13 and 27 completed; seed 42 was not launched. The pre-registered
  3-seed promotion rule cannot be executed, no paired-bootstrap promotion claim
  is made, and **no R4.1 weights are published**. Per-seed AP is 0.4742 (seed 13)
  and 0.5160 (seed 27); the 2-seed exploratory mean is AP 0.4951 ± 0.0296,
  best F0.5 0.5094 ± 0.0062, F0.5@0.5 0.5074 ± 0.0076. These values must be read
  as partial exploratory diagnostics, not as an improvement claim.
- **LIM-19 — R4.2 meets its pre-registered internal criterion only.** On the
  unchanged frozen PHerc1667 internal validation (1,891 tiles / 158,385 points,
  patch 128, view 128³, 8,000 updates), the three R4.2 seeds score AP 0.5545 /
  0.5456 / 0.5433, mean AP **0.5478 ± 0.0059**, mean ΔAP vs R4.0 **+0.0750 ±
  0.0201**, best F0.5 0.5355 ± 0.0037, F0.5@0.5 0.5290 ± 0.0008. The
  pre-registered success criterion (mean AP ≥ 0.5000 and mean ΔAP ≥ +0.0200)
  is met, so three verified R4.2 teacher weights are included. This is still
  internal single-scroll sparse-point validation: **not holdout, not
  cross-scroll, not readable text**; `best F0.5` threshold selection is
  in-sample; per-seed CIs are marginal block-bootstrap intervals. The secondary
  pre-registered arm B (R4.1 seed-13 init, seed 13 only) was **not launched**
  and is not reported; no arm B claim is made.
- **LIM-20 — PHerc0841 external decision is NOT_ESTABLISHED; R4.0 baseline is
  near chance.** On PHerc0841 (3 public segments, 9 label-only windows,
  588,976 supervised points, prevalence 0.2733; zero-shot, no training or
  tuning on external data; fixed threshold 0.5), R4.0 baseline ensemble scores
  AP 0.2790, AUROC 0.4982, F0.5@0.5 0.2699, ECE 0.1892 — near chance, worse
  calibrated than the PHerc1667 prevalence constant (ECE 0.1260), with segment
  AUROCs 0.5276 / 0.5082 / 0.4389. R4.2 candidate ensemble scores AP 0.3025,
  AUROC 0.5118, F0.5@0.5 0.2752, best F0.5 0.3198, ECE 0.1752. Paired spatial
  block bootstrap (1,000 draws, seed 13, 1 mm blocks, 132 blocks, 417 vox):
  ΔAP **+0.0235 [0.0081; 0.0401]** (P(Δ>0)=0.998, 1,000 finite draws), ΔAUROC
  **+0.0136 [−0.0006; +0.0278]** (P=0.971), ΔF0.5@0.5 **+0.0053 [−0.0199;
  +0.0295]**, ΔECE −0.0139 [−0.0382; +0.0184]. All three segments have positive
  point ΔAP (`w00` +0.0070, `ag144` +0.0539, `ag174` +0.0040). Four of five
  pre-registered criteria pass, but the pooled ΔAUROC 95 % CI lower bound is
  −0.0006, not > 0: the pre-registered decision is **NOT_ESTABLISHED**, so **no
  external gain is claimed** and only descriptive metrics are reported. Even
  the directional AP improvement is relative to a near-chance R4.0 baseline
  and does not prove absolute external usefulness. Residual untested risks:
  CT orientation/preparation not re-executed and the “air response” hypothesis
  untested; post-hoc CPU diagnostics found no cache/alignment/spacing defect.
  No post-hoc change to windows, thresholds, metrics or decision rule was made.
- **LIM-21 — Fragments 2D fallback is diagnostic only.** It uses exposed-surface
  2D data from two fragments (18 windows, 294,912 points, prevalence 0.2669),
  is not directly comparable to the 3D CT model on intact volumes, and is not a
  substitute for PHerc0841. The label-free v2 recalibration improves ECE
  (0.1324 vs 0.2037) but lowers fixed-0.5-threshold F0.5 because few pixels
  exceed 0.5 (0.3119 vs 0.3646). No primary decision is based on it; no tuning
  on fragment labels was done.
- **LIM-22 — No readable-text or prize-outcome claim.** Sparse-point ink metrics
  do not demonstrate legible letters, columns or reading. Award decisions
  belong to Scroll Prize, Inc. Raw scans, labels, coordinates, per-point scores
  and prediction maps are not redistributed. The R4.0 weights remain unchanged;
  v1.1.0 is published and no prize outcome is claimed.
