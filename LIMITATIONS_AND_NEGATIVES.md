# Limitations and non-claims — Island 1 R4.0 package

These limits are part of the contribution and must be quoted with any result.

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
- **LIM-06 — Seed-only baseline; R4.1 not claimed.** R4.0 uses only PHerc1667
  seed scribbles (5,081 rows / 776,978 points) and does not use grown rows. The
  pre-registered R4.1 seed+grown follow-up was still running at this snapshot;
  no R4.1 metric, improvement, or promotion verdict is claimed. It may turn out
  worse or inconclusive.
- **LIM-07 — Small sample and single model family.** Three seeds, one scroll,
  one architecture family (`stos` residual 25.58 M parameters), 2,000 updates,
  patch 128 primary evaluation. No ensemble, test-time augmentation, wider view,
  multi-scroll training, or external SOTA comparison is included. Generalization
  to other scrolls or imaging conditions is untested.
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
