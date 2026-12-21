# Vesuvius Progress Prizes — Island 1: R4.0 baseline and R4.2 3-seed follow-up

**Status of this package:** **v1.1.0 is the current public release** (published
2026-12-21 UTC), prepared for the December 2026 Vesuvius Challenge **Progress
Prizes**. The public repository
[`toskaman/vesuvius-progress-2026-island1-r4`](https://github.com/toskaman/vesuvius-progress-2026-island1-r4)
is at tag [`v1.1.0`](https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.1.0)
with six teacher weight assets: the three R4.0 weights (identical to releases
[`v1.0.0`](https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.0)
and [`v1.0.1`](https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.1))
and the three new R4.2 weights. The official prize form is submitted manually by
the author; see `SUBMISSION_GUIDE.md`.

**v1.1.0 additions over v1.0.1:** R4.2 pre-registered 3-seed fine-tune (internal
PHerc1667 validation) with three new verified teacher weights; the R4.1 partial
follow-up (2 of 3 seeds only, exploratory, no weights, no promotion claim); the
clean zero-shot PHerc0841 external evaluation of R4.2 vs R4.0 (pre-registered
decision **NOT_ESTABLISHED**); aggregate-only R4.0 PHerc0841 diagnostics and the
2D fragments diagnostic. The three R4.0 weights and their headline metrics are
unchanged and remain included.

**Post-v1.0.0 additions in release v1.0.1:** the single-tile qualitative example,
the 3-seed ensemble evaluation (+ one aggregate category diagnostic), aggregate-only
results of negative cheap-improvement tests (mirror TTA, label smoothing,
Dice+BCE, larger view context; nothing adopted, `LIM-16`), a negative surface
3D→2D depth-aggregated variant test (`LIM-17`), and the submission dossier and
documentation updates. The three R4.0 weights and their headline metrics are
unchanged from v1.0.0.

This package contributes an open, reproducible **3D ink detection baseline** that
predicts ink directly inside small 3D CT crops, with **no surface segmentation at
inference**. v1.1.0 includes six trained teacher models: three R4.0
baselines and three R4.2 fine-tunes (seeds 13, 27, 42 each), a strict spatial
validation report, a clean zero-shot PHerc0841 external evaluation, compact
inference weights, evaluation code, offline checks, and explicit limits.

> **Scope warning.** Internal metrics are **PHerc1667 internal validation**, not
> a holdout, not cross-scroll, and **not a readable-text claim**. PHerc0841 is a
> separate public scroll evaluated zero-shot; its pre-registered decision is
> **`NOT_ESTABLISHED`** (no external gain claimed) and absolute performance there
> remains near chance. PHerc0139 was not evaluated or opened. No `PHerc. Paris. 4`
> data was accessed (publication reservation until 2027-06-25 respected).

## At a glance

| Item | Value |
| :--- | :--- |
| Task | Ink probability at labeled 3D voxels directly from CT |
| Input view | R4.0: 96³ voxels (0.230 mm); R4.2: 128³ voxels (0.307 mm); one CT channel + papyrus valid mask |
| Evaluation crop | 128 voxels = **0.307 mm** per side (far below the separate 3D Ink Detection Prize cap of 2.5 mm = 1,042 vox) |
| Model | 3D residual U-Net (`stos`), spacing-conditioned norms, 25,576,416 parameters |
| Training data | PHerc1667 seed scribbles only: 5,081 rows / 776,978 points |
| R4.0 seeds | 13, 27, 42 (2,000 updates each, batch 4, view 96³, EMA teacher) |
| R4.2 seeds | 13, 27, 42 (8,000 updates each, batch 4, view 128³, warmup+cosine, aux 5-class head, EMA teacher) |
| Validation | PHerc1667 internal validation: 1,119 rows / 158,385 points / **1,891 tiles** |
| R4.0 metrics (unchanged) | AP **0.4728 ± 0.0146**; best F0.5 **0.4981 ± 0.0144**; F0.5@0.5 **0.4930 ± 0.0097** |
| R4.2 metrics (new) | AP **0.5478 ± 0.0059**; best F0.5 **0.5355 ± 0.0037**; F0.5@0.5 **0.5290 ± 0.0008**; ΔAP vs R4.0 **+0.0750 ± 0.0201** |
| External PHerc0841 | R4.2 ensemble vs R4.0: ΔAP +0.0235 [0.0081; 0.0401], ΔAUROC +0.0136 [−0.0006; +0.0278], ΔF0.5@0.5 +0.0053; decision **NOT_ESTABLISHED** |
| Bootstrap | Spatial blocks of 1,043 vox (2.502 mm), 229 blocks, 1,000 draws, seed 13 |
| Weights | 6 compact EMA-teacher files (3 unchanged R4.0 + 3 new R4.2), 97.7 MiB each, under GitHub's 100 MiB limit |
| Governance | Zero PHerc0139 evaluation; zero holdout; zero `PHerc. Paris. 4`; raw data not redistributed; no readable-text claim |

## v1.1.0 results

### R4.2 — pre-registered 3-seed fine-tune (internal PHerc1667 validation)

![R4.2 internal validation summary](results/figures/r4_2_summary.svg)

R4.2 fine-tunes each same-seed R4.0 teacher for 8,000 updates (batch 4,
`max_queries` 8,192, view 128³, linear warmup 320 updates then cosine cooldown,
5-class auxiliary head weight 0.3 outside `stos`). Validation is the unchanged
frozen PHerc1667 internal split: 1,891 tiles / 158,385 points (63,249 ink /
95,136 background), patch 128 vox. All three seeds reached `EVAL_PASS`.

| Seed | AP (per-seed 95 % CI) | Best F0.5 (per-seed 95 % CI) | F0.5@0.5 | Best threshold | ΔAP vs R4.0 same seed |
|---:|---:|---:|---:|---:|---:|
| 13 | 0.5545 [0.4815; 0.6166] | 0.5389 [0.4807; 0.5912] | 0.5294 | 0.5711 | +0.0980 |
| 27 | 0.5456 [0.4724; 0.6125] | 0.5361 [0.4773; 0.5894] | 0.5295 | 0.5460 | +0.0609 |
| 42 | 0.5433 [0.4745; 0.6052] | 0.5315 [0.4770; 0.5839] | 0.5281 | 0.5512 | +0.0661 |
| **Mean ± sample std** | **0.5478 ± 0.0059** | **0.5355 ± 0.0037** | **0.5290 ± 0.0008** | — | **+0.0750 ± 0.0201** |

The pre-registered success criterion was mean AP ≥ 0.5000 **and** mean ΔAP vs
R4.0 (0.4728) ≥ +0.0200. **Both criteria are met** (0.5478 and +0.0750), so the
three R4.2 teacher weights are included in v1.1.0 after export, bitwise source
equivalence, SHA-256 and synthetic CPU-forward checks. This remains internal
single-scroll validation: not holdout, not cross-scroll, not readable text;
`best F0.5` selects its threshold in-sample. The pre-registered secondary arm B
(R4.1 seed-13 init, seed 13 only) was **not launched** and is not reported.

### R4.1 partial follow-up (exploratory only; no weights)

Only seeds 13 and 27 completed; seed 42 was not launched. No 3-seed promotion
rule can be executed and **no R4.1 weight or improvement is claimed**. Per-seed
AP is 0.4742 (seed 13) and 0.5160 (seed 27); the 2-seed mean is AP 0.4951,
best F0.5 0.5094, F0.5@0.5 0.5074. This 2/3 aggregate is exploratory only.

### Clean zero-shot PHerc0841 external evaluation (pre-registered)

![PHerc0841 external evaluation](results/figures/external_eval_summary.svg)

PHerc0841 is a different public scroll (3 segments, 9 label-only pre-registered
windows, 588,976 supervised points, prevalence 0.2733, CT 2.403 µm). Zero-shot
only: no training, threshold or window tuning on PHerc0841; decision threshold
fixed at 0.5; 1,000 paired spatial block-bootstrap draws (1 mm blocks, 132
blocks, seed 13). Primary comparison: R4.2 3-seed ensemble vs R4.0 3-seed
ensemble.

| Model (PHerc0841 pooled) | AP | AUROC | F0.5@0.5 | best F0.5 (diag.) | ECE foreground |
|---|---:|---:|---:|---:|---:|
| R4.0 baseline ensemble | 0.2790 | 0.4982 | 0.2699 | 0.3201 | 0.1892 |
| R4.2 candidate ensemble | 0.3025 | 0.5118 | 0.2752 | 0.3198 | 0.1752 |
| Δ (R4.2 − R4.0) [95 % CI] | **+0.0235 [0.0081; 0.0401]** | +0.0136 [−0.0006; +0.0278] | +0.0053 [−0.0199; +0.0295] | −0.0003 | −0.0139 |

Per-segment AP deltas (R4.2 − R4.0): `w00` +0.0070, `ag144` +0.0539, `ag174`
+0.0040 (3/3 positive). Four of the five pre-registered criteria are met, but
the 95 % CI lower bound of pooled ΔAUROC is **−0.0006**, not > 0. The
pre-registered decision is therefore **`NOT_ESTABLISHED`**: no external gain is
claimed and descriptive metrics only are reported. Even the directional AP
improvement is relative to a near-chance R4.0 baseline and does not establish
absolute external usefulness. Aggregate-only JSON:
`results/external_eval_pherc0841.json`.

### R4.0 diagnostics on PHerc0841 and 2D fragments fallback (diagnostic only)

R4.0 on PHerc0841 was near chance (`LIM-20`); post-hoc CPU checks found no cache,
alignment or spacing defect, while CT orientation/preparation and the untested
“air response” hypothesis remain residual risks
(`results/external_eval_pherc0841_r4_0_diagnostics.json`, `LIM-20`). The 2D
exposed-surface fragments fallback (`LIM-21`) is diagnostic only and not
comparable to the 3D CT model.

## Real R4.0 results (PHerc1667 internal validation, unchanged)

Bars show per-seed scores; whiskers show the per-seed 95 % spatial block-bootstrap
CI (marginal, not paired between arms):

![R4.0 internal validation summary](results/figures/validation_summary.svg)

| Seed | Tiles | Points | AP (95 % CI) | Best F0.5 (95 % CI) | F0.5@0.5 | Best threshold | Effective train s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 1891/1891 | 158,385 | 0.4565 [0.3893; 0.5206] | 0.4824 [0.4210; 0.5415] | 0.4818 | 0.5169 | 5,171.989 |
| 27 | 1891/1891 | 158,385 | 0.4846 [0.4134; 0.5525] | 0.5108 [0.4465; 0.5672] | 0.4991 | 0.5369 | 3,908.746 |
| 42 | 1891/1891 | 158,385 | 0.4772 [0.4119; 0.5369] | 0.5011 [0.4390; 0.5556] | 0.4982 | 0.5199 | 3,866.792 |
| **Aggregate** | **3/3** | **158,385** | **0.4728 ± 0.0146** | **0.4981 ± 0.0144** | **0.4930 ± 0.0097** | 0.5246 ± 0.0108 | **4,315.84 ± 741.74** |

Validation details: 63,249 positive and 95,136 negative labeled points; strict
`CroppedVolumeView` parent reads; `best_f0_5` selects its threshold on the same
validation points (optimistic) while `F0.5@0.5` uses a fixed threshold 0.5.
Effective training time is reconstructed from 2,000 audited `updates.jsonl` rows
per seed because the stored `training_seconds` field is `0.0` after the final
validation-only resume session.

### Post-v1.0.0 follow-up — 3-seed mean-probability ensemble (published in v1.0.1)

`repro/eval_ensemble_validation.py` scores the three released teacher weights
separately on the same 1,891 validation tiles / 158,385 points (single-seed
replication within 4×10⁻⁵ of the published metrics; thresholds within 0.0016;
exported weights are bitwise identical to source checkpoints), then averages
their probabilities (no TTA):

![3-seed ensemble internal validation summary](results/figures/ensemble_summary.svg)

| Model (PHerc1667 internal validation) | AP | Best F0.5 | F0.5@0.5 | Best threshold |
|---|---:|---:|---:|---:|
| Seed 13 | 0.4565 | 0.4824 | 0.4818 | 0.5171 |
| Seed 27 | 0.4846 | 0.5108 | 0.4991 | 0.5369 |
| Seed 42 | 0.4772 | 0.5011 | 0.4981 | 0.5199 |
| Single-seed mean ± sample std | 0.4728 ± 0.0146 | 0.4981 ± 0.0144 | 0.4930 ± 0.0097 | 0.5246 ± 0.0108 |
| **3-seed ensemble** | **0.4777** [0.4081; 0.5397] | **0.5015** [0.4388; 0.5564] | **0.4971** [0.4332; 0.5552] | 0.5290 |

The ensemble is above the single-seed mean and significantly above seed 13
(paired ΔAP +0.0207, 95 % CI [0.0070; 0.0342]), **but below the best single seed
27** (paired ΔAP −0.0067, 95 % CI [−0.0280; +0.0134]; Δbest F0.5 −0.0090, 95 %
CI [−0.0170; −0.0009]). **No ensemble gain is claimed.** Category diagnostics show
weak separation: ensemble mean probability is 0.5295 for ink (63,249 points),
0.4959 for `no_ink` (86,781), 0.5041 for `verso`, 0.5151 for `verso_fibre` and
0.0478 for `air`; raw probabilities are not calibrated. All values are
aggregate-only; JSON: `results/r4_0_ensemble_validation.json` (1,000 paired
spatial block-bootstrap draws, seed 13). This follow-up is published in release
v1.0.1; the weights are unchanged from v1.0.0.

### Post-v1.0.0 follow-up — cheap improvements tested and rejected (published in v1.0.1)

No tested low-cost change was kept; the public weights and headline results are
unchanged. On the same 1,891 tiles / 158,385 points (paired spatial block
bootstrap, 1,000 draws, seed 13):

- **Mirror TTA along x (3-seed probability average):** ensemble AP +0.0038
  [−0.0064; +0.0132], best F0.5 +0.0009 [−0.0035; +0.0060]; seed 42 AP −0.0021;
  only seed 13 F0.5@0.5 is positive (+0.0052 [0.0011; 0.0085]). Rejected.
- **Larger context `view_side=128` (seed 13):** AP 0.4533 vs 0.4565 (Δ −0.0032
  [−0.0104; +0.0053]); best F0.5 +0.0009; 2.37× view compute. Rejected.
- **Loss variants in matched 100-update fine-tunes from seed 13** (control /
  label smoothing 0.1 / 0.5 BCE + 0.5 soft Dice): AP 0.4697 / 0.4695 / 0.4702,
  best F0.5 0.4875 / 0.4873 / 0.4881, F0.5@0.5 0.4863 / 0.4861 / 0.4865.
  Versus matched control, label smoothing is slightly lower on AP (−0.00024) and
  Dice+BCE adds only +0.00052 AP [−0.00006; +0.00104] and +0.00017 F0.5@0.5
  [−0.00273; +0.00311]. The shared control fine-tune gains AP (+0.0132 [0.0024;
  0.0238]) on this single seed but not F0.5 (intervals include zero); no new
  weights are adopted. A matched follow-up on seeds 27 and 42 (control and
  Dice+BCE only) gave Dice-vs-control ΔAP +0.00034 [−0.00014; +0.00083] and
  +0.00035 [−0.00044; +0.00113], with seed 27 F0.5@0.5 lower (−0.00266
  [−0.00484; −0.00052]); control-vs-base ΔAP +0.00097 [−0.00687; +0.00793]
  (seed 27) and +0.00745 [+0.00002; +0.01505] (seed 42); best F0.5 intervals
  include zero on both, and fixed-threshold F0.5@0.5 is positive only on seed 27
  (+0.00604 [+0.00166; +0.01045]) while seed 42 includes zero (+0.00353
  [−0.00077; +0.00763]). The fine-tune gain is inconsistent across seeds and
  the loss change is negligible; nothing adopted.

Aggregate-only JSON: `results/r4_0_cheap_improvement_tests.json`; details and
limits in `LIMITATIONS_AND_NEGATIVES.md` (`LIM-16`). No R4.1, PHerc0139 or
Paris4 access.

### Post-v1.0.0 follow-up — surface 3D→2D variant (rejected, published in v1.0.1)

A surface 3D→2D depth-aggregated variant was prepared and tested on the same
frozen PHerc1667 validation points. Each 128³ CT tile is projected onto a local
tangent plane (normal from the smoothed CT structure tensor), an 80×80 grid at
3-voxel spacing samples 97 depth steps, the papyrus surface is detected along
each ray, and CT is aggregated in a ±3-voxel slab into 7 channels. Dense
pseudo-labels are the public R4.0 3-seed teacher probabilities averaged over
±2 voxels around the detected surface on the same grid. Three small 2D U-Nets
(880,297 parameters, 80 epochs, BCE on soft dense targets) were trained from
scratch on 320 safe train seed-only tiles (no validation tile or 26-neighbour
tile used); validation inference uses CT projection only.

| Model | AP | Best F0.5 | F0.5@0.5 |
|---|---:|---:|---:|
| R4.0 3-seed ensemble | 0.4777 | 0.5015 | 0.4971 |
| Surface 2D seed 13 | 0.3988 | 0.4578 | 0.4543 |
| Surface 2D seed 27 | 0.3987 | 0.4580 | 0.4532 |
| Surface 2D seed 42 | 0.3980 | 0.4580 | 0.4536 |
| **Surface 2D ensemble** | **0.3984** | **0.4580** | **0.4535** |

Paired spatial block bootstrap (1,043-vox blocks, 229 blocks, 1,000 draws, seed
13): surface ensemble minus R4.0 3-seed ensemble ΔAP −0.0796 [−0.1161;
−0.0461], Δbest F0.5 −0.0436 [−0.0692; −0.0198], ΔF0.5@0.5 −0.0437 [−0.0654;
−0.0234]; versus best R4.0 seed 27 ΔAP −0.0863 [−0.1259; −0.0506]. On these
labeled points the ensemble AP (0.3984) equals validation prevalence (0.3993)
and F0.5@0.5 (0.4535) equals the all-positive baseline (≈0.4539): near
no-skill. Rejected: clearly below R4.0 on every metric and seed; no weights or
headline metrics changed. Aggregate-only JSON: `results/r4_0_surface3d2d_variant.json`; details
and limits in `LIMITATIONS_AND_NEGATIVES.md` (`LIM-17`). No R4.1, PHerc0139 or
Paris4 access.

### Secondary patch-size sensitivity — not the primary result

Same 32 fixed tiles selected by highest ink prevalence on a 256-vox grid
(14,996 labeled points per evaluation, 3 seeds):

![Secondary patch-size sensitivity](results/figures/patch_sensitivity.svg)

| Patch | AP mean ± std | Best F0.5 mean ± std |
|---:|---:|---:|
| 256 vox (0.614 mm) | 0.97755 ± 0.00165 | 0.98164 ± 0.00024 |
| 512 vox (1.228 mm) | 0.97710 ± 0.00128 | 0.98179 ± 0.00017 |

**Caveat:** `top_ink_on_256_tile_grid_v1` selects very high-prevalence tiles, so
these values are **not comparable** with the primary all-1,891-tile patch-128
result and are **not holdout**. They are reported only as a secondary diagnostic.

### Qualitative example — one real validation tile (illustrative only)

![Aggregate qualitative example on one PHerc1667 validation tile](results/figures/qualitative_example.svg)

`repro/qualitative_example.py` runs the seed-13 teacher on CPU for one
deterministic mixed-label PHerc1667 validation tile: among patch-128 tiles with
at least 30 positive and 30 negative labeled points, the tile whose total point
count is closest to the candidate median (tie-break by tile key; key/bbox not
published). The selected tile has 195 labeled points (90 ink / 105 background).
On this single tile: AP **0.949**, F0.5@0.5 **0.871**, best F0.5 **0.895** at
threshold 0.453; mean predicted probability is **0.531** for ink and **0.125**
for background. The chart publishes only aggregate bins and class means: no raw
CT scans, labels, coordinates, per-point scores or prediction maps are included.
**This single tile is illustrative only**, selected by rule rather than outcome;
it is not a performance estimate. The full 1,891-tile validation above remains
the evidence.

Reproduce locally on CPU (never PHerc0139 holdout or `PHerc. Paris. 4`). This
requires the public PHerc1667 volume, the frozen split JSON, the frozen data
manifest JSON and the frozen source labels Parquet in the governed layout
described in `code/experiments/island1/README_REPRODUCTION.md`; on another
machine, update the path constants in `code/experiments/island1/split_guard.py`
as documented there. The script is pinned to the released seed-13 teacher weight
(identical in v1.0.0 and v1.0.1).

```bash
python repro/qualitative_example.py \
  --split-json <frozen_split.json> --labels <frozen_labels.parquet> \
  --weights weights/r4_0_seed13_teacher.pt --device cpu \
  --out-json <local>/qualitative_example.json \
  --out-panel <local>/qualitative_example_LOCAL_ONLY.svg
```

`--out-json` reproduces the aggregate values. `--out-panel` writes a
**local-only** three-panel SVG (CT slice, labeled points, predicted probability)
and is refused inside the package; never redistribute that panel.

## What this contribution adds

1. **A direct 3D ink model with open weights.** The R4.0 model predicts ink on
   arbitrary small 3D crops (0.307 mm evaluation patch, far below the 2.5 mm
   maximum crop of the separate 3D Ink Detection Prize) without requiring a surface segmentation or 2D render at inference.
   Three independent seeds and their EMA-teacher weights are included.
2. **A strict, fail-closed validation protocol.** Frozen PHerc1667 split hashes,
   exact row/point/tile counts, zero PHerc0139/`PHerc. Paris. 4` rows, strict crop
   clipping inside `CroppedVolumeView`, 2.5 mm spatial block bootstrap, and
   audited training logs.
3. **Reproducible evaluation and audit code.** R4.0/R4.1 aggregators, update-log
   audit, sensitivity evaluator, paired block-bootstrap analysis and comparison
   scripts are included with CPU tests and offline release checks.
4. **Explicit limitations and negatives.** Internal single-scroll validation,
   in-sample threshold selection, high-prevalence sensitivity tiles, the partial
   R4.1 status, and the pre-registered `NOT_ESTABLISHED` PHerc0841 external
   decision are documented rather than hidden.

### Why it can help read the scrolls

Direct 3D ink probability gives a surface-independent signal that can be computed
once per local CT cube and later sampled on any segmented surface. A compact,
open, reproducible 3D baseline with exact training/evaluation contracts lowers
the cost of testing new scrolls and of comparing future 3D ink models. This is a
building block toward reading, **not** a demonstration of readable letters.

## Package contents

| Path | Role |
| :--- | :--- |
| `README.md` | Entry point, real results, quick start, limits, license. |
| `TECHNICAL_REPORT.md` | Method, data governance, validation protocol, results, reproduction. |
| `LIMITATIONS_AND_NEGATIVES.md` | Numbered limits (`LIM-01`…`LIM-22`) and non-claims. |
| `SUBMISSION_GUIDE.md` | Publication/submission checklist and ready-to-paste English form text (French guide). |
| `FINAL_SUBMISSION_DOSSIER.md` | Dossier final vérifié : règles et dates officielles, liens publics, champs exacts du formulaire, texte à coller et checklist. |
| `DISCORD_POST.md` | Draft community post (not sent). |
| `results/r4_0_3seed_summary.json` | Sanitized per-seed and aggregate metrics, counts, provenance hashes. |
| `results/r4_0_config.json` | Model and validation configuration; public data hashes. |
| `results/r4_0_training_diagnostics.json` | Effective training times and update-log audit. |
| `results/r4_0_sensitivity_summary.json` | Secondary top-ink patch sensitivity with caveat. |
| `results/r4_0_qualitative_example.json` | Aggregate-only single-tile qualitative example (no raw data/coordinates/scores). |
| `results/r4_0_ensemble_validation.json` | Local follow-up: 3-seed mean-probability ensemble metrics, paired spatial block bootstrap and category diagnostic. |
| `results/r4_0_cheap_improvement_tests.json` | Post-v1.0.0 negative follow-up (published in v1.0.1): mirror TTA, label smoothing, Dice+BCE and larger view context, plus seeds 27/42 fine-tune follow-up; no change adopted (`LIM-16`). |
| `results/r4_0_surface3d2d_variant.json` | Post-v1.0.0 negative follow-up (published in v1.0.1): surface 3D→2D depth-aggregated variant with dense R4.0 pseudo-labels; rejected (`LIM-17`). |
| `results/weights_verification.json` | CPU synthetic forward and bitwise source-equivalence report for all 6 weights. |
| `results/r4_1_status.json` | R4.1 status: partial 2/3 seeds, exploratory only, no weights, no promotion claim. |
| `results/r4_1_partial_summary.json` | R4.1 partial 2-seed exploratory aggregates. |
| `results/r4_2_config.json` | Sanitized extract of the R4.2 pre-registered configuration (`config_sha256` field = SHA-256 `5760d43b…` of the original private config, not of this sanitized extract). |
| `results/r4_2_3seed_summary.json` | R4.2 per-seed and aggregate metrics, counts, pre-registered success verdict, hashes and exported-weight records. |
| `results/external_eval_pherc0841.json` | Pre-registered zero-shot PHerc0841 external evaluation, paired bootstrap and decision (`NOT_ESTABLISHED`). |
| `results/external_eval_pherc0841_r4_0_diagnostics.json` | Aggregate-only post-hoc diagnostics of the R4.0 PHerc0841 baseline. |
| `results/external_eval_fragments_2d_diagnostic.json` | Secondary 2D fragments fallback (diagnostic only, not holdout). |
| `results/figures/*.svg` | Aggregate-only SVG figures (6) regenerated from result JSON. |
| `weights/r4_0_seed{13,27,42}_teacher.pt` | Unchanged compact inference-only R4.0 EMA teacher weights (97.7 MiB each). |
| `weights/r4_2_seed{13,27,42}_teacher.pt` | New verified R4.2 EMA teacher weights (97.7 MiB each; 128³ input view). |
| `code/experiments/island1/` | Frozen source snapshot of training, evaluation, aggregators, audits and tests. |
| `code/vendor/vesuvius/` | Vendored public `stos` model/data/inference modules used by the scripts. |
| `repro/` | Offline verifier, weight smoke test, figure/result builders, single-tile qualitative script, 3-seed ensemble evaluation script, requirements, sealing script. |
| `MANIFEST.json`, `CHECKSUMS.sha256` | Package manifest and SHA-256 checksums. |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | MIT for original code, docs, aggregate results and exported weights; underlying data CC BY-NC 4.0 (not redistributed). |

## Quick start (CPU only, no scan access)

The `.pt` weight files are excluded from git to keep the repository small (each
is below 100 MiB). From a fresh clone of v1.1.0, first download the six weights
from the repository's [v1.1.0 Releases page](https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.1.0)
into `weights/` (or see `weights/README.md`), then install the CPU dependencies
and verify:

```bash
# 1. Download the 3 unchanged R4.0 and 3 new R4.2 teacher weights into weights/
#    Option with GitHub CLI: gh release download v1.1.0 --dir weights --pattern 'r4_*_teacher.pt'
python -m pip install -r repro/requirements-cpu.txt
python repro/verify_release.py
python repro/smoke_weights_cpu.py --weights-dir weights
```

Expected: `RELEASE_VERIFY_PASS` and `WEIGHTS_VERIFICATION_PASS`. The release
verifier checks every file listed in the manifest, including all six weights;
`verify_release.py` fails with a clear missing-file message if they were not
downloaded first.

### Regenerate aggregate figures

```bash
python repro/build_figures.py
```

This reads only the sanitized result JSON files and rewrites the six SVG figures
deterministically. Re-seal checksums with `python repro/seal_manifest.py` after
any intentional edit.

### Load a weight and run a synthetic forward (CPU)

```python
import sys
sys.path[:0] = ["code/vendor", "code/experiments/island1"]
import torch
from vesuvius.ink_detection.stos.model import load_checkpoint

model, ckpt = load_checkpoint("weights/r4_0_seed13_teacher.pt", weights="teacher", device="cpu")
model.eval()
ct = torch.zeros((1, 96, 96, 96), dtype=torch.float32)
valid = torch.ones((1, 96, 96, 96), dtype=torch.bool)
spacing = torch.tensor([2.399], dtype=torch.float32)
with torch.inference_mode():
    field = model(ct, valid, spacing)  # [1, 48, 24, 24, 24]
print(tuple(field.shape), bool(torch.isfinite(field).all()))
```

For the R4.2 weights use a `128³` input view (same code and spacing): the
synthetic output shape is `[1, 48, 32, 32, 32]`.

For inference on a public CT volume, the vendored upstream
`vesuvius.ink_detection.stos.infer` CLI accepts the exported checkpoint with
`--weights teacher`; install the full data stack in `repro/requirements-full.txt`
and pass a public volume and bbox. The package's own real-data tests were done on
PHerc1667 validation only; no holdout or `PHerc. Paris. 4` volume is included or
required.

## Reproducibility and data access

This package **does not redistribute raw CT scans, labels, label coordinates,
per-point scores, or per-tile prediction maps**. The Vesuvius Challenge data
terms prohibit redistribution without written approval. The public volume URL
used by the validation is recorded in `results/r4_0_config.json`; the frozen
split/labels hashes are recorded there and enforced by `split_guard.py`.

Full retraining or full re-evaluation requires the public Vesuvius data and the
frozen split JSON, fetched separately by the user under the Vesuvius terms.
`code/experiments/island1/README_REPRODUCTION.md` lists the source layout and
entry points. The offline release verifier and exported-weight equivalence test
run without any scan access.

## Limitations in one paragraph

These results are an **internal validation on one scroll (PHerc1667)**, with
3 seeds, on sparse labeled points, not a holdout and not a cross-scroll test.
`best_f0_5` threshold selection is optimistic; the secondary patch-size numbers
use high-prevalence top-ink tiles and are not comparable to the primary result.
R4.2 meets its pre-registered **internal** success criterion but remains
single-scroll PHerc1667 internal validation (not holdout, not cross-scroll, not
readable text). R4.1 is partial (2 of 3 seeds), exploratory only, with no weights
and no promotion claim (`LIM-18`). On PHerc0841, the pre-registered external
decision is **NOT_ESTABLISHED**: R4.2 directionally improves AP over the
near-chance R4.0 baseline (+0.0235 [0.0081; 0.0401], 3/3 segments positive) but
the pooled ΔAUROC 95 % CI lower bound is −0.0006 and absolute external
performance remains near chance (`LIM-20`). The 2D fragments fallback is
diagnostic only (`LIM-21`). The post-v1.0.0 3-seed ensemble test is incremental
over the single-seed mean but below the best single seed 27 (no ensemble gain
claimed), and aggregate category means show weak separation of ink from
`no_ink`/`verso_fibre` (raw probabilities are not calibrated). Post-v1.0.0
cheap improvement tests (mirror TTA, label smoothing, Dice+BCE, larger view
context) gave no robust gain and nothing was adopted (`LIM-16`); a post-v1.0.0
surface 3D→2D depth-aggregated variant trained on dense R4.0 pseudo-labels was
also clearly negative (`LIM-17`). The public `stos` model saw the PHerc1667
validation scribbles during its 6-scroll training, so no clean comparison to it
is claimed. No readable text, letter, sentence or scroll-level prize claim is
made. See `LIMITATIONS_AND_NEGATIVES.md`.

## License and data terms

- **Original code, documentation, aggregate results and exported trained model
  weights:** **MIT** (`LICENSE`), following the public Vesuvius Challenge model
  release practice (MIT model weights with underlying CT data kept CC BY-NC 4.0).
  This keeps the contribution under a standard open-source license for the Progress Prizes.
- **Underlying Vesuvius Challenge data** (not redistributed): **CC BY-NC 4.0**
  with attribution; see `THIRD_PARTY_NOTICES.md`. Redistribution of data requires
  written approval. No raw scans, labels, coordinates or per-point predictions
  are included.
- **Vendored `stos` modules:** public Vesuvius Challenge tooling from
  `ScrollPrize/villa` under **MIT** (`code/vendor/vesuvius/LICENSE`); see
  `THIRD_PARTY_NOTICES.md` for provenance and local modifications.
- No raw CT scans, label files, coordinates or per-point predictions are
  redistributed. No `PHerc. Paris. 4` data was accessed. `PHerc0139` was never
  evaluated or opened; the holdout remains untouched.

## Citation

If you use this package or its results, cite:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà,
> Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson,
> Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader,
> C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of
> Herculaneum Papyri*. Vesuvius Challenge.

and cite this package by its repository URL:
<https://github.com/toskaman/vesuvius-progress-2026-island1-r4>.

## Submission status

- Progress Prizes rules (current official page): <https://vesuviuschallenge.org/prizes>
- FAQ: <https://vesuviuschallenge.org/faq>
- December 2026 deadline: **2026-12-31 23:59 Pacific** = **2027-01-01 07:59 UTC** = **2027-01-01 08:59 CET**.
- Public repository: <https://github.com/toskaman/vesuvius-progress-2026-island1-r4>.
- Current public release: v1.1.0 (published 2026-12-21 UTC) with the R4.2
  results/weights, R4.1 partial status, PHerc0841 external evaluation
  (`NOT_ESTABLISHED`), and the six weight assets (three unchanged R4.0 + three
  new R4.2):
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.1.0>.
- Previous releases: v1.0.1 with the post-v1.0.0 additions and the three R4.0
  weight assets (identical to v1.0.0):
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.1>.
- Official form: [December 2026 Progress Prizes](https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform); fields and exact paste text in `FINAL_SUBMISSION_DOSSIER.md`.
- **No prize submission has been sent automatically.** The author must submit
  the official form.
