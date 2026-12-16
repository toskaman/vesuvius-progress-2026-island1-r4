# Draft Discord post (repository and release v1.0.0 are live; post not sent)

**Title:** Open-weight 3D ink detector baseline (R4.0, 3 seeds) + strict PHerc1667 internal validation

Hi everyone — I published a small reproducible 3D ink detection baseline for the
December Progress Prizes:

**Repository:** https://github.com/toskaman/vesuvius-progress-2026-island1-r4
**Weights:** 3 compact EMA-teacher checkpoints (97.7 MiB each) on the Releases page.

What it is:
- Direct 3D ink probability from 96³ CT views, no segmentation at inference.
- 128³ evaluation patch = 0.307 mm, well below the 2.5 mm limit.
- Trained on PHerc1667 seed-only scribbles; 3 seeds (13/27/42), 25.6 M params.
- All 1,891 internal PHerc1667 validation tiles: AP 0.4728 ± 0.0146, best F0.5
  0.4981 ± 0.0144; F0.5@0.5 = 0.4930 ± 0.0097. Spatial block bootstrap (2.5 mm
  blocks, 1,000 draws, seed 13).
- Full evaluation/audit code, CPU tests, offline package verification, figures
  regenerated from sanitized JSON, and explicit limitations.

Important limits:
- Internal validation on one scroll only — NOT holdout, NOT cross-scroll, and NO
  readable-text claim.
- Best-F0.5 threshold is selected in-sample; the secondary 32-tile top-ink
  patch-size sensitivity is high-prevalence and not comparable to the primary
  result.
- PHerc0139 was never evaluated/opened and no PHerc. Paris. 4 data was accessed.
- Raw scans/labels/coordinates are not redistributed; code, docs, aggregate
  results and exported weights are MIT (underlying Vesuvius data remain
  CC BY-NC 4.0 with attribution).

Feedback, bug reports and reuse on public data are welcome. Thanks!
