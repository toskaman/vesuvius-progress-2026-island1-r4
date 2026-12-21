# Draft Discord post (v1.1.0 published; post NOT sent)

> **Draft status:** the public repository and releases `v1.0.0`, `v1.0.1` and
> `v1.1.0` are live. **v1.1.0 was published on 2026-12-21 UTC.** This post is
> not sent. v1.1.0 adds R4.2 (pre-registered 3-seed internal follow-up, AP
> 0.5478 ± 0.0059, three new verified weights), the R4.1 partial 2-of-3
> exploratory status, and the clean zero-shot PHerc0841 external evaluation
> (pre-registered decision `NOT_ESTABLISHED`).

**Title:** Open-weight 3D ink detector (R4.0 + R4.2) + strict PHerc1667 validation and zero-shot PHerc0841 evaluation

Hi everyone — I published a small reproducible 3D ink detection project for the
December Progress Prizes:

**Repository:** https://github.com/toskaman/vesuvius-progress-2026-island1-r4
**Current public release:** v1.1.0, with six verified compact EMA-teacher
checkpoints (97.7 MiB each, 3 R4.0 + 3 R4.2):
https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.1.0

What it is:
- Direct 3D ink probability from small CT views, no segmentation at inference.
  R4.0 uses 96³ views; R4.2 uses 128³ views; evaluation patch 128³ = 0.307 mm,
  far below the 2.5 mm maximum crop of the separate 3D Ink Detection Prize.
- Trained on PHerc1667 seed-only scribbles; 3 seeds (13/27/42), 25.6 M params.
- R4.0 (unchanged): all 1,891 internal PHerc1667 validation tiles, AP 0.4728 ±
  0.0146, best F0.5 0.4981 ± 0.0144, F0.5@0.5 0.4930 ± 0.0097.
- R4.2 (v1.1.0, pre-registered 8,000-update fine-tune, view 128³):
  internal validation AP 0.5478 ± 0.0059, best F0.5 0.5355 ± 0.0037, F0.5@0.5
  0.5290 ± 0.0008; mean ΔAP vs R4.0 +0.0750 ± 0.0201. Pre-registered internal
  success criteria met (mean AP ≥ 0.5000 and ΔAP ≥ +0.0200).
- Clean zero-shot PHerc0841 external evaluation (3 segments, 9 label-only
  windows, 588,976 points): R4.2 vs R4.0 ΔAP +0.0235 [0.0081; 0.0401], ΔAUROC
  +0.0136 [−0.0006; +0.0278], ΔF0.5@0.5 +0.0053. Pre-registered decision is
  **NOT_ESTABLISHED** (AUROC CI lower bound is negative); R4.0 was near chance
  on PHerc0841, and no external gain or absolute external usefulness is claimed.
- R4.1 is partial (2 of 3 seeds), exploratory only, no weights, no promotion.
- Full evaluation/audit code, CPU tests, offline package verification, figures
  regenerated from sanitized JSON, and explicit limitations.

Important limits:
- Internal validation on one scroll only — NOT holdout, NOT cross-scroll, and NO
  readable-text claim.
- Best-F0.5 threshold is selected in-sample; the secondary 32-tile top-ink
  patch-size sensitivity is high-prevalence and not comparable to the primary
  result.
- PHerc0139 was never evaluated/opened and no PHerc. Paris. 4 data was accessed.
- Raw scans/labels/coordinates/per-point scores are not redistributed; code,
  docs, aggregate results and exported weights are MIT (underlying Vesuvius
  data remain CC BY-NC 4.0 with attribution).

Feedback, bug reports and reuse on public data are welcome. Thanks!
