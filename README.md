# Vesuvius Progress Prizes — Island 1: R4.0 3D ink detector (seed-only baseline, 3 seeds)

**Status of this package:** published on GitHub on 2026-12-16 as
[`toskaman/vesuvius-progress-2026-island1-r4`](https://github.com/toskaman/vesuvius-progress-2026-island1-r4)
with the three weight files in
[release v1.0.0](https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.0),
for the December 2026 Vesuvius Challenge **Progress Prizes**. The official prize
form has **not** been submitted yet; see `SUBMISSION_GUIDE.md`.
The R4.1 (seed + grown) follow-up is **not complete and not reported here**.

This package contributes an open, reproducible **3D ink detection baseline** that
predicts ink directly inside small 3D CT crops, with **no surface segmentation at
inference**. It includes three trained R4.0 models (seeds 13, 27, 42), a strict
spatial-validation report, compact inference weights, evaluation code, offline
checks, and explicit limits.

> **Scope warning.** All scores are **internal validation on PHerc1667**, not a
> holdout, not cross-scroll, and **not a readable-text claim**. PHerc0139 was not
> evaluated or opened. No `PHerc. Paris. 4` data was accessed (publication
> reservation until 2027-06-25 respected).

## At a glance

| Item | Value |
| :--- | :--- |
| Task | Ink probability at labeled 3D voxels directly from CT |
| Input view | 96³ voxels (0.230 mm), one CT channel + papyrus valid mask |
| Evaluation crop | 128 voxels = **0.307 mm** per side (limit: 2.5 mm = 1,042 vox) |
| Model | 3D residual U-Net (`stos`), spacing-conditioned norms, 25,576,416 parameters |
| Training data | PHerc1667 seed scribbles only: 5,081 rows / 776,978 points |
| Seeds | 13, 27, 42 (2,000 updates each, batch 4, EMA teacher) |
| Validation | PHerc1667 internal validation: 1,119 rows / 158,385 points / **1,891 tiles** |
| Metrics | AP **0.4728 ± 0.0146**; best F0.5 **0.4981 ± 0.0144**; F0.5@0.5 **0.4930 ± 0.0097** |
| Bootstrap | Spatial blocks of 1,043 vox (2.502 mm), 229 blocks, 1,000 draws, seed 13 |
| Weights | 3 compact EMA-teacher files, 97.7 MiB each, under GitHub's 100 MiB file limit |
| Governance | Zero PHerc0139 evaluation; zero holdout; zero `PHerc. Paris. 4`; raw data not redistributed |

## Real R4.0 results (PHerc1667 internal validation)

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

## What this contribution adds

1. **A direct 3D ink model with open weights.** The R4.0 model predicts ink on
   arbitrary small 3D crops (0.307 mm evaluation patch, far below the 2.5 mm
   limit) without requiring a surface segmentation or 2D render at inference.
   Three independent seeds and their EMA-teacher weights are included.
2. **A strict, fail-closed validation protocol.** Frozen PHerc1667 split hashes,
   exact row/point/tile counts, zero PHerc0139/`PHerc. Paris. 4` rows, strict crop
   clipping inside `CroppedVolumeView`, 2.5 mm spatial block bootstrap, and
   audited training logs.
3. **Reproducible evaluation and audit code.** R4.0/R4.1 aggregators, update-log
   audit, sensitivity evaluator, paired block-bootstrap analysis and comparison
   scripts are included with CPU tests and offline release checks.
4. **Explicit limitations and negatives.** Internal single-scroll validation,
   in-sample threshold selection, high-prevalence sensitivity tiles, and R4.1
   not being reported are documented rather than hidden.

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
| `LIMITATIONS_AND_NEGATIVES.md` | Numbered limits (`LIM-01`…`LIM-11`) and non-claims. |
| `SUBMISSION_GUIDE.md` | Publication/submission checklist and ready-to-adapt English form text (French guide). |
| `DISCORD_POST.md` | Draft community post (not sent). |
| `results/r4_0_3seed_summary.json` | Sanitized per-seed and aggregate metrics, counts, provenance hashes. |
| `results/r4_0_config.json` | Model and validation configuration; public data hashes. |
| `results/r4_0_training_diagnostics.json` | Effective training times and update-log audit. |
| `results/r4_0_sensitivity_summary.json` | Secondary top-ink patch sensitivity with caveat. |
| `results/weights_verification.json` | CPU synthetic forward and bitwise source-equivalence report. |
| `results/r4_1_status.json` | Explicit statement that R4.1 is not reported in this snapshot. |
| `results/figures/*.svg` | Aggregate-only SVG figures regenerated from result JSON. |
| `weights/r4_0_seed{13,27,42}_teacher.pt` | Compact inference-only EMA teacher weights (97.7 MiB each). |
| `code/experiments/island1/` | Frozen source snapshot of training, evaluation, aggregators, audits and tests. |
| `code/vendor/vesuvius/` | Vendored public `stos` model/data/inference modules used by the scripts. |
| `repro/` | Offline verifier, weight smoke test, figure/result builders, requirements, sealing script. |
| `MANIFEST.json`, `CHECKSUMS.sha256` | Package manifest and SHA-256 checksums. |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | MIT for original code, docs, aggregate results and exported weights; underlying data CC BY-NC 4.0 (not redistributed). |

## Quick start (CPU only, no scan access)

The `.pt` weight files are excluded from git to keep the repository small (each
is below 100 MiB). From a fresh clone, first download the three weights from the
repository's [Releases page](https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.0)
into `weights/` (or see `weights/README.md`), then install the CPU dependencies
and verify:

```bash
# 1. Put r4_0_seed13_teacher.pt, r4_0_seed27_teacher.pt and r4_0_seed42_teacher.pt in weights/
#    Option with GitHub CLI: gh release download v1.0.0 --dir weights --pattern 'r4_0_seed*_teacher.pt'
python -m pip install -r repro/requirements-cpu.txt
python repro/verify_release.py
python repro/smoke_weights_cpu.py --weights-dir weights
```

Expected: `RELEASE_VERIFY_PASS` and `WEIGHTS_VERIFICATION_PASS`. The release
verifier checks every file listed in the manifest, including the three weights;
`verify_release.py` fails with a clear missing-file message if they were not
downloaded first.

### Regenerate aggregate figures

```bash
python repro/build_figures.py
```

This reads only the sanitized result JSON files and rewrites the two SVG figures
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
The model is a seed-only baseline; the pre-registered seed+grown R4.1 follow-up
is not yet complete and no R4.1 gain is claimed. No readable text, letter,
sentence or scroll-level prize claim is made. See `LIMITATIONS_AND_NEGATIVES.md`.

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

- Progress Prizes rules: <https://scrollprize.org/prizes>
- December 2026 deadline: **2026-12-31 23:59 Pacific** (2027-01-01 08:59 CET).
- Public repository: <https://github.com/toskaman/vesuvius-progress-2026-island1-r4>.
- Release v1.0.0 with the three weight assets:
  <https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.0>.
- Official form: see `SUBMISSION_GUIDE.md`.
- **No prize submission has been sent automatically.** The author must submit
  the official form.
