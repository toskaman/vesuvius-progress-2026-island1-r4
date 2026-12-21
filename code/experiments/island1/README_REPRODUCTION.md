# Source snapshot and full-data reproduction notes

This directory is a frozen snapshot of the Island 1 Cycle 4 scripts used to
produce the R4.0 results in `../../../results/`. It is intentionally separate
from the sealed Island 4 repository. No raw scans, labels, coordinates, splits or
per-point predictions are included.

## Files

| File | Role |
| :--- | :--- |
| `train_r4_3d.py` | Native `stos` 3D training with strict split guards, EMA teacher, checkpoints, validation hook. |
| `r4_eval.py` | Strict crop evaluator (`CroppedVolumeView`), AP / F0.5 / F0.5@0.5 and spatial block bootstrap. |
| `split_guard.py` | Frozen split/label hash verifier; PHerc1667-only derived labels; zero PHerc0139 / zero Paris4 rules. |
| `make_pherc1667_labels.py` | One-time streaming derivation of the PHerc1667-only labels Parquet (hashes/counts). |
| `export_training_coordinates.py` | Read-only audit export of exact R4.0 seed training coordinates (not redistributed here). |
| `r4_updates_audit.py` | Audit of 2,000-row `updates.jsonl`, resume boundaries and effective training time reconstruction. |
| `aggregate_r4_results.py` | Fail-closed R4.0 3-seed aggregation (schemas `v1`/`v2`). |
| `aggregate_r4_1_results.py` | Strict R4.1 3-seed aggregation (seed+grown); v1.1.0 reports only the partial 2/3 exploratory aggregate, no R4.1 weights. |
| `r4_sensitivity_eval.py` | Secondary patch-size sensitivity (`top_ink` and `stratified` selection rules). |
| `compare_r4_1_vs_r4_0.py` | Pre-registered CPU comparison R4.1 vs R4.0 with paired-bootstrap linkage. |
| `r4_paired_block_bootstrap.py` | CPU paired spatial block bootstrap; `--score` GPU cache builder (refuses until `PIPELINE_DONE`). |
| `wait_and_compare_r4_1_vs_r4_0.sh` | Waiter for `PIPELINE_DONE` + comparison launcher. |
| `tests_*.py` | Synthetic-fixture CPU tests (not real-data evidence). |
| `../../vendor/vesuvius/` | Public `stos` model/data/inference/volume I/O modules (MIT; see `THIRD_PARTY_NOTICES.md`). |

## Data prerequisites

The scripts enforce **exact SHA-256 hashes** of the frozen split and labels. Those
files are governed by the Vesuvius Challenge data terms and are **not** included:

- split JSON SHA-256 `5cc98c0d…` (core `5e055c9a…`)
- source labels SHA-256 `098b0d98…` (PHerc1667-only derived `388329f1…`)

`split_guard.py` currently defaults to the private worktree root `G:/Papyrus`
(a legacy local path inherited from the v1.0.1 source snapshot; it is not a
release requirement). For another machine, update `ROOT`, `SPLIT_PATH`,
`MANIFEST_PATH`, `LABELS_PATH`, `PHERC1667_LABELS_PATH` and
`PHERC1667_LABELS_META_PATH` in `split_guard.py` (or mount the governed data at
those paths). `train_r4_3d.py` also accepts
`--split-json` and `--labels`. `make_pherc1667_labels.py` and
`export_training_coordinates.py` have their own path constants at the top of the
file.

The PHerc1667 volume URL and spacing validation are hard-coded in the training
and evaluation code; the public URL is recorded in `results/r4_0_config.json`.
No PHerc0139 or `PHerc. Paris. 4` path is needed for R4.0.

## Original R4.0 run shape (per seed 13, 27, 42)

```bash
# Example for seed 13; repeat with 27 and 42 in separate --run-dir directories.
PYTHONPATH="../../vendor:$PYTHONPATH" python train_r4_3d.py \
  --mode r4.0 --seed 13 --updates 2000 --batch-size 4 --view-side 96 \
  --learning-rate 3e-4 --spacing-um 2.399 --standardization view --workers 0 \
  --cache-dir <cache_train> --cache-max-gb 50 --val-cache-dir <cache_val> \
  --run-dir <r4_0_root>/seed_13 --checkpoint-every 250 --audit-every 100 \
  --validate --val-patch-side 128 --val-bootstrap-draws 1000 \
  --val-bootstrap-seed 13 --split-json <split.json> --labels <labels.parquet>
```

R4.0 writes `checkpoint-2000.pt` (student + EMA teacher + optimizer),
`validation_eval.json`, `r4_metrics.json`, `updates.jsonl`, `split_report.json`
and `settings.json`. Note: the stored `training_seconds` in `r4_metrics.json` is
`0.0` for the validation-only final session; effective time is reconstructed
from `updates.jsonl` by `r4_updates_audit.py`.

Aggregation and secondary sensitivity (CPU aggregation; GPU for sensitivity):

```bash
PYTHONPATH="../../vendor:$PYTHONPATH" python aggregate_r4_results.py \
  --root <r4_0_root> --out-json <out>/r4_0_3seed_summary.json \
  --out-md <out>/R4_0_3SEED_RESULTS.md

PYTHONPATH="../../vendor:$PYTHONPATH" python r4_sensitivity_eval.py \
  --root <r4_0_root> --selection-rule top_ink --tile-grid 256 \
  --patch-sides 256 512 --dry-run   # remove --dry-run to execute on GPU when idle
```

The secondary run uses only 32 high-prevalence tiles; see
`LIMITATIONS_AND_NEGATIVES.md` (`LIM-05`). For a stratified diagnostic on R4.1,
use `--selection-rule stratified --tile-grid 128 --patch-sides 128 256 512`
after `PIPELINE_DONE` only.

## Tests (synthetic fixtures, CPU)

From this directory with vendored code on `PYTHONPATH`:

```bash
PYTHONPATH="../../vendor:$PYTHONPATH" python tests_r4_compliance.py
PYTHONPATH="../../vendor:$PYTHONPATH" python tests_compare_r4.py
PYTHONPATH="../../vendor:$PYTHONPATH" python tests_paired_bootstrap.py
PYTHONPATH="../../vendor:$PYTHONPATH" python tests_r4_1_compact.py
```

These tests use synthetic data and temporary files; passing them is not evidence
of real-data performance. Real R4.0 metrics are in `../../../results/`.

## Post-v1.0.0 follow-up: 3-seed ensemble (published in v1.0.1)

After the public v1.0.0 release (results published in v1.0.1), `repro/eval_ensemble_validation.py` scores the
three exported teacher weights on all 1,891 validation tiles and analyzes the
mean-probability ensemble with the same frozen labels and paired spatial block
bootstrap (1,000 draws, seed 13). It enforces the same PHerc1667-only safeguards,
refuses PHerc0139/holdout/Paris4 paths, and verifies exact split/labels and
weight SHA-256 hashes. Scoring needs the public PHerc1667 volume and governed
frozen split/labels in the layout described above; score caches stay outside the
package (`*.npz` is forbidden in the release). CPU analysis needs the cached
`.npz` score files plus the governed frozen split/labels (read-only via
`split_guard`) for hash verification and the aggregate category diagnostic; no
volume or GPU is needed for analysis.

```bash
# GPU scoring (run from code/experiments/island1; keep caches outside the package)
PYTHONPATH="../../vendor:.:$PYTHONPATH" python ../../../repro/eval_ensemble_validation.py \
  --score --device cuda --batch-size 8 --weights-dir ../../../weights \
  --scores-dir <local>/ensemble_eval/val_scores --cache-dir <local>/ensemble_eval/cache_val

# CPU analysis -> aggregate JSON (reproduces results/r4_0_ensemble_validation.json)
PYTHONPATH="../../vendor:.:$PYTHONPATH" python ../../../repro/eval_ensemble_validation.py \
  --scores-dir <local>/ensemble_eval/val_scores \
  --out-json ../../../results/r4_0_ensemble_validation.json
```

Result: ensemble AP 0.4777 [0.4081; 0.5397], best F0.5 0.5015, F0.5@0.5 0.4971,
incremental over the single-seed mean (AP 0.4728 ± 0.0146) but below the best
single seed 27 (AP 0.4846, best F0.5 0.5108, F0.5@0.5 0.4991); no ensemble gain
is claimed. Category diagnostics show weak ink/negative separation (see
`LIMITATIONS_AND_NEGATIVES.md`, LIM-13 to LIM-17). Post-v1.0.0 cheap improvement
tests (mirror TTA, view_side=128, label smoothing, Dice+BCE, plus seeds 27/42
fine-tune follow-up) were negative or negligible; aggregate-only results are in
`../../../results/r4_0_cheap_improvement_tests.json` (`LIM-16`). A post-v1.0.0 surface
3D→2D depth-aggregated variant trained on dense R4.0 pseudo-labels was clearly
negative and rejected; aggregate-only results are in
`../../../results/r4_0_surface3d2d_variant.json` (`LIM-17`). Their experimental
scripts, caches, dense maps and checkpoints stay outside the package.

The ensemble script uses its own cache schema
(`r4-ensemble-val-score-cache-v1`), distinct from the shared
`r4-val-score-cache-v1` paired-bootstrap schema. Regression tests for the
documented CLI flags (`--weights-dir`), output-path guards, cache schema and
metric helpers are in `repro/test_eval_ensemble_validation.py` (requires NumPy):

```bash
python repro/test_eval_ensemble_validation.py
```

## Release package scripts

The public package adds, outside this source snapshot:

- `repro/export_teacher_weights.py` — compact inference-only EMA teacher export
  for R4.0 (update 2000, view 96) and R4.2 (update 8000, view 128).
- `repro/smoke_weights_cpu.py` — strict CPU weight load, synthetic forward and
  optional bitwise source-checkpoint equivalence check for all six weights.
- `repro/build_results.py` — sanitized public JSON builder from private frozen
  results (maintainer use; reads original validation files read-only).
- `repro/build_figures.py` — aggregate-only SVG generator from public JSON.
- `repro/seal_manifest.py` — `MANIFEST.json` + `CHECKSUMS.sha256`.
- `repro/verify_release.py` — offline stdlib-only package verifier.
- `repro/eval_ensemble_validation.py` — post-v1.0.0 3-seed mean-probability
  ensemble scoring/analysis (PHerc1667 internal validation; no TTA; published in
  v1.0.1).
- `repro/qualitative_example.py` — post-v1.0.0 single-tile aggregate
  qualitative example (published in v1.0.1).

No PHerc0139 holdout evaluation is included, and none was run.
