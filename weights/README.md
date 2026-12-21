# Exported R4.0 and R4.2 EMA teacher weights

Six compact inference-only checkpoints are released in v1.1.0, from the
real PHerc1667 internal-validation runs. The three R4.0 weights are unchanged
(identical SHA-256 to v1.0.0/v1.0.1) and are re-attached to v1.1.0. The three
R4.2 weights are new.

| Model | Seed | File | Bytes | View | Update | SHA-256 |
|---|---:|---|---:|---:|---:|---|
| R4.0 | 13 | `r4_0_seed13_teacher.pt` | 102,414,028 | 96³ | 2,000 | `562e52b0857ccdcc7b3adc5ad24d1afbce1dcb46eb537633aa8be00e00579873` |
| R4.0 | 27 | `r4_0_seed27_teacher.pt` | 102,414,028 | 96³ | 2,000 | `574671c3e7fcb780c994858220e4e5f3d622797db3b0bd3920b8da6990794451` |
| R4.0 | 42 | `r4_0_seed42_teacher.pt` | 102,414,028 | 96³ | 2,000 | `899982a761075c0b9f45b044bb0281d9d4555527b6df69e33ec49e324af5fc50` |
| R4.2 | 13 | `r4_2_seed13_teacher.pt` | 102,414,092 | 128³ | 8,000 | `dbf1d437c507414fbaade6614b0350863afd86f9e1714a1ad825c01484ee7a85` |
| R4.2 | 27 | `r4_2_seed27_teacher.pt` | 102,414,092 | 128³ | 8,000 | `a38559ae52ddaf1978b89d69b668f0340bc9e98a5a8a316c8e37943e788d83ba` |
| R4.2 | 42 | `r4_2_seed42_teacher.pt` | 102,414,092 | 128³ | 8,000 | `67180b325ddd85d2113ac6deba78f441cb722f7dfe78858d8f5fce1706487cf5` |

## Download

The `.pt` files are excluded from git (`.gitignore`) to keep the repository
small. Download them from the repository's **Releases** page
(<https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.1.0>)
and place them in this `weights/` directory, or run:

```bash
gh release download v1.1.0 --dir weights \
  --pattern 'r4_*_teacher.pt'
```

The three R4.0 files are also still available in v1.0.1 and v1.0.0. Each file is
97.7 MiB, below GitHub's 100 MiB per-file limit.

## Format

- `format`: `r4-teacher-weights-v1`
- `settings`: clean model configuration only (residual U-Net, widths
  `[16,32,64,128,160,160]`, field width 48, field stride 4, prototypes head,
  spacing norm, view standardization). R4.0 uses `view_side=96`; R4.2 uses
  `view_side=128`. No cache or local paths.
- `teacher`: EMA teacher state dict, 319 float32 tensors, 25,576,416 parameters.
  R4.2's 5-class auxiliary training head is outside `stos` and is not part of
  the exported teacher state dict.
- `metadata`: seed, update (2,000 for R4.0, 8,000 for R4.2), mode (`r4.0` data
  mode), `model_version` (`r4.0` or `r4.2`), source checkpoint SHA-256, real
  validation metrics and license note. No training data, labels, coordinates or
  local paths.

The exported state dicts were verified **bitwise equal** to the source teacher
state dicts (319/319 tensors, max abs diff `0.0` for all six weights) and the
seed-13 CPU forward output matched exactly for each model version. See
`../results/weights_verification.json`.

## Load (CPU, no scan access)

```bash
python -m pip install -r ../repro/requirements-cpu.txt
python ../repro/verify_release.py
python ../repro/smoke_weights_cpu.py --weights-dir .
```

Or in Python:

```python
import sys
sys.path[:0] = ["../code/vendor", "../code/experiments/island1"]
from vesuvius.ink_detection.stos.model import load_checkpoint
model, ckpt = load_checkpoint("r4_2_seed13_teacher.pt", weights="teacher", device="cpu")
# R4.0 uses a 96^3 input view; R4.2 uses a 128^3 input view (spacing 2.399 um).
```

## License

Released under **MIT** (see root `../LICENSE`), following public Vesuvius
Challenge model release practice. The underlying Vesuvius Challenge CT data are
not included and remain CC BY-NC 4.0 with the citation in
`../THIRD_PARTY_NOTICES.md`. R4.1 weights are not included: only 2 of its 3
planned seeds completed and its partial result is exploratory only.
