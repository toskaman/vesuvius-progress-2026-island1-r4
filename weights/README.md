# Exported R4.0 EMA teacher weights

Three compact inference-only checkpoints from the real R4.0 runs (PHerc1667
internal validation):

| Seed | File | Bytes | Source full checkpoint SHA-256 |
|---:|---|---:|---|
| 13 | `r4_0_seed13_teacher.pt` | 102,414,028 | `a301d02fb0f43b9bdf1b95adf13cb17dbb92f5c06b888946ef42b6fa80f16dd1` |
| 27 | `r4_0_seed27_teacher.pt` | 102,414,028 | `1a5a498081f74c6abbba121bb88b27bbfb9ee6992530a1d0bc377343b843782a` |
| 42 | `r4_0_seed42_teacher.pt` | 102,414,028 | `9897607acbaf867f5d3ba1d8d9fea790e196d111b2481c4a81b539d1bf877c08` |

## Download

The `.pt` files are excluded from git (`.gitignore`) to keep the repository
small. Download them from the repository's **Releases** page
(<https://github.com/toskaman/vesuvius-progress-2026-island1-r4/releases/tag/v1.0.1>;
the same files are also in v1.0.0) and place them in this `weights/` directory,
or run:

```bash
gh release download v1.0.1 --dir weights \
  --pattern 'r4_0_seed*_teacher.pt'
```

Each file is 97.7 MiB, below GitHub's 100 MiB per-file limit.

## Format

- `format`: `r4-teacher-weights-v1`
- `settings`: clean model configuration only (`view_side=96`, residual U-Net,
  widths `[16,32,64,128,160,160]`, field width 48, field stride 4, prototypes
  head, spacing norm, view standardization). No cache or local paths.
- `teacher`: EMA teacher state dict, 319 float32 tensors, 25,576,416 parameters.
- `metadata`: seed, update 2000, mode `r4.0`, source checkpoint SHA-256, real
  validation metrics and license note. No training data, labels, coordinates or
  local paths.

The exported state dicts were verified **bitwise equal** to the source teacher
state dicts (319/319 tensors, max abs diff `0.0`) and the seed-13 CPU forward
output matched exactly. See `../results/weights_verification.json`.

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
model, ckpt = load_checkpoint("r4_0_seed13_teacher.pt", weights="teacher", device="cpu")
```

## License

Released under **MIT** (see root `../LICENSE`), following public Vesuvius
Challenge model release practice. The underlying Vesuvius Challenge CT data are
not included and remain CC BY-NC 4.0 with the citation in
`../THIRD_PARTY_NOTICES.md`. These are seed-only R4.0 weights; R4.1 is not
included.
