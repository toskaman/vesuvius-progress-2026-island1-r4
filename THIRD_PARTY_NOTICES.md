# Third-party notices, data provenance and licenses

## Vesuvius Challenge data

- **Data used:** public PHerc1667 CT volume
  `20251217075048-2.399um-0.2m-78keV-masked.zarr` and public STOS ink scribble
  labels; both obtained from Vesuvius Challenge open data infrastructure
  (<https://scrollprize.org/data>). Training uses PHerc1667 seed-only scribbles;
  validation uses the frozen PHerc1667 internal validation partition.
- **No PHerc0139 holdout evaluation or opening.** PHerc0139 was never evaluated
  by this package. Its holdout gate was not called.
- **No `PHerc. Paris. 4` data accessed.** The publication reservation until
  2027-06-25 is respected; the split enforces a strict zero-Paris4 policy.
- **Terms:** Vesuvius Challenge data is generally provided under
  **CC BY-NC 4.0** (<https://creativecommons.org/licenses/by-nc/4.0/>) unless
  noted otherwise. The data server terms prohibit redistribution of data without
  written approval and require citation. This package redistributes **no raw CT
  scans, no labels, no label coordinates, no per-point scores and no per-tile
  prediction maps**. It contains only aggregate metrics, configuration, hashes,
  aggregate-only SVG figures, code, documentation and trained model weights.
- **Reference URLs (not redistributed):**
  - Volume: `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr`
  - Data page: <https://scrollprize.org/data>
  - Data server license: <https://dl.ash2txt.org/LICENSE.txt>
- **Citation:**

  > Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà,
  > Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson,
  > Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader,
  > C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of
  > Herculaneum Papyri*. Vesuvius Challenge.

## Model weights, aggregate results and original code

- **Original code, documentation, aggregate result JSONs, SVG figures and the
  three exported `weights/r4_0_seed*_teacher.pt` files are released under MIT**
  (`LICENSE`). This follows the public Vesuvius Challenge model release practice:
  official model repositories such as `scrollprize/ink_canonical_2um`,
  `scrollprize/ink_paris4_3d_4.8um_gambiarra` and
  `scrollprize/PHerc.1667-iteration-3` publish model weights under MIT while
  stating that the underlying tomographic data are CC BY-NC 4.0.
- **The underlying Vesuvius Challenge CT data, labels and derived raw data are
  not redistributed** and remain subject to their terms (CC BY-NC 4.0 and no
  redistribution without written approval). The MIT license on this package does
  not relicense the source data. Users must obtain data separately and follow
  the Vesuvius Challenge data terms and citation requirement.
- The weight files contain only trained parameters, clean model settings and
  provenance metadata: no training data, labels, coordinates or local paths.
- If Vesuvius Challenge asks for a license adjustment or confirms a different
  interpretation, contact the package author; do not redistribute data without
  written approval.

## Source snapshot and tests

- `repro/` scripts and `code/experiments/island1/` are a snapshot of the private
  Island 1 Cycle 4 worktree. Scientific logic is unchanged; the public package
  adds sanitized result builders, offline verification, weight export/smoke
  checks, and documentation.
- Tests in `code/experiments/island1/tests_*.py` use synthetic fixtures only;
  they are not presented as real-data evidence.

## Vendored `stos` modules

- `code/vendor/vesuvius/` contains public Vesuvius Challenge `stos` tooling
  modules (data, model, inference, training helpers, grow/kernels, volume I/O)
  with file headers and upstream README. Upstream project: **ScrollPrize/villa**
  (`vesuvius/src/vesuvius/ink_detection/stos/`), **MIT License**, Copyright (c)
  2024 Vesuvius Challenge. The upstream MIT license text is reproduced in
  `code/vendor/vesuvius/LICENSE`. Upstream `main` HEAD observed when packaging
  (2026-12-16): `a546cf25691a1349053e6cca87c2fa86c13c1dac` (reference pin; this
  snapshot also contains local package modifications, notably the compact cell
  index in `data.py`). These files are included so the package's model
  definition and evaluation code are runnable without fetching external source.
- `EVAL_PHERc0139` / holdout evaluation entry point is **not** included in this
  package. No PHerc0139 volume URL, labels or results are included.

## No hidden-text revelations

This package contains no hidden-text transcriptions, translations, letter
interpretations, ink-label images or qualitative CT crops. No LLM, Greek lexicon
or generative inpainting is used. The contribution is a 3D ink-probability model
evaluated at labeled points, not a text-reading claim.
