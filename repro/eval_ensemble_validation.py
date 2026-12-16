#!/usr/bin/env python3
"""Evaluate the released R4.0 3-seed ensemble on PHerc1667 internal validation.

Two explicit steps:
  1. ``--score`` (GPU or CPU): run the three public exported teacher weights on
     all 1,891 frozen PHerc1667 validation tiles (patch 128 vox = 0.307 mm),
     with strict ``CroppedVolumeView`` crops and aligned per-point score caches
     stored outside the package (default
     G:/Papyrus/data/cycle4/ensemble_eval/val_scores).
  2. default analysis (CPU, no torch, no volume): verify cache alignment
     against the governed frozen split/labels (read-only via split_guard),
     check replication of the published per-seed metrics within documented
     numerical tolerances, compute the 3-seed mean-probability ensemble
     metrics, category diagnostic, and a spatial block bootstrap (1,043-vox
     blocks, 1,000 draws, seed 13) with paired ensemble-minus-seed deltas.
     Only aggregate results are written to the JSON report.

This script never opens PHerc0139, the holdout partition or PHerc. Paris. 4.
It uses only the public PHerc1667 validation partition and public R4.0 weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "code" / "vendor"))
sys.path.insert(0, str(RELEASE_ROOT / "code" / "experiments" / "island1"))

SEEDS = (13, 27, 42)
EXPECTED_WEIGHT_SHA256 = {
    13: "562e52b0857ccdcc7b3adc5ad24d1afbce1dcb46eb537633aa8be00e00579873",
    27: "574671c3e7fcb780c994858220e4e5f3d622797db3b0bd3920b8da6990794451",
    42: "899982a761075c0b9f45b044bb0281d9d4555527b6df69e33ec49e324af5fc50",
}
EXPECTED_POINTS = 158385
EXPECTED_POSITIVE = 63249
EXPECTED_NEGATIVE = 95136
EXPECTED_TILES = 1891
EXPECTED_PATCH_SIDE = 128
EXPECTED_VIEW_SIDE = 96
EXPECTED_SPACING_UM = 2.399
EXPECTED_BLOCK_SIDE_VOX = 1043
EXPECTED_N_BLOCKS = 229
EXPECTED_DRAWS = 1000
EXPECTED_BOOTSTRAP_SEED = 13
EXPECTED_SPLIT_SHA256 = "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f"
EXPECTED_LABELS_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"
URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
)
DEFAULT_SCORES_DIR = Path("G:/Papyrus/data/cycle4/ensemble_eval/val_scores")
DEFAULT_CACHE_DIR = Path("G:/Papyrus/data/cycle4/ensemble_eval/cache_val")
DEFAULT_SUMMARY = RELEASE_ROOT / "results" / "r4_0_3seed_summary.json"
DEFAULT_OUT_JSON = RELEASE_ROOT / "results" / "r4_0_ensemble_validation.json"
WEIGHTS_DIR = RELEASE_ROOT / "weights"
METRICS = ("average_precision", "best_f0_5", "f0_5_at_0_5")
CACHE_SCHEMA = "r4-ensemble-val-score-cache-v1"
REPLICATION_TOLERANCES = {
    "average_precision": 1e-4,
    "best_f0_5": 1e-4,
    "best_f0_5_threshold": 2e-3,
    "f0_5_at_0_5": 1e-4,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def weight_path(seed: int, weights_dir: Path | None = None) -> Path:
    base = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR
    return base / f"r4_0_seed{int(seed)}_teacher.pt"


def verify_weights(weights_dir: Path | None = None) -> dict[int, str]:
    hashes: dict[int, str] = {}
    for seed in SEEDS:
        path = weight_path(seed, weights_dir)
        if not path.is_file():
            raise FileNotFoundError(f"missing released weight {path}")
        digest = sha256_file(path)
        if digest != EXPECTED_WEIGHT_SHA256[seed]:
            raise RuntimeError(f"weight seed {seed} SHA-256 mismatch: {digest}")
        hashes[seed] = digest
    return hashes


def _guard_isolated_dir(path: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    parts = {part.lower() for part in resolved.parts}
    if parts & {"r4_0", "r4_1"}:
        raise RuntimeError(f"{label} must not be inside a frozen r4_0/r4_1 root: {resolved}")
    if "cycle4" in parts and not (parts & {"ensemble_eval", "ensemble_smoke"}):
        raise RuntimeError(f"{label} must be outside data/cycle4 frozen roots: {resolved}")
    return resolved


def _json_number(value: float | None) -> float | None:
    if value is None:
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _load_validation_ground_truth() -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    import split_guard
    from vesuvius.ink_detection.stos.data import POSITIVE_LABELS

    split = split_guard.load_split(
        split_guard.SPLIT_PATH, labels_path=split_guard.LABELS_PATH, verify_hashes=True
    )
    table = split_guard.build_partition_table(
        "validation", split_guard.SPLIT_PATH, split_guard.LABELS_PATH, split=split
    )
    scrolls = sorted({str(v) for v in table["scroll"].to_pylist()})
    if scrolls != ["PHerc1667"]:
        raise RuntimeError(f"validation scrolls must be ['PHerc1667'], got {scrolls}")
    grown_values = {bool(v) for v in table["grown"].to_pylist()}
    if grown_values != {False}:
        raise RuntimeError(f"validation must be seed-only, got grown values {grown_values}")
    points_col = table["points_zyx"].combine_chunks()
    offsets = points_col.offsets.to_numpy().astype(np.int64)
    counts = np.diff(offsets)
    points = points_col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(
        np.float32, copy=False
    )
    row_labels = [str(label) for label in table["label"].to_pylist()]
    row_positive = np.array([label in POSITIVE_LABELS for label in row_labels], dtype=np.int64)
    labels = np.repeat(row_positive, counts).astype(np.uint8)
    categories = np.repeat(np.array(row_labels, dtype=object), counts)
    if len(points) != EXPECTED_POINTS or len(labels) != EXPECTED_POINTS or len(categories) != EXPECTED_POINTS:
        raise RuntimeError(f"validation points {len(points)} / labels {len(labels)} / categories {len(categories)} != {EXPECTED_POINTS}")
    if int(labels.sum()) != EXPECTED_POSITIVE or int(len(labels) - labels.sum()) != EXPECTED_NEGATIVE:
        raise RuntimeError("validation positive/negative counts mismatch")
    if not np.isfinite(points).all():
        raise RuntimeError("non-finite validation point coordinates")
    return points, labels, categories, split


def score_validation(args: argparse.Namespace) -> int:
    import torch
    from vesuvius.ink_detection.stos.infer import infer_bbox
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.volume_io import CroppedVolumeView, open_volume

    weights_dir = Path(args.weights_dir)
    weights = verify_weights(weights_dir)
    scores_dir = _guard_isolated_dir(Path(args.scores_dir), "--scores-dir")
    cache_dir = _guard_isolated_dir(Path(args.cache_dir), "--cache-dir")
    scores_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(args.device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    use_autocast = torch_device.type == "cuda"

    models: dict[int, Any] = {}
    for seed in SEEDS:
        path = weight_path(seed, weights_dir)
        model, payload = load_checkpoint(path, weights="teacher", device=torch_device)
        model.eval()
        if payload.get("format") != "r4-teacher-weights-v1":
            raise RuntimeError(f"seed {seed}: unexpected weight format {payload.get('format')!r}")
        metadata = payload.get("metadata") or {}
        if int(metadata.get("seed", -1)) != seed or metadata.get("mode") != "r4.0":
            raise RuntimeError(f"seed {seed}: weight metadata mismatch")
        if int((payload.get("settings") or {}).get("view_side", -1)) != EXPECTED_VIEW_SIDE:
            raise RuntimeError(f"seed {seed}: view_side != {EXPECTED_VIEW_SIDE}")
        models[seed] = model
    step = EXPECTED_VIEW_SIDE // 2

    points, labels, _, split = _load_validation_ground_truth()
    voxel = np.floor(points).astype(np.int64)
    keys = (voxel // EXPECTED_PATCH_SIDE).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    if len(unique_keys) != EXPECTED_TILES:
        raise RuntimeError(f"validation tiles {len(unique_keys)} != {EXPECTED_TILES}")
    tile_indices = list(range(len(unique_keys)))
    partial = False
    if args.max_tiles is not None:
        if args.max_tiles < 1:
            raise ValueError("--max-tiles must be positive")
        if args.max_tiles < len(tile_indices):
            tile_indices = tile_indices[: int(args.max_tiles)]
            partial = True

    y_true = np.asarray(labels, dtype=np.uint8)
    scores_full = {
        seed: np.full(len(y_true), np.nan, dtype=np.float32) for seed in SEEDS
    }
    volume = open_volume(
        URL, 0, cache_dir=str(cache_dir), cache_max_gb=float(args.cache_max_gb)
    )
    started = time.perf_counter()
    try:
        if any(EXPECTED_PATCH_SIDE > int(s) for s in volume.shape):
            raise ValueError(f"patch side exceeds volume shape {volume.shape}")
        for order, tile_i in enumerate(tile_indices, 1):
            key = unique_keys[tile_i]
            origin = np.minimum(
                key * EXPECTED_PATCH_SIDE,
                np.asarray(volume.shape, dtype=np.int64) - EXPECTED_PATCH_SIDE,
            )
            origin = np.maximum(origin, 0)
            bbox = (
                int(origin[0]),
                int(origin[1]),
                int(origin[2]),
                int(origin[0] + EXPECTED_PATCH_SIDE),
                int(origin[1] + EXPECTED_PATCH_SIDE),
                int(origin[2] + EXPECTED_PATCH_SIDE),
            )
            idx = np.flatnonzero(inverse == tile_i)
            local_voxel = voxel[idx] - origin
            if ((local_voxel < 0) | (local_voxel >= EXPECTED_PATCH_SIDE)).any():
                raise RuntimeError(f"tile {key.tolist()} crop missed its labeled points")
            crop_view = CroppedVolumeView(volume, bbox)
            volume.prefetch_bbox(bbox)
            with torch.inference_mode():
                for seed in SEEDS:
                    prob_DHW = infer_bbox(
                        models[seed],
                        crop_view,
                        (0, 0, 0, EXPECTED_PATCH_SIDE, EXPECTED_PATCH_SIDE, EXPECTED_PATCH_SIDE),
                        batch_size=int(args.batch_size),
                        step=step,
                        device=torch_device,
                        use_autocast=use_autocast,
                        output_stride=1,
                        spacing_um=EXPECTED_SPACING_UM,
                    )
                    probs = prob_DHW[
                        local_voxel[:, 0], local_voxel[:, 1], local_voxel[:, 2]
                    ].astype(np.float32)
                    if not np.isfinite(probs).all():
                        raise RuntimeError(
                            f"tile {key.tolist()} seed {seed}: non-finite predictions"
                        )
                    scores_full[seed][idx] = probs
            if order % 25 == 0 or order == len(tile_indices):
                elapsed = time.perf_counter() - started
                print(
                    json.dumps(
                        {
                            "progress": "scoring",
                            "tile": order,
                            "tiles_total": len(tile_indices),
                            "elapsed_seconds": round(elapsed, 1),
                            "eta_seconds": round(elapsed * (len(tile_indices) - order) / order, 1),
                        }
                    ),
                    flush=True,
                )
    finally:
        close = getattr(volume, "close", None)
        if callable(close):
            close()

    saved: dict[str, Any] = {}
    for seed in SEEDS:
        scores = scores_full[seed]
        if partial:
            valid_mask = np.isfinite(scores)
            if not valid_mask.any():
                raise RuntimeError(f"seed {seed}: no scored points")
            point_indices = np.flatnonzero(valid_mask).astype(np.int64)
            y_out = y_true[point_indices]
            scores_out = scores[point_indices]
            voxel_out = voxel[point_indices]
        else:
            if not np.isfinite(scores).all():
                raise RuntimeError(f"seed {seed}: non-finite full predictions")
            point_indices = np.arange(len(y_true), dtype=np.int64)
            y_out = y_true
            scores_out = scores
            voxel_out = voxel
        path = scores_dir / f"seed_{seed}.npz"
        tmp = path.with_name(path.name + ".tmp")
        meta = {
            "schema": CACHE_SCHEMA,
            "arm": "r4_0",
            "seed": int(seed),
            "partition": "validation",
            "scroll": "PHerc1667",
            "checkpoint": str(weight_path(seed, weights_dir).resolve()),
            "checkpoint_sha256": weights[seed],
            "weights": "teacher",
            "exported_weight": True,
            "source_of_weights": "public releases v1.0.0/v1.0.1 (weights identical)",
            "volume_url": URL,
            "split_sha256": EXPECTED_SPLIT_SHA256,
            "labels_sha256": EXPECTED_LABELS_SHA256,
            "spacing_um": EXPECTED_SPACING_UM,
            "patch_side_vox": EXPECTED_PATCH_SIDE,
            "model_view_side": EXPECTED_VIEW_SIDE,
            "partial": bool(partial),
            "tiles_evaluated": int(len(tile_indices)),
            "tiles_total": int(len(unique_keys)),
            "points": int(len(y_out)),
            "positive_points": int(y_out.sum()),
            "negative_points": int(len(y_out) - y_out.sum()),
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_included": False,
        }
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                point_indices=point_indices,
                y_true=np.asarray(y_out, dtype=np.uint8),
                scores=np.asarray(scores_out, dtype=np.float32),
                voxel_zyx=np.asarray(voxel_out, dtype=np.int64),
                meta_json=np.array(json.dumps(meta)),
            )
        tmp.replace(path)
        saved[str(seed)] = {
            "cache": str(path),
            "sha256": sha256_file(path),
            "points": int(len(y_out)),
        }
    print(
        json.dumps(
            {
                "status": "ENSEMBLE_SCORE_PARTIAL" if partial else "ENSEMBLE_SCORE_PASS",
                "elapsed_seconds": round(time.perf_counter() - started, 1),
                "tiles_evaluated": int(len(tile_indices)),
                "tiles_total": int(len(unique_keys)),
                "caches": saved,
                "pherc0139_evaluated": False,
                "holdout_evaluated": False,
                "paris4_included": False,
            },
            indent=2,
        )
    )
    return 0


def _load_cache(path: Path, seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing score cache {path}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {
            key: np.asarray(data[key])
            for key in ("point_indices", "y_true", "scores", "voxel_zyx")
        }
        meta = json.loads(str(data["meta_json"].item()))
    if meta.get("schema") != CACHE_SCHEMA:
        raise RuntimeError(f"seed {seed}: bad cache schema {meta.get('schema')!r}; expected {CACHE_SCHEMA!r}")
    if meta.get("arm") != "r4_0":
        raise RuntimeError(f"seed {seed}: cache arm mismatch")
    if meta.get("seed") != seed or meta.get("partition") != "validation" or meta.get("scroll") != "PHerc1667":
        raise RuntimeError(f"seed {seed}: cache identity mismatch")
    if meta.get("checkpoint_sha256") != EXPECTED_WEIGHT_SHA256[seed]:
        raise RuntimeError(f"seed {seed}: cache checkpoint SHA-256 mismatch")
    if meta.get("split_sha256") != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(f"seed {seed}: cache split SHA-256 mismatch")
    if meta.get("labels_sha256") != EXPECTED_LABELS_SHA256:
        raise RuntimeError(f"seed {seed}: cache labels SHA-256 mismatch")
    if meta.get("partial") is not False:
        raise RuntimeError(f"seed {seed}: partial cache is not full validation")
    for flag in ("pherc0139_evaluated", "holdout_evaluated", "paris4_included"):
        if meta.get(flag) is not False:
            raise RuntimeError(f"seed {seed}: governance flag {flag} must be false")
    if meta.get("patch_side_vox") != EXPECTED_PATCH_SIDE or meta.get("model_view_side") != EXPECTED_VIEW_SIDE:
        raise RuntimeError(f"seed {seed}: patch/view mismatch")
    if float(meta.get("spacing_um", -1)) != EXPECTED_SPACING_UM:
        raise RuntimeError(f"seed {seed}: spacing mismatch")
    idx = arrays["point_indices"]
    y = arrays["y_true"]
    scores = arrays["scores"]
    voxel = arrays["voxel_zyx"]
    if idx.ndim != 1 or y.ndim != 1 or scores.ndim != 1 or voxel.ndim != 2 or voxel.shape[1] != 3:
        raise RuntimeError(f"seed {seed}: bad array shapes")
    if not (len(idx) == len(y) == len(scores) == len(voxel) == EXPECTED_POINTS):
        raise RuntimeError(f"seed {seed}: array lengths mismatch")
    if not np.array_equal(idx, np.arange(EXPECTED_POINTS, dtype=np.int64)):
        raise RuntimeError(f"seed {seed}: point_indices must be 0..N-1")
    if int(y.sum()) != EXPECTED_POSITIVE or int(len(y) - y.sum()) != EXPECTED_NEGATIVE:
        raise RuntimeError(f"seed {seed}: positive/negative counts mismatch")
    if not np.isfinite(scores).all():
        raise RuntimeError(f"seed {seed}: non-finite cache scores")
    if meta.get("points") != EXPECTED_POINTS:
        raise RuntimeError(f"seed {seed}: meta point count mismatch")
    return arrays, meta


def analyze(args: argparse.Namespace) -> int:
    from r4_paired_block_bootstrap import (
        _ap_and_best_f,
        compute_block_indices,
        f_beta_at_threshold,
        summarize_draws,
    )

    out_path: Path | None = None
    if args.out_json is not None:
        out_path = _guard_isolated_dir(Path(args.out_json), "--out-json")
    scores_dir = Path(args.scores_dir)
    caches: dict[int, dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        arrays, _ = _load_cache(scores_dir / f"seed_{seed}.npz", seed)
        caches[seed] = arrays
    reference = caches[SEEDS[0]]
    for seed in SEEDS[1:]:
        for key in ("point_indices", "y_true", "voxel_zyx"):
            if not np.array_equal(reference[key], caches[seed][key]):
                raise RuntimeError(f"alignment mismatch {key}: seed {seed} vs seed {SEEDS[0]}")
    y_true = np.asarray(reference["y_true"], dtype=np.uint8)
    voxel = np.asarray(reference["voxel_zyx"], dtype=np.int64)
    points, governed_labels, categories, _ = _load_validation_ground_truth()
    governed_voxel = np.floor(points).astype(np.int64)
    if not np.array_equal(y_true, governed_labels):
        raise RuntimeError("cache labels do not match governed validation labels")
    if not np.array_equal(voxel, governed_voxel):
        raise RuntimeError("cache voxel coordinates do not match governed validation points")
    block_indices, n_blocks = compute_block_indices(voxel, EXPECTED_BLOCK_SIDE_VOX)
    if n_blocks != EXPECTED_N_BLOCKS:
        raise RuntimeError(f"n_blocks {n_blocks} != {EXPECTED_N_BLOCKS}")

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    if summary.get("status") != "COMPLETE_3SEED":
        raise RuntimeError("published summary is not COMPLETE_3SEED")
    observed_per_seed: dict[str, Any] = {}
    max_abs_diff: dict[str, dict[str, float]] = {}
    seed_scores: dict[int, np.ndarray] = {}
    for seed in SEEDS:
        s = np.asarray(caches[seed]["scores"], dtype=np.float64)
        seed_scores[seed] = s
        ap, best, threshold = _ap_and_best_f(y_true, s)
        fixed = float(f_beta_at_threshold(y_true, s, 0.5))
        observed = {
            "average_precision": _json_number(ap),
            "best_f0_5": _json_number(best),
            "best_f0_5_threshold": _json_number(threshold),
            "f0_5_at_0_5": _json_number(fixed),
        }
        published = summary["per_seed"][str(seed)]["metrics"]
        diffs: dict[str, float] = {}
        for key, tol in REPLICATION_TOLERANCES.items():
            diff = abs(float(observed[key]) - float(published[key]))
            diffs[key] = diff
            if diff > tol:
                raise RuntimeError(
                    f"seed {seed}: cache {key}={observed[key]} != published {published[key]} (diff {diff}, tol {tol})"
                )
        max_abs_diff[str(seed)] = {key: round(value, 12) for key, value in diffs.items()}
        observed_per_seed[str(seed)] = observed

    metric_keys = ("average_precision", "best_f0_5", "f0_5_at_0_5")
    max_metric_diff = max(max_abs_diff[str(s)][k] for s in SEEDS for k in metric_keys)
    max_threshold_diff = max(max_abs_diff[str(s)]["best_f0_5_threshold"] for s in SEEDS)
    all_replicated = all(
        max_abs_diff[str(s)][k] <= REPLICATION_TOLERANCES[k]
        for s in SEEDS
        for k in REPLICATION_TOLERANCES
    )
    replication_note = (
        f"Single-seed metrics recomputed from released weights match the published summary within "
        f"{max_metric_diff:.2e} absolute (thresholds within {max_threshold_diff:.2e}); tolerances "
        f"{REPLICATION_TOLERANCES}; small GPU numerical differences; weights are bitwise identical to source checkpoints."
    )

    ensemble_scores = np.mean([seed_scores[seed] for seed in SEEDS], axis=0)
    ens_ap, ens_best, ens_threshold = _ap_and_best_f(y_true, ensemble_scores)
    ensemble_observed = {
        "average_precision": _json_number(ens_ap),
        "best_f0_5": _json_number(ens_best),
        "best_f0_5_threshold": _json_number(ens_threshold),
        "f0_5_at_0_5": _json_number(float(f_beta_at_threshold(y_true, ensemble_scores, 0.5))),
    }
    single_aps = [float(observed_per_seed[str(s)]["average_precision"]) for s in SEEDS]
    single_fixed = [float(observed_per_seed[str(s)]["f0_5_at_0_5"]) for s in SEEDS]
    single_best = [float(observed_per_seed[str(s)]["best_f0_5"]) for s in SEEDS]

    draws = int(args.draws)
    bootstrap_seed = int(args.bootstrap_seed)
    rng = np.random.default_rng(bootstrap_seed)
    seed_draws = {
        seed: {metric: [] for metric in METRICS} for seed in SEEDS
    }
    ens_draws = {metric: [] for metric in METRICS}
    delta_draws = {
        seed: {metric: [] for metric in METRICS} for seed in SEEDS
    }
    for _ in range(draws):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[int(b)] for b in chosen])
        y_b = y_true[idx]
        for seed in SEEDS:
            s_b = seed_scores[seed][idx]
            ap, best, _ = _ap_and_best_f(y_b, s_b)
            fixed = float(f_beta_at_threshold(y_b, s_b, 0.5))
            seed_draws[seed]["average_precision"].append(ap)
            seed_draws[seed]["best_f0_5"].append(best)
            seed_draws[seed]["f0_5_at_0_5"].append(fixed)
        s_ens = ensemble_scores[idx]
        ap_e, best_e, _ = _ap_and_best_f(y_b, s_ens)
        fixed_e = float(f_beta_at_threshold(y_b, s_ens, 0.5))
        ens_draws["average_precision"].append(ap_e)
        ens_draws["best_f0_5"].append(best_e)
        ens_draws["f0_5_at_0_5"].append(fixed_e)
        for seed in SEEDS:
            for metric, value in (
                ("average_precision", ap_e),
                ("best_f0_5", best_e),
                ("f0_5_at_0_5", fixed_e),
            ):
                delta_draws[seed][metric].append(
                    float(value) - float(seed_draws[seed][metric][-1])
                )

    def marginal(values: list[float]) -> dict[str, Any]:
        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return {
            "mean": _json_number(float(finite.mean())) if len(finite) else None,
            "ci95_low": _json_number(float(np.percentile(finite, 2.5))) if len(finite) else None,
            "ci95_high": _json_number(float(np.percentile(finite, 97.5))) if len(finite) else None,
            "finite_draws": int(len(finite)),
            "n_draws": int(draws),
        }

    bootstrap_report = {
        "method": "spatial block bootstrap; same resampled blocks for per-seed and ensemble",
        "draws": draws,
        "seed": bootstrap_seed,
        "block_side_vox": EXPECTED_BLOCK_SIDE_VOX,
        "block_side_mm": round(EXPECTED_BLOCK_SIDE_VOX * EXPECTED_SPACING_UM / 1000.0, 6),
        "n_blocks": int(n_blocks),
        "ensemble": {metric: marginal(ens_draws[metric]) for metric in METRICS},
        "per_seed": {
            str(seed): {
                metric: marginal(seed_draws[seed][metric]) for metric in METRICS
            }
            for seed in SEEDS
        },
    }
    paired_delta = {
        str(seed): {
            metric: summarize_draws(delta_draws[seed][metric], draws)
            for metric in METRICS
        }
        for seed in SEEDS
    }
    prevalence = float(y_true.sum()) / float(len(y_true))
    category_diagnostic: dict[str, Any] = {}
    for category in sorted(set(categories.tolist())):
        mask = categories == category
        vals = ensemble_scores[mask]
        category_diagnostic[str(category)] = {
            "points": int(mask.sum()),
            "ensemble_mean_probability": round(float(vals.mean()), 6),
            "ensemble_median_probability": round(float(np.median(vals)), 6),
            "ensemble_fraction_probability_ge_0_5": round(float((vals >= 0.5).mean()), 6),
        }
    if sum(int(v["points"]) for v in category_diagnostic.values()) != EXPECTED_POINTS:
        raise RuntimeError("category diagnostic point counts do not sum to validation points")
    def _cat_mean(name: str) -> float:
        return float(category_diagnostic[name]["ensemble_mean_probability"])
    category_observation = (
        f"The ensemble separates ink (mean {_cat_mean('ink'):.3f}) only weakly from no_ink "
        f"({_cat_mean('no_ink'):.3f}) and verso_fibre ({_cat_mean('verso_fibre'):.3f}); "
        f"air is low ({_cat_mean('air'):.3f}). This weak calibration/negative-class "
        "separation is a concrete target for future work and reinforces that scores are "
        "internal sparse-point rankings, not readable text."
    )
    result: dict[str, Any] = {
        "schema": "r4-0-ensemble-validation-v1",
        "status": "ENSEMBLE_VALIDATION_PASS",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "R4.0 3-seed mean-probability ensemble of released teacher weights",
        "ensemble_rule": "arithmetic mean of per-seed predicted ink probabilities at each labeled voxel; no TTA",
        "weights_sha256": {str(seed): EXPECTED_WEIGHT_SHA256[seed] for seed in SEEDS},
        "validation": {
            "partition": "validation",
            "scroll": "PHerc1667",
            "seed_only": True,
            "tiles": EXPECTED_TILES,
            "points": EXPECTED_POINTS,
            "positive_points": EXPECTED_POSITIVE,
            "negative_points": EXPECTED_NEGATIVE,
            "prevalence": round(prevalence, 12),
            "prevalence_baseline_ap": round(prevalence, 12),
            "patch_side_vox": EXPECTED_PATCH_SIDE,
            "patch_side_mm": round(EXPECTED_PATCH_SIDE * EXPECTED_SPACING_UM / 1000.0, 6),
            "view_side_vox": EXPECTED_VIEW_SIDE,
            "spacing_um": EXPECTED_SPACING_UM,
            "strict_crop_view": "CroppedVolumeView",
            "source_metrics_replicated": bool(all_replicated),
            "source_replication_note": replication_note,
            "replication_tolerances": REPLICATION_TOLERANCES,
            "replication_max_abs_diff_vs_published": max_abs_diff,
        },
        "observed": {
            "per_seed": observed_per_seed,
            "single_seed_mean": {
                "average_precision": float(np.mean(single_aps)),
                "best_f0_5": float(np.mean(single_best)),
                "f0_5_at_0_5": float(np.mean(single_fixed)),
            },
            "single_seed_std_sample": {
                "average_precision": float(np.std(single_aps, ddof=1)),
                "best_f0_5": float(np.std(single_best, ddof=1)),
                "f0_5_at_0_5": float(np.std(single_fixed, ddof=1)),
            },
            "ensemble": ensemble_observed,
        },
        "bootstrap": bootstrap_report,
        "paired_ensemble_minus_seed": paired_delta,
        "category_diagnostic": {
            "source": "frozen PHerc1667 validation row labels; aggregate statistics only",
            "categories": category_diagnostic,
            "observation": category_observation,
        },
        "improvement_flags": {
            "ensemble_ap_gt_best_single_seed_ap": bool(
                float(ensemble_observed["average_precision"]) > max(single_aps)
            ),
            "ensemble_best_f0_5_gt_best_single_seed": bool(
                float(ensemble_observed["best_f0_5"]) > max(single_best)
            ),
            "ensemble_f0_5_at_0_5_gt_best_single_seed": bool(
                float(ensemble_observed["f0_5_at_0_5"]) > max(single_fixed)
            ),
        },
        "limits": [
            "Internal PHerc1667 validation only; not a holdout and not cross-scroll.",
            "No readable-text claim; metrics score sparse ink labels at 3D voxels.",
            "best_f0_5 re-optimises the threshold on the same validation points and is optimistic; f0_5_at_0_5 is fixed.",
            "No TTA is applied; the ensemble is the arithmetic mean of the three released seed probabilities.",
            "The 3 seeds were trained on the same seed-only partition; ensemble diversity is limited.",
            "The 3-seed ensemble is incremental over the single-seed mean but does not beat the best single seed (seed 27) on AP or best F0.5; no ensemble gain is claimed.",
            "Category diagnostics show weak separation of ink from papyrus negatives (no_ink, verso, verso_fibre); raw probabilities are not calibrated.",
            "No external baseline comparison is made here; the public stos checkpoint saw PHerc1667 validation labels and is not a clean baseline.",
            "Bootstrap intervals are internal-validation uncertainty estimates, not a competition score or prize claim.",
        ],
        "governance": {
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_included": False,
            "raw_scans_redistributed": False,
            "labels_redistributed": False,
            "per_point_scores_redistributed": False,
        },
    }
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        tmp.replace(out_path)
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score/analyze the released R4.0 3-seed ensemble on PHerc1667 internal validation."
    )
    parser.add_argument("--score", action="store_true", help="Run inference and save aligned score caches.")
    parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR, help="Directory with the three released teacher weights.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=50.0)
    parser.add_argument("--draws", type=int, default=EXPECTED_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=EXPECTED_BOOTSTRAP_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.score:
        return score_validation(args)
    return analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
