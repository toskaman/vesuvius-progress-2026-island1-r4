#!/usr/bin/env python3
"""Seed-only local patch evaluator with >=2.5 mm block bootstrap.

The evaluator never asks the model for a crop larger than 2.5 mm on any axis.
It tiles labeled seed points into crops of side ``patch_side`` voxels, strictly
clips each crop through ``CroppedVolumeView``, and records predictions only at
the labeled voxels. PHerc0139 holdout use stays behind the HITL gate in
``eval_pherc0139.py``.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vesuvius.ink_detection.stos.data import POSITIVE_LABELS
from vesuvius.ink_detection.stos.infer import infer_bbox
from vesuvius.ink_detection.stos.model import load_checkpoint
from vesuvius.ink_detection.volume_io import CroppedVolumeView, open_volume

import split_guard

MAX_CROP_MM = 2.5
BLOCK_SIDE_MM = 2.5


def max_crop_side_vox(spacing_um: float) -> int:
    spacing_um = float(spacing_um)
    if not math.isfinite(spacing_um) or spacing_um <= 0:
        raise ValueError(f"invalid spacing_um {spacing_um!r}")
    side = int(math.floor(MAX_CROP_MM * 1000.0 / spacing_um + 1e-9))
    if side < 1:
        raise ValueError(f"spacing {spacing_um} um leaves no voxel inside 2.5 mm")
    return side


def block_side_vox(spacing_um: float) -> int:
    side = int(math.ceil(BLOCK_SIDE_MM * 1000.0 / float(spacing_um) - 1e-9))
    if side < 1:
        raise ValueError(f"invalid block side for spacing {spacing_um}")
    return side


def load_partition_samples(
    partition: str,
    split_path: str | Path = split_guard.SPLIT_PATH,
    labels_path: str | Path = split_guard.LABELS_PATH,
    *,
    split: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if split is None:
        split = split_guard.load_split(split_path, labels_path=labels_path, verify_hashes=True)
    table = split_guard.build_partition_table(
        partition, split_path, labels_path, split=split
    )
    points_col = table["points_zyx"].combine_chunks()
    offsets = points_col.offsets.to_numpy().astype(np.int64)
    counts = np.diff(offsets)
    points = points_col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float32, copy=False)
    row_labels = table["label"].to_pylist()
    row_positive = np.array([str(label) in POSITIVE_LABELS for label in row_labels], dtype=np.int64)
    labels = np.repeat(row_positive, counts).astype(np.uint8)
    if len(points) != len(labels) or len(points) == 0:
        raise RuntimeError(f"{partition}: empty or inconsistent points/labels")
    if not np.isfinite(points).all():
        raise RuntimeError(f"{partition}: non-finite point coordinates")
    return points, labels


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.uint8)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0:
        return float("nan")
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    precision = tp / (tp + fp)
    recall = tp / positives
    keep = np.r_[ss[:-1] != ss[1:], True]
    precision = precision[keep]
    recall = recall[keep]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def best_f_beta(y_true: np.ndarray, scores: np.ndarray, beta: float = 0.5) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.uint8)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(y.sum()) if len(y) else 0
    if len(y) == 0 or positives == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    keep = np.r_[ss[:-1] != ss[1:], True]
    tp = tp[keep]
    fp = fp[keep]
    thresholds = ss[keep]
    fn = float(positives) - tp
    beta2 = beta * beta
    denom = (1.0 + beta2) * tp + beta2 * fn + fp
    f = np.divide((1.0 + beta2) * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    idx = int(np.argmax(f))
    return float(f[idx]), float(thresholds[idx])


def f_beta_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float, beta: float = 0.5) -> float:
    y = np.asarray(y_true, dtype=np.uint8)
    pred = np.asarray(scores, dtype=np.float64) >= float(threshold)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    beta2 = beta * beta
    denom = (1.0 + beta2) * tp + beta2 * fn + fp
    return float((1.0 + beta2) * tp / denom) if denom > 0 else 0.0


def _json_number(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if not math.isfinite(value) else value


def block_bootstrap(
    y_true: np.ndarray,
    scores: np.ndarray,
    voxel_zyx: np.ndarray,
    *,
    spacing_um: float,
    draws: int = 1000,
    seed: int = 13,
) -> dict[str, Any]:
    side = block_side_vox(spacing_um)
    blocks = np.floor(voxel_zyx.astype(np.int64) / side).astype(np.int64)
    _, inverse = np.unique(blocks, axis=0, return_inverse=True)
    n_blocks = int(inverse.max()) + 1 if len(inverse) else 0
    if n_blocks == 0:
        raise RuntimeError("empty block bootstrap input")
    block_indices = [np.flatnonzero(inverse == i) for i in range(n_blocks)]
    rng = np.random.default_rng(int(seed))
    ap_draws: list[float] = []
    f_draws: list[float] = []
    for _ in range(int(draws)):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[int(b)] for b in chosen])
        y_b = y_true[idx]
        s_b = scores[idx]
        ap = average_precision(y_b, s_b)
        f05, _ = best_f_beta(y_b, s_b, beta=0.5)
        ap_draws.append(ap)
        f_draws.append(f05)

    def summarize(values: list[float]) -> dict[str, Any]:
        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            return {"mean": None, "ci95_low": None, "ci95_high": None, "finite_draws": 0}
        return {
            "mean": _json_number(float(finite.mean())),
            "ci95_low": _json_number(float(np.percentile(finite, 2.5))),
            "ci95_high": _json_number(float(np.percentile(finite, 97.5))),
            "finite_draws": int(len(finite)),
        }

    return {
        "draws": int(draws),
        "seed": int(seed),
        "block_side_vox": int(side),
        "block_side_mm": round(side * float(spacing_um) / 1000.0, 6),
        "n_blocks": int(n_blocks),
        "average_precision": summarize(ap_draws),
        "best_f0_5": summarize(f_draws),
    }


def _tile_keys(voxel_zyx: np.ndarray, patch_side: int) -> np.ndarray:
    return (voxel_zyx.astype(np.int64) // int(patch_side)).astype(np.int64)


def evaluate_partition(
    partition: str,
    checkpoint: str | Path,
    volume_url: str,
    *,
    split_path: str | Path = split_guard.SPLIT_PATH,
    labels_path: str | Path = split_guard.LABELS_PATH,
    cache_dir: str | Path | None = None,
    cache_max_gb: float | None = 50.0,
    patch_side: int = 512,
    max_tiles: int | None = None,
    bootstrap_draws: int = 1000,
    bootstrap_seed: int = 13,
    batch_size: int = 8,
    step: int | None = None,
    spacing_um: float | None = None,
    device: str = "cuda",
    weights: str = "teacher",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    if partition not in {"validation", "holdout"}:
        raise ValueError("partition must be validation or holdout")
    if max_tiles is not None and max_tiles < 1:
        raise ValueError("max_tiles must be positive or None")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, _ = load_checkpoint(Path(checkpoint), weights=weights, device=torch_device)
    model.eval()
    step = model.config.view_side // 2 if step is None else int(step)
    use_autocast = torch_device.type == "cuda"

    volume = open_volume(
        volume_url,
        0,
        cache_dir=cache_dir,
        cache_max_gb=cache_max_gb,
    )
    try:
        resolved_spacing = spacing_um if spacing_um is not None else volume.spacing_um
        if resolved_spacing is None:
            raise ValueError("cannot determine voxel spacing; pass spacing_um explicitly")
        resolved_spacing = float(resolved_spacing)
        max_side = max_crop_side_vox(resolved_spacing)
        if patch_side > max_side:
            raise ValueError(
                f"patch_side {patch_side} exceeds 2.5 mm limit ({max_side} vox at {resolved_spacing} um)"
            )
        if patch_side < model.config.view_side:
            # Still valid: the model pads strictly inside the crop view.
            pass
        if any(int(patch_side) > int(s) for s in volume.shape):
            raise ValueError(f"patch_side {patch_side} exceeds volume shape {volume.shape}")

        split = split_guard.load_split(split_path, labels_path=labels_path, verify_hashes=True)
        if partition == "holdout":
            # Never allow PHerc0139 holdout rows into anything but the gated eval entry.
            if not (split["partitions"]["holdout_test"]["role"] == "final_test_seed_only_read_only"):
                raise RuntimeError("unexpected holdout role")
        points, labels = load_partition_samples(partition, split_path, labels_path, split=split)
        voxel = np.floor(points).astype(np.int64)
        keys = _tile_keys(voxel, patch_side)
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        tile_indices = list(range(len(unique_keys)))
        if max_tiles is not None and max_tiles < len(tile_indices):
            # Deterministic partial selection: tiles with most ink points first.
            ink_per_tile = np.bincount(inverse, weights=labels.astype(np.float64), minlength=len(unique_keys))
            tile_indices = sorted(
                range(len(unique_keys)),
                key=lambda i: (-float(ink_per_tile[i]), tuple(int(v) for v in unique_keys[i])),
            )[: int(max_tiles)]

        sampled_idx: list[np.ndarray] = []
        sampled_prob: list[np.ndarray] = []
        prefetch_seconds = 0.0
        inference_seconds = 0.0
        tile_reports: list[dict[str, Any]] = []
        for tile_i in tile_indices:
            key = unique_keys[tile_i]
            origin = np.minimum(key * int(patch_side), np.asarray(volume.shape, dtype=np.int64) - int(patch_side))
            origin = np.maximum(origin, 0)
            bbox = (
                int(origin[0]), int(origin[1]), int(origin[2]),
                int(origin[0] + patch_side), int(origin[1] + patch_side), int(origin[2] + patch_side),
            )
            idx = np.flatnonzero(inverse == tile_i)
            local_voxel = voxel[idx] - origin
            if ((local_voxel < 0) | (local_voxel >= int(patch_side))).any():
                raise RuntimeError(f"tile {key.tolist()} crop missed its assigned labeled points")
            crop_view = CroppedVolumeView(volume, bbox)
            t0 = time.perf_counter()
            volume.prefetch_bbox(bbox)
            prefetch_seconds += time.perf_counter() - t0
            t1 = time.perf_counter()
            with torch.inference_mode():
                prob_DHW = infer_bbox(
                    model,
                    crop_view,
                    (0, 0, 0, int(patch_side), int(patch_side), int(patch_side)),
                    batch_size=int(batch_size),
                    step=step,
                    device=torch_device,
                    use_autocast=use_autocast,
                    output_stride=1,
                    spacing_um=resolved_spacing,
                )
            inference_seconds += time.perf_counter() - t1
            probs = prob_DHW[local_voxel[:, 0], local_voxel[:, 1], local_voxel[:, 2]].astype(np.float32)
            finite = np.isfinite(probs)
            if finite.any():
                sampled_idx.append(idx[finite])
                sampled_prob.append(probs[finite])
            tile_reports.append({
                "tile_key_zyx": [int(v) for v in key],
                "bbox_zyx": list(bbox),
                "points": int(len(idx)),
                "finite": int(finite.sum()),
            })

        if not sampled_prob:
            raise RuntimeError("no finite model predictions for labeled seed points")
        all_idx = np.concatenate(sampled_idx)
        scores = np.concatenate(sampled_prob).astype(np.float64)
        y_true = labels[all_idx].astype(np.uint8)
        vox_used = voxel[all_idx]
        ap = average_precision(y_true, scores)
        best_f, best_threshold = best_f_beta(y_true, scores, beta=0.5)
        fixed_f = f_beta_at_threshold(y_true, scores, 0.5, beta=0.5)
        boot = block_bootstrap(
            y_true,
            scores,
            vox_used,
            spacing_um=resolved_spacing,
            draws=int(bootstrap_draws),
            seed=int(bootstrap_seed),
        )
        report: dict[str, Any] = {
            "status": "EVAL_PARTIAL" if len(tile_indices) < len(unique_keys) else "EVAL_PASS",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "partition": partition,
            "scroll": "PHerc0139" if partition == "holdout" else "PHerc1667",
            "seed_only": True,
            "checkpoint": str(checkpoint),
            "volume_url": volume_url,
            "model_view_side": int(model.config.view_side),
            "spacing_um": resolved_spacing,
            "max_crop_side_vox": int(max_side),
            "max_crop_side_mm": round(max_side * resolved_spacing / 1000.0, 6),
            "patch_side_vox": int(patch_side),
            "patch_side_mm": round(int(patch_side) * resolved_spacing / 1000.0, 6),
            "strict_crop_view": "CroppedVolumeView",
            "tiles_total": int(len(unique_keys)),
            "tiles_evaluated": int(len(tile_indices)),
            "partial": bool(len(tile_indices) < len(unique_keys)),
            "points_total": int(len(labels)),
            "points_scored": int(len(all_idx)),
            "positive_points": int(y_true.sum()),
            "negative_points": int(len(y_true) - y_true.sum()),
            "metrics": {
                "average_precision": _json_number(ap),
                "best_f0_5": _json_number(best_f),
                "best_f0_5_threshold": _json_number(best_threshold),
                "f0_5_at_0_5": _json_number(fixed_f),
            },
            "block_bootstrap": boot,
            "prefetch_seconds": round(prefetch_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "tiles": tile_reports,
        }
        if out_path is not None:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        close = getattr(volume, "close", None)
        if callable(close):
            close()
