#!/usr/bin/env python3
"""Compare R4.1 (seed+grown) vs R4.0 (seed-only) on the same PHerc1667 validation.

CPU-only and read-only on R4.0/R4.1 result files. It never imports torch, never
opens a CT volume, never calls eval_pherc0139.py, and never evaluates PHerc0139
or PHercParis4. The script fails closed until both 3-seed summaries and all six
per-seed validation files are complete and protocol-identical.

Primary comparison: paired per-seed delta on average_precision (R4.1 - R4.0).
Secondary: best_f0_5, f0_5_at_0_5, best_f0_5_threshold. With only 3 seeds, the
verdict is a pre-registered internal decision aid; a paired spatial block
bootstrap is still required to confirm a positive delta.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from r4_updates_audit import audit_updates_jsonl, safe_int

DEFAULT_R4_0_ROOT = Path("G:/Papyrus/data/cycle4/r4_0")
DEFAULT_R4_1_ROOT = Path("G:/Papyrus/data/cycle4/r4_1")
DEFAULT_OUT_JSON = Path("G:/Papyrus/data/cycle4/comparisons/r4_1_vs_r4_0_summary.json")
DEFAULT_OUT_MD = Path("G:/Papyrus/wt-island1/experiments/island1/R4_1_VS_R4_0_COMPARISON.md")
DEFAULT_SEEDS = (13, 27, 42)
EXPECTED_TILES = 1891
EXPECTED_POINTS = 158385
EXPECTED_POSITIVE = 63249
EXPECTED_NEGATIVE = 95136
EXPECTED_UPDATES = 2000
EXPECTED_PATCH_SIDE = 128
EXPECTED_BOOTSTRAP_DRAWS = 1000
EXPECTED_BOOTSTRAP_SEED = 13
EXPECTED_BLOCK_SIDE_VOX = 1043
EXPECTED_N_BLOCKS = 229
EXPECTED_SPACING_UM = 2.399
EXPECTED_BATCH_SIZE = 4
EXPECTED_VIEW_SIDE = 96
EXPECTED_LR = 0.0003
EXPECTED_STANDARDIZATION = "view"
EXPECTED_SCROLL = "PHerc1667"
EXPECTED_MODEL_VIEW_SIDE = 96
EXPECTED_MAX_CROP_SIDE_VOX = 1042
ALLOWED_SUMMARY_SCHEMAS = {
    "r4.0": {"r4-0-3seed-summary-v1", "r4-0-3seed-summary-v2"},
    "r4.1": {"r4-1-3seed-summary-v1", "r4-1-3seed-summary-v2"},
}
EXPECTED_SPLIT_SHA256 = "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f"
EXPECTED_LABELS_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"
ARM_EXPECT = {
    "r4.0": {"mode": "r4.0", "summary": "r4_0_3seed_summary.json", "train_rows": 5081, "train_points": 776978},
    "r4.1": {"mode": "r4.1", "summary": "r4_1_3seed_summary.json", "train_rows": 11157, "train_points": 104395906},
}
MIN_DELTA_AP = 0.015
MIN_DELTA_BEST_F05 = 0.010
MIN_DELTA_F05_AT_05 = -0.005
METRICS = ("average_precision", "best_f0_5", "f0_5_at_0_5", "best_f0_5_threshold")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name}: non-finite value {value!r}")
    return out


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def mean_std(values: list[float]) -> dict[str, Any]:
    arr = [float(v) for v in values]
    if not arr:
        return {"n": 0, "mean": None, "std_sample": None, "min": None, "max": None}
    return {
        "n": len(arr),
        "mean": sum(arr) / len(arr),
        "std_sample": statistics.stdev(arr) if len(arr) > 1 else 0.0,
        "min": min(arr),
        "max": max(arr),
    }


def _check(cond: bool, errors: list[str], message: str) -> None:
    if not cond:
        errors.append(message)


def _is_close(value: Any, expected: float, tol: float = 1e-6) -> bool:
    try:
        return abs(float(value) - expected) <= tol
    except (TypeError, ValueError):
        return False


def _load_seed(root: Path, arm: str, seed: int, expected_updates: int) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    run_dir = root / f"seed_{seed}"
    metrics_path = run_dir / "r4_metrics.json"
    val_path = run_dir / "validation_eval.json"
    for label, path in (("metrics", metrics_path), ("validation", val_path)):
        if not path.is_file():
            errors.append(f"{arm} seed {seed}: missing {label} {path}")
    if errors:
        return None, errors
    try:
        metrics = read_json(metrics_path)
        val = read_json(val_path)
    except Exception as exc:  # noqa: BLE001
        return None, [f"{arm} seed {seed}: invalid JSON ({exc})"]
    arm_cfg = ARM_EXPECT[arm]
    if int(metrics.get("seed", -1)) != int(seed):
        errors.append(f"{arm} seed {seed}: metrics seed mismatch {metrics.get('seed')!r}")
    if metrics.get("mode") != arm_cfg["mode"]:
        errors.append(f"{arm} seed {seed}: metrics mode {metrics.get('mode')!r} != {arm_cfg['mode']}")
    if metrics.get("status") != "R4_VALIDATION_PASS":
        errors.append(f"{arm} seed {seed}: metrics status {metrics.get('status')!r}")
    if val.get("status") != "EVAL_PASS":
        errors.append(f"{arm} seed {seed}: validation status {val.get('status')!r}")
    if int(metrics.get("updates", -1)) != int(expected_updates):
        errors.append(f"{arm} seed {seed}: updates {metrics.get('updates')!r} != {expected_updates}")
    if metrics.get("vram_pass") is not True:
        errors.append(f"{arm} seed {seed}: vram_pass is not true")
    for key, expected in (
        ("batch_size", EXPECTED_BATCH_SIZE),
        ("view_side", EXPECTED_VIEW_SIDE),
    ):
        if int(metrics.get(key, -1)) != expected:
            errors.append(f"{arm} seed {seed}: {key}={metrics.get(key)!r} != {expected}")
    if not _is_close(metrics.get("learning_rate"), EXPECTED_LR):
        errors.append(f"{arm} seed {seed}: learning_rate={metrics.get('learning_rate')!r}")
    if not _is_close(metrics.get("spacing_um"), EXPECTED_SPACING_UM):
        errors.append(f"{arm} seed {seed}: spacing_um={metrics.get('spacing_um')!r}")
    if metrics.get("standardization") != EXPECTED_STANDARDIZATION:
        errors.append(f"{arm} seed {seed}: standardization={metrics.get('standardization')!r}")

    split = metrics.get("split_report") or {}
    if split.get("mode") != arm_cfg["mode"]:
        errors.append(f"{arm} seed {seed}: split_report mode {split.get('mode')!r}")
    if split.get("split_sha256") != EXPECTED_SPLIT_SHA256:
        errors.append(f"{arm} seed {seed}: split_sha256 mismatch")
    if split.get("labels_sha256") != EXPECTED_LABELS_SHA256:
        errors.append(f"{arm} seed {seed}: labels_sha256 mismatch")
    if split.get("pherc0139_in_train_or_val") is not False:
        errors.append(f"{arm} seed {seed}: split_report does not assert zero PHerc0139")
    if split.get("paris4_in_train_or_val") is not False:
        errors.append(f"{arm} seed {seed}: split_report does not assert zero Paris4")
    for part in ("train", "validation"):
        if sorted(split.get(part, {}).get("scrolls", [])) != [EXPECTED_SCROLL]:
            errors.append(f"{arm} seed {seed}: {part} scrolls {split.get(part, {}).get('scrolls')!r}")
    train = split.get("train") or {}
    if int(train.get("rows", -1)) != arm_cfg["train_rows"]:
        errors.append(f"{arm} seed {seed}: train rows {train.get('rows')!r} != {arm_cfg['train_rows']}")
    if int(train.get("points", -1)) != arm_cfg["train_points"]:
        errors.append(f"{arm} seed {seed}: train points {train.get('points')!r} != {arm_cfg['train_points']}")
    val_split = split.get("validation") or {}
    if int(val_split.get("rows", -1)) != 1119 or int(val_split.get("points", -1)) != EXPECTED_POINTS:
        errors.append(f"{arm} seed {seed}: validation split counts {val_split!r}")
    if arm == "r4.1":
        if split.get("streamed_r4_1") is not True:
            errors.append(f"r4.1 seed {seed}: split_report.streamed_r4_1 is not true")
        if split.get("compact_cells") is not True:
            errors.append(f"r4.1 seed {seed}: split_report.compact_cells is not true")

    if val.get("partition") != "validation" or val.get("scroll") != EXPECTED_SCROLL:
        errors.append(f"{arm} seed {seed}: validation must be PHerc1667 internal validation")
    if val.get("seed_only") is not True:
        errors.append(f"{arm} seed {seed}: validation is not seed-only")
    if val.get("partial") is not False:
        errors.append(f"{arm} seed {seed}: validation is partial")
    if int(val.get("tiles_evaluated", -1)) != EXPECTED_TILES or int(val.get("tiles_total", -1)) != EXPECTED_TILES:
        errors.append(f"{arm} seed {seed}: tiles {val.get('tiles_evaluated')}/{val.get('tiles_total')}")
    if int(val.get("points_scored", -1)) != EXPECTED_POINTS or int(val.get("points_total", -1)) != EXPECTED_POINTS:
        errors.append(f"{arm} seed {seed}: points {val.get('points_scored')}/{val.get('points_total')}")
    if int(val.get("positive_points", -1)) != EXPECTED_POSITIVE or int(val.get("negative_points", -1)) != EXPECTED_NEGATIVE:
        errors.append(f"{arm} seed {seed}: positive/negative points mismatch")
    if int(val.get("patch_side_vox", -1)) != EXPECTED_PATCH_SIDE:
        errors.append(f"{arm} seed {seed}: patch_side_vox={val.get('patch_side_vox')!r}")
    if not _is_close(val.get("spacing_um"), EXPECTED_SPACING_UM):
        errors.append(f"{arm} seed {seed}: validation spacing_um={val.get('spacing_um')!r}")
    if val.get("strict_crop_view") != "CroppedVolumeView":
        errors.append(f"{arm} seed {seed}: strict_crop_view={val.get('strict_crop_view')!r}")
    url = str(val.get("volume_url", ""))
    if "PHerc1667" not in url or "PHerc0139" in url or "Paris4" in url:
        errors.append(f"{arm} seed {seed}: unexpected volume_url {url!r}")
    if safe_int(val.get("model_view_side"), -1) != EXPECTED_MODEL_VIEW_SIDE:
        errors.append(f"{arm} seed {seed}: model_view_side={val.get('model_view_side')!r}")
    if safe_int(val.get("max_crop_side_vox"), -1) != EXPECTED_MAX_CROP_SIDE_VOX:
        errors.append(f"{arm} seed {seed}: max_crop_side_vox={val.get('max_crop_side_vox')!r}")
    checkpoint = Path(str(val.get("checkpoint", ""))).resolve()
    expected_checkpoint = (run_dir / f"checkpoint-{expected_updates}.pt").resolve()
    if checkpoint != expected_checkpoint:
        errors.append(f"{arm} seed {seed}: checkpoint path {checkpoint} != {expected_checkpoint}")
    elif not checkpoint.is_file():
        errors.append(f"{arm} seed {seed}: checkpoint missing {checkpoint}")

    tiles = val.get("tiles")
    tile_keys: list[tuple[int, int, int]] = []
    tile_records: list[dict[str, Any]] = []
    tile_list_sha256: str | None = None
    if not isinstance(tiles, list) or len(tiles) != EXPECTED_TILES:
        errors.append(f"{arm} seed {seed}: tiles list length {len(tiles) if isinstance(tiles, list) else None}")
    else:
        sum_points = 0
        sum_finite = 0
        for tile in tiles:
            key = tile.get("tile_key_zyx") if isinstance(tile, dict) else None
            if not isinstance(key, list) or len(key) != 3:
                errors.append(f"{arm} seed {seed}: malformed tile key {key!r}")
                continue
            tile_keys.append((int(key[0]), int(key[1]), int(key[2])))
            bbox = tile.get("bbox_zyx") if isinstance(tile, dict) else None
            if not isinstance(bbox, list) or len(bbox) != 6:
                errors.append(f"{arm} seed {seed}: malformed bbox_zyx {bbox!r}")
                bbox = []
            tile_records.append({
                "tile_key_zyx": [int(v) for v in key],
                "bbox_zyx": [int(v) for v in bbox],
                "points": int(tile.get("points", 0)),
                "finite": int(tile.get("finite", 0)),
            })
            sum_points += int(tile.get("points", 0))
            sum_finite += int(tile.get("finite", 0))
        if len(set(tile_keys)) != EXPECTED_TILES:
            errors.append(f"{arm} seed {seed}: duplicate tile keys ({len(set(tile_keys))})")
        if sum_points != EXPECTED_POINTS:
            errors.append(f"{arm} seed {seed}: sum tile points {sum_points} != {EXPECTED_POINTS}")
        if sum_finite != EXPECTED_POINTS:
            errors.append(f"{arm} seed {seed}: sum tile finite {sum_finite} != {EXPECTED_POINTS}")
        if any(int(t.get("finite", -1)) > int(t.get("points", -1)) for t in tiles if isinstance(t, dict)):
            errors.append(f"{arm} seed {seed}: some tile finite > points")
        if len(tile_records) == EXPECTED_TILES:
            tile_list_sha256 = hashlib.sha256(
                json.dumps(tile_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

    boot = val.get("block_bootstrap") or {}
    if int(boot.get("draws", -1)) != EXPECTED_BOOTSTRAP_DRAWS:
        errors.append(f"{arm} seed {seed}: bootstrap draws={boot.get('draws')!r}")
    if int(boot.get("seed", -1)) != EXPECTED_BOOTSTRAP_SEED:
        errors.append(f"{arm} seed {seed}: bootstrap seed={boot.get('seed')!r}")
    if int(boot.get("block_side_vox", -1)) != EXPECTED_BLOCK_SIDE_VOX:
        errors.append(f"{arm} seed {seed}: block_side_vox={boot.get('block_side_vox')!r}")
    if int(boot.get("n_blocks", -1)) != EXPECTED_N_BLOCKS:
        errors.append(f"{arm} seed {seed}: n_blocks={boot.get('n_blocks')!r}")
    for key in ("average_precision", "best_f0_5"):
        entry = boot.get(key) or {}
        if int(entry.get("finite_draws", -1)) != EXPECTED_BOOTSTRAP_DRAWS:
            errors.append(f"{arm} seed {seed}: bootstrap {key} finite_draws={entry.get('finite_draws')!r}")
        try:
            lo = finite_number(entry.get("ci95_low"), f"{key}.ci95_low")
            hi = finite_number(entry.get("ci95_high"), f"{key}.ci95_high")
            finite_number(entry.get("mean"), f"{key}.mean")
            if lo > hi:
                errors.append(f"{arm} seed {seed}: bootstrap {key} CI low > high")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{arm} seed {seed}: bootstrap {key} invalid ({exc})")

    m = val.get("metrics") or {}
    try:
        metrics_num = {k: finite_number(m[k], k) for k in METRICS}
    except Exception as exc:  # noqa: BLE001
        return None, errors + [f"{arm} seed {seed}: invalid validation metrics ({exc})"]
    if errors:
        return None, errors
    record = {
        "arm": arm,
        "seed": int(seed),
        "metrics_path": str(metrics_path),
        "metrics_sha256": sha256_file(metrics_path),
        "validation_path": str(val_path),
        "validation_sha256": sha256_file(val_path),
        "checkpoint": str(checkpoint),
        "checkpoint_exists": True,
        "volume_url": url,
        "model_view_side": safe_int(val.get("model_view_side"), -1),
        "max_crop_side_vox": safe_int(val.get("max_crop_side_vox"), -1),
        "tiles_sha256": tile_list_sha256,
        "status": metrics.get("status"),
        "validation_status": val.get("status"),
        "mode": metrics.get("mode"),
        "updates": int(metrics.get("updates", 0)),
        "batch_size": int(metrics.get("batch_size", 0)),
        "view_side": int(metrics.get("view_side", 0)),
        "learning_rate": float(metrics.get("learning_rate", 0.0)),
        "spacing_um": float(metrics.get("spacing_um", 0.0)),
        "standardization": metrics.get("standardization"),
        "vram_pass": bool(metrics.get("vram_pass")),
        "resumed_from": metrics.get("resumed_from"),
        "training_seconds_reported": finite_number(metrics.get("training_seconds"), "training_seconds"),
        "peak_vram_allocated_gb": finite_number(metrics.get("peak_vram_allocated_gb"), "peak_vram_allocated_gb"),
        "peak_vram_reserved_gb": finite_number(metrics.get("peak_vram_reserved_gb"), "peak_vram_reserved_gb"),
        "gpu_total_used_peak_gb": finite_number(metrics.get("gpu_total_used_peak_gb"), "gpu_total_used_peak_gb"),
        "split_sha256": split.get("split_sha256"),
        "labels_sha256": split.get("labels_sha256"),
        "train_rows": int(train.get("rows", 0)),
        "train_points": int(train.get("points", 0)),
        "validation_rows": int(val_split.get("rows", 0)),
        "validation_points": int(val_split.get("points", 0)),
        "tiles_evaluated": int(val.get("tiles_evaluated", 0)),
        "tiles_total": int(val.get("tiles_total", 0)),
        "points_scored": int(val.get("points_scored", 0)),
        "positive_points": int(val.get("positive_points", 0)),
        "negative_points": int(val.get("negative_points", 0)),
        "patch_side_vox": int(val.get("patch_side_vox", 0)),
        "block_side_vox": int(boot.get("block_side_vox", 0)),
        "n_blocks": int(boot.get("n_blocks", 0)),
        "bootstrap_draws": int(boot.get("draws", 0)),
        "bootstrap_seed": int(boot.get("seed", 0)),
        "average_precision": metrics_num["average_precision"],
        "best_f0_5": metrics_num["best_f0_5"],
        "f0_5_at_0_5": metrics_num["f0_5_at_0_5"],
        "best_f0_5_threshold": metrics_num["best_f0_5_threshold"],
        "average_precision_ci95": [
            float(boot["average_precision"]["ci95_low"]),
            float(boot["average_precision"]["ci95_high"]),
        ],
        "best_f0_5_ci95": [
            float(boot["best_f0_5"]["ci95_low"]),
            float(boot["best_f0_5"]["ci95_high"]),
        ],
        "tile_keys": tile_keys,
        "tiles": tile_records,
    }
    return record, []


def load_and_verify_arm(
    root: str | Path, arm: str, seeds: tuple[int, ...] = DEFAULT_SEEDS,
    *, expected_updates: int = EXPECTED_UPDATES,
) -> tuple[dict[str, Any], list[str]]:
    root = Path(root).expanduser().resolve()
    cfg = ARM_EXPECT[arm]
    errors: list[str] = []
    summary_path = root / cfg["summary"]
    arm_out: dict[str, Any] = {
        "arm": arm,
        "root": str(root),
        "summary_path": str(summary_path),
        "seeds": [int(s) for s in seeds],
        "per_seed": {},
    }
    if not summary_path.is_file():
        return arm_out, [f"{arm}: missing summary {summary_path} (3 seeds not aggregated yet)"]
    try:
        summary = read_json(summary_path)
    except Exception as exc:  # noqa: BLE001
        return arm_out, [f"{arm}: invalid summary JSON ({exc})"]
    arm_out["summary_sha256"] = sha256_file(summary_path)
    arm_out["summary_schema"] = summary.get("schema")
    arm_out["summary_status"] = summary.get("status")
    _check(summary.get("schema") in ALLOWED_SUMMARY_SCHEMAS[arm], errors, f"{arm}: unsupported summary schema {summary.get('schema')!r}")
    _check(summary.get("status") == "COMPLETE_3SEED", errors, f"{arm}: summary status {summary.get('status')!r} != COMPLETE_3SEED")
    _check(summary.get("complete") is True, errors, f"{arm}: summary complete is not true")
    _check(summary.get("mode") == cfg["mode"], errors, f"{arm}: summary mode {summary.get('mode')!r}")
    _check(summary.get("errors") == [], errors, f"{arm}: summary has errors")
    _check(summary.get("pherc0139_evaluated") is False, errors, f"{arm}: summary pherc0139_evaluated is not false")
    _check(summary.get("holdout_evaluated") is False, errors, f"{arm}: summary holdout_evaluated is not false")
    seeds_expected_raw = summary.get("seeds_expected")
    seeds_expected = [safe_int(s, -999) for s in seeds_expected_raw] if isinstance(seeds_expected_raw, list) else []
    _check(seeds_expected == [int(s) for s in seeds], errors, f"{arm}: summary seeds_expected mismatch")
    _check(summary.get("missing_seeds") == [], errors, f"{arm}: summary missing_seeds not empty")
    _check(safe_int(summary.get("expected_tiles"), -1) == EXPECTED_TILES, errors, f"{arm}: summary expected_tiles mismatch")
    pipeline_status_path = root / "pipeline_status.txt"
    if pipeline_status_path.is_file():
        try:
            status_lines = pipeline_status_path.read_text(encoding="utf-8").splitlines()
            first_status = status_lines[0].strip() if status_lines else ""
            arm_out["pipeline_status"] = first_status
            if not first_status.startswith("PIPELINE_DONE"):
                errors.append(f"{arm}: pipeline_status is {first_status!r}, not PIPELINE_DONE")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{arm}: cannot read pipeline_status.txt ({exc})")
    per_seed_summary = summary.get("per_seed") or {}
    if not isinstance(per_seed_summary, dict):
        errors.append(f"{arm}: summary per_seed is not an object")
        per_seed_summary = {}
    for seed in seeds:
        try:
            rec, seed_errors = _load_seed(root, arm, int(seed), expected_updates)
        except Exception as exc:  # noqa: BLE001
            rec, seed_errors = None, [f"{arm} seed {seed}: parser error ({exc})"]
        errors.extend(seed_errors)
        if rec is None:
            continue
        summary_rec = per_seed_summary.get(str(seed)) or {}
        if summary_rec.get("metrics_sha256") != rec["metrics_sha256"]:
            errors.append(f"{arm} seed {seed}: summary metrics_sha256 does not match file")
        if summary_rec.get("validation_sha256") != rec["validation_sha256"]:
            errors.append(f"{arm} seed {seed}: summary validation_sha256 does not match file")
        if summary_rec.get("status") != rec["status"] or summary_rec.get("validation_status") != rec["validation_status"]:
            errors.append(f"{arm} seed {seed}: summary status mismatch")
        for key in ("average_precision", "best_f0_5", "f0_5_at_0_5", "best_f0_5_threshold"):
            try:
                if not _is_close(summary_rec.get(key), rec[key], 1e-9):
                    errors.append(f"{arm} seed {seed}: summary {key} mismatch")
            except (TypeError, ValueError):
                errors.append(f"{arm} seed {seed}: summary {key} missing/invalid")
        arm_out["per_seed"][str(seed)] = rec
    return arm_out, errors


def verify_protocol_parity(
    arm0: dict[str, Any], arm1: dict[str, Any], seeds: tuple[int, ...] = DEFAULT_SEEDS
) -> list[str]:
    errors: list[str] = []
    reference_tiles: list[tuple[int, int, int]] | None = None
    reference_tile_records: list[dict[str, Any]] | None = None
    reference_volume_url: str | None = None
    for seed in seeds:
        r0 = (arm0.get("per_seed") or {}).get(str(seed))
        r1 = (arm1.get("per_seed") or {}).get(str(seed))
        if r0 is None or r1 is None:
            errors.append(f"parity seed {seed}: missing record in one arm")
            continue
        for key in ("updates", "batch_size", "view_side", "spacing_um", "standardization",
                    "tiles_evaluated", "tiles_total", "points_scored", "positive_points",
                    "negative_points", "patch_side_vox", "block_side_vox", "n_blocks",
                    "bootstrap_draws", "bootstrap_seed", "model_view_side", "max_crop_side_vox",
                    "volume_url"):
            if r0[key] != r1[key]:
                errors.append(f"parity seed {seed}: {key} differs R4.0={r0[key]!r} R4.1={r1[key]!r}")
        if not _is_close(r0["learning_rate"], r1["learning_rate"]):
            errors.append(f"parity seed {seed}: learning_rate differs")
        if r0["split_sha256"] != r1["split_sha256"] or r1["split_sha256"] != EXPECTED_SPLIT_SHA256:
            errors.append(f"parity seed {seed}: split sha differs")
        if r0["labels_sha256"] != r1["labels_sha256"] or r1["labels_sha256"] != EXPECTED_LABELS_SHA256:
            errors.append(f"parity seed {seed}: labels sha differs")
        if r0["train_rows"] != ARM_EXPECT["r4.0"]["train_rows"] or r0["train_points"] != ARM_EXPECT["r4.0"]["train_points"]:
            errors.append(f"parity seed {seed}: R4.0 train table mismatch")
        if r1["train_rows"] != ARM_EXPECT["r4.1"]["train_rows"] or r1["train_points"] != ARM_EXPECT["r4.1"]["train_points"]:
            errors.append(f"parity seed {seed}: R4.1 train table mismatch")
        if list(r0["tile_keys"]) != list(r1["tile_keys"]):
            errors.append(f"parity seed {seed}: validation tile keys differ between arms")
        if r0.get("tiles") != r1.get("tiles"):
            errors.append(f"parity seed {seed}: full validation tiles (key/bbox/points/finite) differ between arms")
        if r0["tiles_sha256"] != r1["tiles_sha256"]:
            errors.append(f"parity seed {seed}: tiles_sha256 differs between arms")
        if reference_tiles is None:
            reference_tiles = list(r0["tile_keys"])
            reference_tile_records = r0.get("tiles")
            reference_volume_url = r0.get("volume_url")
        elif (list(r0["tile_keys"]) != reference_tiles or list(r1["tile_keys"]) != reference_tiles
              or r0.get("tiles") != reference_tile_records or r1.get("tiles") != reference_tile_records):
            errors.append(f"parity seed {seed}: validation tiles differ from reference seed")
        if r0.get("volume_url") != reference_volume_url or r1.get("volume_url") != reference_volume_url:
            errors.append(f"parity seed {seed}: volume_url differs from reference seed")
    return errors


def extract_training_diagnostics(
    arm_root: str | Path, arm: str, seeds: tuple[int, ...] = DEFAULT_SEEDS,
    *, expected_updates: int = EXPECTED_UPDATES,
) -> tuple[dict[str, Any], list[str]]:
    root = Path(arm_root).expanduser().resolve()
    errors: list[str] = []
    out: dict[str, Any] = {"arm": arm, "root": str(root), "per_seed": {}}
    for seed in seeds:
        try:
            run_dir = root / f"seed_{seed}"
            rec, audit_errors = audit_updates_jsonl(run_dir / "updates.jsonl", expected_updates)
            errors.extend(f"{arm} seed {seed}: {error}" for error in audit_errors)
            metrics_path = run_dir / "r4_metrics.json"
            metrics = read_json(metrics_path) if metrics_path.is_file() else {}
            first = rec.get("loss_first50_mean")
            last = rec.get("loss_last50_mean")
            rec.update({
                "updates": int(rec.get("unique_updates_count", 0)),
                "loss_last50_minus_first50": (
                    round(float(last) - float(first), 6)
                    if first is not None and last is not None else None
                ),
                "reported_training_seconds": metrics.get("training_seconds"),
                "training_seconds_reported": metrics.get("training_seconds"),
                "training_seconds_mismatch_note": (
                    "reported training_seconds is session-only; effective_training_seconds is reconstructed from updates.jsonl"
                ),
                "remote_stats_metrics": metrics.get("remote_stats"),
                "resumed_from": metrics.get("resumed_from"),
                "reported_peak_vram_allocated_gb": metrics.get("peak_vram_allocated_gb"),
                "reported_peak_vram_reserved_gb": metrics.get("peak_vram_reserved_gb"),
                "reported_gpu_total_used_peak_gb": metrics.get("gpu_total_used_peak_gb"),
                "vram_caveat": (
                    "If resumed_from is checkpoint-2000.pt (validation-only resume), reported VRAM reflects validation, not training"
                ),
            })
            out["per_seed"][str(seed)] = rec
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{arm} seed {seed}: diagnostics parser error ({exc})")
    return out, errors


def compute_paired_seed_deltas(
    arm0: dict[str, Any], arm1: dict[str, Any], seeds: tuple[int, ...] = DEFAULT_SEEDS
) -> dict[str, Any]:
    out: dict[str, Any] = {"per_seed": {}, "metrics": {}}
    for seed in seeds:
        r0 = (arm0.get("per_seed") or {}).get(str(seed))
        r1 = (arm1.get("per_seed") or {}).get(str(seed))
        if r0 is None or r1 is None:
            continue
        row = {"seed": int(seed)}
        for key in METRICS:
            row[key] = {"r4_0": r0[key], "r4_1": r1[key], "delta": r1[key] - r0[key]}
        out["per_seed"][str(seed)] = row
    for key in METRICS:
        deltas = [out["per_seed"][str(s)][key]["delta"] for s in seeds if str(s) in out["per_seed"]]
        base = [arm0["per_seed"][str(s)][key] for s in seeds if str(s) in arm0.get("per_seed", {})]
        new = [arm1["per_seed"][str(s)][key] for s in seeds if str(s) in arm1.get("per_seed", {})]
        d_stats = mean_std(deltas)
        d_stats["positive_count"] = sum(1 for v in deltas if v > 0.0)
        d_stats["negative_count"] = sum(1 for v in deltas if v < 0.0)
        d_stats["zero_count"] = sum(1 for v in deltas if v == 0.0)
        d_stats["all_positive"] = bool(deltas) and all(v > 0.0 for v in deltas)
        b_stats = mean_std(base)
        n_stats = mean_std(new)
        d_stats["effect_size_vs_r4_0_std"] = (
            (d_stats["mean"] / b_stats["std_sample"]) if b_stats["std_sample"] and d_stats["mean"] is not None else None
        )
        d_stats["relative_change_pct"] = (
            (100.0 * d_stats["mean"] / b_stats["mean"]) if b_stats["mean"] not in (None, 0.0) and d_stats["mean"] is not None else None
        )
        out["metrics"][key] = {
            "r4_0": b_stats,
            "r4_1": n_stats,
            "delta": d_stats,
            "unit": "fraction",
        }
    return out


def evaluate_decision_rules(
    deltas: dict[str, Any],
    *,
    paired_bootstrap_confirmed: bool | None = None,
) -> dict[str, Any]:
    ap = deltas["metrics"]["average_precision"]["delta"]
    fbest = deltas["metrics"]["best_f0_5"]["delta"]
    ffixed = deltas["metrics"]["f0_5_at_0_5"]["delta"]
    n_seeds = int(ap.get("n") or 0)
    required_positive = n_seeds
    thresholds = {
        "min_delta_ap_mean": MIN_DELTA_AP,
        "min_delta_best_f0_5_mean": MIN_DELTA_BEST_F05,
        "min_delta_f0_5_at_0_5_mean": MIN_DELTA_F05_AT_05,
        "required_positive_ap_seeds": required_positive,
        "requires_paired_bootstrap_for_final_promotion": True,
    }
    reasons: list[str] = []
    eps = 1e-12  # float representation tolerance only; thresholds stay pre-registered
    cond_seeds = n_seeds > 0 and ap["positive_count"] == n_seeds
    cond_ap = ap["mean"] is not None and ap["mean"] >= MIN_DELTA_AP - eps
    cond_fbest = fbest["mean"] is not None and fbest["mean"] >= MIN_DELTA_BEST_F05 - eps
    cond_ffixed = ffixed["mean"] is not None and ffixed["mean"] >= MIN_DELTA_F05_AT_05 - eps
    reasons.append(f"AP delta positive on {ap['positive_count']}/{n_seeds} seeds (need {required_positive}/{n_seeds}): {'OK' if cond_seeds else 'FAIL'}")
    reasons.append(f"mean AP delta {ap['mean']:+.6f} >= {MIN_DELTA_AP:+.6f}: {'OK' if cond_ap else 'FAIL'}")
    reasons.append(f"mean best F0.5 delta {fbest['mean']:+.6f} >= {MIN_DELTA_BEST_F05:+.6f}: {'OK' if cond_fbest else 'FAIL'}")
    reasons.append(f"mean F0.5@0.5 delta {ffixed['mean']:+.6f} >= {MIN_DELTA_F05_AT_05:+.6f}: {'OK' if cond_ffixed else 'FAIL'}")
    reject = (ap["mean"] is not None and ap["mean"] <= 0.0) or ap["positive_count"] <= (n_seeds // 3)
    paired_status = "confirmed" if paired_bootstrap_confirmed is True else ("not_confirmed" if paired_bootstrap_confirmed is False else "pending")
    if cond_seeds and cond_ap and cond_fbest and cond_ffixed:
        if paired_bootstrap_confirmed is True:
            verdict = "PROMOTE_R4_1_CANDIDATE"
            decision_stage = "level1_and_level2"
        elif paired_bootstrap_confirmed is False:
            verdict = "HOLD_R4_1_PAIRED_BOOTSTRAP_NOT_CONFIRMED"
            decision_stage = "level1_pass_level2_not_confirmed"
            reasons.append("Paired spatial block bootstrap was run and did not confirm the AP gain; keep R4.0 as candidate.")
        else:
            verdict = "PROMOTE_R4_1_CANDIDATE_PENDING_PAIRED_BOOTSTRAP"
            decision_stage = "level1_pass_level2_pending"
            reasons.append("Paired spatial block bootstrap is still required before final internal promotion.")
    elif reject:
        verdict = "REJECT_R4_1_KEEP_R4_0"
        decision_stage = "level1_reject"
    else:
        verdict = "INCONCLUSIVE_RUN_PAIRED_CHECK"
        decision_stage = "level1_inconclusive"
        reasons.append("Run the paired spatial block bootstrap on the same validation points before deciding.")
    return {
        "verdict": verdict,
        "decision_stage": decision_stage,
        "reasons": reasons,
        "thresholds": thresholds,
        "paired_bootstrap_confirmed": paired_bootstrap_confirmed,
        "paired_bootstrap_status": paired_status,
        "promote_level1_conditions": {
            "ap_all_seeds_positive": cond_seeds,
            "ap_mean_ge_threshold": cond_ap,
            "best_f0_5_mean_ge_threshold": cond_fbest,
            "f0_5_at_0_5_mean_ge_threshold": cond_ffixed,
        },
        "note": f"Internal PHerc1667 validation only; n={n_seeds} seeds; never triggers PHerc0139/holdout evaluation.",
    }


def render_comparison_md(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# R4.1 vs R4.0 — comparaison de validation interne PHerc1667")
    lines.append("")
    lines.append(f"- Statut : **{result['status']}**")
    lines.append(f"- Généré (UTC) : `{result['generated_at_utc']}`")
    lines.append(f"- Seeds : `{result['seeds']}` (appariées par seed)")
    lines.append("- Validation : PHerc1667 interne, partition `validation`, seed-only, patch 128, 1891/1891 tuiles, 158 385 points, bootstrap bloc 1043 vox × 1000 tirages, seed 13.")
    lines.append("- **PHerc0139 : non évalué, holdout non ouvert. Aucun Paris4.**")
    lines.append("- R4.0 = seed-only (5 081 lignes / 776 978 points) ; R4.1 = seed+grown (11 157 lignes / 104 395 906 points).")
    lines.append("")
    decision = result["decision"]
    lines.append(f"## Verdict interne : `{decision['verdict']}`")
    lines.append("")
    lines.append(f"- Étape : `{decision['decision_stage']}`")
    for reason in decision["reasons"]:
        lines.append(f"- {reason}")
    lines.append("- Rappel : ce verdict est une aide de décision interne à 3 seeds ; il ne remplace pas le bootstrap spatial apparié ni le holdout PHerc0139 (interdit sans accord écrit).")
    lines.append("")
    lines.append("## Résultats par seed")
    lines.append("")
    lines.append("| Seed | R4.0 AP | R4.1 AP | ΔAP | R4.0 best F0.5 | R4.1 best F0.5 | Δbest F0.5 | ΔF0.5@0.5 | Δseuil |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for seed in result["seeds"]:
        row = result["deltas"]["per_seed"].get(str(seed))
        if not row:
            lines.append(f"| {seed} | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {seed} | {row['average_precision']['r4_0']:.6f} | {row['average_precision']['r4_1']:.6f} | "
            f"{row['average_precision']['delta']:+.6f} | {row['best_f0_5']['r4_0']:.6f} | "
            f"{row['best_f0_5']['r4_1']:.6f} | {row['best_f0_5']['delta']:+.6f} | "
            f"{row['f0_5_at_0_5']['delta']:+.6f} | {row['best_f0_5_threshold']['delta']:+.6f} |"
        )
    lines.append("")
    lines.append("## Agrégats et deltas appariés (moyenne ± écart-type échantillon)")
    lines.append("")
    lines.append("| Métrique | R4.0 | R4.1 | Δ apparié | Seeds Δ>0 | Taille d'effet / σ R4.0 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, label in (("average_precision", "AP (primaire)"), ("best_f0_5", "best F0.5"), ("f0_5_at_0_5", "F0.5@0.5"), ("best_f0_5_threshold", "Seuil F0.5")):
        m = result["deltas"]["metrics"][key]
        b, n, d = m["r4_0"], m["r4_1"], m["delta"]
        eff = f"{d['effect_size_vs_r4_0_std']:.2f}" if d["effect_size_vs_r4_0_std"] is not None else "-"
        n_seeds = int(d.get("n") or 0)
        lines.append(
            f"| {label} | {b['mean']:.6f} ± {b['std_sample']:.6f} | {n['mean']:.6f} ± {n['std_sample']:.6f} | "
            f"{d['mean']:+.6f} ± {d['std_sample']:.6f} | {d['positive_count']}/{n_seeds} | {eff} |"
        )
    lines.append("")
    lines.append("Lecture : les IC95 bootstrap par seed sont spatiaux et non appariés ; ils ne prouvent pas ΔAP. Le test de référence est le bootstrap par blocs apparié sur les mêmes points (niveau 2).")
    lines.append("")
    lines.append("## Diagnostics d'entraînement (reconstitués depuis updates.jsonl)")
    lines.append("")
    lines.append("| Seed | R4.0 durée s | R4.1 durée s | R4.0 loss L50−F50 | R4.1 loss L50−F50 | R4.0 chunks manquants | R4.1 chunks manquants | Reprises |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for seed in result["seeds"]:
        d0 = result["training_diagnostics"]["r4_0"]["per_seed"].get(str(seed), {})
        d1 = result["training_diagnostics"]["r4_1"]["per_seed"].get(str(seed), {})
        resumed = []
        if d0.get("resumed_from"):
            resumed.append(f"R4.0:{Path(str(d0['resumed_from'])).name}")
        if d1.get("resumed_from"):
            resumed.append(f"R4.1:{Path(str(d1['resumed_from'])).name}")
        lines.append(
            f"| {seed} | {d0.get('effective_training_seconds', '-')} | {d1.get('effective_training_seconds', '-')} | "
            f"{d0.get('loss_last50_minus_first50', '-')} | {d1.get('loss_last50_minus_first50', '-')} | "
            f"{(d0.get('remote_delta_sums') or {}).get('missing_chunks', '-')} | "
            f"{(d1.get('remote_delta_sums') or {}).get('missing_chunks', '-')} | {', '.join(resumed) or 'aucune'} |"
        )
    lines.append("")
    lines.append("## Contrôles de protocole et limites")
    lines.append("")
    lines.append("- Vérifiés : 6/6 `R4_VALIDATION_PASS` + `EVAL_PASS`, 1891/1891 tuiles, 158 385 points (63 249 positifs / 95 136 négatifs), patch 128, bootstrap 1000 × blocs 1043, hashes split/labels, parité des hyperparamètres, mêmes tuiles complètes de validation (clé/bbox/points/finite), même URL de volume, chemins de checkpoints exacts.")
    lines.append("- R4.1 vérifie aussi `streamed_r4_1=true` et `compact_cells=true` dans ses `split_report`.")
    n_seeds_txt = len(result["seeds"])
    lines.append(f"- Limites : n={n_seeds_txt} seeds ; un test t sur n={n_seeds_txt} est très peu puissant ; ne pas moyenner les bornes IC95 par seed comme un IC global ; ne pas sélectionner la meilleure seed ni multiplier les variantes sur PHerc0139 ; aucune conclusion holdout.")
    paired = result.get("paired_bootstrap") or {}
    if paired.get("provided") is True:
        lines.append("## Preuve niveau 2 (bootstrap spatial par blocs apparié)")
        lines.append("")
        lines.append(f"- Verdict niveau 2 : **{paired.get('verdict')}** (confirmé : `{paired.get('paired_bootstrap_confirmed')}`).")
        lines.append(f"- Preuve JSON : `{paired.get('path')}` (sha256 `{paired.get('sha256')}`).")
        dec = paired.get("decision_rule") or {}
        lines.append(
            f"- Règle : borne basse IC95 ensemble ΔAP > 0 ET ≥ 2/3 seeds > 0 ET tirages finis. "
            f"Borne basse ensemble : `{dec.get('ensemble_ap_ci95_low')}` ; seeds positifs : "
            f"`{dec.get('per_seed_ap_ci95_low_positive_count')}` ; tirages finis : `{dec.get('all_finite_draws')}`."
        )
        if paired.get("paired_bootstrap_confirmed") is True:
            lines.append("- Prochaine étape de preuve : sensibilité stratifiée patch 128/256/512 et calibration ; holdout PHerc0139 interdit sans accord écrit.")
        else:
            lines.append("- Prochaine étape de preuve : le bootstrap apparié n'a pas confirmé le gain ; conserver R4.0 et ne pas promouvoir R4.1.")
    else:
        lines.append("- Prochaine étape de preuve : bootstrap par blocs apparié sur les scores voxel-par-voxel (PHerc1667 validation uniquement), ensemble 3 seeds, calibration et sensibilité stratifiée patch 128/256/512.")
    lines.append("")
    if result.get("errors"):
        lines.append("## Erreurs")
        lines.append("")
        for err in result["errors"]:
            lines.append(f"- {err}")
        lines.append("")
    return "\n".join(lines)


def load_paired_bootstrap(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Optional level-2 paired block bootstrap proof; fail-closed on malformed input."""
    if not path.is_file():
        return None, [f"paired bootstrap JSON missing: {path}"]
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return None, [f"paired bootstrap JSON unreadable: {exc}"]
    if not isinstance(data, dict):
        return None, ["paired bootstrap JSON is not an object"]
    errors: list[str] = []
    if data.get("schema") != "r4-paired-block-bootstrap-v1":
        errors.append("paired bootstrap schema mismatch")
    if data.get("status") != "PAIRED_BOOTSTRAP_DONE":
        errors.append(f"paired bootstrap status invalid: {data.get('status')!r}")
    confirmed = data.get("paired_bootstrap_confirmed")
    verdict = data.get("verdict")
    if not isinstance(confirmed, bool):
        errors.append("paired_bootstrap_confirmed must be boolean")
    expected_verdict = "PAIRED_BOOTSTRAP_CONFIRMED" if confirmed is True else "PAIRED_BOOTSTRAP_NOT_CONFIRMED"
    if verdict != expected_verdict:
        errors.append(f"paired bootstrap verdict mismatch: {verdict!r} vs {expected_verdict!r}")
    for flag in ("pherc0139_evaluated", "holdout_evaluated", "paris4_included", "torch_imported"):
        if data.get(flag) is not False and not (flag == "torch_imported" and "torch_imported" not in data):
            errors.append(f"paired bootstrap {flag} must be false")
    cfg = data.get("config") or {}
    if cfg.get("seeds") != list(DEFAULT_SEEDS):
        errors.append("paired bootstrap seeds mismatch")
    for key, expected in (("draws", EXPECTED_BOOTSTRAP_DRAWS), ("bootstrap_seed", EXPECTED_BOOTSTRAP_SEED),
                          ("block_side_vox", EXPECTED_BLOCK_SIDE_VOX), ("n_blocks", EXPECTED_N_BLOCKS),
                          ("points", EXPECTED_POINTS), ("positive_points", EXPECTED_POSITIVE),
                          ("negative_points", EXPECTED_NEGATIVE)):
        if cfg.get(key) != expected:
            errors.append(f"paired bootstrap config {key} mismatch: {cfg.get(key)!r} != {expected!r}")
    if cfg.get("partition") != "validation" or cfg.get("scroll") != EXPECTED_SCROLL:
        errors.append("paired bootstrap partition/scroll invalid")
    dec = data.get("decision_rule") or {}
    if not isinstance(dec, dict):
        errors.append("paired bootstrap decision_rule is not an object")
        dec = {}
    if not isinstance(dec.get("all_finite_draws"), bool):
        errors.append("paired bootstrap decision_rule.all_finite_draws must be boolean")
    if dec.get("all_finite_draws") is not True and confirmed is True:
        errors.append("paired bootstrap confirmed with non-finite draws")
    try:
        ci_low = finite_number(dec.get("ensemble_ap_ci95_low"), "ensemble_ap_ci95_low")
        if ci_low > 0 and confirmed is not True:
            errors.append("paired bootstrap ci_low > 0 but paired_bootstrap_confirmed is not true")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"paired bootstrap decision_rule bounds invalid ({exc})")
        ci_low = None
    pos_count = dec.get("per_seed_ap_ci95_low_positive_count")
    if isinstance(pos_count, bool) or not isinstance(pos_count, int) or pos_count < 0 or pos_count > len(DEFAULT_SEEDS):
        errors.append("paired bootstrap decision_rule positive seed count invalid")
        pos_count = None
    if confirmed is True and not (ci_low is not None and ci_low > 0 and pos_count is not None and pos_count >= 2):
        errors.append("paired bootstrap confirmed but decision_rule bounds invalid")
    observed = data.get("observed") or {}
    observed_per_seed: dict[str, dict[str, dict[str, float]]] = {}
    if not isinstance(observed, dict) or not isinstance(observed.get("per_seed"), dict):
        errors.append("paired bootstrap observed.per_seed missing")
    else:
        for arm in ("r4_0", "r4_1"):
            arm_obs = observed["per_seed"].get(arm)
            if not isinstance(arm_obs, dict):
                errors.append(f"paired bootstrap observed.per_seed.{arm} missing")
                continue
            observed_per_seed[arm] = {}
            for seed in DEFAULT_SEEDS:
                row = arm_obs.get(str(seed))
                if not isinstance(row, dict):
                    errors.append(f"paired bootstrap observed.per_seed.{arm}.{seed} missing")
                    continue
                vals: dict[str, float] = {}
                for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
                    try:
                        vals[metric] = finite_number(row.get(metric), f"observed.{arm}.{seed}.{metric}")
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"paired bootstrap observed invalid ({exc})")
                observed_per_seed[arm][str(seed)] = vals
    val_sha = data.get("validation_sha256")
    validation_hashes: dict[str, dict[str, str]] = {}
    if not isinstance(val_sha, dict):
        errors.append("paired bootstrap validation_sha256 mapping missing")
    else:
        for arm in ("r4_0", "r4_1"):
            arm_map = val_sha.get(arm)
            if not isinstance(arm_map, dict):
                errors.append(f"paired bootstrap validation_sha256.{arm} missing")
                continue
            validation_hashes[arm] = {}
            for seed in DEFAULT_SEEDS:
                val = arm_map.get(str(seed))
                if not isinstance(val, str) or len(val) != 64:
                    errors.append(f"paired bootstrap validation_sha256.{arm}.{seed} invalid")
                    continue
                validation_hashes[arm][str(seed)] = val
    inputs = data.get("inputs")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("r4_0_root"), str) or not isinstance(inputs.get("r4_1_root"), str):
        errors.append("paired bootstrap inputs roots missing")
        inputs = {}
    if errors:
        return None, errors
    return {
        "provided": True,
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "verdict": verdict,
        "paired_bootstrap_confirmed": confirmed,
        "decision_rule": dec,
        "observed_per_seed": observed_per_seed,
        "validation_sha256": validation_hashes,
        "inputs": inputs,
    }, []


def verify_paired_bootstrap_link(
    meta: dict[str, Any], arm0: dict[str, Any], arm1: dict[str, Any], seeds: tuple[int, ...]
) -> list[str]:
    """Fail closed if the level-2 JSON does not match the exact arms/validation files loaded."""
    errors: list[str] = []
    inputs = meta.get("inputs") or {}
    for key, arm in (("r4_0_root", arm0), ("r4_1_root", arm1)):
        try:
            if Path(str(inputs.get(key))).expanduser().resolve() != Path(str(arm.get("root"))).expanduser().resolve():
                errors.append(f"paired bootstrap inputs.{key} does not match loaded root")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"paired bootstrap inputs.{key} invalid ({exc})")
    obs = meta.get("observed_per_seed") or {}
    hashes = meta.get("validation_sha256") or {}
    for arm_name, arm in (("r4_0", arm0), ("r4_1", arm1)):
        for seed in seeds:
            row = (arm.get("per_seed") or {}).get(str(seed))
            if not isinstance(row, dict):
                errors.append(f"paired bootstrap: loaded arm {arm_name} seed {seed} missing")
                continue
            if ((hashes.get(arm_name) or {}).get(str(seed))) != row.get("validation_sha256"):
                errors.append(f"paired bootstrap validation_sha256 mismatch for {arm_name} seed {seed}")
            for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
                try:
                    observed = finite_number((obs.get(arm_name) or {}).get(str(seed), {}).get(metric),
                                             f"paired observed {arm_name} {seed} {metric}")
                    loaded = finite_number(row.get(metric), f"loaded {arm_name} {seed} {metric}")
                    if not _is_close(observed, loaded, 1e-5):
                        errors.append(
                            f"paired bootstrap observed {arm_name} seed {seed} {metric} {observed:.8f} != loaded {loaded:.8f}"
                        )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"paired bootstrap observed link invalid ({exc})")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare R4.1 vs R4.0 internal PHerc1667 validation (CPU-only, fail-closed).")
    parser.add_argument("--r4-0-root", type=Path, default=DEFAULT_R4_0_ROOT)
    parser.add_argument("--r4-1-root", type=Path, default=DEFAULT_R4_1_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--paired-bootstrap-json", type=Path, default=None,
                        help="optional level-2 paired spatial block bootstrap JSON (PHerc1667 validation only)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    seeds = tuple(int(s) for s in args.seeds)
    if seeds != DEFAULT_SEEDS:
        print(json.dumps({
            "status": "R4_COMPARISON_BLOCKED",
            "ready": False,
            "errors": [f"frozen protocol requires seeds {list(DEFAULT_SEEDS)}, got {list(seeds)}"],
            "pherc0139_evaluated": False,
        }, indent=2, ensure_ascii=False))
        return 2
    out_json = args.out_json.expanduser().resolve()
    out_md = args.out_md.expanduser().resolve()
    torch_loaded = "torch" in sys.modules
    errors: list[str] = []
    if torch_loaded:
        errors.append("torch was imported in the CPU-only comparison process")
    arm0: dict[str, Any] = {"per_seed": {}}
    arm1: dict[str, Any] = {"per_seed": {}}
    err0: list[str] = []
    err1: list[str] = []
    paired_meta: dict[str, Any] | None = None
    if args.paired_bootstrap_json is not None:
        paired_meta, paired_errs = load_paired_bootstrap(args.paired_bootstrap_json)
        errors.extend(paired_errs)
    if not errors:
        try:
            arm0, err0 = load_and_verify_arm(args.r4_0_root, "r4.0", seeds)
            arm1, err1 = load_and_verify_arm(args.r4_1_root, "r4.1", seeds)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"arm loader parser error ({exc})")
        errors.extend(err0 + err1)
    parity_errors: list[str] = []
    if not errors:
        try:
            parity_errors = verify_protocol_parity(arm0, arm1, seeds)
            errors.extend(parity_errors)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"parity parser error ({exc})")
    if not errors and paired_meta is not None:
        try:
            errors.extend(verify_paired_bootstrap_link(paired_meta, arm0, arm1, seeds))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"paired bootstrap link parser error ({exc})")
    diag0: dict[str, Any] = {"arm": "r4.0", "per_seed": {}}
    diag1: dict[str, Any] = {"arm": "r4.1", "per_seed": {}}
    if not errors:
        try:
            diag0, diag_err0 = extract_training_diagnostics(args.r4_0_root, "r4.0", seeds)
            diag1, diag_err1 = extract_training_diagnostics(args.r4_1_root, "r4.1", seeds)
            errors.extend(diag_err0 + diag_err1)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"diagnostics parser error ({exc})")
    if errors:
        payload = {
            "status": "R4_COMPARISON_BLOCKED",
            "ready": False,
            "dry_run": bool(args.dry_run),
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "r4_0_root": str(Path(args.r4_0_root).expanduser().resolve()),
            "r4_1_root": str(Path(args.r4_1_root).expanduser().resolve()),
            "seeds": list(seeds),
            "errors": errors,
            "torch_imported": torch_loaded,
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_included": False,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 2
    deltas = compute_paired_seed_deltas(arm0, arm1, seeds)
    paired_confirmed = None if paired_meta is None else bool(paired_meta.get("paired_bootstrap_confirmed"))
    decision = evaluate_decision_rules(deltas, paired_bootstrap_confirmed=paired_confirmed)
    result: dict[str, Any] = {
        "schema": "r4-1-vs-r4-0-comparison-v2",
        "status": "R4_COMPARISON_READY",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "r4_0_root": arm0["root"],
        "r4_1_root": arm1["root"],
        "seeds": list(seeds),
        "summary_inputs": {
            "r4_0": {"summary_path": arm0["summary_path"], "summary_sha256": arm0["summary_sha256"],
                     "per_seed_metrics_sha256": {str(s): arm0["per_seed"][str(s)]["metrics_sha256"] for s in seeds},
                     "per_seed_validation_sha256": {str(s): arm0["per_seed"][str(s)]["validation_sha256"] for s in seeds}},
            "r4_1": {"summary_path": arm1["summary_path"], "summary_sha256": arm1["summary_sha256"],
                     "per_seed_metrics_sha256": {str(s): arm1["per_seed"][str(s)]["metrics_sha256"] for s in seeds},
                     "per_seed_validation_sha256": {str(s): arm1["per_seed"][str(s)]["validation_sha256"] for s in seeds}},
        },
        "protocol_parity": {
            "passed": not parity_errors,
            "errors": parity_errors,
            "same_seeds": list(seeds),
            "same_validation_tiles": True,
            "same_validation_tiles_full_key_bbox_points_finite": True,
            "same_validation_points": EXPECTED_POINTS,
            "same_hyperparameters": True,
            "same_volume_url": True,
            "tiles_sha256": {str(s): arm0["per_seed"][str(s)]["tiles_sha256"] for s in seeds},
            "r4_0_train_rows": ARM_EXPECT["r4.0"]["train_rows"],
            "r4_0_train_points": ARM_EXPECT["r4.0"]["train_points"],
            "r4_1_train_rows": ARM_EXPECT["r4.1"]["train_rows"],
            "r4_1_train_points": ARM_EXPECT["r4.1"]["train_points"],
            "split_sha256": EXPECTED_SPLIT_SHA256,
            "labels_sha256": EXPECTED_LABELS_SHA256,
        },
        "validation": {
            "partition": "validation",
            "scroll": EXPECTED_SCROLL,
            "seed_only": True,
            "tiles": EXPECTED_TILES,
            "points_scored": EXPECTED_POINTS,
            "positive_points": EXPECTED_POSITIVE,
            "negative_points": EXPECTED_NEGATIVE,
            "patch_side_vox": EXPECTED_PATCH_SIDE,
            "bootstrap_draws": EXPECTED_BOOTSTRAP_DRAWS,
            "bootstrap_seed": EXPECTED_BOOTSTRAP_SEED,
            "block_side_vox": EXPECTED_BLOCK_SIDE_VOX,
            "n_blocks": EXPECTED_N_BLOCKS,
        },
        "per_seed": {
            "r4_0": {str(s): {k: v for k, v in arm0["per_seed"][str(s)].items() if k not in ("tiles", "tile_keys")} for s in seeds},
            "r4_1": {str(s): {k: v for k, v in arm1["per_seed"][str(s)].items() if k not in ("tiles", "tile_keys")} for s in seeds},
        },
        "deltas": deltas,
        "decision": decision,
        "paired_bootstrap": paired_meta if paired_meta is not None else {"provided": False, "paired_bootstrap_confirmed": None, "verdict": "PAIRED_BOOTSTRAP_PENDING"},
        "training_diagnostics": {"r4_0": diag0, "r4_1": diag1},
        "limitations": [
            "Internal PHerc1667 validation only; not holdout and not a competition score.",
            ("n=3 seeds; paired spatial block bootstrap proof attached and applied to the decision." if paired_meta is not None
             else "n=3 seeds; marginal per-seed bootstrap CIs are spatial and unpaired; paired block bootstrap is still required."),
            "Do not average per-seed CI bounds as a global CI; do not select the best seed; do not evaluate PHerc0139 without written approval.",
            "best_f0_5 threshold is optimized on the same validation points; f0_5_at_0_5 is reported alongside.",
        ],
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
        "paris4_included": False,
        "torch_imported": torch_loaded,
        "gpu_used": False,
        "volume_opened": False,
    }
    if args.dry_run:
        print(json.dumps({
            "status": "R4_COMPARISON_DRY_RUN_READY",
            "ready": True,
            "dry_run": True,
            "verdict": decision["verdict"],
            "ap_delta_mean": deltas["metrics"]["average_precision"]["delta"]["mean"],
            "ap_positive_seeds": deltas["metrics"]["average_precision"]["delta"]["positive_count"],
            "would_write_json": str(out_json),
            "would_write_md": str(out_md),
            "pherc0139_evaluated": False,
        }, indent=2, ensure_ascii=False))
        return 0
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    json_tmp = out_json.with_name(out_json.name + ".tmp")
    md_tmp = out_md.with_name(out_md.name + ".tmp")
    json_tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md_tmp.write_text(render_comparison_md(result), encoding="utf-8")
    json_tmp.replace(out_json)
    md_tmp.replace(out_md)
    print(json.dumps({
        "status": "R4_COMPARISON_READY",
        "verdict": decision["verdict"],
        "ap_delta_mean": deltas["metrics"]["average_precision"]["delta"]["mean"],
        "ap_positive_seeds": deltas["metrics"]["average_precision"]["delta"]["positive_count"],
        "out_json": str(out_json),
        "out_md": str(out_md),
        "pherc0139_evaluated": False,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
