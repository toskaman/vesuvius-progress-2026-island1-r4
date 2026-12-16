#!/usr/bin/env python3
"""Secondary sensitivity check on the SAME fixed PHerc1667 validation tiles.

Selects `max_tiles` fixed tiles on a 256-vox grid (deterministic top-ink rule,
independent of model and patch size). The exact same labeled points in those
tiles are scored with patch side 256 and 512, so crop-size sensitivity is not
confounded with a different region selection. This is secondary evidence only:
the primary result remains the full 1891-tile patch-128 validation.

Never calls eval_pherc0139.py, never opens the PHerc0139 volume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from r4_updates_audit import finite_number, safe_int

URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
)
DEFAULT_ROOT = Path("G:/Papyrus/data/cycle4/r4_0")
DEFAULT_SEEDS = (13, 27, 42)
SCHEMA = "r4-sensitivity-fixed-tile-v1"
SELECTION_RULE = "top_ink_on_256_tile_grid_v1"
STRATIFIED_RULE = "stratified_ink_rate_on_256_tile_grid_v1"
SELECTION_RULES = {"top_ink": SELECTION_RULE, "stratified": STRATIFIED_RULE}


def make_rule_label(rule: str, grid: int) -> str:
    if rule == "top_ink":
        return f"top_ink_on_{int(grid)}_tile_grid_v1"
    if rule == "stratified":
        return f"stratified_ink_rate_on_{int(grid)}_tile_grid_v1"
    raise ValueError(f"unknown selection rule: {rule!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def select_fixed_tiles(
    voxel: Any, labels: Any, *, grid: int = 256, max_tiles: int = 32, rule: str = "top_ink"
) -> dict[str, Any]:
    """Deterministic tile selection independent of patch size on a fixed 256 grid.

    top_ink: historical rule (highest ink count; high-prevalence tiles).
    stratified: deterministic spread across tile ink-rate strata with both classes,
    to avoid confounding patch size with prevalence inflation.
    """
    import numpy as np

    if rule not in SELECTION_RULES:
        raise ValueError(f"unknown selection rule: {rule!r}")
    voxel = np.asarray(voxel, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float64)
    keys = voxel // int(grid)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    ink_per_tile = np.bincount(inverse, weights=labels, minlength=len(unique))
    points_per_tile = np.bincount(inverse, minlength=len(unique))
    rates = np.divide(ink_per_tile, np.maximum(points_per_tile, 1), dtype=np.float64)
    if rule == "top_ink":
        order = sorted(
            range(len(unique)),
            key=lambda i: (-float(ink_per_tile[i]), tuple(int(v) for v in unique[i])),
        )
        chosen = order[: min(int(max_tiles), len(unique))]
    else:
        eligible = [
            i for i in range(len(unique))
            if ink_per_tile[i] > 0 and (points_per_tile[i] - ink_per_tile[i]) > 0
        ]
        eligible.sort(key=lambda i: (float(rates[i]), tuple(int(v) for v in unique[i])))
        k = min(int(max_tiles), len(eligible))
        if k == 0:
            chosen = []
        elif k == len(eligible):
            chosen = list(eligible)
        elif k == 1:
            chosen = [eligible[len(eligible) // 2]]
        else:
            chosen = []
            seen: set[int] = set()
            for j in range(k):
                idx = int(round(j * (len(eligible) - 1) / (k - 1)))
                tile_i = eligible[idx]
                if tile_i in seen:
                    continue
                seen.add(tile_i)
                chosen.append(tile_i)
            # Fill any rounding collision deterministically from the remaining eligible tiles.
            for tile_i in eligible:
                if len(chosen) >= k:
                    break
                if tile_i not in seen:
                    seen.add(tile_i)
                    chosen.append(tile_i)
    prevs = [float(rates[i]) for i in chosen]
    return {
        "unique_keys": unique,
        "inverse": inverse,
        "chosen": chosen,
        "grid": int(grid),
        "selection_rule": make_rule_label(rule, grid),
        "tile_prevalence_mean": (sum(prevs) / len(prevs)) if prevs else None,
        "tile_prevalence_min": min(prevs) if prevs else None,
        "tile_prevalence_max": max(prevs) if prevs else None,
    }


def _valid_reused(path: Path, *, seed: int, patch_side: int, checkpoint_sha: str, args: argparse.Namespace) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            return None
        expected_rule = make_rule_label(
            getattr(args, "selection_rule", "top_ink"), getattr(args, "tile_grid", 256)
        )
        spacing = float(report.get("spacing_um"))
        checks = [
            report.get("schema") == SCHEMA,
            report.get("status") == "EVAL_PARTIAL",
            report.get("selection_rule") == expected_rule,
            report.get("weights") == args.weights,
            safe_int(report.get("bootstrap_seed"), -1) == int(args.bootstrap_seed),
            safe_int(report.get("seed"), -1) == int(seed),
            safe_int(report.get("patch_side_vox"), -1) == int(patch_side),
            safe_int(report.get("tile_grid_vox"), -1) == int(args.tile_grid),
            safe_int(report.get("requested_tiles"), -1) == int(args.max_tiles),
            safe_int(report.get("tiles_evaluated"), -1) == int(args.max_tiles),
            safe_int(report.get("bootstrap_draws"), -1) == int(args.bootstrap_draws),
            math.isclose(spacing, float(args.spacing_um), abs_tol=1e-9),
            report.get("checkpoint_sha256") == checkpoint_sha,
            report.get("partition") == "validation",
            report.get("scroll") == "PHerc1667",
            report.get("partial") is True,
            isinstance(report.get("fixed_tile_keys"), list) and len(report["fixed_tile_keys"]) == int(args.max_tiles),
            safe_int(report.get("points_scored"), 0) > 0,
            report.get("pherc0139_evaluated") is False,
        ]
        return report if all(checks) else None
    except Exception:  # noqa: BLE001
        return None


def evaluate_seed(args: argparse.Namespace, seed: int, out_dir: Path) -> list[dict[str, Any]]:
    import numpy as np
    import torch
    from vesuvius.ink_detection.stos.infer import infer_bbox
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.volume_io import CroppedVolumeView, open_volume
    from r4_eval import (
        average_precision,
        best_f_beta,
        block_bootstrap,
        f_beta_at_threshold,
        load_partition_samples,
        max_crop_side_vox,
    )
    import split_guard

    root = args.root.expanduser().resolve()
    checkpoint = root / f"seed_{seed}" / f"checkpoint-{args.checkpoint_update}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    checkpoint_sha = sha256_file(checkpoint)
    outputs = {p: out_dir / f"sensitivity_seed{seed}_patch{p}.json" for p in args.patch_sides}
    reports: dict[int, dict[str, Any] | None] = {}
    for patch_side, path in outputs.items():
        reports[patch_side] = None if args.overwrite else _valid_reused(
            path, seed=seed, patch_side=patch_side, checkpoint_sha=checkpoint_sha, args=args
        )
    if all(r is not None for r in reports.values()):
        return [reports[p] for p in args.patch_sides]  # type: ignore[misc]

    split = split_guard.load_split(split_guard.SPLIT_PATH, labels_path=split_guard.LABELS_PATH, verify_hashes=True)
    points, labels = load_partition_samples("validation", split_guard.SPLIT_PATH, split_guard.LABELS_PATH, split=split)
    voxel = np.floor(points).astype(np.int64)
    rule_label = make_rule_label(args.selection_rule, args.tile_grid)
    selection = select_fixed_tiles(
        voxel, labels, grid=args.tile_grid, max_tiles=args.max_tiles, rule=args.selection_rule
    )
    unique = selection["unique_keys"]
    inverse = selection["inverse"]
    chosen = selection["chosen"]
    selected_keys = [[int(v) for v in unique[i]] for i in chosen]
    if len(selected_keys) != int(args.max_tiles):
        raise RuntimeError(f"only {len(selected_keys)} tiles available, requested {args.max_tiles}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, _ = load_checkpoint(checkpoint, weights=args.weights, device=device)
    model.eval()
    step = int(model.config.view_side // 2)
    resolved_spacing = float(args.spacing_um)
    max_side = max_crop_side_vox(resolved_spacing)
    for patch_side in args.patch_sides:
        if patch_side > max_side:
            raise ValueError(f"patch_side {patch_side} exceeds 2.5 mm max {max_side} vox")
    volume = open_volume(URL, 0, cache_dir=str(args.cache_dir), cache_max_gb=args.cache_max_gb)
    try:
        for patch_side in args.patch_sides:
            if reports[patch_side] is not None:
                continue
            prefetch_s = 0.0
            infer_s = 0.0
            all_idx: list[np.ndarray] = []
            all_prob: list[np.ndarray] = []
            half = int(patch_side) // 2
            for tile_i in chosen:
                key = unique[tile_i]
                idx = np.flatnonzero(inverse == tile_i)
                base_origin = np.minimum(np.asarray(key, dtype=np.int64) * int(args.tile_grid), np.asarray(volume.shape, dtype=np.int64) - int(args.tile_grid))
                base_origin = np.maximum(base_origin, 0)
                center = base_origin + int(args.tile_grid) // 2
                if int(patch_side) == int(args.tile_grid):
                    origin = base_origin
                else:
                    origin = center - half
                origin = np.maximum(np.minimum(origin, np.asarray(volume.shape, dtype=np.int64) - int(patch_side)), 0)
                bbox = (
                    int(origin[0]), int(origin[1]), int(origin[2]),
                    int(origin[0] + patch_side), int(origin[1] + patch_side), int(origin[2] + patch_side),
                )
                local = voxel[idx] - origin
                if ((local < 0) | (local >= int(patch_side))).any():
                    raise RuntimeError(f"points outside crop for tile {key.tolist()} patch {patch_side}")
                crop_view = CroppedVolumeView(volume, bbox)
                t0 = time.perf_counter()
                volume.prefetch_bbox(bbox)
                prefetch_s += time.perf_counter() - t0
                t1 = time.perf_counter()
                with torch.inference_mode():
                    prob_DHW = infer_bbox(
                        model,
                        crop_view,
                        (0, 0, 0, int(patch_side), int(patch_side), int(patch_side)),
                        batch_size=int(args.batch_size),
                        step=step,
                        device=device,
                        use_autocast=device.type == "cuda",
                        output_stride=1,
                        spacing_um=resolved_spacing,
                    )
                infer_s += time.perf_counter() - t1
                probs = prob_DHW[local[:, 0], local[:, 1], local[:, 2]].astype(np.float32)
                finite = np.isfinite(probs)
                if finite.any():
                    all_idx.append(idx[finite])
                    all_prob.append(probs[finite])
            if not all_prob:
                raise RuntimeError(f"seed {seed} patch {patch_side}: no finite predictions")
            flat_idx = np.concatenate(all_idx)
            scores = np.concatenate(all_prob).astype(np.float64)
            y_true = labels[flat_idx].astype(np.uint8)
            vox_used = voxel[flat_idx]
            ap = average_precision(y_true, scores)
            best_f, best_thr = best_f_beta(y_true, scores, beta=0.5)
            fixed_f = f_beta_at_threshold(y_true, scores, 0.5, beta=0.5)
            boot = block_bootstrap(
                y_true, scores, vox_used,
                spacing_um=resolved_spacing,
                draws=int(args.bootstrap_draws),
                seed=int(args.bootstrap_seed),
            )
            tiles_total_grid = len(unique)
            report = {
                "schema": SCHEMA,
                "status": "EVAL_PARTIAL",
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "secondary": True,
                "weights": args.weights,
                "selection_rule": rule_label,
                "tile_prevalence_mean": selection["tile_prevalence_mean"],
                "tile_prevalence_min": selection["tile_prevalence_min"],
                "tile_prevalence_max": selection["tile_prevalence_max"],
                "partition": "validation",
                "scroll": "PHerc1667",
                "seed_only": True,
                "seed": int(seed),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha,
                "model_view_side": int(model.config.view_side),
                "spacing_um": resolved_spacing,
                "max_crop_side_vox": int(max_side),
                "tile_grid_vox": int(args.tile_grid),
                "patch_side_vox": int(patch_side),
                "requested_tiles": int(args.max_tiles),
                "tiles_evaluated": int(len(chosen)),
                "tiles_total_on_grid": int(tiles_total_grid),
                "partial": True,
                "points_total": int(len(labels)),
                "points_scored": int(len(flat_idx)),
                "positive_points": int(y_true.sum()),
                "negative_points": int(len(y_true) - int(y_true.sum())),
                "fixed_tile_keys": selected_keys,
                "bootstrap_draws": int(args.bootstrap_draws),
                "bootstrap_seed": int(args.bootstrap_seed),
                "block_bootstrap": boot,
                "metrics": {
                    "average_precision": float(ap),
                    "best_f0_5": float(best_f),
                    "best_f0_5_threshold": float(best_thr),
                    "f0_5_at_0_5": float(fixed_f),
                },
                "prefetch_seconds": round(prefetch_s, 3),
                "inference_seconds": round(infer_s, 3),
                "pherc0139_evaluated": False,
            }
            if int(args.tile_grid) == 256:
                report["tiles_total_on_256_grid"] = int(tiles_total_grid)
            tmp_path = outputs[patch_side].with_name(outputs[patch_side].name + ".tmp")
            tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(outputs[patch_side])
            reports[patch_side] = report
    finally:
        close = getattr(volume, "close", None)
        if callable(close):
            close()
    return [reports[p] for p in args.patch_sides]  # type: ignore[misc]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None, help="defaults to <root>/sensitivity (top_ink) or <root>/sensitivity_stratified (stratified)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--patch-sides", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--selection-rule", choices=sorted(SELECTION_RULES), default="top_ink")
    parser.add_argument("--max-tiles", type=int, default=32)
    parser.add_argument("--tile-grid", type=int, default=256)
    parser.add_argument("--checkpoint-update", type=int, default=2000)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--spacing-um", type=float, default=2.399)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=50.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", choices=("teacher", "student"), default="teacher")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    default_subdir = "sensitivity_stratified" if args.selection_rule == "stratified" else "sensitivity"
    args.out_dir = (args.out_dir or (args.root / default_subdir)).expanduser().resolve()
    args.cache_dir = (args.cache_dir or (args.root / "cache_val")).expanduser().resolve()

    if args.max_tiles < 1:
        raise SystemExit("--max-tiles must be positive")
    if args.tile_grid < 128:
        raise SystemExit("--tile-grid must be >= 128")
    if any(p < 128 for p in args.patch_sides):
        raise SystemExit("patch sides must be >= 128")
    if len(set(args.patch_sides)) != len(args.patch_sides):
        raise SystemExit("duplicate patch sides")
    if min(args.patch_sides) < args.tile_grid:
        raise SystemExit(
            f"--tile-grid {args.tile_grid} must be <= min(patch-sides) {min(args.patch_sides)}; "
            f"use e.g. --tile-grid 128 --patch-sides 128 256 512"
        )
    plan = []
    missing = []
    for seed in args.seeds:
        ckpt = args.root / f"seed_{seed}" / f"checkpoint-{args.checkpoint_update}.pt"
        if not ckpt.is_file():
            missing.append(str(ckpt))
        for p in args.patch_sides:
            plan.append({
                "seed": int(seed),
                "patch_side": int(p),
                "checkpoint": str(ckpt),
                "out_path": str(args.out_dir / f"sensitivity_seed{seed}_patch{p}.json"),
            })
    rule_label = make_rule_label(args.selection_rule, args.tile_grid)
    if args.dry_run:
        print(json.dumps({
            "status": "DRY_RUN_SECONDARY_SENSITIVITY",
            "selection_rule": rule_label,
            "out_dir": str(args.out_dir),
            "tile_grid": args.tile_grid,
            "max_tiles": args.max_tiles,
            "same_fixed_tiles_for_all_patch_sides": True,
            "partition": "validation",
            "scroll": "PHerc1667",
            "pherc0139_evaluated": False,
            "plan": plan,
            "missing_checkpoints": sorted(set(missing)),
        }, indent=2))
        return 0
    status_path = args.root / "pipeline_status.txt"
    if status_path.is_file():
        status_line = ((status_path.read_text(encoding="utf-8").splitlines() or [""])[0]).strip()
        if not status_line.startswith("PIPELINE_DONE"):
            print(json.dumps({
                "status": "R4_SENSITIVITY_BLOCKED",
                "errors": [f"pipeline_status not PIPELINE_DONE ({status_line!r}); GPU inference refused"],
                "pherc0139_evaluated": False,
            }, indent=2))
            return 2
    if missing:
        raise SystemExit(f"missing checkpoints: {sorted(set(missing))}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        reports = evaluate_seed(args, int(seed), args.out_dir)
        for p, report in zip(args.patch_sides, reports, strict=True):
            if report.get("fixed_tile_keys") != reports[0].get("fixed_tile_keys"):
                raise RuntimeError("tile selection changed between patch sizes")
            metrics = report.get("metrics") or {}
            try:
                ap_value = finite_number(metrics.get("average_precision"), f"seed {seed} patch {p} average_precision")
                best_value = finite_number(metrics.get("best_f0_5"), f"seed {seed} patch {p} best_f0_5")
                fixed_value = finite_number(metrics.get("f0_5_at_0_5"), f"seed {seed} patch {p} f0_5_at_0_5")
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"non-finite sensitivity metrics: {exc}") from exc
            runs.append({
                "seed": int(seed),
                "patch_side": int(p),
                "tiles_evaluated": int(report["tiles_evaluated"]),
                "points_scored": int(report["points_scored"]),
                "average_precision": ap_value,
                "best_f0_5": best_value,
                "f0_5_at_0_5": fixed_value,
                "tile_prevalence_mean": report.get("tile_prevalence_mean"),
                "tile_prevalence_min": report.get("tile_prevalence_min"),
                "tile_prevalence_max": report.get("tile_prevalence_max"),
                "validation_status": report.get("status", "EVAL_PARTIAL"),
                "out_path": str(args.out_dir / f"sensitivity_seed{seed}_patch{p}.json"),
            })
    per_patch: dict[str, Any] = {}
    for p in args.patch_sides:
        rows = [r for r in runs if r["patch_side"] == p]
        per_patch[str(p)] = {
            "n_seeds": len(rows),
            "average_precision": mean_std([r["average_precision"] for r in rows]),
            "best_f0_5": mean_std([r["best_f0_5"] for r in rows]),
            "tile_prevalence_mean_over_seeds": mean_std([
                float(r["tile_prevalence_mean"]) for r in rows if r.get("tile_prevalence_mean") is not None
            ]),
            "seeds": rows,
        }
    summary = {
        "schema": "r4-sensitivity-summary-v2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "SECONDARY_SENSITIVITY_DONE",
        "secondary": True,
        "note": f"Same fixed tiles selected on a {int(args.tile_grid)}-vox grid are scored at each patch side; NOT the primary all-1891-tile patch-128 result and NOT holdout. top_ink selects high-prevalence tiles; stratified spreads across ink-rate strata.",
        "selection_rule": rule_label,
        "tile_grid_vox": int(args.tile_grid),
        "requested_tiles": int(args.max_tiles),
        "partition": "validation",
        "scroll": "PHerc1667",
        "weights": args.weights,
        "bootstrap_seed": int(args.bootstrap_seed),
        "pherc0139_evaluated": False,
        "bootstrap_draws": int(args.bootstrap_draws),
        "spacing_um": float(args.spacing_um),
        "per_patch": per_patch,
        "runs": runs,
    }
    summary_tmp = (args.out_dir / "sensitivity_summary.json").with_name("sensitivity_summary.json.tmp")
    summary_tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_tmp.replace(args.out_dir / "sensitivity_summary.json")
    print(json.dumps({
        "status": summary["status"],
        "runs": len(runs),
        "out": str(args.out_dir / "sensitivity_summary.json"),
        "per_patch": {
            k: {"AP_mean": v["average_precision"]["mean"], "F0.5_mean": v["best_f0_5"]["mean"]}
            for k, v in per_patch.items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
