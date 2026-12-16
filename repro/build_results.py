#!/usr/bin/env python3
"""Build sanitized public result JSONs from the frozen local R4.0 results.

Reads the real local validation/aggregation outputs (read-only), re-validates
every seed through ``aggregate_r4_results.load_seed``, and writes public JSONs
without local filesystem paths, raw scans, labels or coordinates.

This script is intended for the package maintainer; ordinary users only need
``repro/verify_release.py``.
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

RELEASE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISLAND1 = RELEASE_ROOT / "code" / "experiments" / "island1"
sys.path.insert(0, str(DEFAULT_ISLAND1))

import aggregate_r4_results as agg  # noqa: E402
import r4_updates_audit as updates_audit  # noqa: E402

SEEDS = (13, 27, 42)
WEIGHTS_FILES = {
    13: "r4_0_seed13_teacher.pt",
    27: "r4_0_seed27_teacher.pt",
    42: "r4_0_seed42_teacher.pt",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def mean_std(values: list[float]) -> dict[str, Any]:
    vals = [float(v) for v in values]
    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "std_sample": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }


def clean_model_settings(raw: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "net",
        "widths",
        "blocks",
        "stem",
        "norm",
        "field_width",
        "field_stride",
        "attention",
        "standardization",
        "ink_head",
        "view_side",
    )
    return {key: raw.get(key) for key in keys}


def build_summary(r4_0_root: Path) -> dict[str, Any]:
    per_seed: dict[str, Any] = {}
    errors_all: list[str] = []
    for seed in SEEDS:
        record, errors = agg.load_seed(
            r4_0_root,
            seed,
            agg.EXPECTED_TILES,
            agg.EXPECTED_POINTS,
            agg.EXPECTED_UPDATES,
        )
        if record is None or errors:
            errors_all.extend(errors or [f"seed {seed}: load failed"])
            continue
        if record.get("status") != "R4_VALIDATION_PASS" or record.get("validation_status") != "EVAL_PASS":
            errors_all.append(f"seed {seed}: unexpected status {record.get('status')}/{record.get('validation_status')}")
        checkpoint_path = r4_0_root / f"seed_{seed}" / "checkpoint-2000.pt"
        if not checkpoint_path.is_file():
            errors_all.append(f"seed {seed}: missing source checkpoint")
            checkpoint_sha = None
        else:
            checkpoint_sha = sha256_file(checkpoint_path)
        per_seed[str(seed)] = {
            "seed": seed,
            "status": record["status"],
            "validation_status": record["validation_status"],
            "metrics": {
                "average_precision": record["average_precision"],
                "average_precision_ci95": record["average_precision_ci95"],
                "best_f0_5": record["best_f0_5"],
                "best_f0_5_ci95": record["best_f0_5_ci95"],
                "best_f0_5_threshold": record["best_f0_5_threshold"],
                "f0_5_at_0_5": record["f0_5_at_0_5"],
            },
            "validation": {
                "scroll": "PHerc1667",
                "partition": "validation",
                "seed_only": True,
                "tiles_evaluated": record["tiles_evaluated"],
                "tiles_total": record["tiles_total"],
                "points_scored": record["points_scored"],
                "points_total": record["points_total"],
                "positive_points": record["positive_points"],
                "negative_points": record["negative_points"],
                "patch_side_vox": record["patch_side_vox"],
                "max_crop_side_vox": record["max_crop_side_vox"],
                "max_crop_side_mm": round(record["max_crop_side_vox"] * record["spacing_um"] / 1000.0, 6),
                "patch_side_mm": round(record["patch_side_vox"] * record["spacing_um"] / 1000.0, 6),
                "block_side_vox": record["block_side_vox"],
                "block_side_mm": round(record["block_side_vox"] * record["spacing_um"] / 1000.0, 6),
                "n_blocks": record["n_blocks"],
                "bootstrap_draws": record["bootstrap_draws"],
                "bootstrap_seed": record["bootstrap_seed"],
                "finite_draws_average_precision": record["finite_draws_average_precision"],
                "finite_draws_best_f0_5": record["finite_draws_best_f0_5"],
            },
            "training": {
                "updates": record["updates"],
                "batch_size": record["batch_size"],
                "view_side": record["view_side"],
                "learning_rate": record["learning_rate"],
                "spacing_um": record["spacing_um"],
                "standardization": record["standardization"],
                "training_seconds_reported": record["training_seconds_reported"],
                "effective_training_seconds": record["effective_training_seconds"],
                "wall_training_seconds_including_retries": record["wall_training_seconds_including_retries"],
                "resumes_detected": len(record.get("detected_resumes") or []),
                "updates_jsonl_rows": record["updates_jsonl_rows"],
                "updates_contiguous_1_to_N": record["updates_contiguous_1_to_N"],
                "missing_chunks_sum": record["missing_chunks_sum"],
                "loss_first50_mean": record["loss_first50_mean"],
                "loss_last50_mean": record["loss_last50_mean"],
            },
            "provenance": {
                "checkpoint_sha256": checkpoint_sha,
                "metrics_sha256": record["metrics_sha256"],
                "validation_eval_sha256": record["validation_sha256"],
                "updates_jsonl_sha256": record["updates_jsonl_sha256"],
            },
        }
    if errors_all:
        raise RuntimeError("R4.0 source validation errors:\n- " + "\n- ".join(errors_all))
    if sorted(per_seed) != [str(s) for s in SEEDS]:
        raise RuntimeError(f"seed set mismatch: {sorted(per_seed)}")
    ap_vals = [per_seed[str(s)]["metrics"]["average_precision"] for s in SEEDS]
    f_vals = [per_seed[str(s)]["metrics"]["best_f0_5"] for s in SEEDS]
    fixed_vals = [per_seed[str(s)]["metrics"]["f0_5_at_0_5"] for s in SEEDS]
    thr_vals = [per_seed[str(s)]["metrics"]["best_f0_5_threshold"] for s in SEEDS]
    eff_vals = [per_seed[str(s)]["training"]["effective_training_seconds"] for s in SEEDS]
    return {
        "schema": "r4-0-3seed-summary-public-v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "COMPLETE_3SEED",
        "model": "R4.0 seed-only 3D ink detector",
        "seeds_expected": list(SEEDS),
        "seeds_present": [int(s) for s in sorted(per_seed, key=int)],
        "per_seed": per_seed,
        "aggregate": {
            "n_seeds": len(SEEDS),
            "average_precision": mean_std(ap_vals),
            "best_f0_5": mean_std(f_vals),
            "f0_5_at_0_5": mean_std(fixed_vals),
            "best_f0_5_threshold": mean_std(thr_vals),
            "effective_training_seconds": mean_std(eff_vals),
            "std_note": "std_sample is the sample standard deviation (n-1) across the 3 seeds.",
        },
        "validation_protocol": {
            "scope": "internal PHerc1667 validation only",
            "partition": "validation",
            "scroll": "PHerc1667",
            "seed_only": True,
            "tiles": 1891,
            "points": 158385,
            "positive_points": 63249,
            "negative_points": 95136,
            "patch_side_vox": 128,
            "max_crop_side_vox": 1042,
            "max_crop_side_mm": 2.499758,
            "strict_crop_view": "CroppedVolumeView",
            "bootstrap": {
                "draws": 1000,
                "seed": 13,
                "block_side_vox": 1043,
                "block_side_mm": 2.502157,
                "n_blocks": 229,
                "finite_draws": 1000,
            },
            "metric_notes": [
                "average_precision uses the labeled validation points.",
                "best_f0_5 selects the threshold on the same validation points (optimistic).",
                "f0_5_at_0_5 uses a fixed threshold 0.5.",
                "Per-seed CI bounds come from a spatial block bootstrap; they are marginal, not paired between arms.",
            ],
        },
        "governance": {
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_accessed": False,
            "raw_scans_redistributed": False,
            "labels_redistributed": False,
        },
    }


def build_config(r4_0_root: Path, weights_verification: dict[str, Any]) -> dict[str, Any]:
    settings = read_json(r4_0_root / "seed_13" / "settings.json")
    meta = weights_verification["seeds"][0]["metadata"]
    return {
        "schema": "r4-0-config-public-v1",
        "model": clean_model_settings(settings),
        "training": {
            "mode": "r4.0 (seed-only)",
            "seeds": list(SEEDS),
            "updates": 2000,
            "batch_size": 4,
            "learning_rate": 0.0003,
            "optimizer_beta2": 0.99,
            "weight_decay": 0.04,
            "ema_momentum": 0.994,
            "view_side": 96,
            "spacing_um": 2.399,
            "standardization": "view",
            "augmentation": True,
            "native_stos_no_checkpoint": True,
            "checkpoint_interval": 250,
            "teacher_weights": "EMA teacher",
            "train_data": "PHerc1667 seed scribbles only (5,081 rows; 776,978 points)",
            "validation_data": "PHerc1667 internal validation (1,119 rows; 158,385 points; 1,891 tiles at patch 128)",
        },
        "validation": {
            "patch_side_vox": 128,
            "patch_side_mm": 0.307072,
            "max_crop_side_vox": 1042,
            "max_crop_side_mm": 2.499758,
            "block_bootstrap_draws": 1000,
            "block_bootstrap_seed": 13,
            "block_side_vox": 1043,
            "block_side_mm": 2.502157,
            "strict_crop_view": "CroppedVolumeView",
            "weights": "teacher",
        },
        "data_policy": {
            "public_volume_url": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",
            "split_sha256": "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f",
            "split_core_sha256": "5e055c9a1b9342a14f63fbbefd13fb5a4c96d16bd66b0e5ddbe1b19a7b3af748",
            "labels_sha256": "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35",
            "pherc1667_only_labels_sha256": "388329f10a2607f3582b36129022e09dcee4bab776401d5e5aa40d62b83bcb4c",
            "zero_paris4_policy": "STRICT",
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_accessed": False,
        },
        "exported_weight_metadata": {
            "format": meta["schema"],
            "source_checkpoint_sha256": {str(r["seed"]): r["metadata"]["source_checkpoint_sha256"] for r in weights_verification["seeds"]},
            "n_parameters": meta["n_parameters"],
            "n_state_tensors": meta["n_state_tensors"],
            "weights": meta["weights"],
        },
    }


def build_sensitivity(r4_0_root: Path) -> dict[str, Any]:
    source = read_json(r4_0_root / "sensitivity" / "sensitivity_summary.json")
    if source.get("status") != "SECONDARY_SENSITIVITY_DONE":
        raise RuntimeError(f"unexpected sensitivity status: {source.get('status')!r}")
    if source.get("secondary") is not True or source.get("pherc0139_evaluated") is not False:
        raise RuntimeError("sensitivity flags do not assert secondary-only and zero PHerc0139")
    if source.get("scroll") != "PHerc1667" or source.get("partition") != "validation":
        raise RuntimeError("sensitivity must be PHerc1667 internal validation")
    runs = source.get("runs") or []
    boot_draws: set[int] = set()
    boot_seeds: set[int] = set()
    boot_blocks: set[int] = set()
    boot_n_blocks: set[int] = set()
    boot_ap_finite: set[int] = set()
    for patch in (256, 512):
        for seed in (13, 27, 42):
            report = read_json(r4_0_root / "sensitivity" / f"sensitivity_seed{seed}_patch{patch}.json")
            boot = report.get("block_bootstrap") or {}
            boot_draws.add(int(report.get("bootstrap_draws", boot.get("draws", -1))))
            boot_seeds.add(int(boot.get("seed", -1)))
            boot_blocks.add(int(boot.get("block_side_vox", -1)))
            boot_n_blocks.add(int(boot.get("n_blocks", -1)))
            boot_ap_finite.add(int((boot.get("average_precision") or {}).get("finite_draws", -1)))
    if boot_draws != {1000} or boot_seeds != {13} or boot_blocks != {1043} or boot_n_blocks != {34}:
        raise RuntimeError(
            f"sensitivity bootstrap provenance mismatch: draws={sorted(boot_draws)} seeds={sorted(boot_seeds)} "
            f"blocks={sorted(boot_blocks)} n_blocks={sorted(boot_n_blocks)}"
        )
    if boot_ap_finite != {950}:
        raise RuntimeError(f"unexpected sensitivity AP finite bootstrap draws: {sorted(boot_ap_finite)}")
    per_patch: dict[str, Any] = {}
    for patch_key, block in sorted((source.get("per_patch") or {}).items()):
        patch = int(patch_key)
        rows = [r for r in runs if int(r.get("patch_side")) == patch]
        if len(rows) != 3:
            raise RuntimeError(f"patch {patch}: expected 3 seed runs, got {len(rows)}")
        ap = mean_std([r["average_precision"] for r in rows])
        f05 = mean_std([r["best_f0_5"] for r in rows])
        fixed = mean_std([r["f0_5_at_0_5"] for r in rows])
        if abs(ap["mean"] - float(block["average_precision"]["mean"])) > 1e-9:
            raise RuntimeError(f"patch {patch}: AP mean mismatch with source summary")
        if abs(f05["mean"] - float(block["best_f0_5"]["mean"])) > 1e-9:
            raise RuntimeError(f"patch {patch}: F0.5 mean mismatch with source summary")
        per_patch[str(patch)] = {
            "n_seeds": len(rows),
            "tiles_evaluated": int(rows[0]["tiles_evaluated"]),
            "points_scored": int(rows[0]["points_scored"]),
            "average_precision": ap,
            "best_f0_5": f05,
            "f0_5_at_0_5": fixed,
            "seeds": [
                {
                    "seed": int(r["seed"]),
                    "patch_side": int(r["patch_side"]),
                    "tiles_evaluated": int(r["tiles_evaluated"]),
                    "points_scored": int(r["points_scored"]),
                    "average_precision": float(r["average_precision"]),
                    "best_f0_5": float(r["best_f0_5"]),
                    "f0_5_at_0_5": float(r["f0_5_at_0_5"]),
                    "validation_status": r.get("validation_status", "EVAL_PARTIAL"),
                }
                for r in sorted(rows, key=lambda x: int(x["seed"]))
            ],
        }
    return {
        "schema": "r4-0-sensitivity-public-v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": source["status"],
        "secondary": True,
        "selection_rule": source.get("selection_rule"),
        "tile_grid_vox": source.get("tile_grid_vox"),
        "requested_tiles": source.get("requested_tiles"),
        "partition": "validation",
        "scroll": "PHerc1667",
        "bootstrap_draws": 1000,
        "bootstrap_seed": 13,
        "bootstrap_block_side_vox": 1043,
        "bootstrap_n_blocks": 34,
        "bootstrap_average_precision_finite_draws": 950,
        "bootstrap_note": "Secondary top-ink tile bootstrap: seed 13, 1000 draws, 1043-vox (2.502157 mm) blocks; 950/1000 draws have finite AP (some resamples lack positive points).",
        "spacing_um": source.get("spacing_um"),
        "weights": source.get("weights", "teacher"),
        "caveat": (
            "SECONDARY ONLY: the same 32 tiles with the highest ink prevalence on a 256-vox grid "
            "are scored at patch 256 and 512. Top-ink selection inflates prevalence; these numbers "
            "are NOT comparable with the primary all-1,891-tile patch-128 result and are NOT holdout."
        ),
        "per_patch": per_patch,
        "governance": {
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_accessed": False,
        },
    }


def build_training_diagnostics(summary: dict[str, Any]) -> dict[str, Any]:
    seeds = {}
    for seed in SEEDS:
        rec = summary["per_seed"][str(seed)]
        tr = rec["training"]
        seeds[str(seed)] = {
            "updates": tr["updates"],
            "updates_jsonl_rows": tr["updates_jsonl_rows"],
            "updates_contiguous_1_to_N": tr["updates_contiguous_1_to_N"],
            "resumes_detected": tr["resumes_detected"],
            "training_seconds_reported_by_metrics": tr["training_seconds_reported"],
            "effective_training_seconds_reconstructed": tr["effective_training_seconds"],
            "wall_training_seconds_including_retries": tr["wall_training_seconds_including_retries"],
            "missing_chunks_sum": tr["missing_chunks_sum"],
            "loss_first50_mean": tr["loss_first50_mean"],
            "loss_last50_mean": tr["loss_last50_mean"],
        }
    return {
        "schema": "r4-0-training-diagnostics-public-v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": (
            "The metrics JSON reports training_seconds=0.0 because the final validation-only "
            "resume session did not train. Effective training time is reconstructed from the "
            "sum of total_seconds over 2,000 audited updates per seed."
        ),
        "seeds": seeds,
        "aggregate_effective_training_seconds": summary["aggregate"]["effective_training_seconds"],
    }


def build_r4_1_status(r4_1_root: Path) -> dict[str, Any]:
    status_line = ""
    status_path = r4_1_root / "pipeline_status.txt"
    if status_path.is_file():
        lines = status_path.read_text(encoding="utf-8", errors="replace").splitlines()
        status_line = lines[0].strip() if lines else ""
    updates_seen = 0
    updates_path = r4_1_root / "seed_13" / "updates.jsonl"
    if updates_path.is_file():
        with updates_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    updates_seen += 1
    return {
        "schema": "r4-1-status-public-v1",
        "as_of_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "NOT_REPORTED_IN_THIS_RELEASE",
        "reported_in_metrics": False,
        "note": (
            "R4.1 (seed + grown) is a pre-registered follow-up. It was not complete when this "
            "R4.0 release snapshot was built, so no R4.1 score or comparison is claimed here. "
            "See the source R4_1_PLAN.md for the frozen protocol."
        ),
        "observed_backend_pipeline_status": status_line or None,
        "observed_seed13_update_rows": int(updates_seen),
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build sanitized public R4.0 result JSONs.")
    parser.add_argument("--r4-0-root", type=Path, default=Path("G:/Papyrus/data/cycle4/r4_0"))
    parser.add_argument("--r4-1-root", type=Path, default=Path("G:/Papyrus/data/cycle4/r4_1"))
    parser.add_argument("--out-dir", type=Path, default=RELEASE_ROOT / "results")
    args = parser.parse_args(argv)
    out_dir = args.out_dir.expanduser().resolve()
    weights_verification = read_json(RELEASE_ROOT / "results" / "weights_verification.json")
    if weights_verification.get("status") != "WEIGHTS_VERIFICATION_PASS":
        raise RuntimeError("weights verification must pass before building results")
    summary = build_summary(args.r4_0_root.expanduser().resolve())
    write_json(out_dir / "r4_0_3seed_summary.json", summary)
    write_json(out_dir / "r4_0_config.json", build_config(args.r4_0_root.expanduser().resolve(), weights_verification))
    write_json(out_dir / "r4_0_sensitivity_summary.json", build_sensitivity(args.r4_0_root.expanduser().resolve()))
    write_json(out_dir / "r4_0_training_diagnostics.json", build_training_diagnostics(summary))
    write_json(out_dir / "r4_1_status.json", build_r4_1_status(args.r4_1_root.expanduser().resolve()))
    agg_out = summary["aggregate"]
    print(json.dumps({
        "status": "PUBLIC_RESULTS_BUILT",
        "out_dir": str(out_dir),
        "AP_mean": agg_out["average_precision"]["mean"],
        "AP_std": agg_out["average_precision"]["std_sample"],
        "F05_mean": agg_out["best_f0_5"]["mean"],
        "F05_std": agg_out["best_f0_5"]["std_sample"],
        "files": sorted(p.name for p in out_dir.glob("*.json")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
