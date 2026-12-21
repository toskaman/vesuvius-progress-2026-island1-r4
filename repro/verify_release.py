#!/usr/bin/env python3
"""Offline, stdlib-only verification of the public release package.

Checks:
- CHECKSUMS.sha256 covers every package file (except CHECKSUMS.sha256 itself);
- no raw scan/label/coordinate file extensions are present;
- public R4.0 results are finite, complete (3 seeds, 1,891 tiles, 158,385 points),
  governance flags are clear (zero PHerc0139/holdout/Paris4), and aggregates
  recompute from per-seed values;
- secondary sensitivity is marked secondary and non-holdout;
- the qualitative example JSON is aggregate-only and asserts zero raw data or
  holdout/Paris4 access;
- the cheap-improvement tests JSON is aggregate-only, records only rejected or
  not-adopted variants, and asserts zero change to public weights or R4.0/R4.1;
- the surface-3D-to-2D variant JSON is aggregate-only, records a rejected
  variant with paired-bootstrap intervals, and asserts zero change to public
  weights or R4.0/R4.1;
- exported weights match the recorded hashes; verification report is PASS and
  asserts exact state-dict equality with the source checkpoints;
- SVG figures are well-formed XML.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = 8 * 1024 * 1024
FORBIDDEN_SUFFIXES = {
    ".zarr", ".tif", ".tiff", ".parquet", ".npy", ".npz", ".mrc", ".h5",
    ".hdf5", ".raw", ".nii", ".jsonl", ".csv", ".png", ".jpg", ".jpeg",
}
WEIGHT_SEEDS = (13, 27, 42)
WEIGHT_MAX_BYTES = 100 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNKS), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError(f"{name}: expected number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise AssertionError(f"{name}: non-finite {value!r}")
    return out


def assert_close(actual: Any, expected: float, name: str, tol: float = 1e-6) -> None:
    value = finite(actual, name)
    if abs(value - expected) > tol:
        raise AssertionError(f"{name}: {value} != {expected} (tol {tol})")


def mean_std(values: list[float]) -> tuple[float, float]:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals), statistics.stdev(vals)


def check_checksums(errors: list[str], checked: int) -> int:
    checksums_path = ROOT / "CHECKSUMS.sha256"
    if not checksums_path.is_file():
        errors.append("missing CHECKSUMS.sha256")
        return checked
    listed: dict[str, str] = {}
    for line_no, line in enumerate(checksums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            errors.append(f"CHECKSUMS.sha256 malformed line {line_no}")
            continue
        digest, rel = parts
        listed[rel] = digest
    excluded_dirs = {".git", "__pycache__", ".pytest_cache"}
    actual_files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.name != "CHECKSUMS.sha256"
        and not any(part in excluded_dirs for part in p.relative_to(ROOT).parts)
        and p.suffix not in {".pyc", ".pyo"}
        and not p.name.endswith(".partial")
    )
    extra = sorted(set(actual_files) - set(listed))
    missing = sorted(set(listed) - set(actual_files))
    if extra:
        errors.append(f"files not covered by CHECKSUMS.sha256: {extra[:10]}")
    if missing:
        errors.append(f"CHECKSUMS entries missing on disk: {missing[:10]}")
    for rel in actual_files:
        path = ROOT / rel
        if rel not in listed:
            continue
        try:
            digest = sha256_file(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{rel}: cannot hash ({exc})")
            continue
        checked += 1
        if digest != listed[rel]:
            errors.append(f"{rel}: SHA-256 mismatch")
    manifest_path = ROOT / "MANIFEST.json"
    if manifest_path.is_file():
        try:
            manifest = read_json(manifest_path)
            if manifest.get("schema") != "vesuvius-progress-island1-r4-release-v1":
                errors.append("MANIFEST.json: unexpected schema")
            if manifest.get("status") != "PROGRESS_PRIZE_V1_1_0_STAGING_READY":
                errors.append("MANIFEST.json: unexpected status")
            if not isinstance(manifest.get("local_working_tree_status"), str) or not manifest["local_working_tree_status"].strip():
                errors.append("MANIFEST.json: missing local working-tree status")
            commit = manifest.get("public_release_commit")
            if commit is not None and (not isinstance(commit, str) or len(commit) != 40):
                errors.append("MANIFEST.json: public release commit must be null in staging or a 40-char SHA")
            if manifest.get("public_release_tag") != "v1.1.0" or manifest.get("weights_release_tag") != "v1.1.0":
                errors.append("MANIFEST.json: unexpected public/weights release tags")
            if manifest.get("r4_1_promotion_claimed") is not False or manifest.get("r4_2_released") is not True:
                errors.append("MANIFEST.json: release flags mismatch")
            mgov = manifest.get("governance") or {}
            for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed", "raw_scans_redistributed", "labels_redistributed", "coordinates_redistributed", "per_point_scores_redistributed", "readable_text_claimed", "prize_outcome_claimed"):
                if mgov.get(key) is not False:
                    errors.append(f"MANIFEST.json: governance.{key} must be false")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"MANIFEST.json invalid: {exc}")
    else:
        errors.append("missing MANIFEST.json")
    return checked


def check_files(errors: list[str]) -> None:
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(ROOT).parts
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel_parts):
            continue
        if path.suffix in {".pyc", ".pyo"} or path.name.endswith(".partial"):
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden raw/data file extension: {path.relative_to(ROOT)}")
        if path.suffix == ".pt" and path.parent.name != "weights":
            errors.append(f"unexpected .pt outside weights/: {path.relative_to(ROOT)}")


def check_summary(errors: list[str], summary: dict[str, Any]) -> None:
    if summary.get("schema") != "r4-0-3seed-summary-public-v1":
        errors.append("summary: unexpected schema")
    if summary.get("status") != "COMPLETE_3SEED":
        errors.append("summary: status != COMPLETE_3SEED")
    gov = summary.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed", "raw_scans_redistributed", "labels_redistributed"):
        if gov.get(key) is not False:
            errors.append(f"summary governance.{key} must be false")
    per_seed = summary.get("per_seed") or {}
    if sorted(per_seed, key=int) != ["13", "27", "42"]:
        errors.append("summary: seeds must be 13, 27, 42")
    ap_vals: list[float] = []
    f_vals: list[float] = []
    fixed_vals: list[float] = []
    eff_vals: list[float] = []
    for seed in ("13", "27", "42"):
        rec = per_seed.get(seed) or {}
        if rec.get("status") != "R4_VALIDATION_PASS" or rec.get("validation_status") != "EVAL_PASS":
            errors.append(f"seed {seed}: invalid status")
        m = rec.get("metrics") or {}
        v = rec.get("validation") or {}
        ap = finite(m.get("average_precision"), f"seed {seed} AP")
        f05 = finite(m.get("best_f0_5"), f"seed {seed} F0.5")
        fixed = finite(m.get("f0_5_at_0_5"), f"seed {seed} F0.5@0.5")
        finite(m.get("best_f0_5_threshold"), f"seed {seed} threshold")
        if not (0.0 <= ap <= 1.0 and 0.0 <= f05 <= 1.0 and 0.0 <= fixed <= 1.0):
            errors.append(f"seed {seed}: metric outside [0,1]")
        for metric_name, ci_key, metric_value in (
            ("average_precision", "average_precision_ci95", ap),
            ("best_f0_5", "best_f0_5_ci95", f05),
        ):
            ci = m.get(ci_key)
            if not isinstance(ci, list) or len(ci) != 2:
                errors.append(f"seed {seed}: malformed {ci_key}")
                continue
            lo = finite(ci[0], f"seed {seed} {ci_key}[0]")
            hi = finite(ci[1], f"seed {seed} {ci_key}[1]")
            if not (0.0 <= lo <= metric_value <= hi <= 1.0):
                errors.append(f"seed {seed}: {metric_name} {metric_value} outside CI [{lo}, {hi}]")
        if v.get("scroll") != "PHerc1667" or v.get("partition") != "validation" or v.get("seed_only") is not True:
            errors.append(f"seed {seed}: validation scope mismatch")
        if int(v.get("tiles_evaluated", -1)) != 1891 or int(v.get("tiles_total", -1)) != 1891:
            errors.append(f"seed {seed}: tile count mismatch")
        if int(v.get("points_scored", -1)) != 158385 or int(v.get("points_total", -1)) != 158385:
            errors.append(f"seed {seed}: point count mismatch")
        if int(v.get("positive_points", -1)) != 63249 or int(v.get("negative_points", -1)) != 95136:
            errors.append(f"seed {seed}: positive/negative mismatch")
        if int(v.get("patch_side_vox", -1)) != 128 or int(v.get("max_crop_side_vox", -1)) != 1042:
            errors.append(f"seed {seed}: patch/crop mismatch")
        if finite(v.get("patch_side_mm"), "patch mm") > 2.5 or finite(v.get("max_crop_side_mm"), "max mm") > 2.5 + 1e-6:
            errors.append(f"seed {seed}: exceeds 2.5 mm crop limit")
        if int(v.get("block_side_vox", -1)) != 1043 or int(v.get("n_blocks", -1)) != 229:
            errors.append(f"seed {seed}: bootstrap block mismatch")
        if int(v.get("bootstrap_draws", -1)) != 1000 or int(v.get("finite_draws_average_precision", -1)) != 1000 or int(v.get("finite_draws_best_f0_5", -1)) != 1000:
            errors.append(f"seed {seed}: bootstrap draws mismatch")
        tr = rec.get("training") or {}
        if int(tr.get("updates", -1)) != 2000 or tr.get("updates_contiguous_1_to_N") is not True:
            errors.append(f"seed {seed}: update audit mismatch")
        eff_vals.append(finite(tr.get("effective_training_seconds"), f"seed {seed} effective seconds"))
        ap_vals.append(ap)
        f_vals.append(f05)
        fixed_vals.append(fixed)
    if len(ap_vals) == 3:
        aggregate = summary.get("aggregate") or {}
        for key, vals in (("average_precision", ap_vals), ("best_f0_5", f_vals), ("f0_5_at_0_5", fixed_vals), ("effective_training_seconds", eff_vals)):
            mean_v, std_v = mean_std(vals)
            block = aggregate.get(key) or {}
            assert_close(block.get("mean"), mean_v, f"aggregate.{key}.mean", 1e-9)
            assert_close(block.get("std_sample"), std_v, f"aggregate.{key}.std_sample", 1e-9)
        protocol = summary.get("validation_protocol") or {}
        if int(protocol.get("tiles", -1)) != 1891 or int(protocol.get("points", -1)) != 158385:
            errors.append("validation_protocol counts mismatch")
        if int(protocol.get("patch_side_vox", -1)) != 128:
            errors.append("validation_protocol patch mismatch")


def check_sensitivity(errors: list[str], sens: dict[str, Any]) -> None:
    if sens.get("status") != "SECONDARY_SENSITIVITY_DONE":
        errors.append("sensitivity: unexpected status")
    if sens.get("secondary") is not True:
        errors.append("sensitivity: secondary flag missing")
    if sens.get("bootstrap_seed") != 13 or sens.get("bootstrap_draws") != 1000:
        errors.append("sensitivity: bootstrap seed/draws must be 13/1000")
    if sens.get("bootstrap_block_side_vox") != 1043 or sens.get("bootstrap_n_blocks") != 34:
        errors.append("sensitivity: bootstrap block geometry mismatch")
    if sens.get("bootstrap_average_precision_finite_draws") != 950:
        errors.append("sensitivity: bootstrap AP finite draws must be 950")
    if "NOT holdout" not in str(sens.get("caveat", "")):
        errors.append("sensitivity: caveat missing non-holdout statement")
    gov = sens.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed"):
        if gov.get(key) is not False:
            errors.append(f"sensitivity governance.{key} must be false")
    per_patch = sens.get("per_patch") or {}
    if sorted(per_patch, key=int) != ["256", "512"]:
        errors.append("sensitivity: expected patch 256 and 512")
    for patch, block in per_patch.items():
        if int(block.get("n_seeds", -1)) != 3 or int(block.get("tiles_evaluated", -1)) != 32 or int(block.get("points_scored", -1)) != 14996:
            errors.append(f"sensitivity patch {patch}: counts mismatch")
        for metric in ("average_precision", "best_f0_5"):
            mean_v = finite((block.get(metric) or {}).get("mean"), f"sensitivity {patch} {metric}.mean")
            std_v = finite((block.get(metric) or {}).get("std_sample"), f"sensitivity {patch} {metric}.std")
            if not (0.0 <= mean_v <= 1.0) or std_v < 0:
                errors.append(f"sensitivity patch {patch} {metric}: value out of range")
            seed_vals = [float(r[metric]) for r in block.get("seeds", [])]
            if len(seed_vals) != 3:
                errors.append(f"sensitivity patch {patch} {metric}: missing seed values")
                continue
            m2, s2 = mean_std(seed_vals)
            assert_close(mean_v, m2, f"sensitivity {patch} {metric}.mean", 1e-9)
            assert_close(std_v, s2, f"sensitivity {patch} {metric}.std", 1e-9)


def check_qualitative(errors: list[str], q: dict[str, Any], verification: dict[str, Any] | None = None) -> None:
    if q.get("schema") != "r4-0-qualitative-example-public-v1" or q.get("status") != "QUALITATIVE_EXAMPLE_DONE":
        errors.append("qualitative: unexpected schema/status")
    if q.get("selection_rule") != "mixed_label_tile_min_30_per_class_median_total_v1":
        errors.append("qualitative: unexpected selection rule")
    counts = q.get("tile_counts") or {}
    if counts != {"tiles_evaluated": 1, "points_scored": 195, "positive_points": 90, "negative_points": 105}:
        errors.append("qualitative: tile counts mismatch")
    if (q.get("inference") or {}).get("partition") != "validation" or (q.get("inference") or {}).get("scroll") != "PHerc1667":
        errors.append("qualitative: inference scope mismatch")
    if (q.get("inference") or {}).get("all_predictions_finite") is not True:
        errors.append("qualitative: predictions not finite")
    if int((q.get("inference") or {}).get("patch_side_vox", -1)) != 128:
        errors.append("qualitative: patch mismatch")
    gov = q.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed"):
        if gov.get(key) is not False:
            errors.append(f"qualitative governance.{key} must be false")
    if gov.get("partition") != "validation" or gov.get("scroll") != "PHerc1667":
        errors.append("qualitative: governance scope mismatch")
    redist = q.get("public_redistribution") or {}
    for key in ("raw_ct_scans", "labels", "label_coordinates", "per_point_scores", "per_tile_prediction_maps", "ct_or_prediction_images_in_package"):
        if redist.get(key) is not False:
            errors.append(f"qualitative public_redistribution.{key} must be false")
    metrics = q.get("metrics") or {}
    for key in ("average_precision", "best_f0_5", "best_f0_5_threshold", "f0_5_at_0_5"):
        value = finite(metrics.get(key), f"qualitative metrics.{key}")
        if not (0.0 <= value <= 1.0):
            errors.append(f"qualitative metrics.{key} outside [0,1]")
    summary = q.get("predicted_probability_summary") or {}
    for key in ("positive_mean", "negative_mean", "positive_median", "negative_median"):
        value = finite(summary.get(key), f"qualitative summary.{key}")
        if not (0.0 <= value <= 1.0):
            errors.append(f"qualitative summary.{key} outside [0,1]")
    hist = q.get("probability_histogram") or {}
    edges = hist.get("bin_edges")
    pos_counts = hist.get("positive_counts")
    neg_counts = hist.get("negative_counts")
    if not isinstance(edges, list) or len(edges) != 11:
        errors.append("qualitative: histogram edges malformed")
    if not isinstance(pos_counts, list) or len(pos_counts) != 10 or not isinstance(neg_counts, list) or len(neg_counts) != 10:
        errors.append("qualitative: histogram counts malformed")
    else:
        if sum(int(v) for v in pos_counts) != 90 or sum(int(v) for v in neg_counts) != 105:
            errors.append("qualitative: histogram counts do not sum to tile counts")
        if any(int(v) < 0 for v in pos_counts + neg_counts):
            errors.append("qualitative: negative histogram count")
    def forbidden_keys(obj: Any) -> list[str]:
        found: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"tile_key_zyx", "bbox_zyx", "points_zyx", "scores", "prob_DHW", "raw_ct"}:
                    found.append(k)
                found.extend(forbidden_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                found.extend(forbidden_keys(item))
        return found
    bad_keys = forbidden_keys(q)
    if bad_keys:
        errors.append(f"qualitative: forbidden per-data keys present: {sorted(set(bad_keys))}")
    weights = q.get("weights") or {}
    if weights.get("file") != "r4_0_seed13_teacher.pt" or weights.get("weights") != "teacher":
        errors.append("qualitative: unexpected weights metadata")
    if verification is not None:
        records = {int(r.get("seed", -1)): r for r in verification.get("seeds", []) if str(r.get("model_version", "r4.0")) == "r4.0"}
        seed13_sha = (records.get(13) or {}).get("sha256")
        if not isinstance(seed13_sha, str) or weights.get("sha256") != seed13_sha:
            errors.append("qualitative: weights sha256 does not match verified seed-13 export")


def check_ensemble(errors: list[str], ens: dict[str, Any], summary: dict[str, Any], verification: dict[str, Any] | None = None) -> None:
    if ens.get("schema") != "r4-0-ensemble-validation-v1":
        errors.append("ensemble: unexpected schema")
    if ens.get("status") != "ENSEMBLE_VALIDATION_PASS":
        errors.append("ensemble: unexpected status")
    val = ens.get("validation") or {}
    if val.get("partition") != "validation" or val.get("scroll") != "PHerc1667" or val.get("seed_only") is not True:
        errors.append("ensemble: validation scope mismatch")
    if int(val.get("tiles", -1)) != 1891 or int(val.get("points", -1)) != 158385:
        errors.append("ensemble: validation counts mismatch")
    if int(val.get("positive_points", -1)) != 63249 or int(val.get("negative_points", -1)) != 95136:
        errors.append("ensemble: positive/negative mismatch")
    if int(val.get("patch_side_vox", -1)) != 128 or int(val.get("view_side_vox", -1)) != 96:
        errors.append("ensemble: patch/view mismatch")
    prevalence = finite(val.get("prevalence"), "ensemble prevalence")
    if abs(prevalence - 63249.0 / 158385.0) > 1e-9:
        errors.append("ensemble: prevalence mismatch")
    expected_tolerances = {"average_precision": 1e-4, "best_f0_5": 1e-4, "best_f0_5_threshold": 2e-3, "f0_5_at_0_5": 1e-4}
    if val.get("replication_tolerances") != expected_tolerances:
        errors.append("ensemble: replication tolerances mismatch")
    recorded_diffs = val.get("replication_max_abs_diff_vs_published") or {}
    observed = ens.get("observed") or {}
    per_seed = observed.get("per_seed") or {}
    ens_obs = observed.get("ensemble") or {}
    if sorted(per_seed, key=int) != ["13", "27", "42"]:
        errors.append("ensemble: per-seed keys mismatch")
    ap_vals: list[float] = []
    best_vals: list[float] = []
    fixed_vals: list[float] = []
    all_diffs: dict[str, dict[str, float]] = {}
    for seed in ("13", "27", "42"):
        rec = per_seed.get(seed) or {}
        published = ((summary.get("per_seed") or {}).get(seed) or {}).get("metrics") or {}
        seed_diffs: dict[str, float] = {}
        for key in ("average_precision", "best_f0_5", "best_f0_5_threshold", "f0_5_at_0_5"):
            value = finite(rec.get(key), f"ensemble seed {seed} {key}")
            pub_value = finite(published.get(key), f"summary seed {seed} {key}")
            diff = abs(value - pub_value)
            seed_diffs[key] = diff
            if diff > expected_tolerances[key]:
                errors.append(f"ensemble seed {seed} {key} does not match published summary (diff {diff})")
        all_diffs[seed] = seed_diffs
        rec_diffs = recorded_diffs.get(seed) or {}
        for key, diff in seed_diffs.items():
            recorded = finite(rec_diffs.get(key), f"ensemble recorded diff seed {seed} {key}")
            if abs(recorded - diff) > 1e-6:
                errors.append(f"ensemble seed {seed} {key} recorded replication diff mismatch")
        ap_vals.append(float(rec["average_precision"]))
        best_vals.append(float(rec["best_f0_5"]))
        fixed_vals.append(float(rec["f0_5_at_0_5"]))
    all_within = all(
        all_diffs[s][k] <= expected_tolerances[k]
        for s in all_diffs
        for k in expected_tolerances
    )
    if val.get("source_metrics_replicated") is not all_within:
        errors.append("ensemble: source_metrics_replicated does not match computed differences")
    max_metric_diff = max(all_diffs[s][k] for s in all_diffs for k in ("average_precision", "best_f0_5", "f0_5_at_0_5"))
    max_threshold_diff = max(all_diffs[s]["best_f0_5_threshold"] for s in all_diffs)
    note = val.get("source_replication_note")
    if not isinstance(note, str) or not note.strip():
        errors.append("ensemble: source_replication_note missing")
    else:
        if f"{max_metric_diff:.2e}" not in note or f"{max_threshold_diff:.2e}" not in note:
            errors.append("ensemble: source_replication_note does not state computed max differences")
    for key in ("average_precision", "best_f0_5", "best_f0_5_threshold", "f0_5_at_0_5"):
        value = finite(ens_obs.get(key), f"ensemble observed {key}")
        if not (0.0 <= value <= 1.0):
            errors.append(f"ensemble observed {key} outside [0,1]")
    for key, vals in (("average_precision", ap_vals), ("best_f0_5", best_vals), ("f0_5_at_0_5", fixed_vals)):
        mean_v, std_v = mean_std(vals)
        assert_close((observed.get("single_seed_mean") or {}).get(key), mean_v, f"ensemble single_seed_mean.{key}", 1e-9)
        assert_close((observed.get("single_seed_std_sample") or {}).get(key), std_v, f"ensemble single_seed_std_sample.{key}", 1e-9)
    flags = ens.get("improvement_flags") or {}
    expected_flags = {
        "ensemble_ap_gt_best_single_seed_ap": float(ens_obs["average_precision"]) > max(ap_vals),
        "ensemble_best_f0_5_gt_best_single_seed": float(ens_obs["best_f0_5"]) > max(best_vals),
        "ensemble_f0_5_at_0_5_gt_best_single_seed": float(ens_obs["f0_5_at_0_5"]) > max(fixed_vals),
    }
    for key, expected in expected_flags.items():
        if not isinstance(flags.get(key), bool):
            errors.append(f"ensemble improvement_flags.{key} must be bool")
        elif flags[key] is not expected:
            errors.append(f"ensemble improvement_flags.{key} disagrees with observed values")
    boot = ens.get("bootstrap") or {}
    if int(boot.get("draws", -1)) != 1000 or int(boot.get("seed", -1)) != 13:
        errors.append("ensemble: bootstrap draws/seed mismatch")
    if int(boot.get("block_side_vox", -1)) != 1043 or int(boot.get("n_blocks", -1)) != 229:
        errors.append("ensemble: bootstrap block geometry mismatch")
    for scope, block in (("ensemble", boot.get("ensemble") or {}), *[(f"seed {s}", ((boot.get("per_seed") or {}).get(s) or {})) for s in ("13", "27", "42")]):
        for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
            entry = block.get(metric) or {}
            lo = finite(entry.get("ci95_low"), f"ensemble bootstrap {scope} {metric}.ci95_low")
            hi = finite(entry.get("ci95_high"), f"ensemble bootstrap {scope} {metric}.ci95_high")
            if not (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0) or lo > hi:
                errors.append(f"ensemble bootstrap {scope} {metric}: malformed CI")
            if int(entry.get("finite_draws", -1)) != 1000 or int(entry.get("n_draws", -1)) != 1000:
                errors.append(f"ensemble bootstrap {scope} {metric}: draws not all finite")
    paired = ens.get("paired_ensemble_minus_seed") or {}
    if sorted(paired, key=int) != ["13", "27", "42"]:
        errors.append("ensemble: paired delta keys mismatch")
    for seed in ("13", "27", "42"):
        for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
            entry = (paired.get(seed) or {}).get(metric) or {}
            lo = finite(entry.get("ci95_low"), f"ensemble paired {seed} {metric}.ci95_low")
            hi = finite(entry.get("ci95_high"), f"ensemble paired {seed} {metric}.ci95_high")
            if lo > hi:
                errors.append(f"ensemble paired seed {seed} {metric}: inverted CI")
            if int(entry.get("finite_draws", -1)) != 1000 or int(entry.get("n_draws", -1)) != 1000:
                errors.append(f"ensemble paired seed {seed} {metric}: draws not all finite")
    cat = ens.get("category_diagnostic") or {}
    cats = cat.get("categories") or {}
    if sorted(cats) != ["air", "ink", "no_ink", "verso", "verso_fibre"]:
        errors.append("ensemble category diagnostic keys mismatch")
    else:
        total_points = sum(int(cats[k].get("points", -1)) for k in cats)
        if total_points != 158385:
            errors.append("ensemble category diagnostic point counts mismatch")
        if int(cats["ink"].get("points", -1)) != 63249:
            errors.append("ensemble category diagnostic ink count mismatch")
        for name, entry in cats.items():
            n = int(entry.get("points", -1))
            if n < 0:
                errors.append(f"ensemble category {name}: negative count")
            mean_p = finite(entry.get("ensemble_mean_probability"), f"ensemble category {name} mean")
            frac = finite(entry.get("ensemble_fraction_probability_ge_0_5"), f"ensemble category {name} fraction")
            median_p = finite(entry.get("ensemble_median_probability"), f"ensemble category {name} median")
            if not (0.0 <= mean_p <= 1.0 and 0.0 <= median_p <= 1.0 and 0.0 <= frac <= 1.0):
                errors.append(f"ensemble category {name}: probability outside [0,1]")
    if not str(cat.get("observation", "")).strip():
        errors.append("ensemble category diagnostic observation missing")
    weights = ens.get("weights_sha256") or {}
    if verification is not None:
        records = {str(r.get("seed", -1)): r.get("sha256") for r in verification.get("seeds", []) if str(r.get("model_version", "r4.0")) == "r4.0"}
        for seed in ("13", "27", "42"):
            if weights.get(seed) != records.get(seed):
                errors.append(f"ensemble weights_sha256 seed {seed} does not match verified export")
    gov = ens.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_included", "raw_scans_redistributed", "labels_redistributed", "per_point_scores_redistributed"):
        if gov.get(key) is not False:
            errors.append(f"ensemble governance.{key} must be false")
    limits = ens.get("limits")
    if not isinstance(limits, list) or not limits:
        errors.append("ensemble: limitations list missing")

    def forbidden_keys(obj: Any) -> list[str]:
        found: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"tile_key_zyx", "bbox_zyx", "points_zyx", "scores", "prob_DHW", "raw_ct", "voxel_zyx"}:
                    found.append(k)
                found.extend(forbidden_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                found.extend(forbidden_keys(item))
        return found

    bad_keys = forbidden_keys(ens)
    if bad_keys:
        errors.append(f"ensemble: forbidden per-data keys present: {sorted(set(bad_keys))}")


def check_cheap_tests(errors: list[str], cheap: dict[str, Any]) -> None:
    if cheap.get("schema") != "r4-0-cheap-improvement-tests-v1":
        errors.append("cheap_tests: unexpected schema")
    if cheap.get("status") != "CHEAP_IMPROVEMENT_TESTS_COMPLETE":
        errors.append("cheap_tests: unexpected status")
    val = cheap.get("validation") or {}
    if val.get("partition") != "validation" or val.get("scroll") != "PHerc1667" or val.get("seed_only") is not True:
        errors.append("cheap_tests: validation scope mismatch")
    if int(val.get("tiles", -1)) != 1891 or int(val.get("points", -1)) != 158385:
        errors.append("cheap_tests: validation counts mismatch")
    if int(val.get("positive_points", -1)) != 63249 or int(val.get("negative_points", -1)) != 95136:
        errors.append("cheap_tests: positive/negative mismatch")
    if int(val.get("patch_side_vox", -1)) != 128:
        errors.append("cheap_tests: patch mismatch")
    boot = cheap.get("bootstrap") or {}
    if int(boot.get("draws", -1)) != 1000 or int(boot.get("seed", -1)) != 13 or int(boot.get("block_side_vox", -1)) != 1043 or int(boot.get("n_blocks", -1)) != 229:
        errors.append("cheap_tests: bootstrap geometry mismatch")
    summary = cheap.get("summary") or {}
    if summary.get("kept") != []:
        errors.append("cheap_tests: summary.kept must be empty")
    variants = cheap.get("variants") or {}
    expected = {
        "mirror_tta_x_average": "rejected",
        "mirror_tta_x_flipped_only_diagnostic": "rejected",
        "view_side_128_seed13": "rejected",
        "finetune_control_seed13": "not_adopted",
        "finetune_label_smoothing_0_1_seed13": "rejected",
        "finetune_dice_bce_seed13": "rejected",
    }
    for name, verdict in expected.items():
        rec = variants.get(name) or {}
        if rec.get("verdict") != verdict:
            errors.append(f"cheap_tests: {name} verdict must be {verdict}")
        for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
            if rec.get("kind", "").startswith("training"):
                seed_block = ((rec.get("per_seed") or {}).get("13") or {})
                entry = seed_block.get("paired_bootstrap_delta_b_minus_a") or {}
            elif name == "view_side_128_seed13":
                seed_block = ((rec.get("per_seed") or {}).get("13") or {})
                entry = seed_block.get("paired_bootstrap_delta_b_minus_a") or {}
            else:
                ens = rec.get("ensemble") or {}
                entry = ens.get("paired_bootstrap_delta_b_minus_a") or {}
            block = entry.get(metric) or {}
            lo = finite(block.get("ci95_low"), f"cheap_tests {name} {metric} ci95_low")
            hi = finite(block.get("ci95_high"), f"cheap_tests {name} {metric} ci95_high")
            if lo > hi:
                errors.append(f"cheap_tests: {name} {metric} inverted CI")
            if int(block.get("finite_draws", -1)) != 1000 or int(block.get("n_draws", -1)) != 1000:
                errors.append(f"cheap_tests: {name} {metric} draws not all finite")
    multi = cheap.get("multi_seed_finetune_followup")
    if multi is not None:
        if int(multi.get("draws", -1)) != 1000 or int(multi.get("seed", -1)) != 13 or int(multi.get("block_side_vox", -1)) != 1043 or int(multi.get("n_blocks", -1)) != 229:
            errors.append("cheap_tests: multi-seed follow-up bootstrap geometry mismatch")
        per_seed_multi = multi.get("per_seed") or {}
        if sorted(per_seed_multi, key=int) != ["27", "42"]:
            errors.append("cheap_tests: multi-seed follow-up seed set mismatch")
        for seed in ("27", "42"):
            rec = per_seed_multi.get(seed) or {}
            obs_blocks = rec.get("observed") or {}
            for arm in ("base", "control", "dice"):
                arm_obs = obs_blocks.get(arm) or {}
                for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
                    value = finite(arm_obs.get(metric), f"cheap_tests multi seed {seed} {arm} {metric}")
                    if not (0.0 <= value <= 1.0):
                        errors.append(f"cheap_tests: multi seed {seed} {arm} {metric} outside [0,1]")
            contrasts = rec.get("contrasts") or {}
            for cname in ("control_minus_base", "dice_minus_base", "dice_minus_control"):
                contrast = contrasts.get(cname) or {}
                for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
                    rec_m = contrast.get(metric) or {}
                    finite(rec_m.get("observed_delta"), f"cheap_tests multi seed {seed} {cname} {metric} observed_delta")
                    boot_m = rec_m.get("bootstrap_delta") or {}
                    lo = finite(boot_m.get("ci95_low"), f"cheap_tests multi seed {seed} {cname} {metric} ci95_low")
                    hi = finite(boot_m.get("ci95_high"), f"cheap_tests multi seed {seed} {cname} {metric} ci95_high")
                    if lo > hi:
                        errors.append(f"cheap_tests: multi seed {seed} {cname} {metric} inverted CI")
                    if int(boot_m.get("finite_draws", -1)) != 1000 or int(boot_m.get("n_draws", -1)) != 1000:
                        errors.append(f"cheap_tests: multi seed {seed} {cname} {metric} draws not all finite")
    pub = cheap.get("public_release_reference") or {}
    if (
        pub.get("public_weights_unchanged") is not True
        or pub.get("published_in_release") is not True
        or pub.get("weights_release_tag") != "v1.0.0"
        or len(str(pub.get("weights_release_commit", ""))) != 40
        or pub.get("local_only") is not False
        or pub.get("not_in_public_release_until_pushed") is not False
    ):
        errors.append("cheap_tests: public release reference flags invalid")
    gov = cheap.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_included", "r4_0_modified", "r4_1_modified", "raw_scans_redistributed", "labels_redistributed", "per_point_scores_redistributed"):
        if gov.get(key) is not False:
            errors.append(f"cheap_tests governance.{key} must be false")

    def forbidden_keys(obj: Any) -> list[str]:
        found: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"tile_key_zyx", "bbox_zyx", "points_zyx", "scores", "prob_DHW", "raw_ct", "voxel_zyx"}:
                    found.append(k)
                found.extend(forbidden_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                found.extend(forbidden_keys(item))
        return found

    bad_keys = forbidden_keys(cheap)
    if bad_keys:
        errors.append(f"cheap_tests: forbidden per-data keys present: {sorted(set(bad_keys))}")


def check_surface_variant(errors: list[str], surf: dict[str, Any]) -> None:
    if surf.get("schema") != "r4-0-surface3d2d-variant-v1":
        errors.append("surface_variant: unexpected schema")
    if surf.get("status") != "SURFACE3D2D_VARIANT_TESTED":
        errors.append("surface_variant: unexpected status")
    val = surf.get("validation") or {}
    if val.get("partition") != "validation" or val.get("scroll") != "PHerc1667" or val.get("seed_only") is not True:
        errors.append("surface_variant: validation scope mismatch")
    if int(val.get("tiles", -1)) != 1891 or int(val.get("points", -1)) != 158385:
        errors.append("surface_variant: validation counts mismatch")
    if int(val.get("positive_points", -1)) != 63249 or int(val.get("negative_points", -1)) != 95136:
        errors.append("surface_variant: positive/negative mismatch")
    if int(val.get("patch_side_vox", -1)) != 128:
        errors.append("surface_variant: patch mismatch")
    boot = surf.get("bootstrap") or {}
    if int(boot.get("draws", -1)) != 1000 or int(boot.get("seed", -1)) != 13 or int(boot.get("block_side_vox", -1)) != 1043 or int(boot.get("n_blocks", -1)) != 229:
        errors.append("surface_variant: bootstrap geometry mismatch")
    if int(boot.get("validation_points", -1)) != 158385 or int(boot.get("validation_positives", -1)) != 63249:
        errors.append("surface_variant: bootstrap validation counts mismatch")
    summary = surf.get("summary") or {}
    if summary.get("kept") != []:
        errors.append("surface_variant: summary.kept must be empty")
    variant = surf.get("variant") or {}
    if variant.get("verdict") != "rejected":
        errors.append("surface_variant: verdict must be rejected")
    obs = variant.get("observed") or {}
    for name in ("r4_0_ensemble", "r4_0_seed27", "surface2d_s13", "surface2d_s27", "surface2d_s42", "surface2d_ensemble"):
        rec = obs.get(name) or {}
        for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
            value = finite(rec.get(metric), f"surface_variant {name} {metric}")
            if not (0.0 <= value <= 1.0):
                errors.append(f"surface_variant: {name} {metric} outside [0,1]")
    ens_ap = finite((obs.get("surface2d_ensemble") or {}).get("average_precision"), "surface ens AP")
    base_ap = finite((obs.get("r4_0_ensemble") or {}).get("average_precision"), "surface baseline AP")
    if ens_ap >= base_ap:
        errors.append("surface_variant: expected rejected variant below baseline AP")
    deltas = variant.get("paired_bootstrap_deltas") or {}
    required_delta_keys = [
        "surface2d_ensemble_minus_r4_0_ensemble",
        "surface2d_s13_minus_r4_0_ensemble",
        "surface2d_s27_minus_r4_0_ensemble",
        "surface2d_s42_minus_r4_0_ensemble",
        "surface2d_ensemble_minus_r4_0_seed27",
    ]
    obs_alias = {
        "surface2d_ensemble_minus_r4_0_ensemble": ("surface2d_ensemble", "r4_0_ensemble"),
        "surface2d_s13_minus_r4_0_ensemble": ("surface2d_s13", "r4_0_ensemble"),
        "surface2d_s27_minus_r4_0_ensemble": ("surface2d_s27", "r4_0_ensemble"),
        "surface2d_s42_minus_r4_0_ensemble": ("surface2d_s42", "r4_0_ensemble"),
        "surface2d_ensemble_minus_r4_0_seed27": ("surface2d_ensemble", "r4_0_seed27"),
    }
    for key in required_delta_keys:
        rec = deltas.get(key) or {}
        obs_delta = rec.get("observed_delta") or {}
        fin_delta = rec.get("bootstrap_delta") or {}
        arm_a, arm_b = obs_alias[key]
        for metric in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
            actual_delta = finite(obs_delta.get(metric), f"surface_variant {key} observed_delta {metric}")
            expected_delta = finite((obs.get(arm_a) or {}).get(metric), f"surface_variant {arm_a} {metric}") - finite((obs.get(arm_b) or {}).get(metric), f"surface_variant {arm_b} {metric}")
            if abs(actual_delta - expected_delta) > 1e-6:
                errors.append(f"surface_variant: {key} {metric} observed_delta inconsistent with arms")
            entry = fin_delta.get(metric) or {}
            lo = finite(entry.get("ci95_low"), f"surface_variant {key} {metric}.ci95_low")
            hi = finite(entry.get("ci95_high"), f"surface_variant {key} {metric}.ci95_high")
            if lo > hi:
                errors.append(f"surface_variant: {key} {metric} inverted CI")
            if int(entry.get("finite_draws", -1)) != 1000 or int(entry.get("n_draws", -1)) != 1000:
                errors.append(f"surface_variant: {key} {metric} draws not all finite")
    diag = variant.get("no_skill_diagnostic") or {}
    prev_expected = 63249.0 / 158385.0
    allpos_expected = (1.25 * 63249.0) / (1.25 * 63249.0 + 95136.0)
    assert_close(diag.get("validation_prevalence"), prev_expected, "surface_variant no_skill prevalence", 1e-9)
    assert_close(diag.get("all_positive_f0_5_at_0_5"), allpos_expected, "surface_variant no_skill all-positive F0.5", 1e-9)
    assert_close(diag.get("ensemble_ap_minus_prevalence"), ens_ap - prev_expected, "surface_variant no_skill AP delta", 1e-6)
    assert_close(diag.get("ensemble_f0_5_at_0_5_minus_all_positive"), finite((obs.get("surface2d_ensemble") or {}).get("f0_5_at_0_5"), "surface ens F0.5") - allpos_expected, "surface_variant no_skill F0.5 delta", 1e-6)
    if not str(diag.get("note", "")).strip():
        errors.append("surface_variant: no-skill diagnostic note missing")
    tr = variant.get("training") or {}
    if int(tr.get("selected_tiles", -1)) != 320 or tr.get("validation_labels_used_in_training_or_selection") is not False:
        errors.append("surface_variant: training policy mismatch")
    models = tr.get("models") or {}
    if sorted(models) != ["13", "27", "42"]:
        errors.append("surface_variant: model seeds mismatch")
    for seed in ("13", "27", "42"):
        rec = models.get(seed) or {}
        if len(str(rec.get("model_sha256", ""))) != 64:
            errors.append(f"surface_variant: model seed {seed} sha missing")
    pub = surf.get("public_release_reference") or {}
    if (
        pub.get("public_weights_unchanged") is not True
        or pub.get("published_in_release") is not True
        or pub.get("weights_release_tag") != "v1.0.0"
        or len(str(pub.get("weights_release_commit", ""))) != 40
        or pub.get("local_only") is not False
        or pub.get("not_in_public_release_until_pushed") is not False
    ):
        errors.append("surface_variant: public release reference flags invalid")
    gov = surf.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_included", "r4_0_modified", "r4_1_modified", "raw_scans_redistributed", "labels_redistributed", "per_point_scores_redistributed"):
        if gov.get(key) is not False:
            errors.append(f"surface_variant governance.{key} must be false")

    def forbidden_keys(obj: Any) -> list[str]:
        found: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"tile_key_zyx", "bbox_zyx", "points_zyx", "scores", "prob_DHW", "raw_ct", "voxel_zyx", "tile_keys"}:
                    found.append(k)
                found.extend(forbidden_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                found.extend(forbidden_keys(item))
        return found

    bad_keys = forbidden_keys(surf)
    if bad_keys:
        errors.append(f"surface_variant: forbidden per-data keys present: {sorted(set(bad_keys))}")


R4_0_WEIGHT_SHA256 = {
    13: "562e52b0857ccdcc7b3adc5ad24d1afbce1dcb46eb537633aa8be00e00579873",
    27: "574671c3e7fcb780c994858220e4e5f3d622797db3b0bd3920b8da6990794451",
    42: "899982a761075c0b9f45b044bb0281d9d4555527b6df69e33ec49e324af5fc50",
}
WEIGHT_MODELS = (
    ("r4.0", 96, 2000, [1, 48, 24, 24, 24]),
    ("r4.2", 128, 8000, [1, 48, 32, 32, 32]),
)


def check_weights(errors: list[str], verification: dict[str, Any]) -> None:
    if verification.get("status") != "WEIGHTS_VERIFICATION_PASS":
        errors.append("weights verification status is not PASS")
    if verification.get("source_equivalence_checked") is not True:
        errors.append("weights verification did not check source equivalence")
    by_model = verification.get("source_equivalence_checked_by_model") or {}
    if by_model.get("r4.0") is not True or by_model.get("r4.2") is not True:
        errors.append("weights verification must check source equivalence for r4.0 and r4.2")
    if verification.get("pherc0139_evaluated") is not False or verification.get("holdout_evaluated") is not False:
        errors.append("weights verification governance flags invalid")
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in verification.get("seeds", []):
        key = (str(rec.get("model_version", "r4.0")), int(rec.get("seed", -1)))
        records[key] = rec
    expected_keys = [(mv, seed) for mv, _side, _upd, _shape in WEIGHT_MODELS for seed in WEIGHT_SEEDS]
    if sorted(records) != sorted(expected_keys):
        errors.append("weights verification model/seed set mismatch")
    for model_version, side, expected_update, output_shape in WEIGHT_MODELS:
        for seed in WEIGHT_SEEDS:
            rec = records.get((model_version, seed)) or {}
            label = f"weights {model_version} seed {seed}"
            if rec.get("status") != "PASS":
                errors.append(f"{label}: verification not PASS")
            if rec.get("source_state_dict_equal") is not True:
                errors.append(f"{label}: source state dict not bitwise equal")
            if int(rec.get("source_state_dict_tensors", -1)) != 319:
                errors.append(f"{label}: tensor count mismatch")
            if rec.get("source_state_dict_max_abs_diff") != 0.0:
                errors.append(f"{label}: source max diff != 0")
            forward = rec.get("forward") or {}
            if forward.get("all_finite") is not True or forward.get("output_shape") != output_shape:
                errors.append(f"{label}: synthetic forward failed or wrong shape")
            metadata = rec.get("metadata") or {}
            if metadata.get("view_side") != side or metadata.get("update") != expected_update:
                errors.append(f"{label}: metadata view_side/update mismatch")
            if metadata.get("holdout_evaluated") is not False or metadata.get("pherc0139_evaluated") is not False:
                errors.append(f"{label}: metadata governance flags invalid")
            path = ROOT / "weights" / f"{model_version.replace('.', '_')}_seed{seed}_teacher.pt"
            if not path.is_file():
                errors.append(f"{label}: missing file (download release assets into weights/)")
                continue
            size = path.stat().st_size
            if size >= WEIGHT_MAX_BYTES:
                errors.append(f"{label}: file exceeds 100 MiB ({size} bytes)")
            if size != int(rec.get("bytes", -1)):
                errors.append(f"{label}: size mismatch")
            digest = sha256_file(path)
            if digest != rec.get("sha256"):
                errors.append(f"{label}: SHA-256 mismatch")
            if model_version == "r4.0" and digest != R4_0_WEIGHT_SHA256[seed]:
                errors.append(f"{label}: R4.0 weight SHA-256 changed from v1.0.0/v1.0.1")
            if seed == 13:
                if rec.get("source_forward_seed13_max_abs_diff") != 0.0 or rec.get("source_forward_seed13_allclose_1e-6") is not True:
                    errors.append(f"{label}: source forward equivalence failed")


def _collect_forbidden_keys(obj: Any) -> list[str]:
    found: list[str] = []
    forbidden = {"tile_key_zyx", "bbox_zyx", "points_zyx", "scores", "prob_DHW", "raw_ct", "points", "labels", "coordinates"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden and not (k == "points" and isinstance(v, int)):
                found.append(k)
            found.extend(_collect_forbidden_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_forbidden_keys(item))
    return found


def _scan_local_paths(obj: Any, path: str = "root") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_scan_local_paths(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_scan_local_paths(item, f"{path}[{i}]"))
    elif isinstance(obj, str):
        lowered = obj.lower()
        if any(tok in lowered for tok in ("g:/", "g:\\", "c:/", "c:\\", "/users/", "/tmp/", ".npz", ".zarr")):
            found.append(path)
    return found


def check_r4_2(errors: list[str], r42: dict[str, Any], r40: dict[str, Any]) -> None:
    if r42.get("schema") != "r4-2-3seed-summary-public-v1" or r42.get("status") != "COMPLETE_3SEED":
        errors.append("r4_2: unexpected schema/status")
    success = r42.get("pre_registered_success") or {}
    if success.get("verdict") != "SUCCESS_PRE_REGISTERED_CRITERIA_MET":
        errors.append("r4_2: pre-registered verdict is not success")
    for key, value in (success.get("checks") or {}).items():
        if value is not True:
            errors.append(f"r4_2: criterion {key} is not true")
    gov = r42.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed", "raw_scans_redistributed", "labels_redistributed", "coordinates_redistributed", "per_point_scores_redistributed", "readable_text_claimed", "prize_outcome_claimed"):
        if gov.get(key) is not False:
            errors.append(f"r4_2 governance.{key} must be false")
    per_seed = r42.get("per_seed") or {}
    if sorted(per_seed, key=int) != ["13", "27", "42"]:
        errors.append("r4_2: seeds must be 13, 27, 42")
    ap_vals: list[float] = []
    f_vals: list[float] = []
    fixed_vals: list[float] = []
    delta_vals: list[float] = []
    r40_seed = (r40.get("per_seed") or {})
    for seed in ("13", "27", "42"):
        rec = per_seed.get(seed) or {}
        if rec.get("status") != "R4_2_VALIDATION_PASS":
            errors.append(f"r4_2 seed {seed}: invalid status")
        m = rec.get("metrics") or {}
        v = rec.get("validation") or {}
        ap = finite(m.get("average_precision"), f"r4_2 seed {seed} AP")
        f05 = finite(m.get("best_f0_5"), f"r4_2 seed {seed} best F0.5")
        fixed = finite(m.get("f0_5_at_0_5"), f"r4_2 seed {seed} F0.5@0.5")
        finite(m.get("best_f0_5_threshold"), f"r4_2 seed {seed} threshold")
        if not (0.0 <= ap <= 1.0 and 0.0 <= f05 <= 1.0 and 0.0 <= fixed <= 1.0):
            errors.append(f"r4_2 seed {seed}: metric outside [0,1]")
        for metric_name, ci_key, metric_value in (("average_precision", "average_precision_ci95", ap), ("best_f0_5", "best_f0_5_ci95", f05)):
            ci = m.get(ci_key)
            if not isinstance(ci, list) or len(ci) != 2:
                errors.append(f"r4_2 seed {seed}: malformed {ci_key}")
                continue
            lo, hi = finite(ci[0], f"r4_2 seed {seed} {ci_key}[0]"), finite(ci[1], f"r4_2 seed {seed} {ci_key}[1]")
            if not (0.0 <= lo <= metric_value <= hi <= 1.0):
                errors.append(f"r4_2 seed {seed}: {metric_name} outside CI")
        if v.get("scroll") != "PHerc1667" or v.get("partition") != "validation" or v.get("seed_only") is not True:
            errors.append(f"r4_2 seed {seed}: validation scope mismatch")
        if int(v.get("tiles_evaluated", -1)) != 1891 or int(v.get("tiles_total", -1)) != 1891:
            errors.append(f"r4_2 seed {seed}: tile count mismatch")
        if int(v.get("points_scored", -1)) != 158385 or int(v.get("positive_points", -1)) != 63249 or int(v.get("negative_points", -1)) != 95136:
            errors.append(f"r4_2 seed {seed}: point counts mismatch")
        if int(v.get("patch_side_vox", -1)) != 128 or int(v.get("model_view_side", -1)) != 128 or int(v.get("max_crop_side_vox", -1)) != 1042:
            errors.append(f"r4_2 seed {seed}: view/patch/crop mismatch")
        if int(v.get("block_side_vox", -1)) != 1043 or int(v.get("n_blocks", -1)) != 229 or int(v.get("bootstrap_draws", -1)) != 1000:
            errors.append(f"r4_2 seed {seed}: bootstrap geometry mismatch")
        tr = rec.get("training") or {}
        if int(tr.get("updates", -1)) != 8000 or int(tr.get("view_side", -1)) != 128 or tr.get("updates_contiguous") is not True:
            errors.append(f"r4_2 seed {seed}: training audit mismatch")
        if tr.get("config_sha256") != "5760d43b0616034a906fdba8234274887ddd797b4d341b9baceb6a7577839345":
            errors.append(f"r4_2 seed {seed}: config SHA mismatch")
        exp = rec.get("exported_weight") or {}
        if exp.get("filename") != f"r4_2_seed{seed}_teacher.pt" or exp.get("source_state_dict_equal") is not True:
            errors.append(f"r4_2 seed {seed}: exported weight record invalid")
        r40_ap = finite((r40_seed.get(seed) or {}).get("metrics", {}).get("average_precision"), f"r4_0 seed {seed} AP")
        delta_vals.append(ap - r40_ap)
        ap_vals.append(ap)
        f_vals.append(f05)
        fixed_vals.append(fixed)
    agg = r42.get("aggregate") or {}
    if len(ap_vals) == 3:
        for key, vals in (("average_precision", ap_vals), ("best_f0_5", f_vals), ("f0_5_at_0_5", fixed_vals), ("delta_ap_vs_r4_0_same_seed", delta_vals)):
            mean_v, std_v = mean_std(vals)
            block = agg.get(key) or {}
            assert_close(block.get("mean"), mean_v, f"r4_2 aggregate.{key}.mean", 1e-9)
            assert_close(block.get("std_sample"), std_v, f"r4_2 aggregate.{key}.std_sample", 1e-9)
    observed = success.get("observed") or {}
    if finite(observed.get("average_precision_mean"), "r4_2 observed mean AP") < 0.5:
        errors.append("r4_2: mean AP below pre-registered threshold")
    if finite(observed.get("delta_average_precision_vs_r4_0_mean"), "r4_2 observed delta AP") < 0.02:
        errors.append("r4_2: delta AP below pre-registered threshold")
    if (r42.get("arm_b_secondary") or {}).get("status") != "NOT_LAUNCHED_NOT_REPORTED":
        errors.append("r4_2: arm B status mismatch")
    bad = _collect_forbidden_keys(r42) + _scan_local_paths(r42)
    if bad:
        errors.append(f"r4_2: forbidden keys or local paths present: {sorted(set(bad))[:8]}")


def check_r4_1(errors: list[str]) -> None:
    status = read_json(ROOT / "results" / "r4_1_status.json")
    if status.get("schema") != "r4-1-status-public-v2" or status.get("status") != "PARTIAL_2_OF_3_NOT_CLAIMED":
        errors.append("r4_1_status: unexpected schema/status")
    if status.get("promotion_claimed") is not False or status.get("weights_published") is not False:
        errors.append("r4_1_status: partial result must not claim promotion or weights")
    if status.get("seeds_completed") != [13, 27] or status.get("seeds_not_launched") != [42]:
        errors.append("r4_1_status: seed sets mismatch")
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed"):
        if status.get(key) is not False:
            errors.append(f"r4_1_status: governance.{key} must be false")
    partial = read_json(ROOT / "results" / "r4_1_partial_summary.json")
    if partial.get("schema") != "r4-1-partial-summary-public-v1" or partial.get("status") != "PARTIAL_2_OF_3_NOT_CLAIMED":
        errors.append("r4_1_partial: unexpected schema/status")
    if sorted((partial.get("per_seed") or {}), key=int) != ["13", "27"]:
        errors.append("r4_1_partial: expected seeds 13 and 27 only")
    if not any("2 of 3" in str(x) for x in partial.get("limits", [])):
        errors.append("r4_1_partial: missing 2-of-3 limit")
    pgov = partial.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed", "raw_scans_redistributed", "labels_redistributed", "coordinates_redistributed", "per_point_scores_redistributed", "readable_text_claimed", "prize_outcome_claimed"):
        if pgov.get(key) is not False:
            errors.append(f"r4_1_partial governance.{key} must be false")
    ap_vals = []
    for seed in ("13", "27"):
        rec = (partial.get("per_seed") or {}).get(seed) or {}
        if rec.get("status") != "EVAL_PASS":
            errors.append(f"r4_1_partial seed {seed}: invalid status")
        ap_vals.append(finite(rec.get("average_precision"), f"r4_1 seed {seed} AP"))
        finite(rec.get("best_f0_5"), f"r4_1 seed {seed} best F0.5")
        finite(rec.get("f0_5_at_0_5"), f"r4_1 seed {seed} F0.5@0.5")
    if len(ap_vals) == 2:
        mean_v, std_v = mean_std(ap_vals)
        block = (partial.get("two_seed_mean_exploratory") or {}).get("average_precision") or {}
        assert_close(block.get("mean"), mean_v, "r4_1 partial AP mean", 1e-9)
        assert_close(block.get("std_sample"), std_v, "r4_1 partial AP std", 1e-9)
    bad = _collect_forbidden_keys(partial) + _scan_local_paths(partial)
    if bad:
        errors.append(f"r4_1_partial: forbidden keys or local paths present: {sorted(set(bad))[:8]}")


def check_external(errors: list[str]) -> None:
    ext = read_json(ROOT / "results" / "external_eval_pherc0841.json")
    if ext.get("schema") != "external-eval-pherc0841-public-v1":
        errors.append("external_eval: unexpected schema")
    if ext.get("config_sha256") != "690d32bdc3248436e4040d84a32bc383f23063dc39973e0e6caa9f8072927aee":
        errors.append("external_eval: config SHA mismatch")
    ds = ext.get("dataset") or {}
    if int(ds.get("n_points", -1)) != 588976 or int(ds.get("positive_points", -1)) != 160996 or int(ds.get("n_segments", -1)) != 3 or int(ds.get("n_windows", -1)) != 9:
        errors.append("external_eval: dataset counts mismatch")
    if abs(finite(ds.get("prevalence"), "external prevalence") - 0.2733489989405341) > 1e-9:
        errors.append("external_eval: prevalence mismatch")
    gov = ext.get("governance") or {}
    for key in ("pherc0139_evaluated", "holdout_evaluated", "paris4_accessed", "raw_scans_redistributed", "labels_redistributed", "coordinates_redistributed", "per_point_scores_redistributed", "external_training_or_tuning", "readable_text_claimed", "prize_outcome_claimed"):
        if gov.get(key) is not False:
            errors.append(f"external_eval governance.{key} must be false")
    if gov.get("aggregates_only") is not True:
        errors.append("external_eval: aggregates_only must be true")
    guards = ext.get("guard_checks") or {}
    for key in ("strict_exclusion_pherc0139", "strict_exclusion_paris4", "strict_exclusion_holdout", "strict_exclusion_pherc1667_external_data", "no_training_on_external", "window_selection_label_only", "no_threshold_tuning_best_f0_5_diagnostic_only", "ece_foreground_only_supervised_points", "alignment_bit_exact_checked", "all_scores_finite", "no_raw_points_or_scores_in_report", "protected_paths_not_written"):
        if guards.get(key) is not True:
            errors.append(f"external_eval guard.{key} must be true")
    pf = guards.get("prepared_flags") or {}
    if pf.get("holdout_used") is not False or pf.get("paris4_used") is not False or pf.get("pherc0139_used") is not False or pf.get("training_on_external") is not False:
        errors.append("external_eval prepared flags invalid")
    pooled = ext.get("metrics_pooled") or {}
    required_models = ["baseline_r4_0_seed13", "baseline_r4_0_seed27", "baseline_r4_0_seed42", "baseline_r4_0_ensemble", "candidate_r4_2_seed13", "candidate_r4_2_seed27", "candidate_r4_2_seed42", "candidate_r4_2_ensemble", "baseline_ph1667_prevalence_const", "baseline_external_prevalence_oracle", "negative_control_shuffled"]
    for name in required_models:
        block = pooled.get(name)
        if not isinstance(block, dict):
            errors.append(f"external_eval: missing pooled metrics for {name}")
            continue
        for metric in ("average_precision", "auroc", "f0_5_at_0_5", "ece_foreground", "brier", "log_loss"):
            val = finite(block.get(metric), f"external {name} {metric}")
            if metric in ("average_precision", "auroc", "f0_5_at_0_5", "ece_foreground") and not (0.0 <= val <= 1.0):
                errors.append(f"external {name} {metric}: outside [0,1]")
    boot = ext.get("bootstrap") or {}
    if boot.get("status") != "COMPUTED" or int(boot.get("draws", -1)) != 1000 or int(boot.get("seed", -1)) != 13:
        errors.append("external_eval: bootstrap configuration mismatch")
    if int(boot.get("block_side_vox", -1)) != 417 or int(boot.get("n_blocks", -1)) != 132:
        errors.append("external_eval: bootstrap block geometry mismatch")
    bpool = boot.get("pooled") or {}
    deltas = bpool.get("delta_by_target") or {}
    for target in ("candidate_r4_2_seed13", "candidate_r4_2_seed27", "candidate_r4_2_seed42", "candidate_r4_2_ensemble"):
        block = deltas.get(target) or {}
        for metric in ("average_precision", "auroc", "f0_5_at_0_5", "ece_foreground"):
            entry = block.get(metric) or {}
            obs = finite(entry.get("observed_delta"), f"external {target} {metric} delta")
            lo = finite(entry.get("ci95_low"), f"external {target} {metric} ci low")
            hi = finite(entry.get("ci95_high"), f"external {target} {metric} ci high")
            fin = int(entry.get("finite_draws", -1) or -1)
            if not (lo <= obs <= hi):
                errors.append(f"external {target} {metric}: observed delta outside CI")
            if metric in ("average_precision", "auroc", "f0_5_at_0_5") and fin < 950:
                errors.append(f"external {target} {metric}: finite draws < 950")
    decision = ext.get("decision") or {}
    status = decision.get("status")
    if status not in {"SUPPORTED", "NOT_ESTABLISHED"}:
        errors.append(f"external_eval: unexpected decision {status!r}")
    criteria = decision.get("criteria") or {}
    for key in ("pooled_delta_ap_ci95_low_gt_0", "pooled_delta_auroc_ci95_low_gt_0", "pooled_delta_f0_5_at_0_5_point_ge_minus_0_02", "at_least_2_of_3_segments_positive_delta_ap", "at_least_950_finite_bootstrap_draws"):
        if not isinstance(criteria.get(key), bool):
            errors.append(f"external_eval: missing criterion {key}")
    if all(isinstance(v, bool) for v in criteria.values()) and criteria:
        expected = "SUPPORTED" if all(criteria.values()) else "NOT_ESTABLISHED"
        if status != expected:
            errors.append(f"external_eval: decision {status} inconsistent with criteria (expected {expected})")
    if status == "SUPPORTED":
        for key, val in criteria.items():
            if val is not True:
                errors.append(f"external_eval: SUPPORTED but {key} is false")
    ens = (deltas.get("candidate_r4_2_ensemble") or {})
    if status in {"SUPPORTED", "NOT_ESTABLISHED"}:
        for metric, key in (("average_precision", "average_precision"), ("auroc", "auroc"), ("f0_5_at_0_5", "f0_5_at_0_5")):
            entry = ens.get(metric) or {}
            expected_delta = finite(pooled.get("candidate_r4_2_ensemble", {}).get(key), f"candidate {key}") - finite(pooled.get("baseline_r4_0_ensemble", {}).get(key), f"baseline {key}")
            assert_close(entry.get("observed_delta"), expected_delta, f"external {metric} observed delta", 1e-6)
    segs = ext.get("metrics_by_segment") or {}
    if sorted(segs) != ["ag144", "ag174", "w00"]:
        errors.append("external_eval: segment set mismatch")
    expected_seg_counts = {"w00": (196608, 40654), "ag144": (195760, 68019), "ag174": (196608, 52323)}
    per_seg_boot = boot.get("per_segment") or {}
    for seg_id, block in segs.items():
        if "candidate_r4_2_ensemble" not in (block.get("models") or {}) or "baseline_r4_0_ensemble" not in (block.get("models") or {}):
            errors.append(f"external_eval: segment {seg_id} missing ensemble metrics")
            continue
        if seg_id in expected_seg_counts:
            exp_n, exp_pos = expected_seg_counts[seg_id]
            if int(block.get("n", -1)) != exp_n or int(block.get("positive_points", -1)) != exp_pos:
                errors.append(f"external_eval: segment {seg_id} counts mismatch")
        seg_boot = per_seg_boot.get(seg_id) or {}
        seg_delta = (seg_boot.get("delta_average_precision") or {}).get("candidate_r4_2_ensemble") or {}
        if not seg_delta:
            errors.append(f"external_eval: segment {seg_id} missing bootstrap AP delta")
            continue
        seg_obs = finite(seg_delta.get("observed_delta"), f"external {seg_id} delta AP")
        seg_lo = finite(seg_delta.get("ci95_low"), f"external {seg_id} delta AP ci low")
        seg_hi = finite(seg_delta.get("ci95_high"), f"external {seg_id} delta AP ci high")
        c_ap = finite(segs[seg_id]["models"]["candidate_r4_2_ensemble"].get("average_precision"), f"external {seg_id} candidate AP")
        b_ap = finite(segs[seg_id]["models"]["baseline_r4_0_ensemble"].get("average_precision"), f"external {seg_id} baseline AP")
        assert_close(seg_obs, c_ap - b_ap, f"external {seg_id} observed delta AP", 1e-6)
        if not (seg_lo <= seg_obs <= seg_hi):
            errors.append(f"external_eval: segment {seg_id} observed delta AP outside CI")
    pos_segments = sum(
        1 for seg_id, block in segs.items()
        if finite(block["models"]["candidate_r4_2_ensemble"].get("average_precision"), "seg c AP") > finite(block["models"]["baseline_r4_0_ensemble"].get("average_precision"), "seg b AP")
    )
    if bool(criteria.get("at_least_2_of_3_segments_positive_delta_ap")) != (pos_segments >= 2):
        errors.append("external_eval: segment-positive criterion inconsistent with per-segment AP")
    bad = _collect_forbidden_keys(ext) + _scan_local_paths(ext)
    if bad:
        errors.append(f"external_eval: forbidden keys or local paths present: {sorted(set(bad))[:8]}")


def check_aux(errors: list[str]) -> None:
    for name in ("r4_0_config.json", "r4_0_training_diagnostics.json", "r4_1_status.json"):
        try:
            data = read_json(ROOT / "results" / name)
            if not isinstance(data, dict) or not data.get("schema"):
                errors.append(f"{name}: missing schema")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: invalid JSON ({exc})")
    for name in ("r4_2_config.json", "r4_2_3seed_summary.json", "r4_1_status.json", "r4_1_partial_summary.json", "external_eval_pherc0841.json", "external_eval_pherc0841_r4_0_diagnostics.json", "external_eval_fragments_2d_diagnostic.json", "weights_verification.json"):
        try:
            data = read_json(ROOT / "results" / name)
            if not isinstance(data, dict) or not data.get("schema"):
                errors.append(f"{name}: missing schema")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: invalid JSON ({exc})")
    figures = sorted((ROOT / "results" / "figures").glob("*.svg"))
    if [p.name for p in figures] != ["ensemble_summary.svg", "external_eval_summary.svg", "patch_sensitivity.svg", "qualitative_example.svg", "r4_2_summary.svg", "validation_summary.svg"]:
        errors.append(f"figures: unexpected set {[p.name for p in figures]}")
    for path in figures:
        try:
            ET.parse(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: invalid XML ({exc})")
        if path.name in {"qualitative_example.svg", "ensemble_summary.svg"}:
            svg_text = path.read_text(encoding="utf-8")
            if "<image" in svg_text.lower() or "data:image" in svg_text.lower():
                errors.append(f"{path.name}: embedded image/base64 content is not allowed")
    for required in ("README.md", "TECHNICAL_REPORT.md", "LIMITATIONS_AND_NEGATIVES.md", "SUBMISSION_GUIDE.md", "FINAL_SUBMISSION_DOSSIER.md", "DISCORD_POST.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        if not (ROOT / required).is_file():
            errors.append(f"missing required document {required}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else ""
    if "not holdout" not in readme.lower() and "not a holdout" not in readme.lower():
        errors.append("README must state that results are not holdout")


def main() -> int:
    errors: list[str] = []
    checked = 0
    check_files(errors)
    checked = check_checksums(errors, checked)
    summary: dict[str, Any] = {}
    try:
        summary = read_json(ROOT / "results" / "r4_0_3seed_summary.json")
        check_summary(errors, summary)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"summary: cannot load ({exc})")
    try:
        sens = read_json(ROOT / "results" / "r4_0_sensitivity_summary.json")
        check_sensitivity(errors, sens)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"sensitivity: cannot load ({exc})")
    verification = None
    try:
        verification = read_json(ROOT / "results" / "weights_verification.json")
        check_weights(errors, verification)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"weights_verification: cannot load ({exc})")
    try:
        r42 = read_json(ROOT / "results" / "r4_2_3seed_summary.json")
        check_r4_2(errors, r42, summary)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"r4_2: cannot load ({exc})")
    try:
        check_r4_1(errors)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"r4_1: cannot load ({exc})")
    try:
        check_external(errors)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"external_eval: cannot load ({exc})")
    try:
        qualitative = read_json(ROOT / "results" / "r4_0_qualitative_example.json")
        check_qualitative(errors, qualitative, verification)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"qualitative: cannot load ({exc})")
    try:
        ensemble = read_json(ROOT / "results" / "r4_0_ensemble_validation.json")
        check_ensemble(errors, ensemble, summary, verification)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ensemble: cannot load ({exc})")
    try:
        cheap = read_json(ROOT / "results" / "r4_0_cheap_improvement_tests.json")
        check_cheap_tests(errors, cheap)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cheap_tests: cannot load ({exc})")
    try:
        surface_variant = read_json(ROOT / "results" / "r4_0_surface3d2d_variant.json")
        check_surface_variant(errors, surface_variant)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"surface_variant: cannot load ({exc})")
    try:
        check_aux(errors)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"aux checks failed: {exc}")
    result = {
        "schema": "release-verify-result-v1",
        "status": "RELEASE_VERIFY_PASS" if not errors else "RELEASE_VERIFY_FAIL",
        "files_hashed": int(checked),
        "error_count": len(errors),
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
