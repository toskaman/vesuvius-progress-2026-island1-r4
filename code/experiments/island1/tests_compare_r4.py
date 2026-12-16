#!/usr/bin/env python3
"""CPU-only synthetic tests for compare_r4_1_vs_r4_0.py (no GPU, no volume, no holdout)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import compare_r4_1_vs_r4_0 as cmp

SEEDS = (13, 27, 42)
EXPECTED_TILES = 1891
EXPECTED_POINTS = 158385
SPLIT_SHA = cmp.EXPECTED_SPLIT_SHA256
LABELS_SHA = cmp.EXPECTED_LABELS_SHA256


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tiles(offset: int = 0):
    tiles = []
    for i in range(EXPECTED_TILES):
        points = 84 if i < 1432 else 83
        tiles.append({"tile_key_zyx": [i // 100 + offset, i % 100, 0], "bbox_zyx": [0, 0, 0, 1, 1, 1], "points": points, "finite": points})
    return tiles


def _write_fixture(root: Path, arm: str, *, deltas: dict[str, list[float]] | None = None,
                   tile_offset: int = 0, updates_override: int | None = None,
                   validation_mutation: str | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    base = {
        "average_precision": [0.45, 0.47, 0.46],
        "best_f0_5": [0.48, 0.50, 0.49],
        "f0_5_at_0_5": [0.47, 0.49, 0.48],
        "best_f0_5_threshold": [0.52, 0.54, 0.53],
    }
    deltas = deltas or {k: [0.0, 0.0, 0.0] for k in base}
    per_seed = {}
    train_rows = 5081 if arm == "r4.0" else 11157
    train_points = 776978 if arm == "r4.0" else 104395906
    for idx, seed in enumerate(SEEDS):
        run_dir = root / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = run_dir / "checkpoint-2000.pt"
        checkpoint.write_bytes(b"synthetic-checkpoint")
        metrics_vals = {}
        for key in base:
            value = base[key][idx] + (deltas[key][idx] if arm == "r4.1" else 0.0)
            metrics_vals[key] = float(value)
        updates = updates_override if updates_override is not None else 2000
        update_rows = []
        for i in range(1, updates + 1):
            update_rows.append({
                "update": i,
                "loss": 1.0 - 0.0002 * i,
                "queries": 16,
                "views": 1,
                "audited": i <= 2 or i % 100 == 0,
                "grad_norm": 1.25,
                "weight_delta_l2": 0.002,
                "data_seconds": 0.25,
                "prepare_seconds": 0.05,
                "total_seconds": 0.75,
                "remote_delta": {"requests": 1.0, "download_chunks": 0.0, "cache_hits": 1.0, "missing_chunks": 0.0},
            })
        (run_dir / "updates.jsonl").write_text("\n".join(json.dumps(r) for r in update_rows) + "\n", encoding="utf-8")
        split = {
            "mode": arm,
            "split_sha256": SPLIT_SHA,
            "labels_sha256": LABELS_SHA,
            "pherc0139_in_train_or_val": False,
            "paris4_in_train_or_val": False,
            "train": {"rows": train_rows, "points": train_points, "scrolls": ["PHerc1667"]},
            "validation": {"rows": 1119, "points": EXPECTED_POINTS, "scrolls": ["PHerc1667"]},
        }
        if arm == "r4.1":
            split["streamed_r4_1"] = True
            split["compact_cells"] = True
        metrics = {
            "status": "R4_VALIDATION_PASS",
            "mode": arm,
            "seed": seed,
            "updates": updates,
            "batch_size": 4,
            "view_side": 96,
            "learning_rate": 0.0003,
            "spacing_um": 2.399,
            "standardization": "view",
            "vram_pass": True,
            "split_report": split,
            "training_seconds": 0.0 if (arm == "r4.1" and idx == 0) else 1500.0,
            "peak_vram_allocated_gb": 3.2,
            "peak_vram_reserved_gb": 4.1,
            "gpu_total_used_peak_gb": 5.0,
            "resumed_from": str(checkpoint) if (arm == "r4.1" and idx == 0) else None,
            "updates_jsonl": str(run_dir / "updates.jsonl"),
            "remote_stats": {"requests": 2000.0, "missing_chunks": 0.0},
        }
        val = {
            "status": "EVAL_PASS",
            "partition": "validation",
            "scroll": "PHerc1667",
            "seed_only": True,
            "partial": False,
            "tiles_evaluated": EXPECTED_TILES,
            "tiles_total": EXPECTED_TILES,
            "points_scored": EXPECTED_POINTS,
            "points_total": EXPECTED_POINTS,
            "positive_points": 63249,
            "negative_points": 95136,
            "patch_side_vox": 128,
            "spacing_um": 2.399,
            "strict_crop_view": "CroppedVolumeView",
            "model_view_side": 96,
            "max_crop_side_vox": 1042,
            "volume_url": "https://example.invalid/PHerc1667/volumes/masked.zarr",
            "checkpoint": str(checkpoint),
            "metrics": metrics_vals,
            "block_bootstrap": {
                "draws": 1000,
                "seed": 13,
                "block_side_vox": 1043,
                "n_blocks": 229,
                "average_precision": {
                    "mean": metrics_vals["average_precision"],
                    "ci95_low": metrics_vals["average_precision"] - 0.05,
                    "ci95_high": metrics_vals["average_precision"] + 0.05,
                    "finite_draws": 1000,
                },
                "best_f0_5": {
                    "mean": metrics_vals["best_f0_5"],
                    "ci95_low": metrics_vals["best_f0_5"] - 0.05,
                    "ci95_high": metrics_vals["best_f0_5"] + 0.05,
                    "finite_draws": 1000,
                },
            },
            "tiles": _tiles(tile_offset),
        }
        if validation_mutation == "patch_side":
            val["patch_side_vox"] = 256
        elif validation_mutation == "status":
            val["status"] = "EVAL_INCOMPLETE"
        elif validation_mutation == "tile_sum":
            val["tiles"][0]["points"] = 80
            val["tiles"][0]["finite"] = 80
        mpath = run_dir / "r4_metrics.json"
        vpath = run_dir / "validation_eval.json"
        mpath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        vpath.write_text(json.dumps(val, indent=2), encoding="utf-8")
        per_seed[str(seed)] = {
            "seed": seed,
            "metrics_sha256": _sha256(mpath),
            "validation_sha256": _sha256(vpath),
            "status": "R4_VALIDATION_PASS",
            "validation_status": "EVAL_PASS",
            **metrics_vals,
        }
    summary = {
        "schema": "r4-0-3seed-summary-v1" if arm == "r4.0" else "r4-1-3seed-summary-v1",
        "status": "COMPLETE_3SEED",
        "mode": arm,
        "complete": True,
        "errors": [],
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
        "seeds_expected": list(SEEDS),
        "missing_seeds": [],
        "expected_tiles": EXPECTED_TILES,
        "per_seed": per_seed,
        "root": str(root),
    }
    name = "r4_0_3seed_summary.json" if arm == "r4.0" else "r4_1_3seed_summary.json"
    (root / name).write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _make_dirs(tmp: Path, *, arm1_kwargs: dict | None = None, arm0_kwargs: dict | None = None):
    r0 = tmp / "r4_0"
    r1 = tmp / "r4_1"
    _write_fixture(r0, "r4.0", **(arm0_kwargs or {}))
    _write_fixture(r1, "r4.1", **(arm1_kwargs or {}))
    return r0, r1


def _refresh_summary_hashes(root: Path, arm: str) -> None:
    name = "r4_0_3seed_summary.json" if arm == "r4.0" else "r4_1_3seed_summary.json"
    path = root / name
    summary = json.loads(path.read_text(encoding="utf-8"))
    for seed in SEEDS:
        run_dir = root / f"seed_{seed}"
        summary["per_seed"][str(seed)]["metrics_sha256"] = _sha256(run_dir / "r4_metrics.json")
        summary["per_seed"][str(seed)]["validation_sha256"] = _sha256(run_dir / "validation_eval.json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _load(r0: Path, r1: Path):
    a0, e0 = cmp.load_and_verify_arm(r0, "r4.0", SEEDS)
    a1, e1 = cmp.load_and_verify_arm(r1, "r4.1", SEEDS)
    errors = e0 + e1
    if not errors:
        errors.extend(cmp.verify_protocol_parity(a0, a1, SEEDS))
    return a0, a1, errors


def test_promote_case() -> None:
    deltas = {
        "average_precision": [0.020, 0.020, 0.020],
        "best_f0_5": [0.015, 0.015, 0.015],
        "f0_5_at_0_5": [0.002, 0.001, -0.002],
        "best_f0_5_threshold": [0.01, 0.01, 0.01],
    }
    with tempfile.TemporaryDirectory() as td:
        r0, r1 = _make_dirs(Path(td), arm1_kwargs={"deltas": deltas})
        a0, a1, errors = _load(r0, r1)
        assert errors == [], errors
        d = cmp.compute_paired_seed_deltas(a0, a1, SEEDS)
        assert d["metrics"]["average_precision"]["delta"]["mean"] > 0.019
        assert d["metrics"]["average_precision"]["delta"]["positive_count"] == 3
        pending = cmp.evaluate_decision_rules(d)
        assert pending["verdict"] == "PROMOTE_R4_1_CANDIDATE_PENDING_PAIRED_BOOTSTRAP", pending
        confirmed = cmp.evaluate_decision_rules(d, paired_bootstrap_confirmed=True)
        assert confirmed["verdict"] == "PROMOTE_R4_1_CANDIDATE", confirmed


def test_inconclusive_case() -> None:
    deltas = {
        "average_precision": [0.010, 0.012, -0.005],
        "best_f0_5": [0.01, 0.01, 0.02],
        "f0_5_at_0_5": [0.0, 0.0, 0.0],
        "best_f0_5_threshold": [0.0, 0.0, 0.0],
    }
    with tempfile.TemporaryDirectory() as td:
        r0, r1 = _make_dirs(Path(td), arm1_kwargs={"deltas": deltas})
        a0, a1, errors = _load(r0, r1)
        assert errors == [], errors
        d = cmp.compute_paired_seed_deltas(a0, a1, SEEDS)
        dec = cmp.evaluate_decision_rules(d)
        assert dec["verdict"] == "INCONCLUSIVE_RUN_PAIRED_CHECK", dec


def test_reject_case() -> None:
    deltas = {
        "average_precision": [-0.010, -0.002, -0.008],
        "best_f0_5": [0.0, 0.0, 0.0],
        "f0_5_at_0_5": [0.0, 0.0, 0.0],
        "best_f0_5_threshold": [0.0, 0.0, 0.0],
    }
    with tempfile.TemporaryDirectory() as td:
        r0, r1 = _make_dirs(Path(td), arm1_kwargs={"deltas": deltas})
        a0, a1, errors = _load(r0, r1)
        assert errors == [], errors
        d = cmp.compute_paired_seed_deltas(a0, a1, SEEDS)
        dec = cmp.evaluate_decision_rules(d)
        assert dec["verdict"] == "REJECT_R4_1_KEEP_R4_0", dec


def test_fail_closed_mismatch() -> None:
    with tempfile.TemporaryDirectory() as td:
        r0, r1 = _make_dirs(Path(td))
        # Corrupt one validation file after summary creation -> hash mismatch.
        vpath = r1 / "seed_27" / "validation_eval.json"
        val = json.loads(vpath.read_text(encoding="utf-8"))
        val["points_scored"] = 100
        vpath.write_text(json.dumps(val), encoding="utf-8")
        _, _, errors = _load(r0, r1)
        assert errors, "expected hash/field failure"
        assert any("summary validation_sha256" in e or "points" in e for e in errors), errors
    with tempfile.TemporaryDirectory() as td:
        # Protocol mismatch with internally consistent hashes: different tile keys.
        r0, r1 = _make_dirs(Path(td), arm1_kwargs={"tile_offset": 1})
        _, _, errors = _load(r0, r1)
        assert any("validation tile keys differ" in e for e in errors), errors
    with tempfile.TemporaryDirectory() as td:
        # Missing R4.1 summary -> main returns 2 and writes nothing.
        r0 = Path(td) / "r4_0"
        _write_fixture(r0, "r4.0")
        r1 = Path(td) / "r4_1"
        out_json = Path(td) / "out.json"
        out_md = Path(td) / "out.md"
        rc = cmp.main(["--r4-0-root", str(r0), "--r4-1-root", str(r1), "--out-json", str(out_json), "--out-md", str(out_md)])
        assert rc == 2, rc
        assert not out_json.exists() and not out_md.exists()


def test_training_seconds_from_jsonl() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        d0, e0 = cmp.extract_training_diagnostics(r0, "r4.0", SEEDS)
        d1, e1 = cmp.extract_training_diagnostics(r1, "r4.1", SEEDS)
        assert e0 == [] and e1 == [], (e0, e1)
        rec = d0["per_seed"]["13"]
        assert abs(rec["effective_training_seconds"] - 1500.0) < 1e-6, rec
        assert rec["updates"] == 2000 and rec["updates_contiguous_1_to_N"] is True
        assert rec["resumed_from"] is None
        rec1 = d1["per_seed"]["13"]
        assert rec1["reported_training_seconds"] == 0.0
        assert abs(rec1["effective_training_seconds"] - 1500.0) < 1e-6
        assert rec1["resumed_from"] is not None
        assert rec1["loss_last50_minus_first50"] < 0
        assert rec1["remote_delta_sums"]["missing_chunks"] == 0.0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        # Duplicate update number -> fail-closed diagnostics.
        path = r1 / "seed_13" / "updates.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[0]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _, errs = cmp.extract_training_diagnostics(r1, "r4.1", SEEDS)
        assert any("duplicate immediate update" in e or "does not cover exactly" in e for e in errs), errs


def test_dry_run_and_outputs() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        out_json = root / "comparisons" / "summary.json"
        out_md = root / "comparison.md"
        base_args = ["--r4-0-root", str(r0), "--r4-1-root", str(r1), "--out-json", str(out_json), "--out-md", str(out_md)]
        rc = cmp.main(base_args + ["--dry-run"])
        assert rc == 0 and not out_json.exists() and not out_md.exists()
        rc = cmp.main(base_args)
        assert rc == 0, rc
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["status"] == "R4_COMPARISON_READY"
        assert payload["protocol_parity"]["passed"] is True
        assert payload["pherc0139_evaluated"] is False and payload["holdout_evaluated"] is False
        md = out_md.read_text(encoding="utf-8")
        assert "PHerc0139" in md and "R4.1 vs R4.0" in md
        assert "torch_imported" not in md  # JSON-only implementation detail
        # Verify no torch import happened in this process.
        assert "torch" not in sys.modules


def test_fail_closed_validation_mutations() -> None:
    for mutation in ("patch_side", "status", "tile_sum"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r0 = root / "r4_0"
            r1 = root / "r4_1"
            _write_fixture(r0, "r4.0")
            _write_fixture(r1, "r4.1", validation_mutation=mutation)
            _, _, errors = _load(r0, r1)
            assert errors, f"mutation {mutation} not caught"


def test_aggregate_synthetic_fixtures() -> None:
    import aggregate_r4_results as agg0
    import aggregate_r4_1_results as agg1

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        # Add a synthetic secondary sensitivity summary so R4.0 Markdown preserves it.
        sens_dir = r0 / "sensitivity"
        sens_dir.mkdir(parents=True, exist_ok=True)
        sens = {
            "schema": "r4-sensitivity-summary-v2",
            "status": "SECONDARY_SENSITIVITY_DONE",
            "partition": "validation",
            "scroll": "PHerc1667",
            "pherc0139_evaluated": False,
            "selection_rule": "top_ink_on_256_tile_grid_v1",
            "tile_grid_vox": 256,
            "requested_tiles": 32,
            "runs": [{"seed": 13, "patch_side": 256, "points_scored": 100, "tile_prevalence_mean": 0.9}],
            "per_patch": {
                "256": {
                    "n_seeds": 3,
                    "average_precision": {"mean": 0.97755, "std_sample": 0.00165},
                    "best_f0_5": {"mean": 0.98164, "std_sample": 0.00024},
                    "seeds": [{"points_scored": 14996}, {"points_scored": 14996}, {"points_scored": 14996}],
                }
            },
        }
        (sens_dir / "sensitivity_summary.json").write_text(json.dumps(sens), encoding="utf-8")
        out0 = root / "agg0.json"
        md0 = root / "agg0.md"
        out1 = root / "agg1.json"
        md1 = root / "agg1.md"
        rc1 = agg1.main(["--root", str(r1), "--out-json", str(out1), "--out-md", str(md1)])
        assert rc1 == 0, rc1
        s1 = json.loads(out1.read_text(encoding="utf-8"))
        assert s1["status"] == "COMPLETE_3SEED" and s1["complete"] is True
        assert abs(s1["aggregate"]["effective_training_seconds"]["mean"] - 1500.0) < 1e-6
        assert "mean_of_per_seed_average_precision_ci95_low" in s1["aggregate"]
        assert "Train s (reconst.)" in md1.read_text(encoding="utf-8")
        rc0 = agg0.main(["--root", str(r0), "--out-json", str(out0), "--out-md", str(md0)])
        assert rc0 == 0, rc0
        s0 = json.loads(out0.read_text(encoding="utf-8"))
        assert s0["status"] == "COMPLETE_3SEED"
        assert s0["secondary_sensitivity_status"] == "SECONDARY_SENSITIVITY_DONE"
        md0_text = md0.read_text(encoding="utf-8")
        assert "Sensibilité secondaire" in md0_text and "0.97755" in md0_text


def test_sensitivity_selection_stratified() -> None:
    import numpy as np
    import r4_sensitivity_eval as sens

    pts = []
    labs = []
    for t in range(12):
        key = [t // 3, t % 3, 0]
        pos = 1 + (t % 3)
        for j in range(4):
            pts.append([key[0] * 8 + j, key[1] * 8, key[2] * 8])
            labs.append(1.0 if j < pos else 0.0)
    voxel = np.asarray(pts, dtype=np.int64)
    labels = np.asarray(labs, dtype=np.float64)
    top = sens.select_fixed_tiles(voxel, labels, grid=8, max_tiles=4, rule="top_ink")
    strat = sens.select_fixed_tiles(voxel, labels, grid=8, max_tiles=4, rule="stratified")
    assert len(top["chosen"]) == 4 and len(strat["chosen"]) == 4
    assert len(set(strat["chosen"])) == 4
    assert strat["selection_rule"] == sens.make_rule_label("stratified", 8)
    assert strat["tile_prevalence_min"] < strat["tile_prevalence_max"], strat
    assert strat["tile_prevalence_mean"] < top["tile_prevalence_mean"], (strat, top)
    one = sens.select_fixed_tiles(voxel, labels, grid=8, max_tiles=1, rule="stratified")
    assert len(one["chosen"]) == 1
    try:
        sens.select_fixed_tiles(voxel, labels, grid=8, max_tiles=4, rule="bogus")
        raise AssertionError("unknown rule should fail")
    except ValueError:
        pass


def test_resume_updates_last_wins() -> None:
    import aggregate_r4_1_results as agg1
    import r4_updates_audit as audit

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        path = r1 / "seed_13" / "updates.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        raw = rows[:312] + [dict(r, total_seconds=2.0, loss=0.5) for r in rows[250:312]] + rows[312:]
        path.write_text("\n".join(json.dumps(r) for r in raw) + "\n", encoding="utf-8")
        rec, errs = audit.audit_updates_jsonl(path, 2000)
        assert errs == [], errs
        assert rec["raw_jsonl_rows"] == 2062
        assert rec["retried_updates_count"] == 62
        assert len(rec["detected_resumes"]) == 1
        assert rec["detected_resumes"][0]["resume_update"] == 251
        assert abs(rec["effective_training_seconds"] - 1577.5) < 1e-6, rec
        assert rec["wall_training_seconds_including_retries"] > rec["effective_training_seconds"]
        expected_last50 = sum(1.0 - 0.0002 * i for i in range(1951, 2001)) / 50.0
        assert abs(rec["loss_last50_mean"] - expected_last50) < 5e-5
        diag, derr = cmp.extract_training_diagnostics(r1, "r4.1", SEEDS)
        assert derr == [], derr
        assert diag["per_seed"]["13"]["retried_updates_count"] == 62
        out_json = root / "agg1.json"
        out_md = root / "agg1.md"
        rc = agg1.main(["--root", str(r1), "--out-json", str(out_json), "--out-md", str(out_md)])
        assert rc == 0, rc
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert abs(payload["per_seed"]["13"]["effective_training_seconds"] - 1577.5) < 1e-6
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _, r1 = _make_dirs(root)
        path = r1 / "seed_13" / "updates.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        path.write_text("\n".join(json.dumps(r) for r in [rows[0]] + rows) + "\n", encoding="utf-8")
        _, errs = audit.audit_updates_jsonl(path, 2000)
        assert any("duplicate immediate update" in e for e in errs), errs
        raw_gap = rows[:499] + rows[500:]
        path.write_text("\n".join(json.dumps(r) for r in raw_gap) + "\n", encoding="utf-8")
        _, errs_gap = audit.audit_updates_jsonl(path, 2000)
        assert any("does not cover exactly" in e for e in errs_gap), errs_gap
        raw_fwd = [rows[0], rows[2]] + rows[1:2000]
        path.write_text("\n".join(json.dumps(r) for r in raw_fwd) + "\n", encoding="utf-8")
        _, errs_fwd = audit.audit_updates_jsonl(path, 2000)
        assert any("gap in updates.jsonl" in e for e in errs_fwd), errs_fwd


def test_preflight_own_process_filter() -> None:
    import r4_1_preflight as pf

    own = {100, 50}
    lines = [
        "100|bash run_r4_1_pipeline.sh --execute",
        "50|python r4_1_preflight.py --root x",
        "200|bash run_r4_1_pipeline.sh --execute",
        "300|python train_r4_3d.py --mode r4.1",
    ]
    busy = pf.filter_process_lines(lines, own)
    assert busy == [lines[2], lines[3]], busy
    assert os.getpid() in pf.own_process_pids()


def test_fail_closed_null_and_nan() -> None:
    import aggregate_r4_1_results as agg1

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        vpath = r1 / "seed_13" / "validation_eval.json"
        val = json.loads(vpath.read_text(encoding="utf-8"))
        val["patch_side_vox"] = None
        vpath.write_text(json.dumps(val), encoding="utf-8")
        _refresh_summary_hashes(r1, "r4.1")
        _, errors = cmp.load_and_verify_arm(r1, "r4.1", SEEDS)
        assert errors, "null patch_side_vox must fail closed"
        out_json = root / "bad.json"
        out_md = root / "bad.md"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cmp.main(["--r4-0-root", str(r0), "--r4-1-root", str(r1),
                           "--out-json", str(out_json), "--out-md", str(out_md)])
        assert rc == 2
        payload = json.loads(buf.getvalue())
        assert payload["status"] == "R4_COMPARISON_BLOCKED"
        assert not out_json.exists() and not out_md.exists()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        updates = r1 / "seed_27" / "updates.jsonl"
        rows = [json.loads(line) for line in updates.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows[10]["loss"] = float("nan")
        updates.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cmp.main(["--r4-0-root", str(r0), "--r4-1-root", str(r1), "--dry-run"])
        assert rc == 2
        payload = json.loads(buf.getvalue())
        assert any("invalid updates.jsonl values" in e for e in payload["errors"]), payload["errors"]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _, r1 = _make_dirs(root)
        vpath = r1 / "seed_13" / "validation_eval.json"
        val = json.loads(vpath.read_text(encoding="utf-8"))
        val["tiles_evaluated"] = None
        vpath.write_text(json.dumps(val), encoding="utf-8")
        rc = agg1.main(["--root", str(r1), "--out-json", str(root / "x.json"), "--out-md", str(root / "x.md")])
        assert rc == 2, rc
        assert not (root / "x.json").exists()


def test_contamination_parity_and_pipeline_status() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        vpath = r1 / "seed_13" / "validation_eval.json"
        val = json.loads(vpath.read_text(encoding="utf-8"))
        val["checkpoint"] = str(r0 / "seed_13" / "checkpoint-2000.pt")
        vpath.write_text(json.dumps(val), encoding="utf-8")
        _refresh_summary_hashes(r1, "r4.1")
        _, errors = cmp.load_and_verify_arm(r1, "r4.1", SEEDS)
        assert any("checkpoint path" in e for e in errors), errors
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        vpath = r1 / "seed_13" / "validation_eval.json"
        val = json.loads(vpath.read_text(encoding="utf-8"))
        val["tiles"][0]["bbox_zyx"][0] += 1
        vpath.write_text(json.dumps(val), encoding="utf-8")
        _refresh_summary_hashes(r1, "r4.1")
        _, _, errors = _load(r0, r1)
        assert any("full validation tiles" in e for e in errors), errors
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        (r1 / "pipeline_status.txt").write_text("RUNNING seed=13 attempt=1 fresh\r\n", encoding="utf-8")
        _, errors = cmp.load_and_verify_arm(r1, "r4.1", SEEDS)
        assert any("pipeline_status" in e for e in errors), errors
        (r1 / "pipeline_status.txt").write_text("PIPELINE_DONE 2026-12-16T23:00:00Z\r\n", encoding="utf-8")
        _, errors_done = cmp.load_and_verify_arm(r1, "r4.1", SEEDS)
        assert errors_done == [], errors_done
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        mpath = r1 / "seed_13" / "r4_metrics.json"
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        metrics["split_report"]["streamed_r4_1"] = False
        mpath.write_text(json.dumps(metrics), encoding="utf-8")
        _refresh_summary_hashes(r1, "r4.1")
        _, errors = cmp.load_and_verify_arm(r1, "r4.1", SEEDS)
        assert any("streamed_r4_1" in e for e in errors), errors


def test_decision_boundaries() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        deltas = {
            "average_precision": [0.015, 0.015, 0.015],
            "best_f0_5": [0.010, 0.010, 0.010],
            "f0_5_at_0_5": [-0.005, -0.005, -0.005],
            "best_f0_5_threshold": [0.0, 0.0, 0.0],
        }
        r0, r1 = _make_dirs(root, arm1_kwargs={"deltas": deltas})
        a0, a1, errors = _load(r0, r1)
        assert errors == [], errors
        dec = cmp.evaluate_decision_rules(cmp.compute_paired_seed_deltas(a0, a1, SEEDS))
        assert dec["verdict"] == "PROMOTE_R4_1_CANDIDATE_PENDING_PAIRED_BOOTSTRAP", dec
        assert dec["paired_bootstrap_status"] == "pending"
        hold = cmp.evaluate_decision_rules(cmp.compute_paired_seed_deltas(a0, a1, SEEDS), paired_bootstrap_confirmed=False)
        assert hold["verdict"] == "HOLD_R4_1_PAIRED_BOOTSTRAP_NOT_CONFIRMED", hold
        assert hold["decision_stage"] == "level1_pass_level2_not_confirmed"
        promoted = cmp.evaluate_decision_rules(cmp.compute_paired_seed_deltas(a0, a1, SEEDS), paired_bootstrap_confirmed=True)
        assert promoted["verdict"] == "PROMOTE_R4_1_CANDIDATE", promoted
        assert promoted["decision_stage"] == "level1_and_level2"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        deltas = {
            "average_precision": [0.015, 0.015, 0.015],
            "best_f0_5": [0.010, 0.010, 0.010],
            "f0_5_at_0_5": [-0.006, -0.006, -0.006],
            "best_f0_5_threshold": [0.0, 0.0, 0.0],
        }
        r0, r1 = _make_dirs(root, arm1_kwargs={"deltas": deltas})
        a0, a1, errors = _load(r0, r1)
        assert errors == [], errors
        dec = cmp.evaluate_decision_rules(cmp.compute_paired_seed_deltas(a0, a1, SEEDS))
        assert dec["verdict"] == "INCONCLUSIVE_RUN_PAIRED_CHECK", dec
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        deltas = {
            "average_precision": [0.10, -0.001, -0.001],
            "best_f0_5": [0.0, 0.0, 0.0],
            "f0_5_at_0_5": [0.0, 0.0, 0.0],
            "best_f0_5_threshold": [0.0, 0.0, 0.0],
        }
        r0, r1 = _make_dirs(root, arm1_kwargs={"deltas": deltas})
        a0, a1, errors = _load(r0, r1)
        assert errors == [], errors
        dec = cmp.evaluate_decision_rules(cmp.compute_paired_seed_deltas(a0, a1, SEEDS))
        assert dec["verdict"] == "REJECT_R4_1_KEEP_R4_0", dec


def test_aggregator_failures_and_sensitivity() -> None:
    import aggregate_r4_results as agg0
    import aggregate_r4_1_results as agg1
    import r4_sensitivity_eval as sens

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = _make_dirs(root)
        mpath = r1 / "seed_13" / "r4_metrics.json"
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        metrics["split_report"]["train"]["points"] = 1
        mpath.write_text(json.dumps(metrics), encoding="utf-8")
        rc = agg1.main(["--root", str(r1), "--out-json", str(root / "a1.json"), "--out-md", str(root / "a1.md")])
        assert rc == 2 and not (root / "a1.json").exists()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, _ = _make_dirs(root)
        sens_dir = r0 / "sensitivity"
        sens_dir.mkdir(parents=True, exist_ok=True)
        (sens_dir / "sensitivity_summary.json").write_text("[]", encoding="utf-8")
        rc = agg0.main(["--root", str(r0), "--out-json", str(root / "a0.json"), "--out-md", str(root / "a0.md")])
        assert rc == 2 and not (root / "a0.json").exists()
        bad_nested = {
            "status": "SECONDARY_SENSITIVITY_DONE", "partition": "validation", "scroll": "PHerc1667",
            "pherc0139_evaluated": False, "selection_rule": "top_ink_on_256_tile_grid_v1",
            "tile_grid_vox": 256, "requested_tiles": 32, "runs": [],
            "per_patch": {"256": {"n_seeds": 3, "average_precision": {"mean": None, "std_sample": None},
                                 "best_f0_5": {"mean": 0.5, "std_sample": 0.01}, "seeds": []}},
        }
        (sens_dir / "sensitivity_summary.json").write_text(json.dumps(bad_nested), encoding="utf-8")
        rc = agg0.main(["--root", str(r0), "--out-json", str(root / "a0.json"), "--out-md", str(root / "a0.md")])
        assert rc == 0, rc
        assert "n/a" in (root / "a0.md").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        try:
            sens.main(["--root", str(root), "--tile-grid", "256", "--patch-sides", "128", "256", "--dry-run"])
            raise AssertionError("patch side < tile grid must fail")
        except SystemExit as exc:
            assert exc.code not in (0, None)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sens.main(["--root", str(root), "--tile-grid", "128", "--patch-sides", "128", "256", "512",
                            "--selection-rule", "stratified", "--dry-run"])
        assert rc == 0, rc
        payload = json.loads(buf.getvalue())
        assert payload["out_dir"].replace("\\", "/").endswith("sensitivity_stratified")
        assert payload["selection_rule"] == "stratified_ink_rate_on_128_tile_grid_v1"
        assert not Path(payload["out_dir"]).exists()


def test_wrapper_shell_guards() -> None:
    script = Path(__file__).resolve().parent / "wait_and_compare_r4_1_vs_r4_0.sh"
    bash_exe = shutil.which("bash") or "bash"

    def run_wrapper(args, env_overrides):
        env = dict(os.environ)
        env.update(env_overrides)
        return subprocess.run([bash_exe, str(script)] + args, cwd=str(script.parent), env=env,
                              capture_output=True, text=True, timeout=30, check=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r1 = root / "r4_1"
        r0 = root / "r4_0"
        out_dir = root / "out"
        r1.mkdir(parents=True, exist_ok=True)
        r0.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        env = {
            "WAIT_COMPARE_R4_1_ROOT": str(r1),
            "WAIT_COMPARE_R4_0_ROOT": str(r0),
            "WAIT_COMPARE_OUT_DIR": str(out_dir),
            "WAIT_COMPARE_JSON": str(out_dir / "summary.json"),
            "WAIT_COMPARE_MD": str(out_dir / "comparison.md"),
        }
        res = run_wrapper(["--interval=abc"], env)
        assert res.returncode == 64, (res.returncode, res.stdout, res.stderr)
        res = run_wrapper(["--interval=0"], env)
        assert res.returncode == 64, res.returncode
        (r1 / "pipeline_status.txt").write_text("RUNNING seed=13 attempt=1 fresh\r\n", encoding="utf-8")
        lock = out_dir / ".wait_compare_r4_1.lock"
        lock.mkdir()
        res = run_wrapper([], env)
        assert res.returncode == 3, (res.returncode, res.stderr)
        (lock / "pid").write_text("999999\n", encoding="utf-8")
        res = run_wrapper([], env)
        assert res.returncode == 2, (res.returncode, res.stderr)
        assert not lock.exists()
        (r1 / "pipeline_status.txt").write_text("PIPELINE_FAILED seed=13 2026-12-16T23:00:00Z\r\n", encoding="utf-8")
        res = run_wrapper(["--wait", "--interval=1"], env)
        assert res.returncode == 1, (res.returncode, res.stderr)
        (r1 / "pipeline_status.txt").write_text("PIPELINE_DONE 2026-12-16T23:00:00Z\r\n", encoding="utf-8")
        res = run_wrapper([], env)
        assert res.returncode == 2, (res.returncode, res.stdout, res.stderr)
        assert "R4_COMPARISON_BLOCKED" in (res.stdout + res.stderr), res.stdout
        log_text = (out_dir / "wait_and_compare.log").read_text(encoding="utf-8")
        assert "COMPARE_START" in log_text and "COMPARE_END" in log_text
        assert not lock.exists()


def main() -> int:
    tests = [
        ("promote_case", test_promote_case),
        ("inconclusive_case", test_inconclusive_case),
        ("reject_case", test_reject_case),
        ("fail_closed_mismatch", test_fail_closed_mismatch),
        ("training_seconds_from_jsonl", test_training_seconds_from_jsonl),
        ("dry_run_and_outputs", test_dry_run_and_outputs),
        ("fail_closed_validation_mutations", test_fail_closed_validation_mutations),
        ("aggregate_synthetic_fixtures", test_aggregate_synthetic_fixtures),
        ("sensitivity_selection_stratified", test_sensitivity_selection_stratified),
        ("resume_updates_last_wins", test_resume_updates_last_wins),
        ("preflight_own_process_filter", test_preflight_own_process_filter),
        ("fail_closed_null_and_nan", test_fail_closed_null_and_nan),
        ("contamination_parity_and_pipeline_status", test_contamination_parity_and_pipeline_status),
        ("decision_boundaries", test_decision_boundaries),
        ("aggregator_failures_and_sensitivity", test_aggregator_failures_and_sensitivity),
        ("wrapper_shell_guards", test_wrapper_shell_guards),
    ]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print("ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
