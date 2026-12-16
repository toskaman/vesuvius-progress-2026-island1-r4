#!/usr/bin/env python3
"""CPU-only tests for the level-2 paired spatial block bootstrap script."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import compare_r4_1_vs_r4_0 as compare
import r4_paired_block_bootstrap as pbb


def _synthetic_arrays(seed: int, *, better_r4_1: bool, n: int = 600) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.uint8)
    y[: n // 3] = 1
    rng.shuffle(y)
    # Three spatial blocks, each containing positives and negatives.
    voxel = np.zeros((n, 3), dtype=np.int64)
    block_ids = np.arange(n) % 3
    voxel[:, 0] = block_ids * 1043 + rng.integers(0, 1042, size=n)
    voxel[:, 1] = rng.integers(0, 1042, size=n)
    voxel[:, 2] = rng.integers(0, 1042, size=n)
    base = rng.normal(0.0, 1.0, size=n)
    noise0 = rng.normal(0.0, 0.4, size=n)
    noise1 = rng.normal(0.0, 0.4, size=n)
    s0 = 1.0 / (1.0 + np.exp(-(base + 1.8 * y + noise0)))
    s1 = 1.0 / (1.0 + np.exp(-(base + (2.8 if better_r4_1 else 0.8) * y + noise1)))
    rng2 = np.random.default_rng(seed + 1000)
    s0b = 1.0 / (1.0 + np.exp(-(rng2.normal(0, 1, n) + 1.8 * y + rng2.normal(0, 0.4, n))))
    s1b = 1.0 / (1.0 + np.exp(-(rng2.normal(0, 1, n) + (2.8 if better_r4_1 else 0.8) * y + rng2.normal(0, 0.4, n))))
    return {
        "r4_0_13": {"point_indices": np.arange(n, dtype=np.int64), "y_true": y.copy(), "scores": s0.astype(np.float32), "voxel_zyx": voxel.copy()},
        "r4_1_13": {"point_indices": np.arange(n, dtype=np.int64), "y_true": y.copy(), "scores": s1.astype(np.float32), "voxel_zyx": voxel.copy()},
        "r4_0_27": {"point_indices": np.arange(n, dtype=np.int64), "y_true": y.copy(), "scores": s0b.astype(np.float32), "voxel_zyx": voxel.copy()},
        "r4_1_27": {"point_indices": np.arange(n, dtype=np.int64), "y_true": y.copy(), "scores": s1b.astype(np.float32), "voxel_zyx": voxel.copy()},
    }


def _cache_tree(arrays_by_key: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, dict[int, dict]], tuple[int, ...]]:
    caches: dict[str, dict[int, dict]] = {"r4_0": {}, "r4_1": {}}
    for arm in ("r4_0", "r4_1"):
        for seed in (13, 27):
            src = arrays_by_key[f"{arm}_{seed}"]
            caches[arm][seed] = {"arrays": {k: v.copy() for k, v in src.items()}}
    return caches, (13, 27)


def _build_full_fixture(root: Path, *, n_blocks: int = 229, n: int = pbb.EXPECTED_POINTS) -> None:
    rng = np.random.default_rng(20261216)
    y = np.zeros(n, dtype=np.uint8)
    offsets = np.r_[0, np.cumsum(np.full(n_blocks, n // n_blocks + 1))]  # >= n, slice later
    # Distribute exactly EXPECTED_POSITIVE positives across all blocks.
    base_pos = pbb.EXPECTED_POSITIVE // n_blocks
    extra = pbb.EXPECTED_POSITIVE - base_pos * n_blocks
    block_size = np.full(n_blocks, n // n_blocks, dtype=np.int64)
    block_size[: n - int(block_size.sum())] += 1
    block_of = np.repeat(np.arange(n_blocks), block_size)
    pos_per_block = np.full(n_blocks, base_pos, dtype=np.int64)
    pos_per_block[:extra] += 1
    starts = np.r_[0, np.cumsum(block_size)]
    for b in range(n_blocks):
        lo, hi = int(starts[b]), int(starts[b + 1])
        chosen = rng.choice(hi - lo, size=int(pos_per_block[b]), replace=False)
        y[lo + chosen] = 1
    assert int(y.sum()) == pbb.EXPECTED_POSITIVE and len(y) == pbb.EXPECTED_POINTS
    voxel = np.empty((n, 3), dtype=np.int64)
    voxel[:, 0] = block_of * 1043 + rng.integers(0, 1042, size=n)
    voxel[:, 1] = rng.integers(0, 1042, size=n)
    voxel[:, 2] = rng.integers(0, 1042, size=n)
    for arm in ("r4_0", "r4_1"):
        arm_root = root / arm
        arm_root.mkdir(parents=True, exist_ok=True)
        (arm_root / "pipeline_status.txt").write_text("PIPELINE_DONE\n", encoding="utf-8")
        (arm_root / "val_scores").mkdir(parents=True, exist_ok=True)
        for seed in pbb.DEFAULT_SEEDS:
            run_dir = arm_root / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            base = rng.normal(0.0, 1.0, size=n)
            strength = 2.0 if arm == "r4_1" else 1.8
            scores = (1.0 / (1.0 + np.exp(-(base + strength * y + rng.normal(0, 0.5, size=n))))).astype(np.float32)
            metrics = {
                "average_precision": float(pbb.average_precision(y, scores.astype(np.float64))),
                "best_f0_5": float(pbb.best_f_beta(y, scores.astype(np.float64))[0]),
                "f0_5_at_0_5": float(pbb.f_beta_at_threshold(y, scores.astype(np.float64), 0.5)),
            }
            val_path = run_dir / "validation_eval.json"
            val_path.write_text(
                json.dumps({"status": "EVAL_PASS", "partition": "validation", "scroll": "PHerc1667", "metrics": metrics}),
                encoding="utf-8",
            )
            ckpt_path = run_dir / "checkpoint-2000.pt"
            ckpt_path.write_bytes(f"synthetic checkpoint {arm} {seed}".encode("utf-8"))
            meta = {
                "schema": "r4-val-score-cache-v1", "arm": arm, "seed": seed,
                "partition": "validation", "scroll": "PHerc1667",
                "pherc0139_evaluated": False, "holdout_evaluated": False,
                "validation_sha256": pbb.sha256_file(val_path),
                "checkpoint_sha256": pbb.sha256_file(ckpt_path),
            }
            with (arm_root / "val_scores" / f"seed_{seed}.npz").open("wb") as handle:
                np.savez_compressed(
                    handle, point_indices=np.arange(n, dtype=np.int64), y_true=y,
                    scores=scores, voxel_zyx=voxel, meta_json=np.array(json.dumps(meta)),
                )


def test_metric_equivalence() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=200).astype(np.uint8)
    s = np.round(rng.random(200), 2)  # includes ties
    ap, best, thr = pbb._ap_and_best_f(y, s)
    assert abs(ap - pbb.average_precision(y, s)) < 1e-12
    b2, t2 = pbb.best_f_beta(y, s)
    assert abs(best - b2) < 1e-12 and abs(thr - t2) < 1e-12
    assert pbb.average_precision(np.array([1, 0], dtype=np.uint8), np.array([0.9, 0.1])) == 1.0
    assert pbb.f_beta_at_threshold(np.array([1, 0], dtype=np.uint8), np.array([0.9, 0.1]), 0.5) == 1.0


def test_paired_confirmed_and_swapped() -> None:
    arrays = _synthetic_arrays(11, better_r4_1=True)
    caches, seeds = _cache_tree(arrays)
    res = pbb.paired_block_bootstrap(caches, seeds=seeds, draws=20, bootstrap_seed=13,
                                     expected_points=600, expected_blocks=None)
    assert res["status"] == "PAIRED_BOOTSTRAP_DONE"
    assert res["config"]["all_finite_draws"] is True
    assert res["verdict"] == "PAIRED_BOOTSTRAP_CONFIRMED" and res["paired_bootstrap_confirmed"] is True
    assert res["decision_rule"]["per_seed_ap_ci95_low_positive_count"] == 2
    ens = res["paired"]["ensemble"]["bootstrap_delta"]["average_precision"]
    assert ens["finite_draws"] == 20 and ens["ci95_low"] > 0.0
    assert res["pherc0139_evaluated"] is False and res["holdout_evaluated"] is False
    md = pbb.render_md(res)
    assert "PAIRED_BOOTSTRAP_CONFIRMED" in md and "PHerc0139" in md
    arrays_bad = _synthetic_arrays(12, better_r4_1=False)
    caches_bad, seeds = _cache_tree(arrays_bad)
    res_bad = pbb.paired_block_bootstrap(caches_bad, seeds=seeds, draws=20, bootstrap_seed=13,
                                         expected_points=600, expected_blocks=None)
    assert res_bad["paired_bootstrap_confirmed"] is False
    assert res_bad["verdict"] == "PAIRED_BOOTSTRAP_NOT_CONFIRMED"


def test_alignment_and_malformed_rejections() -> None:
    arrays = _synthetic_arrays(13, better_r4_1=True)
    caches, seeds = _cache_tree(arrays)
    caches["r4_1"][27]["arrays"]["voxel_zyx"][0, 0] += 1
    try:
        pbb.paired_block_bootstrap(caches, seeds=seeds, draws=5, expected_points=600, expected_blocks=None)
        raise AssertionError("expected alignment error")
    except ValueError as exc:
        assert "alignment mismatch" in str(exc)
    arrays = _synthetic_arrays(14, better_r4_1=True)
    caches, seeds = _cache_tree(arrays)
    caches["r4_0"][13]["arrays"]["scores"][3] = np.nan
    try:
        pbb.paired_block_bootstrap(caches, seeds=seeds, draws=5, expected_points=600, expected_blocks=None)
        raise AssertionError("expected non-finite error")
    except ValueError as exc:
        assert "non-finite" in str(exc)
    arrays = _synthetic_arrays(15, better_r4_1=True)
    caches, seeds = _cache_tree(arrays)
    caches["r4_0"][13]["arrays"]["point_indices"][0] = 5
    try:
        pbb.paired_block_bootstrap(caches, seeds=seeds, draws=5, expected_points=600, expected_blocks=None)
        raise AssertionError("expected point_indices error")
    except ValueError as exc:
        assert "point_indices" in str(exc)
    # n_blocks mismatch must fail closed when expected_blocks is enforced.
    arrays = _synthetic_arrays(16, better_r4_1=True)
    caches, seeds = _cache_tree(arrays)
    try:
        pbb.paired_block_bootstrap(caches, seeds=seeds, draws=5, expected_points=600, expected_blocks=229)
        raise AssertionError("expected n_blocks error")
    except ValueError as exc:
        assert "n_blocks" in str(exc)


def test_cache_meta_roundtrip_and_meta_errors() -> None:
    arrays = _synthetic_arrays(17, better_r4_1=True)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "seed_13.npz"
        meta = {"schema": "r4-val-score-cache-v1", "arm": "r4_0", "seed": 13, "partition": "validation",
                "scroll": "PHerc1667", "pherc0139_evaluated": False, "holdout_evaluated": False}
        arr = arrays["r4_0_13"]
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arr, meta_json=np.array(json.dumps(meta)))
        entry, errs = pbb.load_cache(path, arm="r4_0", seed=13, expected_points=600, require_meta=True)
        assert entry is not None and not errs
        meta_bad = dict(meta, pherc0139_evaluated=True)
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arr, meta_json=np.array(json.dumps(meta_bad)))
        entry, errs = pbb.load_cache(path, arm="r4_0", seed=13, expected_points=600, require_meta=True)
        assert entry is None and any("PHerc0139" in e for e in errs)
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arr)
        entry, errs = pbb.load_cache(path, arm="r4_0", seed=13, expected_points=600, require_meta=True)
        assert entry is None and any("missing meta_json" in e for e in errs)


def test_paired_json_contract_in_compare() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "paired.json"
        valid = {
            "schema": "r4-paired-block-bootstrap-v1", "status": "PAIRED_BOOTSTRAP_DONE",
            "verdict": "PAIRED_BOOTSTRAP_CONFIRMED", "paired_bootstrap_confirmed": True,
            "config": {"seeds": [13, 27, 42], "draws": 1000, "bootstrap_seed": 13, "block_side_vox": 1043,
                       "n_blocks": 229, "points": 158385, "positive_points": 63249, "negative_points": 95136,
                       "partition": "validation", "scroll": "PHerc1667", "all_finite_draws": True},
            "decision_rule": {"ensemble_ap_ci95_low": 0.01, "per_seed_ap_ci95_low_positive_count": 2,
                              "all_finite_draws": True},
            "observed": {"per_seed": {
                arm: {str(seed): {"average_precision": 0.5, "best_f0_5": 0.5, "f0_5_at_0_5": 0.5}
                      for seed in (13, 27, 42)} for arm in ("r4_0", "r4_1")}},
            "validation_sha256": {arm: {str(seed): ("a" if arm == "r4_0" else "b") * 64
                                         for seed in (13, 27, 42)} for arm in ("r4_0", "r4_1")},
            "inputs": {"r4_0_root": "G:/Papyrus/data/cycle4/r4_0", "r4_1_root": "G:/Papyrus/data/cycle4/r4_1"},
            "pherc0139_evaluated": False, "holdout_evaluated": False, "paris4_included": False,
            "torch_imported": False,
        }
        path.write_text(json.dumps(valid), encoding="utf-8")
        meta, errs = compare.load_paired_bootstrap(path)
        assert meta is not None and not errs and meta["paired_bootstrap_confirmed"] is True
        for mutation, needle in [
            (lambda d: d.update({"pherc0139_evaluated": True}), "pherc0139_evaluated"),
            (lambda d: d.update({"holdout_evaluated": True}), "holdout_evaluated"),
            (lambda d: d["config"].update({"n_blocks": 1}), "n_blocks"),
            (lambda d: d["config"].update({"seeds": [1, 2, 3]}), "seeds"),
            (lambda d: d.update({"verdict": "PAIRED_BOOTSTRAP_NOT_CONFIRMED"}), "verdict"),
            (lambda d: d["decision_rule"].update({"all_finite_draws": False}), "non-finite"),
            (lambda d: d["decision_rule"].update({"ensemble_ap_ci95_low": None}), "bounds invalid"),
            (lambda d: d["decision_rule"].update({"ensemble_ap_ci95_low": True}), "bounds invalid"),
            (lambda d: d["decision_rule"].update({"per_seed_ap_ci95_low_positive_count": True}), "positive seed count"),
            (lambda d: d.pop("validation_sha256"), "validation_sha256"),
            (lambda d: d.pop("observed"), "observed"),
            (lambda d: d.pop("inputs"), "inputs"),
        ]:
            bad = json.loads(json.dumps(valid))
            mutation(bad)
            path.write_text(json.dumps(bad), encoding="utf-8")
            meta, errs = compare.load_paired_bootstrap(path)
            assert meta is None and any(needle in e for e in errs), (needle, errs)
        meta, errs = compare.load_paired_bootstrap(Path(td) / "missing.json")
        assert meta is None and any("missing" in e for e in errs)


def test_paired_link_against_loaded_arms() -> None:
    valid = {
        "inputs": {"r4_0_root": "G:/Papyrus/data/cycle4/r4_0", "r4_1_root": "G:/Papyrus/data/cycle4/r4_1"},
        "observed_per_seed": {
            arm: {str(seed): {"average_precision": 0.5, "best_f0_5": 0.6, "f0_5_at_0_5": 0.4}
                  for seed in (13, 27, 42)} for arm in ("r4_0", "r4_1")},
        "validation_sha256": {
            arm: {str(seed): ("a" if arm == "r4_0" else "b") * 64 for seed in (13, 27, 42)}
            for arm in ("r4_0", "r4_1")},
    }
    def arm(root: str, letter: str) -> dict:
        return {"root": root, "per_seed": {
            str(seed): {"average_precision": 0.5, "best_f0_5": 0.6, "f0_5_at_0_5": 0.4,
                        "validation_sha256": letter * 64} for seed in (13, 27, 42)}}
    a0 = arm("G:/Papyrus/data/cycle4/r4_0", "a")
    a1 = arm("G:/Papyrus/data/cycle4/r4_1", "b")
    assert compare.verify_paired_bootstrap_link(valid, a0, a1, (13, 27, 42)) == []
    bad = json.loads(json.dumps(valid)); bad["observed_per_seed"]["r4_1"]["27"]["average_precision"] = 0.9
    errs = compare.verify_paired_bootstrap_link(bad, a0, a1, (13, 27, 42))
    assert any("observed" in e and "r4_1" in e for e in errs), errs
    bad = json.loads(json.dumps(valid)); bad["validation_sha256"]["r4_0"]["13"] = "c" * 64
    errs = compare.verify_paired_bootstrap_link(bad, a0, a1, (13, 27, 42))
    assert any("validation_sha256 mismatch" in e for e in errs), errs
    bad = json.loads(json.dumps(valid)); bad["inputs"]["r4_1_root"] = "G:/elsewhere"
    errs = compare.verify_paired_bootstrap_link(bad, a0, a1, (13, 27, 42))
    assert any("inputs.r4_1_root" in e for e in errs), errs


def test_render_md_none_values() -> None:
    arrays = _synthetic_arrays(18, better_r4_1=True)
    caches, seeds = _cache_tree(arrays)
    res = pbb.paired_block_bootstrap(caches, seeds=seeds, draws=5, bootstrap_seed=13,
                                     expected_points=600, expected_blocks=None)
    res["paired"]["ensemble"]["bootstrap_delta"]["average_precision"]["mean"] = None
    res["paired"]["ensemble"]["bootstrap_delta"]["average_precision"]["ci95_low"] = None
    res["paired"]["ensemble"]["observed_delta"]["best_f0_5"] = None
    md = pbb.render_md(res)
    assert "n/a" in md


def test_score_exits_zero_and_guards() -> None:
    import types
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r0, r1 = root / "r4_0", root / "r4_1"
        for r in (r0, r1):
            r.mkdir()
            (r / "pipeline_status.txt").write_text("PIPELINE_DONE\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc0 = pbb.main(["--r4-0-root", str(r0), "--r4-1-root", str(r1), "--draws", "0"])
        assert rc0 == 2 and "draws" in out.getvalue()
        orig_scorer = pbb.score_validation_cache
        orig_check = pbb.check_no_active_training
        try:
            pbb.check_no_active_training = lambda: (False, ["fake active training"])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc_busy = pbb.main(["--r4-0-root", str(r0), "--r4-1-root", str(r1), "--score"])
            assert rc_busy == 2 and "active training/pipeline process detected" in out.getvalue()
        finally:
            pbb.check_no_active_training = orig_check
        called = []
        def fake_scorer(**kwargs):
            called.append((kwargs["arm"], kwargs["seed"]))
            assert kwargs["cache_dir"].name == "cache_val"
            sys.modules["torch"] = types.ModuleType("torch")
            return {"arm": kwargs["arm"], "seed": kwargs["seed"], "fake": True}
        try:
            pbb.score_validation_cache = fake_scorer
            pbb.check_no_active_training = lambda: (True, [])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = pbb.main(["--r4-0-root", str(r0), "--r4-1-root", str(r1), "--score"])
            assert rc == 0, out.getvalue()
            assert "PAIRED_BOOTSTRAP_SCORES_DONE" in out.getvalue()
            assert len(called) == 6
        finally:
            pbb.score_validation_cache = orig_scorer
            pbb.check_no_active_training = orig_check
            sys.modules.pop("torch", None)


def test_cli_fail_closed_without_done_or_caches() -> None:
    with tempfile.TemporaryDirectory() as td:
        root0, root1 = Path(td) / "r4_0", Path(td) / "r4_1"
        root0.mkdir(); root1.mkdir()
        (root0 / "pipeline_status.txt").write_text("PIPELINE_DONE\n", encoding="utf-8")
        (root1 / "pipeline_status.txt").write_text("RUNNING seed=13 attempt=1 fresh\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = pbb.main(["--r4-0-root", str(root0), "--r4-1-root", str(root1), "--dry-run"])
            rc_score = pbb.main(["--r4-0-root", str(root0), "--r4-1-root", str(root1), "--score", "--dry-run"])
        assert rc == 2 and "PAIRED_BOOTSTRAP_BLOCKED" in out.getvalue()
        assert rc_score == 2 and "scoring refused" in out.getvalue()
        assert "torch" not in sys.modules


def test_full_protocol_cli_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _build_full_fixture(root)
        out_json, out_md = root / "out.json", root / "out.md"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = pbb.main([
                "--r4-0-root", str(root / "r4_0"), "--r4-1-root", str(root / "r4_1"),
                "--out-json", str(out_json), "--out-md", str(out_md), "--draws", "3",
            ])
        assert rc == 0, out.getvalue()
        result = json.loads(out_json.read_text(encoding="utf-8"))
        assert result["status"] == "PAIRED_BOOTSTRAP_DONE"
        assert result["config"]["points"] == 158385
        assert result["config"]["positive_points"] == 63249
        assert result["config"]["n_blocks"] == 229
        assert result["config"]["draws"] == 3
        assert result["torch_imported"] is False
        assert result["pherc0139_evaluated"] is False and result["holdout_evaluated"] is False
        assert len(result["paired"]["per_seed"]) == 3
        assert "PAIRED_BOOTSTRAP" in out_md.read_text(encoding="utf-8")
        assert "PHerc0139" in out_md.read_text(encoding="utf-8")
        # Cache tampering after validation_eval cross-check must be rejected.
        cache_path = root / "r4_1" / "val_scores" / "seed_13.npz"
        with np.load(cache_path, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k]) for k in data.files}
        arrays["scores"] = np.zeros_like(arrays["scores"])
        with cache_path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_bad = pbb.main([
                "--r4-0-root", str(root / "r4_0"), "--r4-1-root", str(root / "r4_1"),
                "--out-json", str(root / "bad.json"), "--out-md", str(root / "bad.md"), "--draws", "3",
            ])
        assert rc_bad == 2 and "validation_eval" in out.getvalue()


def test_scores_root_keeps_frozen_roots_untouched() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _build_full_fixture(root)
        external = root / "external_scores"
        for arm in ("r4_0", "r4_1"):
            shutil.move(str(root / arm / "val_scores"), str(external / arm))
            assert not (root / arm / "val_scores").exists()
        out_json, out_md = root / "out.json", root / "out.md"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = pbb.main([
                "--r4-0-root", str(root / "r4_0"), "--r4-1-root", str(root / "r4_1"),
                "--scores-root", str(external),
                "--out-json", str(out_json), "--out-md", str(out_md), "--draws", "3",
            ])
        assert rc == 0, out.getvalue()
        result = json.loads(out_json.read_text(encoding="utf-8"))
        assert result["status"] == "PAIRED_BOOTSTRAP_DONE"
        assert result["inputs"]["scores_root"] == str(external.resolve())
        assert not (root / "r4_0" / "val_scores").exists()
        assert not (root / "r4_1" / "val_scores").exists()
        # Score mode writes caches under --scores-root, not under the frozen roots.
        dry = io.StringIO()
        with contextlib.redirect_stdout(dry):
            rc_dry = pbb.main([
                "--r4-0-root", str(root / "r4_0"), "--r4-1-root", str(root / "r4_1"),
                "--scores-root", str(external), "--score", "--dry-run",
            ])
        assert rc_dry == 0, dry.getvalue()
        dry_obj = json.loads(dry.getvalue())
        assert dry_obj["scores_root"] == str(external.resolve())
        assert not (root / "r4_0" / "val_scores").exists()
        assert not (root / "r4_1" / "val_scores").exists()


def main() -> int:
    tests = [
        test_metric_equivalence,
        test_paired_confirmed_and_swapped,
        test_alignment_and_malformed_rejections,
        test_cache_meta_roundtrip_and_meta_errors,
        test_paired_json_contract_in_compare,
        test_paired_link_against_loaded_arms,
        test_render_md_none_values,
        test_score_exits_zero_and_guards,
        test_cli_fail_closed_without_done_or_caches,
        test_full_protocol_cli_end_to_end,
        test_scores_root_keeps_frozen_roots_untouched,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print("ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
