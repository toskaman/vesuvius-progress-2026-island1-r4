#!/usr/bin/env python3
"""Synthetic regression tests for repro/eval_ensemble_validation.py (CPU, NumPy).

These tests do not use real scans/labels and are not evidence of model
performance. They protect documented CLI flags, frozen-path output guards,
the dedicated ensemble cache schema and basic metric helpers.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPRO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPRO))
import eval_ensemble_validation as ev  # noqa: E402


class EvalEnsembleValidationTests(unittest.TestCase):
    def test_documented_cli_flags_parse(self) -> None:
        parser = ev.build_parser()
        score_args = parser.parse_args(
            [
                "--score",
                "--device",
                "cuda",
                "--batch-size",
                "8",
                "--weights-dir",
                "weights",
                "--scores-dir",
                "scores",
                "--cache-dir",
                "cache",
            ]
        )
        self.assertTrue(score_args.score)
        self.assertEqual(score_args.weights_dir, Path("weights"))
        self.assertEqual(score_args.device, "cuda")
        self.assertEqual(score_args.batch_size, 8)
        analysis_args = parser.parse_args(
            ["--scores-dir", "scores", "--out-json", "ensemble.json"]
        )
        self.assertFalse(analysis_args.score)
        self.assertEqual(analysis_args.scores_dir, Path("scores"))
        self.assertEqual(analysis_args.out_json, Path("ensemble.json"))

    def test_output_path_guards_reject_frozen_roots(self) -> None:
        for bad in (
            "G:/Papyrus/data/cycle4/r4_0/seed_13/out.json",
            "G:/Papyrus/data/cycle4/r4_1/out.json",
            "G:/Papyrus/data/cycle4/other/out.json",
            "G:/Papyrus/data/cycle4/PHerC0139/out.json",
        ):
            with self.assertRaises(RuntimeError, msg=bad):
                ev._guard_isolated_dir(Path(bad), "--out-json")
        for good in (
            "G:/Papyrus/data/cycle4/ensemble_eval/out.json",
            str(Path(tempfile.gettempdir()) / "ensemble_out.json"),
        ):
            self.assertEqual(
                ev._guard_isolated_dir(Path(good), "--out-json"),
                Path(good).resolve(),
            )

    def test_cache_schema_is_distinct_and_strict(self) -> None:
        self.assertEqual(ev.CACHE_SCHEMA, "r4-ensemble-val-score-cache-v1")
        self.assertNotEqual(ev.CACHE_SCHEMA, "r4-val-score-cache-v1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed_13.npz"
            empty = np.zeros(0, dtype=np.uint8)
            meta = {
                "schema": "r4-val-score-cache-v1",
                "arm": "r4_0",
                "seed": 13,
            }
            np.savez_compressed(
                path,
                point_indices=empty,
                y_true=empty,
                scores=np.zeros(0, dtype=np.float32),
                voxel_zyx=np.zeros((0, 3), dtype=np.int64),
                meta_json=np.array(json.dumps(meta)),
            )
            with self.assertRaisesRegex(RuntimeError, "bad cache schema"):
                ev._load_cache(path, 13)
            meta["schema"] = ev.CACHE_SCHEMA
            meta["arm"] = "r4_1"
            np.savez_compressed(
                path,
                point_indices=empty,
                y_true=empty,
                scores=np.zeros(0, dtype=np.float32),
                voxel_zyx=np.zeros((0, 3), dtype=np.int64),
                meta_json=np.array(json.dumps(meta)),
            )
            with self.assertRaisesRegex(RuntimeError, "arm mismatch"):
                ev._load_cache(path, 13)

    def test_metric_helpers_on_synthetic_fixture(self) -> None:
        from r4_paired_block_bootstrap import _ap_and_best_f, f_beta_at_threshold

        y_true = np.array([1, 1, 0, 0], dtype=np.uint8)
        scores = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
        ap, best, threshold = _ap_and_best_f(y_true, scores)
        self.assertAlmostEqual(ap, 1.0)
        self.assertAlmostEqual(best, 1.0)
        self.assertAlmostEqual(threshold, 0.8)
        self.assertAlmostEqual(f_beta_at_threshold(y_true, scores, 0.5), 1.0)
        weak = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        ap_w, best_w, _ = _ap_and_best_f(y_true, weak)
        self.assertLess(ap_w, ap)
        self.assertLess(best_w, best)

    def test_replication_tolerances_and_weight_paths(self) -> None:
        self.assertEqual(
            sorted(ev.REPLICATION_TOLERANCES),
            ["average_precision", "best_f0_5", "best_f0_5_threshold", "f0_5_at_0_5"],
        )
        self.assertLessEqual(ev.REPLICATION_TOLERANCES["best_f0_5_threshold"], 2e-3)
        self.assertEqual(
            ev.weight_path(13, Path("X")),
            Path("X") / "r4_0_seed13_teacher.pt",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
