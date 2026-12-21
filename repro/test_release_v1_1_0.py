#!/usr/bin/env python3
"""Stdlib-only regression tests for the v1.1.0 aggregate-only release package.

These tests read public aggregate JSON files and the manifest only; they use no
raw scans, labels, coordinates or per-point scores.
"""
from __future__ import annotations

import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class ReleaseV110Tests(unittest.TestCase):
    def test_manifest_lists_six_weights_and_staging_status(self) -> None:
        manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "PROGRESS_PRIZE_V1_1_0_STAGING_READY")
        self.assertEqual(manifest["public_release_tag"], "v1.1.0")
        self.assertEqual(manifest["weights_release_tag"], "v1.1.0")
        self.assertFalse(manifest["r4_1_promotion_claimed"])
        self.assertTrue(manifest["r4_2_released"])
        self.assertEqual(len(manifest["weights_released"]), 6)
        self.assertEqual(
            set(manifest["weights_released"]),
            {f"r4_{m}_seed{s}_teacher.pt" for m in ("0", "2") for s in (13, 27, 42)},
        )

    def test_r4_2_internal_success_and_recomputed_aggregates(self) -> None:
        r42 = load("r4_2_3seed_summary.json")
        r40 = load("r4_0_3seed_summary.json")
        self.assertEqual(r42["status"], "COMPLETE_3SEED")
        self.assertEqual(r42["pre_registered_success"]["verdict"], "SUCCESS_PRE_REGISTERED_CRITERIA_MET")
        self.assertTrue(all(r42["pre_registered_success"]["checks"].values()))
        ap_vals = []
        deltas = []
        for seed in ("13", "27", "42"):
            rec = r42["per_seed"][seed]
            self.assertEqual(rec["status"], "R4_2_VALIDATION_PASS")
            self.assertEqual(rec["validation"]["tiles_evaluated"], 1891)
            self.assertEqual(rec["validation"]["points_scored"], 158385)
            self.assertEqual(rec["training"]["updates"], 8000)
            ap = rec["metrics"]["average_precision"]
            ap_vals.append(ap)
            deltas.append(ap - r40["per_seed"][seed]["metrics"]["average_precision"])
            self.assertEqual(rec["exported_weight"]["filename"], f"r4_2_seed{seed}_teacher.pt")
            self.assertTrue(rec["exported_weight"]["source_state_dict_equal"])
        self.assertAlmostEqual(r42["aggregate"]["average_precision"]["mean"], statistics.mean(ap_vals), places=12)
        self.assertAlmostEqual(r42["aggregate"]["average_precision"]["std_sample"], statistics.stdev(ap_vals), places=12)
        self.assertAlmostEqual(r42["aggregate"]["delta_ap_vs_r4_0_same_seed"]["mean"], statistics.mean(deltas), places=12)
        self.assertGreaterEqual(statistics.mean(ap_vals), 0.5)
        self.assertGreaterEqual(statistics.mean(deltas), 0.02)

    def test_r4_1_is_partial_and_not_claimed(self) -> None:
        status = load("r4_1_status.json")
        partial = load("r4_1_partial_summary.json")
        self.assertEqual(status["status"], "PARTIAL_2_OF_3_NOT_CLAIMED")
        self.assertFalse(status["promotion_claimed"])
        self.assertFalse(status["weights_published"])
        self.assertEqual(status["seeds_not_launched"], [42])
        self.assertEqual(partial["status"], "PARTIAL_2_OF_3_NOT_CLAIMED")
        self.assertEqual(sorted(partial["per_seed"], key=int), ["13", "27"])
        self.assertTrue(any("2 of 3" in limit for limit in partial["limits"]))

    def test_pherc0841_decision_is_consistent_with_criteria(self) -> None:
        ext = load("external_eval_pherc0841.json")
        decision = ext["decision"]
        criteria = decision["criteria"]
        self.assertEqual(
            set(criteria),
            {
                "pooled_delta_ap_ci95_low_gt_0",
                "pooled_delta_auroc_ci95_low_gt_0",
                "pooled_delta_f0_5_at_0_5_point_ge_minus_0_02",
                "at_least_2_of_3_segments_positive_delta_ap",
                "at_least_950_finite_bootstrap_draws",
            },
        )
        expected = "SUPPORTED" if all(criteria.values()) else "NOT_ESTABLISHED"
        self.assertEqual(decision["status"], expected)
        self.assertEqual(decision["status"], "NOT_ESTABLISHED")
        self.assertFalse(criteria["pooled_delta_auroc_ci95_low_gt_0"])
        self.assertTrue(criteria["pooled_delta_ap_ci95_low_gt_0"])
        boot = ext["bootstrap"]["pooled"]["delta_by_target"]["candidate_r4_2_ensemble"]
        for metric in ("average_precision", "auroc", "f0_5_at_0_5", "ece_foreground"):
            self.assertGreaterEqual(boot[metric]["finite_draws"], 950)
            self.assertLessEqual(boot[metric]["ci95_low"], boot[metric]["observed_delta"])
            self.assertLessEqual(boot[metric]["observed_delta"], boot[metric]["ci95_high"])
        pooled = ext["metrics_pooled"]
        delta_ap = pooled["candidate_r4_2_ensemble"]["average_precision"] - pooled["baseline_r4_0_ensemble"]["average_precision"]
        self.assertAlmostEqual(boot["average_precision"]["observed_delta"], delta_ap, places=9)
        self.assertEqual(sorted(ext["metrics_by_segment"]), ["ag144", "ag174", "w00"])
        self.assertFalse(ext["governance"]["external_training_or_tuning"])
        self.assertFalse(ext["governance"]["per_point_scores_redistributed"])

    def test_weights_verification_covers_both_models(self) -> None:
        verification = load("weights_verification.json")
        self.assertEqual(verification["status"], "WEIGHTS_VERIFICATION_PASS")
        keys = {(r["model_version"], r["seed"]) for r in verification["seeds"]}
        self.assertEqual(keys, {(m, s) for m in ("r4.0", "r4.2") for s in (13, 27, 42)})
        for rec in verification["seeds"]:
            self.assertEqual(rec["status"], "PASS")
            self.assertTrue(rec["source_state_dict_equal"])
            self.assertEqual(rec["source_state_dict_tensors"], 319)
            self.assertEqual(rec["source_state_dict_max_abs_diff"], 0.0)
            self.assertTrue(rec["forward"]["all_finite"])
            side = 96 if rec["model_version"] == "r4.0" else 128
            self.assertEqual(rec["settings"]["view_side"], side)
            self.assertEqual(rec["forward"]["output_shape"], [1, 48, side // 4, side // 4, side // 4])
        self.assertTrue(verification["source_equivalence_checked_by_model"]["r4.0"])
        self.assertTrue(verification["source_equivalence_checked_by_model"]["r4.2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
