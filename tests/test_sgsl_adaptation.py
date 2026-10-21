#!/usr/bin/env python3
"""Fast, dependency-light tests for the SgSL adaptation data contract."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from run_sgsl_experiments import EXPERIMENTS, VIEW_REGIMES, matrix_jobs
from sgsl_adaptation_common import ACTIVE_CROP_CONFIGURATION, DETERMINISTIC_CUDNN_ENABLED, EXPECTED_SIGNERS, HAND_MODEL, POSE_MODELS, classification_metrics, feature_configuration, landmark_cache_path, make_loso_splits, motion_interval, sha256_array, sha256_value, validate_processed_manifest


class SgSLContractTests(unittest.TestCase):
    def test_portable_landmark_path_is_relative_to_bundle(self):
        work = Path("portable_bundle")
        row = {"landmark_file_full": "landmarks/signer_01/apple/default/front.npz"}
        self.assertEqual(
            landmark_cache_path(row, work),
            work / "landmarks" / "signer_01" / "apple" / "default" / "front.npz",
        )

    def test_processed_manifest(self):
        rows, report = validate_processed_manifest()
        self.assertTrue(report["valid"])
        self.assertEqual(len(rows), 864)
        self.assertEqual(report["recordings"], 288)

    def test_loso_has_no_signer_leakage(self):
        source, _ = validate_processed_manifest()
        for row in source:
            row["class_index"] = "0"
            row["landmark_status"] = "ok"
        with tempfile.TemporaryDirectory() as temporary:
            splits = make_loso_splits(source, Path(temporary))
            for fold in range(1, 9):
                rows = [row for row in splits if row["fold"] == str(fold)]
                partitions = {part: {row["signer"] for row in rows if row["partition"] == part} for part in ("train", "validation", "test")}
                self.assertEqual(len(partitions["train"]), 6)
                self.assertEqual(len(partitions["validation"]), 1)
                self.assertEqual(len(partitions["test"]), 1)
                self.assertFalse(partitions["train"] & partitions["validation"])
                self.assertFalse(partitions["train"] & partitions["test"])

    def test_motion_fallback_and_interval(self):
        raw = np.zeros((20, 75, 4), dtype=np.float32)
        self.assertEqual(motion_interval(raw)[2], "insufficient_detection_fallback")
        raw[:, 11, 3] = 1; raw[:, 12, 3] = 1; raw[:, 33:, 3] = 1
        raw[8:13, 33:, 0] = np.linspace(0, 1, 5)[:, None]
        start, end, status = motion_interval(raw)
        self.assertEqual(status, "motion")
        self.assertLessEqual(start, 8)
        self.assertGreaterEqual(end, 12)

    def test_metrics_shape(self):
        scores = np.asarray([[.8, .2], [.1, .9], [.7, .3]], dtype=np.float32)
        result = classification_metrics(scores, np.asarray([0, 1, 1]), 2)
        self.assertEqual(result["total"], 3)
        self.assertAlmostEqual(result["top1"], 2 / 3)
        self.assertEqual(len(result["confusion_matrix"]), 2)

    def test_v2_feature_configuration_is_explicit_and_pinned(self):
        config = feature_configuration(1, "full")
        self.assertEqual(config["feature_version"], "sgsl_adaptation_v2_stride1_posefull_tasks_v1")
        self.assertEqual(config["frame_stride"], 1)
        self.assertEqual(config["pose_model_sha256"], POSE_MODELS["full"]["sha256"])
        self.assertEqual(config["hand_model_sha256"], HAND_MODEL["sha256"])
        with self.assertRaises(ValueError):
            feature_configuration(0, "full")

    def test_canonical_fingerprint_is_order_independent(self):
        self.assertEqual(sha256_value({"a": 1, "b": 2}), sha256_value({"b": 2, "a": 1}))
        self.assertNotEqual(sha256_value({"a": 1}), sha256_value({"a": 2}))

    def test_cuda_policy_uses_deterministic_aten_gru(self):
        self.assertFalse(DETERMINISTIC_CUDNN_ENABLED)

    def test_active_crop_configuration_and_array_hash(self):
        self.assertEqual(ACTIVE_CROP_CONFIGURATION, "inclusive_motion_interval_v1")
        value = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        self.assertEqual(sha256_array(value), sha256_array(value.copy()))
        self.assertNotEqual(sha256_array(value), sha256_array(value + 1))

    def test_full_runner_matrix_has_144_unique_jobs(self):
        args = SimpleNamespace(
            experiments=list(EXPERIMENTS),
            view_regimes=list(VIEW_REGIMES),
            folds=list(range(1, 9)),
            seeds=[7, 42, 1337],
        )
        jobs = matrix_jobs(args)
        keys = {(row["experiment"], row["view_regime"], row["fold"], row["seed"]) for row in jobs}
        self.assertEqual(len(jobs), 144)
        self.assertEqual(len(keys), 144)


if __name__ == "__main__":
    unittest.main(verbosity=2)
