#!/usr/bin/env python3
"""Fast, dependency-light tests for the SgSL adaptation data contract."""
from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from run_sgsl_experiments import EXPERIMENTS, VIEW_REGIMES, matrix_jobs
from train_sgsl_adaptation import FINETUNE_VARIANTS, NEW_FINETUNE_VARIANTS, optimizer_parameter_groups, reset_classifier, resolve_finetune_variant, set_backbone_trainable
from sgsl_adaptation_common import ACTIVE_CROP_CONFIGURATION, DETERMINISTIC_CUDNN_ENABLED, EXPECTED_SIGNERS, HAND_MODEL, POSE_MODELS, classification_metrics, feature_configuration, landmark_cache_path, make_loso_splits, motion_interval, sha256_array, sha256_value, validate_processed_manifest


class SgSLContractTests(unittest.TestCase):
    def test_portable_landmark_path_is_relative_to_bundle(self):
        work = Path("portable_bundle")
        row = {"landmark_file_full": "landmarks/signer_01/apple/default/front.npz"}
        self.assertEqual(
            landmark_cache_path(row, work),
            work / "landmarks" / "signer_01" / "apple" / "default" / "front.npz",
        )

    @unittest.skipUnless((ROOT / "dataset" / "processed" / "manifest.csv").is_file(),
                         "Private processed manifest is not included in the code release")
    def test_processed_manifest(self):
        rows, report = validate_processed_manifest()
        self.assertTrue(report["valid"])
        self.assertEqual(len(rows), 864)
        self.assertEqual(report["recordings"], 288)

    def test_loso_has_no_signer_leakage(self):
        source = [
            {"sample_id": f"{signer}/apple/default/{view}", "signer": signer,
             "label": "apple", "variant": "default", "view": view,
             "class_index": "0", "landmark_status": "ok"}
            for signer in EXPECTED_SIGNERS
            for view in ("front", "left", "right")
        ]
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
                self.assertFalse(partitions["validation"] & partitions["test"])
                for signer in EXPECTED_SIGNERS:
                    signer_rows = [row for row in rows if row["signer"] == signer]
                    self.assertEqual({row["view"] for row in signer_rows}, {"front", "left", "right"})
                    self.assertEqual(len({row["partition"] for row in signer_rows}), 1)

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

    def test_finetune_variant_matrices_have_expected_jobs(self):
        for variant in NEW_FINETUNE_VARIANTS:
            args = SimpleNamespace(
                experiments=["finetune"],
                finetune_variants=[variant],
                view_regimes=list(VIEW_REGIMES),
                folds=list(range(1, 9)),
                seeds=[7, 42, 1337],
            )
            jobs = matrix_jobs(args)
            self.assertEqual(len(jobs), 48)
            self.assertEqual({job["finetune_variant"] for job in jobs}, {variant})
        args = SimpleNamespace(
            experiments=["finetune"],
            finetune_variants=list(NEW_FINETUNE_VARIANTS),
            view_regimes=list(VIEW_REGIMES),
            folds=list(range(1, 9)),
            seeds=[7, 42, 1337],
        )
        jobs = matrix_jobs(args)
        keys = {(row["finetune_variant"], row["view_regime"], row["fold"], row["seed"]) for row in jobs}
        self.assertEqual(len(jobs), 144)
        self.assertEqual(len(keys), 144)

    def test_classifier_reset_is_deterministic_and_scoped(self):
        import torch
        from train_sgsl_adaptation import BASELINE
        torch.manual_seed(9)
        model = BASELINE.PoseGRU(651, 35)
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}
        reset_classifier(model, 42)
        first = {key: value.detach().clone() for key, value in model.state_dict().items()}
        torch.manual_seed(9)
        repeat = BASELINE.PoseGRU(651, 35)
        reset_classifier(repeat, 42)
        for key in first:
            self.assertTrue(torch.equal(first[key], repeat.state_dict()[key]))
        for key in before:
            if key.startswith("head.2."):
                self.assertFalse(torch.equal(before[key], first[key]))
            else:
                self.assertTrue(torch.equal(before[key], first[key]))

    def test_variant_trainability_and_ft3_groups(self):
        import torch
        from train_sgsl_adaptation import BASELINE
        model = BASELINE.PoseGRU(651, 35)
        set_backbone_trainable(model, False)
        frozen = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}
        self.assertTrue(frozen)
        self.assertTrue(all(name.startswith(("embedding", "gru", "attention")) for name in frozen))
        self.assertTrue(all(parameter.requires_grad for name, parameter in model.named_parameters() if name.startswith("head.")))
        set_backbone_trainable(model, True)
        groups = optimizer_parameter_groups(model, "finetune", FINETUNE_VARIANTS["ft3_discriminative"], 7e-4)
        self.assertEqual([group["lr"] for group in groups], [1e-4, 7e-4])
        classifier_ids = {id(parameter) for parameter in model.head[2].parameters()}
        self.assertEqual({id(parameter) for parameter in groups[1]["params"]}, classifier_ids)
        self.assertEqual(sum(len(group["params"]) for group in groups), sum(1 for _ in model.parameters()))

    def test_selected_baseline_manifest_matches_ft2(self):
        manifest = json.loads((ROOT / "reports" / "sgsl_v2" / "selected_finetune_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["selected_variant"], "ft2_immediate")
        args = SimpleNamespace(
            finetune_variant=manifest["selected_variant"],
            freeze_epochs=None,
            backbone_learning_rate=None,
            classifier_learning_rate=None,
            finetune_learning_rate=None,
        )
        resolved = resolve_finetune_variant(args)
        recipe = manifest["recipe"]
        self.assertEqual(resolved.reset_classifier, recipe["classifier_reset"])
        self.assertEqual(resolved.freeze_epochs, recipe["freeze_epochs"])
        self.assertEqual(resolved.backbone_learning_rate, recipe["backbone_learning_rate"])
        self.assertEqual(resolved.classifier_learning_rate, recipe["classifier_learning_rate"])
        self.assertEqual(manifest["evaluation_matrix"]["jobs_per_variant"], 48)

    def test_compact_finetune_reports_are_complete(self):
        report_dir = ROOT / "reports" / "sgsl_v2"
        runs = json.loads((report_dir / "finetune_variant_runs.json").read_text(encoding="utf-8"))["rows"]
        summary = json.loads((report_dir / "finetune_variant_summary.json").read_text(encoding="utf-8"))["rows"]
        manifest = json.loads((report_dir / "selected_finetune_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(len(runs), 240)
        self.assertEqual(
            {row.get("finetune_variant") or row["experiment"] for row in runs},
            {"scratch", "ft0_current", "ft1_head_reset", "ft2_immediate", "ft3_discriminative"},
        )
        for method in ("scratch", "ft0_current", "ft1_head_reset", "ft2_immediate", "ft3_discriminative"):
            selected = [row for row in runs if (row.get("finetune_variant") or row["experiment"]) == method]
            self.assertEqual(len(selected), 48)
            self.assertEqual({row["view_regime"] for row in selected}, {"front", "all_views"})
        self.assertEqual(len(summary), 10)
        self.assertTrue(all({"top3_mean", "top3_std"} <= set(row) for row in summary))
        self.assertIn("finetune_variant_runs.json", manifest["result_files"])

    def test_variant_resolution_and_zero_freeze(self):
        args = SimpleNamespace(
            finetune_variant="ft2_immediate",
            freeze_epochs=None,
            backbone_learning_rate=None,
            classifier_learning_rate=None,
            finetune_learning_rate=None,
        )
        resolved = resolve_finetune_variant(args)
        self.assertEqual(resolved.freeze_epochs, 0)
        self.assertEqual(resolved.backbone_learning_rate, 2e-4)
        self.assertEqual(resolved.classifier_learning_rate, 2e-4)
        args.finetune_variant = "ft1_head_reset"
        resolved = resolve_finetune_variant(args)
        self.assertEqual(resolved.freeze_epochs, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
