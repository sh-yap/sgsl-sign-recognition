#!/usr/bin/env python3
"""Tests for the side-view augmentations (camera rotation, hand dropout) and
the ft2_rotation_aug / ft2_hand_dropout variants.

Fast (no dataset or GPU needed). They check that the maths is correct, that
the augmentations only ever touch training data, and that FT0-FT3 are
unchanged.
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import train_sgsl_adaptation as training  # noqa: E402
from run_sgsl_experiments import select_baseline_rows  # noqa: E402
import view_augmentation  # noqa: E402
from view_augmentation import BASELINE, DROPOUT_EXTRA_SHARE, DROPOUT_STRETCH_FRAMES, HANDS, ViewAugmentedDataset, augmentation_enabled, drop_hand_stretches, rotation_enabled, validate_dropout_settings, validate_rotation_settings, yaw_rotate  # noqa: E402

FRAMES = 6


def synthetic_sequence() -> np.ndarray:
    """A simple, fully visible skeleton in the preprocessed (normalised) frame.

    Shoulders 1 unit apart at depth 0, a nose in front of the body, and each
    hand sitting exactly on its pose wrist. Hand depth uses MediaPipe's
    wrist-relative convention plus a constant offset, like real data.
    """
    sequence = np.zeros((FRAMES, BASELINE.NODES, 4), dtype=np.float32)
    sequence[:, :, 3] = 1.0
    sequence[:, 11, :3] = (0.5, 0.0, 0.0)    # left shoulder
    sequence[:, 12, :3] = (-0.5, 0.0, 0.0)   # right shoulder
    sequence[:, 0, :3] = (0.0, -0.8, -0.5)   # nose, in front of the shoulders
    sequence[:, 15, :3] = (0.4, 1.0, -0.6)   # left wrist (pose)
    sequence[:, 16, :3] = (-0.4, 1.0, -0.3)  # right wrist (pose)
    for start, pose_wrist in HANDS:
        hand_offset = -0.2  # wrist-relative depth convention offset
        for point in range(BASELINE.HAND):
            sequence[:, start + point, 0] = sequence[0, pose_wrist, 0] + 0.01 * point
            sequence[:, start + point, 1] = sequence[0, pose_wrist, 1] + 0.005 * point
            sequence[:, start + point, 2] = hand_offset - 0.002 * point
    return sequence


def shoulder_width(sequence: np.ndarray) -> np.ndarray:
    return np.linalg.norm(sequence[:, 11, :2] - sequence[:, 12, :2], axis=1)


class YawRotationTests(unittest.TestCase):
    def test_zero_angle_returns_an_exact_copy(self):
        base = synthetic_sequence()
        rotated = yaw_rotate(base, 0)
        np.testing.assert_array_equal(rotated, base)
        self.assertIsNot(rotated, base)

    def test_input_is_never_modified(self):
        base = synthetic_sequence()
        before = base.copy()
        yaw_rotate(base, 35)
        np.testing.assert_array_equal(base, before)

    def test_depth_moves_into_x_with_the_expected_amount(self):
        # Shoulders lie at depth 0, so their 2D width shrinks to cos(angle)
        # and is then re-scaled back to 1. A nose 0.5 in front of the body
        # should therefore move sideways by 0.5 * tan(angle).
        angle = 30.0
        rotated = yaw_rotate(synthetic_sequence(), angle)
        expected_x = -0.5 * math.tan(math.radians(angle))
        np.testing.assert_allclose(rotated[:, 0, 0], expected_x, atol=1e-5)
        np.testing.assert_allclose(rotated[:, 0, 1], -0.8 / math.cos(math.radians(angle)), atol=1e-5)

    def test_shoulder_width_is_renormalised_like_the_baseline(self):
        rotated = yaw_rotate(synthetic_sequence(), 50)
        np.testing.assert_allclose(shoulder_width(rotated), 1.0, atol=1e-5)

    def test_hands_stay_attached_to_the_body_wrists(self):
        # The key depth fix: hands are rotated at the BODY wrist depth, so the
        # hand wrist must land exactly where the pose wrist lands.
        rotated = yaw_rotate(synthetic_sequence(), 40)
        for start, pose_wrist in HANDS:
            np.testing.assert_allclose(rotated[:, start, 0], rotated[:, pose_wrist, 0], atol=1e-5)

    def test_rotating_back_restores_the_original(self):
        base = synthetic_sequence()
        restored = yaw_rotate(yaw_rotate(base, 30), -30)
        np.testing.assert_allclose(restored, base, atol=1e-4)

    def test_missing_points_and_confidence_are_unchanged(self):
        base = synthetic_sequence()
        base[2, 40] = 0          # one missing left-hand point
        base[3, 54:75] = 0       # whole right hand missing in one frame
        base[1, 0] = 0           # nose missing in one frame
        rotated = yaw_rotate(base, 25)
        np.testing.assert_array_equal(rotated[:, :, 3], base[:, :, 3])
        missing = base[:, :, 3] <= 0
        self.assertTrue(np.all(rotated[missing] == 0))

    def test_extreme_angle_stays_finite_and_bounded(self):
        rotated = yaw_rotate(synthetic_sequence(), 90)
        self.assertTrue(np.isfinite(rotated).all())
        self.assertLessEqual(float(np.abs(rotated[:, :, :3]).max()), 6.0)

    def test_clip_without_shoulders_does_not_crash(self):
        base = synthetic_sequence()
        base[:, 11] = 0
        base[:, 12] = 0
        rotated = yaw_rotate(base, 30)
        self.assertTrue(np.isfinite(rotated).all())

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            yaw_rotate(np.zeros((4, 75, 3), dtype=np.float32), 10)
        with self.assertRaises(ValueError):
            yaw_rotate(synthetic_sequence(), float("nan"))

    def test_settings_validation(self):
        validate_rotation_settings(45, 0.5)
        for degrees, probability in ((-1, 0.5), (91, 0.5), (45, -0.1), (45, 1.1), (float("inf"), 0.5)):
            with self.assertRaises(ValueError):
                validate_rotation_settings(degrees, probability)
        self.assertTrue(rotation_enabled(45, 0.5))
        self.assertFalse(rotation_enabled(0, 0.5))
        self.assertFalse(rotation_enabled(45, 0))


class RotationDatasetTests(unittest.TestCase):
    """Uses small temporary landmark files, like the real training data."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        self.rows = []
        for index in range(3):
            raw = np.zeros((40, BASELINE.NODES, 4), dtype=np.float32)
            raw[:, :, :2] = rng.uniform(0.3, 0.7, size=(40, BASELINE.NODES, 2))
            raw[:, :, 2] = rng.normal(0, 0.05, size=(40, BASELINE.NODES))
            raw[:, :, 3] = 1.0
            raw[:, BASELINE.POSE:, 2] -= raw[:, [BASELINE.POSE], 2]  # wrist-relative hand depth
            raw[:, BASELINE.POSE + BASELINE.HAND:, 2] -= raw[:, [BASELINE.POSE + BASELINE.HAND], 2]
            path = Path(self.temporary.name) / f"clip_{index}.npz"
            np.savez(path, landmarks=raw)
            self.rows.append({"landmark_file_bbox20": str(path), "landmark_file_full": str(path), "class_index": str(index)})

    def tearDown(self):
        self.temporary.cleanup()

    def test_probability_zero_matches_the_baseline_exactly(self):
        baseline = BASELINE.LandmarkDataset(self.rows, training.CONFIG, frames=64, augment=True)
        rotation = ViewAugmentedDataset(self.rows, training.CONFIG, frames=64, rotation_max_degrees=45, rotation_probability=0, dropout_probability=0)
        np.random.seed(7)
        expected = [baseline[i][0].numpy() for i in range(len(self.rows))]
        np.random.seed(7)
        actual = [rotation[i][0].numpy() for i in range(len(self.rows))]
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(left, right)

    def test_stored_data_is_never_changed_between_epochs(self):
        dataset = ViewAugmentedDataset(self.rows, training.CONFIG, frames=64, rotation_max_degrees=45, rotation_probability=1)
        snapshot = [(base.copy(), local.copy()) for base, local in dataset.values]
        np.random.seed(3)
        for _ in range(5):
            for index in range(len(dataset)):
                values, label = dataset[index]
                self.assertEqual(tuple(values.shape), (64, 651))
                self.assertTrue(np.isfinite(values.numpy()).all())
                self.assertEqual(label, index)
        for (base, local), (saved_base, saved_local) in zip(dataset.values, snapshot):
            np.testing.assert_array_equal(base, saved_base)
            np.testing.assert_array_equal(local, saved_local)

    def test_rotation_actually_changes_training_samples(self):
        baseline = BASELINE.LandmarkDataset(self.rows, training.CONFIG, frames=64, augment=True)
        rotation = ViewAugmentedDataset(self.rows, training.CONFIG, frames=64, rotation_max_degrees=45, rotation_probability=1)
        np.random.seed(11)
        plain = baseline[0][0].numpy()
        np.random.seed(11)
        rotated = rotation[0][0].numpy()
        self.assertFalse(np.allclose(plain, rotated))

    def test_rotation_is_reproducible_from_the_seed(self):
        dataset = ViewAugmentedDataset(self.rows, training.CONFIG, frames=64, rotation_max_degrees=45, rotation_probability=1)
        np.random.seed(5)
        first = dataset[1][0].numpy()
        np.random.seed(5)
        second = dataset[1][0].numpy()
        np.testing.assert_array_equal(first, second)

    def test_only_the_training_split_is_augmented(self):
        original = training.active_cache_rows
        training.active_cache_rows = lambda rows, work_dir: rows  # skip on-disk cache step
        try:
            for name in ("ft2_rotation_aug", "ft2_hand_dropout"):
                variant = training.FINETUNE_VARIANTS[name]
                train, validation, test, input_size = training.make_datasets(self.rows, self.rows, self.rows, Path("."), variant)
                self.assertIsInstance(train, ViewAugmentedDataset, name)
                self.assertEqual(train.rotation_probability, variant.rotation_probability)
                self.assertEqual(train.dropout_probability, variant.hand_dropout_probability)
                for split in (validation, test):
                    self.assertIs(type(split), BASELINE.LandmarkDataset)
                    self.assertFalse(split.augment)
                self.assertEqual(input_size, 651)

            # FT2 (and scratch, which passes no variant) keep the plain dataset.
            for variant in (training.FINETUNE_VARIANTS["ft2_immediate"], None):
                train, validation, test, _ = training.make_datasets(self.rows, self.rows, self.rows, Path("."), variant)
                self.assertIs(type(train), BASELINE.LandmarkDataset)
                self.assertTrue(train.augment)
        finally:
            training.active_cache_rows = original

    def test_hand_dropout_dataset_keeps_stored_data_and_is_reproducible(self):
        dataset = ViewAugmentedDataset(self.rows, training.CONFIG, frames=64, dropout_probability=1)
        snapshot = [(base.copy(), local.copy()) for base, local in dataset.values]
        np.random.seed(4)
        first = [dataset[i][0].numpy() for i in range(len(dataset))]
        np.random.seed(4)
        second = [dataset[i][0].numpy() for i in range(len(dataset))]
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
            self.assertTrue(np.isfinite(left).all())
        for (base, local), (saved_base, saved_local) in zip(dataset.values, snapshot):
            np.testing.assert_array_equal(base, saved_base)
            np.testing.assert_array_equal(local, saved_local)

    def test_disabled_dropout_does_not_change_rotation_behaviour(self):
        # Adding hand dropout must not change what ft2_rotation_aug does:
        # with dropout off, no extra random numbers are drawn.
        dataset = ViewAugmentedDataset(self.rows, training.CONFIG, frames=64, rotation_max_degrees=60, rotation_probability=1)
        np.random.seed(21)
        actual = dataset[0][0].numpy()
        np.random.seed(21)
        self.assertLess(np.random.random(), 1.0)      # the rotation coin flip
        angle = float(np.random.uniform(-60, 60))     # the rotation angle
        rotated = yaw_rotate(dataset.values[0][0], angle)
        original = dataset.values[0]
        dataset.values[0] = (rotated, BASELINE.hand_local(rotated))
        try:
            expected = BASELINE.LandmarkDataset.__getitem__(dataset, 0)[0].numpy()
        finally:
            dataset.values[0] = original
        np.testing.assert_array_equal(actual, expected)


class HandDropoutTests(unittest.TestCase):
    def test_input_is_never_modified(self):
        base = synthetic_sequence()
        before = base.copy()
        drop_hand_stretches(base, np.random.default_rng(0))
        np.testing.assert_array_equal(base, before)

    def test_only_one_hand_is_hidden_and_the_body_is_untouched(self):
        base = synthetic_sequence()
        for seed in range(50):
            out = drop_hand_stretches(base, np.random.default_rng(seed))
            np.testing.assert_array_equal(out[:, :BASELINE.POSE], base[:, :BASELINE.POSE])
            changed = [not np.array_equal(out[:, s:s + BASELINE.HAND], base[:, s:s + BASELINE.HAND]) for s, _ in HANDS]
            self.assertLessEqual(sum(changed), 1)

    def test_hidden_points_look_like_real_missing_points(self):
        # A hand MediaPipe did not find is all zeros (coordinates AND confidence),
        # and a hand is hidden as a whole, never point by point.
        base = synthetic_sequence()
        for seed in range(50):
            out = drop_hand_stretches(base, np.random.default_rng(seed))
            for start, _ in HANDS:
                hand = out[:, start:start + BASELINE.HAND]
                hidden_frames = hand[:, :, 3] <= 0
                self.assertTrue(np.all(hand[hidden_frames] == 0))
                self.assertTrue(np.all(hidden_frames.all(axis=1) == hidden_frames.any(axis=1)))

    def test_hidden_share_and_stretch_lengths_follow_the_settings(self):
        frames = 64
        base = np.repeat(synthetic_sequence()[:1], frames, axis=0)
        shortest, longest = DROPOUT_STRETCH_FRAMES
        low, high = DROPOUT_EXTRA_SHARE
        shares = []
        for seed in range(300):
            out = drop_hand_stretches(base, np.random.default_rng(seed))
            hidden = np.zeros(frames, dtype=bool)
            for start, _ in HANDS:
                hidden |= out[:, start, 3] <= 0
            shares.append(hidden.mean())
            # every hidden stretch is at least the shortest allowed length
            runs, length = [], 0
            for value in hidden:
                if value:
                    length += 1
                elif length:
                    runs.append(length)
                    length = 0
            if length:
                runs.append(length)
            self.assertTrue(all(run >= shortest for run in runs), runs)
        # Stretches can overlap or overshoot a little, so allow one stretch of slack.
        self.assertGreaterEqual(min(shares), low - 1e-9)
        self.assertLessEqual(max(shares), high + longest / frames)

    def test_hands_that_are_never_visible_are_left_alone(self):
        base = synthetic_sequence()
        base[:, BASELINE.POSE:] = 0
        np.testing.assert_array_equal(drop_hand_stretches(base, np.random.default_rng(0)), base)

    def test_short_clip_and_bad_input(self):
        short = synthetic_sequence()[:3]
        self.assertEqual(drop_hand_stretches(short, np.random.default_rng(0)).shape, short.shape)
        with self.assertRaises(ValueError):
            drop_hand_stretches(np.zeros((4, 75, 3), dtype=np.float32), np.random.default_rng(0))

    def test_settings_validation(self):
        validate_dropout_settings(0.5)
        for probability in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                validate_dropout_settings(probability)


class VariantRegistrationTests(unittest.TestCase):
    def resolve(self, name):
        args = SimpleNamespace(finetune_variant=name, freeze_epochs=None, backbone_learning_rate=None, classifier_learning_rate=None, finetune_learning_rate=None)
        return training.resolve_finetune_variant(args)

    def test_existing_variants_have_augmentation_switched_off(self):
        for name in ("ft0_current", "ft1_head_reset", "ft2_immediate", "ft3_discriminative"):
            variant = self.resolve(name)
            self.assertEqual(variant.rotation_max_degrees, 0.0)
            self.assertEqual(variant.rotation_probability, 0.0)
            self.assertEqual(variant.hand_dropout_probability, 0.0)
            self.assertFalse(augmentation_enabled(variant))

    def test_new_variants_are_ft2_plus_one_change_only(self):
        ft2 = self.resolve("ft2_immediate")
        expected = {
            "ft2_rotation_aug": {"rotation_max_degrees": 60.0, "rotation_probability": 0.5},
            "ft2_hand_dropout": {"hand_dropout_probability": 0.5},
        }
        for name, changes in expected.items():
            variant = self.resolve(name)
            self.assertTrue(augmentation_enabled(variant))
            for field in fields(ft2):
                if field.name == "name":
                    continue
                wanted = changes.get(field.name, getattr(ft2, field.name))
                self.assertEqual(getattr(variant, field.name), wanted, f"{name}.{field.name}")

    def test_default_runner_variants_are_unchanged(self):
        # Running the runner without --finetune-variants must not start new work.
        self.assertEqual(training.NEW_FINETUNE_VARIANTS, ("ft1_head_reset", "ft2_immediate", "ft3_discriminative"))

    def test_augmentation_settings_and_code_are_part_of_the_run_fingerprint(self):
        import torch
        identity = {"dataset_fingerprint": "d", "derived_manifest_sha256": "m", "loso_splits_sha256": "s", "feature_configuration": {}}

        def configuration(name):
            args = SimpleNamespace(experiment="finetune", finetune_variant=name, freeze_epochs=None, backbone_learning_rate=None,
                                   classifier_learning_rate=None, finetune_learning_rate=None, view_regime="all_views", fold=1,
                                   seed=42, epochs=120, patience=18, batch_size=24, learning_rate=7e-4)
            return training.make_run_configuration(args, identity, "cpu", None, torch)

        ft2, rotation, dropout = configuration("ft2_immediate"), configuration("ft2_rotation_aug"), configuration("ft2_hand_dropout")
        self.assertEqual((ft2["rotation_max_degrees"], ft2["rotation_probability"], ft2["hand_dropout_probability"]), (0.0, 0.0, 0.0))
        self.assertEqual((rotation["rotation_max_degrees"], rotation["rotation_probability"]), (60.0, 0.5))
        self.assertEqual(dropout["hand_dropout_probability"], 0.5)
        self.assertEqual(len({training.sha256_value(c) for c in (ft2, rotation, dropout)}), 3)
        # Editing the augmentation file (e.g. its DROPOUT_* settings) must invalidate saved runs.
        self.assertIn(Path(view_augmentation.__file__).name, ft2["code_sha256"])


class BaselineSelectionTests(unittest.TestCase):
    def row(self, experiment, variant, signer, top1):
        return {"experiment": experiment, "finetune_variant": variant, "view_regime": "all_views", "test_signer": signer, "top1": top1}

    def test_baselines_from_this_matrix_are_never_mixed_with_reference(self):
        current = [self.row("scratch", None, "signer_01", 0.6)]
        reference = [self.row("scratch", None, "signer_01", 0.9)]
        rows, source = select_baseline_rows(current, reference, "scratch", None, "all_views")
        self.assertEqual(source, "this_matrix")
        self.assertEqual([row["top1"] for row in rows], [0.6])

    def test_reference_is_used_only_when_baseline_was_not_rerun(self):
        current = [self.row("finetune", "ft2_rotation_aug", "signer_01", 0.6)]
        reference = [self.row("scratch", None, "signer_01", 0.9)]
        rows, source = select_baseline_rows(current, reference, "scratch", None, "all_views")
        self.assertEqual(source, "reference_results")
        self.assertEqual([row["top1"] for row in rows], [0.9])


if __name__ == "__main__":
    unittest.main(verbosity=2)
