#!/usr/bin/env python3
"""Tests for the pure helpers in analyze_runs.py (ensembling and error analysis)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from analyze_runs import average_probabilities, build_scores, confused_pairs, error_analysis, top1_accuracy  # noqa: E402

NAMES = ["a", "b", "c"]


def scored(method, fold, seed, probabilities, labels):
    return {"method": method, "fold": fold, "seed": seed, "test_signer": f"signer_{fold:02d}",
            "views": np.asarray(["front"] * len(labels)), "probabilities": np.asarray(probabilities, dtype=float),
            "labels": np.asarray(labels), "disagreements": 0}


class AnalyzeRunsTests(unittest.TestCase):
    def test_average_and_top1(self):
        first = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]])
        second = np.array([[0.1, 0.8, 0.1], [0.0, 0.9, 0.1]])
        averaged = average_probabilities([first, second])
        np.testing.assert_allclose(averaged, [[0.5, 0.45, 0.05], [0.1, 0.8, 0.1]])
        self.assertEqual(top1_accuracy(averaged, np.array([0, 1])), 1.0)
        with self.assertRaises(ValueError):
            average_probabilities([first, np.zeros((3, 3))])
        with self.assertRaises(ValueError):
            average_probabilities([])

    def test_confused_pairs_counts_only_mistakes(self):
        labels = np.array([0, 0, 0, 1, 1, 2])
        predictions = np.array([1, 1, 0, 1, 0, 2])
        pairs = confused_pairs(labels, predictions, NAMES)
        self.assertEqual(pairs[0], {"true": "a", "predicted": "b", "count": 2, "share_of_true_sign": 2 / 3})
        self.assertEqual(sum(pair["count"] for pair in pairs), 3)

    def test_ensemble_fixes_a_mistake_one_member_makes(self):
        # Member 1 is wrong on clip 2, member 2 is right and more confident.
        one = scored("m1", 1, 42, [[0.9, 0.1, 0.0], [0.6, 0.4, 0.0]], [0, 1])
        two = scored("m2", 1, 42, [[0.8, 0.2, 0.0], [0.1, 0.9, 0.0]], [0, 1])
        scores = build_scores([one, two], ["m1", "m2"], [["m1", "m2"]], 3)
        self.assertEqual(scores["m1"][0]["top1"], 0.5)
        self.assertEqual(scores["m1+m2 (1 seed)"][0]["top1"], 1.0)

    def test_seed_ensemble_only_when_several_seeds(self):
        runs = [scored("m1", 1, seed, [[0.6, 0.4, 0.0]], [0]) for seed in (7, 42)]
        self.assertIn("m1 (seed ensemble)", build_scores(runs, ["m1"], [], 3))
        self.assertNotIn("m1 (seed ensemble)", build_scores(runs[:1], ["m1"], [], 3))

    def test_ensemble_members_must_share_seeds_and_clips(self):
        one = scored("m1", 1, 7, [[0.9, 0.1, 0.0]], [0])
        two = scored("m2", 1, 42, [[0.9, 0.1, 0.0]], [0])
        with self.assertRaises(ValueError):
            build_scores([one, two], ["m1"], [["m1", "m2"]], 3)
        three = scored("m2", 1, 7, [[0.9, 0.1, 0.0]], [1])  # different test labels
        with self.assertRaises(ValueError):
            build_scores([one, three], ["m1"], [["m1", "m2"]], 3)

    def test_error_analysis_sorts_hardest_sign_first(self):
        run = scored("m1", 1, 42, [[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]], [0, 1, 2])
        errors = error_analysis([run], "m1", NAMES)
        self.assertEqual(errors["per_sign"][0]["sign"], "b")
        self.assertEqual(errors["mistakes"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
