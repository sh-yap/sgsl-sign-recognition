#!/usr/bin/env python3
"""Tests for the OOD / reject-option scores, metrics and data helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts" / "ood"))
from evaluate_ood import BASELINE, parse_system, passes_demo_gate  # noqa: E402
from ood_scores import (KnnScorer, MahalanobisScorer, agreement_score, auroc, energy_score, entropy_score,  # noqa: E402
                        fpr_at_tpr, margin_score, msp_score, risk_coverage, softmax, threshold_for_accuracy)


class ScoreTests(unittest.TestCase):
    def test_confident_beats_unsure_for_every_probability_score(self):
        probabilities = np.array([[0.9, 0.05, 0.05], [0.34, 0.33, 0.33]])
        for score in (msp_score, margin_score, entropy_score):
            values = score(probabilities)
            self.assertGreater(values[0], values[1], score.__name__)

    def test_energy_is_log_sum_exp(self):
        logits = np.array([[1.0, 2.0, 3.0]])
        self.assertAlmostEqual(energy_score(logits)[0], np.log(np.exp(logits).sum()))
        np.testing.assert_allclose(softmax(logits).sum(axis=1), 1.0)

    def test_agreement_is_highest_when_members_agree(self):
        agree = np.array([[[0.8, 0.2]], [[0.8, 0.2]]])
        disagree = np.array([[[0.9, 0.1]], [[0.1, 0.9]]])
        self.assertAlmostEqual(agreement_score(agree)[0], 0.0, places=9)
        self.assertLess(agreement_score(disagree)[0], agreement_score(agree)[0])
        with self.assertRaises(ValueError):
            agreement_score(agree[:1])

    def test_distance_scores_prefer_points_near_training_data(self):
        rng = np.random.default_rng(0)
        train = np.concatenate([rng.normal(0, 1, (200, 8)), rng.normal(6, 1, (200, 8))])
        labels = np.repeat([0, 1], 200)
        near, far = np.zeros((1, 8)), np.full((1, 8), 30.0)
        mahalanobis = MahalanobisScorer(train, labels)
        self.assertGreater(mahalanobis.score(near)[0], mahalanobis.score(far)[0])
        # kNN uses cosine distance: a point pointing the same way as the cluster
        # at +6 is near; one pointing the opposite way is far.
        knn = KnnScorer(train, k=5)
        self.assertGreater(knn.score(np.full((1, 8), 6.0))[0], knn.score(np.full((1, 8), -6.0))[0])
        with self.assertRaises(ValueError):
            KnnScorer(train, k=0)


class MetricTests(unittest.TestCase):
    def test_auroc_extremes_and_ties(self):
        self.assertEqual(auroc([2, 3], [0, 1]), 1.0)
        self.assertEqual(auroc([0, 1], [2, 3]), 0.0)
        self.assertEqual(auroc([1, 1], [1, 1]), 0.5)
        with self.assertRaises(ValueError):
            auroc([], [1])

    def test_auroc_matches_scikit_learn(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(1)
        positives, negatives = np.round(rng.normal(1, 1, 300), 1), np.round(rng.normal(0, 1, 200), 1)  # rounding creates ties
        expected = roc_auc_score(np.r_[np.ones(300), np.zeros(200)], np.r_[positives, negatives])
        self.assertAlmostEqual(auroc(positives, negatives), expected, places=10)

    def test_fpr_at_tpr(self):
        positives = np.arange(100, dtype=float)   # threshold keeps the top 95 -> >= 5
        negatives = np.array([0.0, 4.0, 5.0, 50.0])
        self.assertAlmostEqual(fpr_at_tpr(positives, negatives, 0.95), 0.5, places=2)

    def test_risk_coverage_rewards_good_ranking(self):
        correct = np.array([1, 1, 1, 0, 0], dtype=bool)
        good = risk_coverage(np.array([5, 4, 3, 2, 1.0]), correct)
        bad = risk_coverage(np.array([1, 2, 3, 4, 5.0]), correct)
        self.assertLess(good["aurc"], bad["aurc"])
        self.assertEqual(good["accuracy_at_100pct"], 0.6)
        self.assertEqual(good["accuracy_at_50pct"], 1.0)

    def test_threshold_for_accuracy(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        correct = np.array([1, 1, 0, 1, 0], dtype=bool)
        # Answering the top 4 gives 3/4 = 75%; the top 2 give 100%.
        self.assertEqual(threshold_for_accuracy(scores, correct, 0.75), 0.6)
        self.assertEqual(threshold_for_accuracy(scores, correct, 1.0), 0.8)
        self.assertEqual(threshold_for_accuracy(scores, np.zeros(5, bool), 0.5), float("inf"))


class DataHelperTests(unittest.TestCase):
    def test_demo_gate_matches_demo_rules(self):
        clip = np.zeros((20, BASELINE.NODES, 4), dtype=np.float32)
        clip[:, 11, 3] = clip[:, 12, 3] = 1.0
        self.assertFalse(passes_demo_gate(clip))   # no hand at all
        clip[:4, 40, 3] = 1.0                      # a hand in 20% of frames
        self.assertTrue(passes_demo_gate(clip))
        clip[:, 12, 3] = 0.4                       # right shoulder not confident
        self.assertFalse(passes_demo_gate(clip))

    def test_parse_system(self):
        self.assertEqual(parse_system("scratch+ft2_hand_dropout"), [("scratch", None), ("ft2_hand_dropout", None)])
        self.assertEqual(parse_system("ft2_hand_dropout@42"), [("ft2_hand_dropout", 42)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
