#!/usr/bin/env python3
"""Confidence scores and metrics for "should the model answer at all?".

Every score follows one convention: HIGHER = more confident the input is a
real, known sign the model will get right. A reject rule is then simply
"answer only if score >= threshold".

Scores from the class probabilities / logits:
  msp      - highest class probability (the usual baseline)
  margin   - gap between the top two probabilities
  entropy  - negative entropy (a flat, unsure distribution scores low)
  energy   - log-sum-exp of the logits (a standard OOD score)
  agreement- negative mutual information between ensemble members
             (members that disagree score low; needs 2+ models)

Scores from the model's internal 640-number clip summary ("embedding"):
  mahalanobis - negative distance to the nearest class centre, using a
                shared, shrinkage-regularised covariance fitted on TRAINING
                clips only
  knn         - negative cosine distance to the k-th nearest TRAINING clip
"""
from __future__ import annotations

import numpy as np

EPSILON = 1e-12


# --------------------------------------------------------------------------
# Scores from probabilities / logits
# --------------------------------------------------------------------------

def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=-1, keepdims=True)


def msp_score(probabilities: np.ndarray) -> np.ndarray:
    return probabilities.max(axis=1)


def margin_score(probabilities: np.ndarray) -> np.ndarray:
    top_two = np.sort(probabilities, axis=1)[:, -2:]
    return top_two[:, 1] - top_two[:, 0]


def entropy(probabilities: np.ndarray) -> np.ndarray:
    return -np.sum(probabilities * np.log(probabilities + EPSILON), axis=-1)


def entropy_score(probabilities: np.ndarray) -> np.ndarray:
    return -entropy(probabilities)


def energy_score(logits: np.ndarray) -> np.ndarray:
    peak = logits.max(axis=1)
    return peak + np.log(np.exp(logits - peak[:, None]).sum(axis=1))


def agreement_score(member_probabilities: np.ndarray) -> np.ndarray:
    """member_probabilities: (models, clips, classes). Negative mutual information."""
    if member_probabilities.ndim != 3 or len(member_probabilities) < 2:
        raise ValueError("agreement needs probabilities from at least two models")
    mean = member_probabilities.mean(axis=0)
    mutual_information = entropy(mean) - entropy(member_probabilities).mean(axis=0)
    return -mutual_information


# --------------------------------------------------------------------------
# Scores from embeddings (fitted on training clips only)
# --------------------------------------------------------------------------

class MahalanobisScorer:
    """Class centres + one shared covariance, fitted on training embeddings."""

    def __init__(self, train_embeddings: np.ndarray, train_labels: np.ndarray):
        from sklearn.covariance import LedoitWolf
        classes = np.unique(train_labels)
        self.centres = np.stack([train_embeddings[train_labels == c].mean(axis=0) for c in classes])
        centred = train_embeddings - self.centres[np.searchsorted(classes, train_labels)]
        # Ledoit-Wolf shrinkage: ~650 training clips for 640 dimensions makes a
        # plain covariance unstable, so it is shrunk towards a simple diagonal.
        self.precision = LedoitWolf().fit(centred).precision_

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        differences = embeddings[:, None, :] - self.centres[None, :, :]       # (clips, classes, dims)
        distances = np.einsum("ncd,de,nce->nc", differences, self.precision, differences)
        return -distances.min(axis=1)


class KnnScorer:
    """Cosine distance to the k-th nearest training clip."""

    def __init__(self, train_embeddings: np.ndarray, k: int = 10):
        if k < 1 or k > len(train_embeddings):
            raise ValueError(f"k must be between 1 and {len(train_embeddings)}")
        self.train = _normalise(train_embeddings)
        self.k = k

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        similarities = _normalise(embeddings) @ self.train.T
        kth_similarity = np.sort(similarities, axis=1)[:, -self.k]
        return -(1.0 - kth_similarity)


def _normalise(values: np.ndarray) -> np.ndarray:
    return values / (np.linalg.norm(values, axis=1, keepdims=True) + EPSILON)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def auroc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Chance that a random positive scores higher than a random negative.

    1.0 = perfect separation, 0.5 = no better than guessing. Ties count half.
    """
    positive_scores, negative_scores = np.asarray(positive_scores, float), np.asarray(negative_scores, float)
    if not len(positive_scores) or not len(negative_scores):
        raise ValueError("auroc needs at least one positive and one negative")
    values = np.concatenate([positive_scores, negative_scores])
    order = values.argsort(kind="mergesort")
    ranks = np.empty(len(values))
    sorted_values = values[order]
    # average ranks for ties
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    positive_rank_sum = ranks[:len(positive_scores)].sum()
    n_pos, n_neg = len(positive_scores), len(negative_scores)
    return float((positive_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fpr_at_tpr(positive_scores: np.ndarray, negative_scores: np.ndarray, tpr: float = 0.95) -> float:
    """Share of negatives still accepted when the threshold keeps `tpr` of positives."""
    threshold = np.quantile(np.asarray(positive_scores, float), 1 - tpr)
    return float(np.mean(np.asarray(negative_scores, float) >= threshold))


def risk_coverage(scores: np.ndarray, correct: np.ndarray) -> dict:
    """Selective prediction: answer the most confident clips first.

    Returns accuracy at several coverages and AURC (area under the
    risk-coverage curve; lower is better, i.e. errors are rejected first).
    """
    order = np.argsort(-np.asarray(scores, float), kind="mergesort")
    correct_sorted = np.asarray(correct, float)[order]
    answered = np.arange(1, len(order) + 1)
    accuracy_curve = np.cumsum(correct_sorted) / answered
    result = {"aurc": float(np.mean(1 - accuracy_curve))}
    for coverage in (1.0, 0.9, 0.8, 0.7, 0.5):
        count = max(1, int(round(coverage * len(order))))
        result[f"accuracy_at_{int(coverage * 100)}pct"] = float(accuracy_curve[count - 1])
    return result


def threshold_for_accuracy(scores: np.ndarray, correct: np.ndarray, target_accuracy: float) -> float:
    """Lowest threshold whose accepted clips reach `target_accuracy`.

    Picked on VALIDATION data only. Returns +inf if no threshold reaches it.
    """
    order = np.argsort(-np.asarray(scores, float), kind="mergesort")
    sorted_scores = np.asarray(scores, float)[order]
    accuracy_curve = np.cumsum(np.asarray(correct, float)[order]) / np.arange(1, len(order) + 1)
    reached = np.flatnonzero(accuracy_curve >= target_accuracy)
    # Keep the largest coverage that still reaches the target.
    return float(sorted_scores[reached[-1]]) if len(reached) else float("inf")
