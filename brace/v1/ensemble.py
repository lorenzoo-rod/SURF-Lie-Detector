"""Reliability-weighted ensemble combination and threshold calibration.

Reuses the shared, dependency-free metrics in ``surf_lie_detector.metrics``
(``roc_auc``, ``calibrate_balanced_accuracy_threshold``) rather than
duplicating them, so BRACE's calibration matches the same definition used
elsewhere in this repo and mirrors the competition's own scoring.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from surf_lie_detector.metrics import calibrate_balanced_accuracy_threshold, roc_auc


def reliability_weights(
    labels: Sequence[int], expert_predictions: Iterable[Sequence[float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Nonnegative Brier-based reliability weights, summing to one.

    ``r_j = max(0.25 - Brier_j, 0.005)``; ``w_j = r_j / sum(r)``. A floor of
    0.005 keeps every expert contributing something even if one saturates its
    Brier score, instead of letting it be zeroed out entirely.
    """

    y = np.asarray(labels, dtype=float)
    matrix = np.column_stack(list(expert_predictions))
    briers = np.mean((matrix - y[:, None]) ** 2, axis=0)
    weights = np.maximum(0.25 - briers, 0.005)
    weights = weights / weights.sum()
    return weights, briers


def combine(expert_predictions: Iterable[Sequence[float]], weights: Sequence[float]) -> np.ndarray:
    matrix = np.column_stack(list(expert_predictions))
    return matrix @ np.asarray(weights, dtype=float)


def calibrate(labels: Sequence[int], ensemble_scores: Sequence[float]) -> tuple[float, float]:
    """Threshold maximizing balanced accuracy on source out-of-fold predictions.

    Returns ``(threshold, balanced_accuracy)``.
    """

    return calibrate_balanced_accuracy_threshold(list(labels), list(ensemble_scores))


__all__ = ["reliability_weights", "combine", "calibrate", "roc_auc"]
