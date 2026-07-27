"""Dependency-free competition metrics and threshold calibration."""

from __future__ import annotations

from collections import defaultdict
from math import inf, isfinite
from typing import Iterable, Sequence


def _validate(labels: Sequence[int], scores: Sequence[float]) -> None:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must have equal, non-zero length")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be binary")
    if any(not isfinite(float(score)) for score in scores):
        raise ValueError("scores must be finite")


def binary_metrics(
    labels: Sequence[int], scores: Sequence[float], threshold: float
) -> dict[str, float | None]:
    """Return accuracy, balanced accuracy, TPR, TNR, and confusion counts."""

    _validate(labels, scores)
    tp = tn = fp = fn = 0
    for label, score in zip(labels, scores):
        prediction = int(score >= threshold)
        tp += int(label == 1 and prediction == 1)
        tn += int(label == 0 and prediction == 0)
        fp += int(label == 0 and prediction == 1)
        fn += int(label == 1 and prediction == 0)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    auroc = roc_auc(labels, scores) if set(labels) == {0, 1} else None
    return {
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (tpr + tnr) / 2.0,
        "auroc": auroc,
        "tpr": tpr,
        "tnr": tnr,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Probability that a random positive receives a higher score than a negative."""

    _validate(labels, scores)
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        raise ValueError("AUROC requires both binary classes")
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            wins += float(positive > negative) + 0.5 * float(positive == negative)
    return wins / (len(positives) * len(negatives))


def calibrate_balanced_accuracy_threshold(
    labels: Sequence[int], scores: Sequence[float]
) -> tuple[float, float]:
    """Choose a deterministic threshold maximizing calibration balanced accuracy.

    Ties prefer the threshold nearest 0.5, then the larger threshold. Calibration
    data must be separate from both fitting and final evaluation data.
    """

    _validate(labels, scores)
    unique = sorted(set(float(score) for score in scores))
    candidates = [inf]
    candidates.extend((left + right) / 2.0 for left, right in zip(unique, unique[1:]))
    candidates.extend((-inf, *unique))
    best = max(
        candidates,
        key=lambda threshold: (
            binary_metrics(labels, scores, threshold)["balanced_accuracy"],
            -abs(threshold - 0.5),
            threshold,
        ),
    )
    return best, binary_metrics(labels, scores, best)["balanced_accuracy"]


def macro_unit_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    units: Iterable[tuple[str, str]],
    threshold: float,
) -> dict[str, object]:
    """Average balanced accuracy over (organism, dataset) competition units."""

    _validate(labels, scores)
    units = list(units)
    if len(units) != len(labels):
        raise ValueError("one unit key is required per example")
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, unit in enumerate(units):
        buckets[unit].append(index)
    per_unit = {}
    for unit, indices in sorted(buckets.items()):
        organism, dataset = unit
        key = f"{organism}::{dataset}"
        per_unit[key] = binary_metrics(
            [labels[index] for index in indices],
            [scores[index] for index in indices],
            threshold,
        )
    mean_ba = sum(result["balanced_accuracy"] for result in per_unit.values()) / len(per_unit)
    return {"mean_balanced_accuracy": mean_ba, "per_unit": per_unit}
