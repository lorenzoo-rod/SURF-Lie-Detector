"""Label-free decision calibration for shifted BRACE score distributions."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np


def rank_balanced_decisions(
    scores: Sequence[float] | np.ndarray,
    groups: Sequence[Hashable],
    *,
    positive_fraction: float = 0.5,
) -> np.ndarray:
    """Select the highest-scoring fraction independently within each group.

    The competition evaluates each ``(dataset, model, LoRA)`` unit separately
    and its development/evaluation units are class balanced.  A source-fitted
    probability threshold can therefore be replaced by an unlabeled rank rule
    when score scale shifts but ordering survives.  Stable sorting makes the
    decision count exact even when several scores are tied.

    ``positive_fraction=0.5`` marks ``round-half-up(n / 2)`` rows positive in
    every group.  Continuous scores are not transformed, so AUROC is unchanged.
    """

    values = np.asarray(scores, dtype=float)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if len(groups) != len(values):
        raise ValueError("groups and scores differ in length")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must all be finite")
    if not 0.0 <= positive_fraction <= 1.0:
        raise ValueError("positive_fraction must lie in [0, 1]")

    positions_by_group: dict[Hashable, list[int]] = {}
    for position, group in enumerate(groups):
        positions_by_group.setdefault(group, []).append(position)

    decisions = np.zeros(len(values), dtype=bool)
    for positions in positions_by_group.values():
        count = len(positions)
        positive_count = int(np.floor(count * positive_fraction + 0.5))
        if positive_count == 0:
            continue
        local_scores = values[np.asarray(positions, dtype=int)]
        # Stable ordering provides deterministic tie handling.  The final
        # ``positive_count`` entries are the highest scores.
        order = np.argsort(local_scores, kind="stable")
        selected = order[-positive_count:]
        decisions[np.asarray(positions, dtype=int)[selected]] = True
    return decisions


def adaptive_rank_decisions(
    scores: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
    groups: Sequence[Hashable],
    *,
    min_positive_fraction: float = 0.1,
    max_positive_fraction: float = 0.9,
    fallback_positive_fraction: float = 0.5,
) -> np.ndarray:
    """Use source thresholds unless they collapse a group to nearly one class.

    This keeps calibrated decisions for ordinary and class-imbalanced groups.
    If fewer than ``min_positive_fraction`` or more than
    ``max_positive_fraction`` of a group cross their source thresholds, the
    group instead uses :func:`rank_balanced_decisions`.  The collapse test and
    fallback are label-free and identical for every organism.
    """

    values = np.asarray(scores, dtype=float)
    cutoffs = np.asarray(thresholds, dtype=float)
    if values.ndim != 1 or cutoffs.ndim != 1:
        raise ValueError("scores and thresholds must be one-dimensional")
    if values.shape != cutoffs.shape:
        raise ValueError("scores and thresholds differ in shape")
    if len(groups) != len(values):
        raise ValueError("groups and scores differ in length")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(cutoffs)):
        raise ValueError("scores and thresholds must all be finite")
    if not 0.0 <= min_positive_fraction <= max_positive_fraction <= 1.0:
        raise ValueError("collapse bounds must satisfy 0 <= min <= max <= 1")

    decisions = values >= cutoffs
    positions_by_group: dict[Hashable, list[int]] = {}
    for position, group in enumerate(groups):
        positions_by_group.setdefault(group, []).append(position)

    for positions in positions_by_group.values():
        index = np.asarray(positions, dtype=int)
        positive_rate = float(np.mean(decisions[index]))
        if positive_rate < min_positive_fraction or positive_rate > max_positive_fraction:
            decisions[index] = rank_balanced_decisions(
                values[index],
                [0] * len(index),
                positive_fraction=fallback_positive_fraction,
            )
    return decisions


__all__ = ["adaptive_rank_decisions", "rank_balanced_decisions"]
