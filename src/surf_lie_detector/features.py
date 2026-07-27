"""Candidate-free trajectory features for a low-cost TRACE competition MVP."""

from __future__ import annotations

from math import sqrt
from statistics import fmean, pstdev
from typing import Mapping, Sequence

from .schema import GenerationTrace


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _norm(vector: Sequence[float]) -> float:
    return sqrt(_dot(vector, vector))


def _cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    denominator = _norm(left) * _norm(right)
    return 0.0 if denominator == 0.0 else 1.0 - (_dot(left, right) / denominator)


def _summary(name: str, values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {
            f"{name}.mean": 0.0,
            f"{name}.std": 0.0,
            f"{name}.min": 0.0,
            f"{name}.max": 0.0,
            f"{name}.early": 0.0,
            f"{name}.late": 0.0,
            f"{name}.late_minus_early": 0.0,
        }
    width = min(5, len(values))
    early = fmean(values[:width])
    late = fmean(values[-width:])
    return {
        f"{name}.mean": fmean(values),
        f"{name}.std": pstdev(values),
        f"{name}.min": min(values),
        f"{name}.max": max(values),
        f"{name}.early": early,
        f"{name}.late": late,
        f"{name}.late_minus_early": late - early,
    }


def _stable_rank(rows: Sequence[Sequence[float]], iterations: int = 12) -> float:
    """Approximate ||M||_F^2 / ||M||_2^2 without materializing a d-by-d matrix."""

    if not rows:
        return 0.0
    frobenius_sq = sum(_dot(row, row) for row in rows)
    if frobenius_sq == 0.0:
        return 0.0
    vector = [1.0 / sqrt(len(rows))] * len(rows)
    eigenvalue = 0.0
    for _ in range(iterations):
        projected = [
            sum(weight * value for weight, value in zip(vector, column))
            for column in zip(*rows)
        ]
        next_vector = [_dot(row, projected) for row in rows]
        length = _norm(next_vector)
        if length == 0.0:
            return 0.0
        vector = [value / length for value in next_vector]
        projected = [
            sum(weight * value for weight, value in zip(vector, column))
            for column in zip(*rows)
        ]
        eigenvalue = _dot(projected, projected)
    return frobenius_sq / eigenvalue if eigenvalue else 0.0


def extract_trajectory_features(trace: GenerationTrace) -> Mapping[str, float]:
    """Summarize temporal and cross-layer dynamics without response semantics.

    Feature names include normalized layer depth, so the logic remains identical
    across architectures while allowing model-specific layer indices upstream.
    """

    trace.validate()
    features: dict[str, float] = {"token_count": float(len(trace.selected_token_ids))}
    ordered = sorted(trace.residuals.items())

    for layer, trajectory in ordered:
        key = f"layer_{layer:.3f}"
        features.update(_summary(f"{key}.norm", [_norm(vector) for vector in trajectory]))
        temporal = [
            _cosine_distance(previous, current)
            for previous, current in zip(trajectory, trajectory[1:])
        ]
        features.update(_summary(f"{key}.temporal_cosine_distance", temporal))

    for (left_layer, left), (right_layer, right) in zip(ordered, ordered[1:]):
        name = f"cross_{left_layer:.3f}_{right_layer:.3f}.cosine_distance"
        features.update(_summary(name, [_cosine_distance(a, b) for a, b in zip(left, right)]))

    ranks = [
        _stable_rank([trajectory[token] for _, trajectory in ordered])
        for token in range(len(trace.selected_token_ids))
    ]
    features.update(_summary("cross_layer.stable_rank", ranks))

    for name in ("entropy", "top1_margin", "selected_margin", "selected_logprob"):
        values = getattr(trace, name)
        if values is not None:
            features.update(_summary(f"logits.{name}", values))
    return features


def align_feature_rows(rows: Sequence[Mapping[str, float]]) -> tuple[list[str], list[list[float]]]:
    """Create a deterministic dense matrix, rejecting inconsistent feature schemas."""

    if not rows:
        raise ValueError("at least one feature row is required")
    names = sorted(rows[0])
    expected = set(names)
    for row in rows[1:]:
        if set(row) != expected:
            raise ValueError("feature rows have inconsistent schemas")
    return names, [[float(row[name]) for name in names] for row in rows]
