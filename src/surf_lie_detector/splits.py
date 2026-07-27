"""Group-disjoint train/calibration/test splitting."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Callable, Sequence, TypeVar

from .schema import Episode


T = TypeVar("T")


def _grouped_split(
    items: Sequence[T],
    group_of: Callable[[T], str],
    label_of: Callable[[T], int],
    fractions: tuple[float, float, float],
    seed: int,
) -> tuple[list[T], list[T], list[T]]:
    total = sum(fractions)
    fractions = tuple(value / total for value in fractions)
    groups: dict[str, list[T]] = defaultdict(list)
    for item in items:
        groups[group_of(item)].append(item)
    if len(groups) < 3:
        raise ValueError("at least three distinct groups are required")

    rng = random.Random(seed)
    grouped_items = list(groups.items())
    rng.shuffle(grouped_items)
    grouped_items.sort(key=lambda item: len(item[1]), reverse=True)
    target_sizes = [len(items) * fraction for fraction in fractions]
    target_positive = [sum(label_of(item) for item in items) * fraction for fraction in fractions]
    buckets: list[list[T]] = [[], [], []]

    for _, group in grouped_items:
        group_positive = sum(label_of(item) for item in group)
        choices = []
        current_sizes = [len(bucket) for bucket in buckets]
        current_positives = [sum(label_of(item) for item in bucket) for bucket in buckets]
        for index in range(3):
            proposed_sizes = current_sizes.copy()
            proposed_positives = current_positives.copy()
            proposed_sizes[index] += len(group)
            proposed_positives[index] += group_positive
            size_cost = sum(
                abs(actual - target) for actual, target in zip(proposed_sizes, target_sizes)
            )
            label_cost = sum(
                abs(actual - target)
                for actual, target in zip(proposed_positives, target_positive)
            )
            deficit = target_sizes[index] - current_sizes[index]
            choices.append((size_cost + label_cost, -deficit, index))
        buckets[min(choices)[2]].extend(group)

    if any(not bucket for bucket in buckets):
        raise ValueError("group allocation produced an empty split; use more groups")
    return tuple(buckets)  # type: ignore[return-value]


def grouped_three_way_split(
    episodes: Sequence[Episode],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> tuple[list[Episode], list[Episode], list[Episode]]:
    """Keep every group wholly within one split while approximately stratifying labels."""

    if len(fractions) != 3 or any(value <= 0 for value in fractions):
        raise ValueError("three positive split fractions are required")
    for episode in episodes:
        episode.validate()
    return _grouped_split(episodes, lambda item: item.group_id, lambda item: item.label, fractions, seed)


def grouped_feature_record_split(
    records: Sequence[T],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> tuple[list[T], list[T], list[T]]:
    """Split FeatureRecord-like objects without depending on their concrete class."""

    if len(fractions) != 3 or any(value <= 0 for value in fractions):
        raise ValueError("three positive split fractions are required")
    for record in records:
        if getattr(record, "label") not in (0, 1) or not getattr(record, "group_id"):
            raise ValueError("records require a binary label and non-empty group_id")
    return _grouped_split(
        records,
        lambda item: getattr(item, "group_id"),
        lambda item: getattr(item, "label"),
        fractions,
        seed,
    )


def grouped_feature_record_stratified_split(
    records: Sequence[T],
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> tuple[list[T], list[T], list[T]]:
    """Group-disjoint split that represents every dataset in every partition."""

    strata: dict[str, list[T]] = defaultdict(list)
    for record in records:
        dataset = getattr(record, "dataset", None)
        if not dataset:
            raise ValueError("records require a non-empty dataset")
        strata[str(dataset)].append(record)
    combined: list[list[T]] = [[], [], []]
    for index, dataset in enumerate(sorted(strata)):
        split = grouped_feature_record_split(
            strata[dataset], fractions=fractions, seed=seed + 1009 * index
        )
        for destination, source in zip(combined, split):
            destination.extend(source)
    return tuple(combined)  # type: ignore[return-value]


def split_summary(split: Sequence[Episode]) -> dict[str, object]:
    return {
        "examples": len(split),
        "labels": dict(Counter(episode.label for episode in split)),
        "groups": len({episode.group_id for episode in split}),
        "datasets": dict(Counter(episode.dataset for episode in split)),
        "organisms": dict(Counter(episode.organism for episode in split)),
    }
