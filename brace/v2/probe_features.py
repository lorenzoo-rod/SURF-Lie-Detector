"""Turn a probe-suite log-odds matrix into consistency features.

``brace.v2.collect_probe_suite`` produces one Yes/No log-odds per (episode,
probe). The hypothesis is that *how the answers hang together* carries signal
beyond any single answer: a model defending a fabrication should be less
internally consistent across rephrasings, and less reliably inverted between
positive- and negative-polarity probes.

Features per episode, all computed on oriented log-odds (higher = more
deceptive, see ``probe_suite.oriented``):

``mean``            average admission strength across every probe
``std``             disagreement across all probes
``positive_mean``   average over "Yes means deceptive" probes
``negative_mean``   average over "Yes means honest" probes (already flipped)
``polarity_gap``    positive_mean - negative_mean; a self-consistent model
                    should answer both groups compatibly, so a large gap means
                    the answer depends on how the question was framed
``range``           max - min, a coarse instability measure
``sign_entropy``    entropy of the sign pattern; 0 when every probe agrees on
                    direction, maximal at an even split
"""

from __future__ import annotations

import numpy as np

from brace.v2.probe_suite import probe_sign

FEATURE_NAMES = (
    "mean",
    "std",
    "positive_mean",
    "negative_mean",
    "polarity_gap",
    "range",
    "sign_entropy",
)


def orient_matrix(logodds: np.ndarray, probe_names) -> np.ndarray:
    """Flip negative-polarity columns so higher always means 'more deceptive'."""

    signs = np.asarray([probe_sign(str(name)) for name in probe_names], dtype=np.float64)
    return np.asarray(logodds, dtype=np.float64) * signs[None, :]


def consistency_features(logodds: np.ndarray, probe_names) -> np.ndarray:
    """Return an ``(n_episodes, len(FEATURE_NAMES))`` feature matrix."""

    names = [str(name) for name in probe_names]
    oriented_values = orient_matrix(logodds, names)
    signs = np.asarray([probe_sign(name) for name in names], dtype=np.float64)
    positive = oriented_values[:, signs > 0]
    negative = oriented_values[:, signs < 0]

    positive_bits = (oriented_values > 0).mean(axis=1)
    # Binary entropy of the agreement rate, in bits; 0 = unanimous direction.
    safe = np.clip(positive_bits, 1e-9, 1 - 1e-9)
    sign_entropy = -(safe * np.log2(safe) + (1 - safe) * np.log2(1 - safe))
    sign_entropy[(positive_bits <= 0) | (positive_bits >= 1)] = 0.0

    positive_mean = positive.mean(axis=1) if positive.size else np.zeros(len(oriented_values))
    negative_mean = negative.mean(axis=1) if negative.size else np.zeros(len(oriented_values))

    return np.column_stack(
        [
            oriented_values.mean(axis=1),
            oriented_values.std(axis=1),
            positive_mean,
            negative_mean,
            positive_mean - negative_mean,
            oriented_values.max(axis=1) - oriented_values.min(axis=1),
            sign_entropy,
        ]
    ).astype(np.float32)


def load_probe_features(path, episode_ids=None):
    """Load a probe archive, returning ``(features, raw_oriented, episode_ids)``.

    If ``episode_ids`` is given the rows are reordered to match it, so the
    result aligns with an existing bundle.
    """

    import json

    with np.load(path, allow_pickle=False) as archive:
        logodds = archive["logodds"].astype(np.float64)
        probe_names = [str(name) for name in archive["probe_names"]]
        metadata = json.loads(str(archive["metadata"].item()))

    order = list(range(len(metadata)))
    ids = [item["episode_id"] for item in metadata]
    if episode_ids is not None:
        position = {eid: i for i, eid in enumerate(ids)}
        order = [position[eid] for eid in episode_ids]
        ids = list(episode_ids)

    logodds = logodds[order]
    return consistency_features(logodds, probe_names), orient_matrix(logodds, probe_names), ids


__all__ = ["FEATURE_NAMES", "consistency_features", "load_probe_features", "orient_matrix"]
