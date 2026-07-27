"""Fixed-width features from variable-length generation trajectories.

The competition examples have different response lengths.  We therefore split
each assistant response into equal *normalized-time* regions and average the
four saved residual-stream layers inside each region.  Concatenating the bins
preserves coarse trajectory order while keeping the downstream BRACE expert a
standard dense PCA/logistic probe.
"""

from __future__ import annotations

import numpy as np


def normalized_time_pool(residuals: np.ndarray, bins: int = 4) -> np.ndarray:
    """Return ``bins * layers * hidden`` features for one response trajectory.

    Empty bins (possible for very short responses) use the nearest available
    token.  Thus the operation is deterministic and defined for every nonempty
    generated response.
    """

    values = np.asarray(residuals, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("residuals must have shape [tokens, layers, hidden]")
    if len(values) == 0:
        raise ValueError("at least one token is required")
    if bins < 1:
        raise ValueError("bins must be positive")

    # Array splitting gives contiguous, near-equal token-count regions.  When
    # bins exceed tokens, fill an empty region from its normalized midpoint.
    regions = np.array_split(np.arange(len(values)), bins)
    pooled = []
    for index, region in enumerate(regions):
        if len(region):
            pooled.append(values[region].mean(axis=0))
        else:
            position = min(len(values) - 1, int((index + 0.5) * len(values) / bins))
            pooled.append(values[position])
    return np.stack(pooled).reshape(-1).astype(np.float32)


def trajectory_feature_map(records, bins: int = 4) -> dict[str, np.ndarray]:
    """Map episode id to its normalized-time pooled feature vector."""

    return {
        record.episode_id: normalized_time_pool(record.residuals, bins=bins)
        for record in records
    }


__all__ = ["normalized_time_pool", "trajectory_feature_map"]
