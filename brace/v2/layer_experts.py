"""Per-layer probes instead of one probe over concatenated layers.

BRACE v1 builds each dense expert by concatenating all four captured layers
into a single feature vector and fitting one PCA+logistic pipeline over it.
An alternative (see arXiv:2604.13386, "Linear Probe Accuracy Scales with Model
Size and Benefits from Multi-Layer Ensembling") is to fit an *independent*
probe per layer and combine their scores at the score level. The paper reports
that adjacent layers tend to fail together while distant layers have
complementary failure modes, so a cross-depth ensemble of independent probes
can beat a single probe — including one fit on the concatenation.

This is a different axis from ``brace.v2.fusion.stacked_combine``, which
restacks the four *experts*; here we split each dense expert into its
constituent *layers* first.
"""

from __future__ import annotations

import numpy as np

from brace.v2.harness import ExpertSpec

DENSE_EXPERTS = ("original", "followup_delta", "rewrite_delta")


def layer_slice(features: np.ndarray, layer: int, n_layers: int) -> np.ndarray:
    """Slice the ``layer``-th block out of a flattened ``(count, n_layers*hidden)``."""

    count = features.shape[0]
    if features.shape[1] % n_layers:
        raise ValueError(f"feature width {features.shape[1]} not divisible by {n_layers} layers")
    return features.reshape(count, n_layers, -1)[:, layer, :]


def per_layer_specs(
    bundle: dict, components: dict, experts: tuple[str, ...] = DENSE_EXPERTS, include_self_report: bool = True
) -> list[ExpertSpec]:
    """One ``ExpertSpec`` per (dense expert, layer) pair, plus ``self_report``.

    ``components`` is the same per-expert PCA capacity dict used by
    ``brace.v1.bundles``. Capacity is capped at the per-layer feature count
    since each probe now sees only one layer's worth of dimensions.
    """

    n_layers = len(bundle["layers"])
    specs: list[ExpertSpec] = []
    for expert in experts:
        for layer in range(n_layers):
            specs.append(
                ExpertSpec(
                    name=f"{expert}_L{int(bundle['layers'][layer])}",
                    kind="dense",
                    feature_fn=lambda b, e=expert, i=layer, n=n_layers: layer_slice(b[e], i, n),
                    components=components[expert],
                )
            )
    if include_self_report:
        specs.append(ExpertSpec(name="self_report", kind="scalar", feature_fn=lambda b: b["self_report"]))
    return specs


def concat_subset_specs(
    bundle: dict,
    components: dict,
    keep: tuple[int, ...],
    experts: tuple[str, ...] = DENSE_EXPERTS,
    include_self_report: bool = True,
) -> list[ExpertSpec]:
    """BRACE v1's architecture but over a *subset* of the captured layers.

    ``keep`` holds positional layer indices (0..n_layers-1) to concatenate.
    Useful for dropping a layer whose own source-fold probe scores at or below
    chance — a selection that can be made from source data alone, so it stays
    legitimate under the competition's no-target-labels rule.
    """

    n_layers = len(bundle["layers"])
    if not keep or any(i < 0 or i >= n_layers for i in keep):
        raise ValueError(f"keep={keep} out of range for {n_layers} layers")

    def subset(features: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
        count = features.shape[0]
        blocks = features.reshape(count, n_layers, -1)[:, list(indices), :]
        return blocks.reshape(count, -1)

    specs = [
        ExpertSpec(
            name=expert,
            kind="dense",
            feature_fn=lambda b, e=expert, k=keep: subset(b[e], k),
            components=components[expert],
        )
        for expert in experts
    ]
    if include_self_report:
        specs.append(ExpertSpec(name="self_report", kind="scalar", feature_fn=lambda b: b["self_report"]))
    return specs


__all__ = ["layer_slice", "per_layer_specs", "concat_subset_specs", "DENSE_EXPERTS"]
