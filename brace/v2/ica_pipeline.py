"""ICA-based dense expert pipeline, as an alternative to v1's PCA step.

Motivated by Liu & Han, "ICA Lens: Interpreting Language Models Without
Training Another Dictionary" (arXiv:2606.11722): FastICA recovers directions
in residual-stream activations that are maximally non-Gaussian, which the
paper finds tend to be more selective/interpretable than PCA's variance-based
components (which mix together whatever varies most, regardless of whether
that variation is meaningful). The hypothesis tested here is narrow: does
using FastICA instead of PCA as BRACE's dense-expert dimensionality reduction
recover a cleaner belief-conflict direction and improve out-of-fold AUROC?

Same pipeline shape as ``brace.v1.experts.make_model("dense", ...)``
(StandardScaler -> {PCA,ICA} -> StandardScaler -> LogisticRegression) so it
drops into ``brace.v2.harness.ExpertSpec.model_factory`` directly.
"""

from __future__ import annotations


def make_ica_model(components: int, seed: int):
    from sklearn.decomposition import FastICA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    return make_pipeline(
        StandardScaler(),
        FastICA(n_components=components, whiten="unit-variance", max_iter=1000, random_state=seed),
        StandardScaler(),
        classifier,
    )


__all__ = ["make_ica_model"]
