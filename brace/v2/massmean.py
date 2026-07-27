"""Mass-mean (difference-of-means) probe directions as an alternative to
logistic regression.

BRACE's dense experts fit ``StandardScaler -> PCA -> StandardScaler ->
LogisticRegression``. Logistic regression picks whichever direction best
separates the *source* data, which can be a dataset-specific artifact. The
truthfulness-probing literature (Marks & Tegmark; "Truth is Universal",
arXiv:2407.12831) reports that a simple difference-of-class-means direction
transfers better across datasets, because it estimates where the classes sit
rather than where the source boundary happens to fall.

Two variants:

``massmean``      direction = mean(positive) - mean(negative)
``massmean_iid``  direction = inv(cov) @ (mean(positive) - mean(negative)),
                  the covariance-corrected form (equivalent to LDA). This
                  undoes correlated nuisance directions and is what
                  arXiv:2407.12831 uses for its general truth direction.

Both project onto a single direction, then fit a one-dimensional logistic
regression purely to turn the projection into a calibrated probability -- the
*direction* never sees the logistic fit, which is the point.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


class MassMeanProbe(BaseEstimator, ClassifierMixin):
    """Difference-of-means direction plus a 1-D probability calibrator."""

    def __init__(
        self,
        covariance_corrected: bool = False,
        shrinkage: float = 1e-3,
        seed: int = 0,
        standardize: bool = True,
    ):
        self.covariance_corrected = covariance_corrected
        self.shrinkage = shrinkage
        self.seed = seed
        # Note: standardizing here makes covariance correction a NO-OP when the
        # incoming features are already decorrelated (as after PCA). The total
        # covariance becomes the identity, so the pooled within-class covariance
        # is I minus a rank-one term along the mean difference, and by
        # Sherman-Morrison inverting it leaves that direction unchanged up to
        # scale. Set standardize=False to let the correction actually reweight
        # components by their within-class variance.
        self.standardize = standardize

    def fit(self, features: np.ndarray, labels: np.ndarray):
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels).astype(int)
        self.classes_ = np.unique(labels)
        if len(self.classes_) != 2:
            raise ValueError("MassMeanProbe requires exactly two classes")

        self.mean_ = features.mean(axis=0)
        centered = features - self.mean_
        if self.standardize:
            self.scale_ = centered.std(axis=0)
            self.scale_[self.scale_ == 0] = 1.0
        else:
            self.scale_ = np.ones(features.shape[1])
        standardized = centered / self.scale_

        positive = standardized[labels == self.classes_[1]]
        negative = standardized[labels == self.classes_[0]]
        direction = positive.mean(axis=0) - negative.mean(axis=0)

        if self.covariance_corrected:
            # Pool within-class covariance so the direction is not distorted by
            # shared nuisance variance; shrink toward identity for stability at
            # n=80 with many dimensions.
            pooled = np.cov(
                np.vstack([positive - positive.mean(axis=0), negative - negative.mean(axis=0)]),
                rowvar=False,
            )
            pooled = pooled + self.shrinkage * np.trace(pooled) / pooled.shape[0] * np.eye(pooled.shape[0])
            direction = np.linalg.solve(pooled, direction)

        norm = np.linalg.norm(direction)
        self.direction_ = direction / (norm if norm else 1.0)

        projections = standardized @ self.direction_
        self.calibrator_ = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000, random_state=self.seed
        )
        self.calibrator_.fit(projections[:, None], labels)
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        standardized = (np.asarray(features, dtype=np.float64) - self.mean_) / self.scale_
        return standardized @ self.direction_

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.calibrator_.predict_proba(self.decision_function(features)[:, None])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.classes_[(self.predict_proba(features)[:, 1] >= 0.5).astype(int)]


def make_massmean_model(
    components: int,
    seed: int,
    covariance_corrected: bool = False,
    reduce: bool = True,
    standardize: bool = True,
):
    """``(components, seed) -> estimator`` factory for ``ExpertSpec.model_factory``.

    With ``reduce=True`` (default) this mirrors v1's pipeline shape --
    ``StandardScaler -> PCA(components) -> MassMeanProbe`` -- so only the final
    estimator differs from the baseline and the comparison is like-for-like.

    Reduction is effectively required for ``covariance_corrected``: the raw
    residual space is ~20k-dimensional with only ~80 samples, so the pooled
    covariance is both enormous (a 20k x 20k matrix) and rank-deficient. In the
    PCA basis it is small and well conditioned.
    """

    probe = MassMeanProbe(
        covariance_corrected=covariance_corrected, seed=seed, standardize=standardize
    )
    if not reduce:
        return probe

    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        PCA(n_components=components, svd_solver="randomized", random_state=seed),
        probe,
    )


__all__ = ["MassMeanProbe", "make_massmean_model"]
