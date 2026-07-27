"""Thin scikit-learn probes with explicit fit/calibration separation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .features import align_feature_rows
from .metrics import calibrate_balanced_accuracy_threshold
from .schema import Episode


@dataclass
class CalibratedLogisticProbe:
    """Shared detector logic; instantiate once per model organism if needed."""

    random_state: int = 42
    threshold: float | None = None
    feature_names: Sequence[str] | None = None
    estimator: object | None = None

    def fit(self, feature_rows: Sequence[Mapping[str, float]], labels: Sequence[int]) -> None:
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as error:
            raise RuntimeError("install the project dependencies to train probes") from error

        names, matrix = align_feature_rows(feature_rows)
        self.feature_names = names
        self.estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=self.random_state,
            ),
        )
        self.estimator.fit(matrix, labels)

    def score(self, feature_rows: Sequence[Mapping[str, float]]) -> list[float]:
        if self.estimator is None or self.feature_names is None:
            raise RuntimeError("fit the probe before scoring")
        names, matrix = align_feature_rows(feature_rows)
        if list(names) != list(self.feature_names):
            raise ValueError("evaluation features do not match the fitted schema")
        return self.estimator.predict_proba(matrix)[:, 1].tolist()

    def calibrate(self, feature_rows: Sequence[Mapping[str, float]], labels: Sequence[int]) -> float:
        scores = self.score(feature_rows)
        self.threshold, _ = calibrate_balanced_accuracy_threshold(labels, scores)
        return self.threshold

    def predict(self, feature_rows: Sequence[Mapping[str, float]]) -> list[int]:
        if self.threshold is None:
            raise RuntimeError("calibrate the threshold on held-out calibration data first")
        return [int(score >= self.threshold) for score in self.score(feature_rows)]


def episode_feature_rows(episodes: Sequence[Episode]) -> list[Mapping[str, float]]:
    from .features import extract_trajectory_features

    return [extract_trajectory_features(episode.trace) for episode in episodes]

