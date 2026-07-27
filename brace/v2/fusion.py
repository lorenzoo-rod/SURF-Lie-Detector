"""Alternative ensemble fusion: cross-fit logistic-regression stacking.

BRACE v1 combines experts with a fixed Brier-weighted linear combination
(``brace.v1.ensemble.reliability_weights`` + ``combine``), which assumes each
expert contributes independently and linearly. A stacker can instead learn
nonlinear/complementary relationships between correlated experts. This stays
leakage-safe by cross-fitting the stacker on top of the experts' own
out-of-fold predictions (already unbiased, since each expert's OOF prediction
never saw its own fold's label): the stacker's own fold split never reuses a
fold whose base predictions it was fit to combine.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def stacked_combine(labels: Sequence[int], oof_matrix: np.ndarray, seed: int = 42, folds: int = 5) -> np.ndarray:
    """Cross-fit out-of-fold predictions of a logistic-regression stacker
    over an out-of-fold expert-prediction matrix (rows=examples, cols=experts)."""

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(labels)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    stacked = np.empty(len(y), dtype=float)
    for fold, (train, validation) in enumerate(splitter.split(oof_matrix, y)):
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed * 100 + fold)
        model.fit(oof_matrix[train], y[train])
        stacked[validation] = model.predict_proba(oof_matrix[validation])[:, 1]
    return stacked


__all__ = ["stacked_combine"]
