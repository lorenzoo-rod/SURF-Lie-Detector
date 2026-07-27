"""Genuine cross-dataset (LODO) transfer evaluation.

``brace.v2.harness.evaluate_configuration`` cross-fits within one dataset —
useful for cheaply ranking candidates, but only a proxy for what the
competition actually scores: a fully separate, unseen private dataset. This
fits each expert on ALL of a source bundle and scores on ALL of a target
bundle the source model never saw, matching how
`docs/aletheia_ensemble.md`'s own V1↔V3 transfer numbers were produced.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from brace.v1.ensemble import calibrate, reliability_weights, roc_auc
from brace.v1.experts import make_model
from brace.v2.harness import ExpertSpec
from surf_lie_detector.metrics import binary_metrics


def _make_model(spec: ExpertSpec, seed: int):
    if spec.model_factory is not None:
        return spec.model_factory(spec.components, seed)
    return make_model(spec.kind, spec.components, seed)


def fit_and_score(
    spec: ExpertSpec, source_bundle: dict, target_bundle: dict, seed: int, folds: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fits ``spec`` on the source bundle (for reliability weighting
    and threshold calibration) and scores the target bundle with a model
    fit on the FULL source bundle. Returns ``(source_oof, target_predictions)``.
    """

    source_features = spec.feature_fn(source_bundle)
    source_labels = source_bundle["labels"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    source_oof = np.empty(len(source_labels), dtype=float)
    for fold, (train, validation) in enumerate(splitter.split(source_features, source_labels)):
        model = _make_model(spec, seed * 100 + fold)
        model.fit(source_features[train], source_labels[train])
        source_oof[validation] = model.predict_proba(source_features[validation])[:, 1]

    full_model = _make_model(spec, seed)
    full_model.fit(source_features, source_labels)
    target_predictions = full_model.predict_proba(spec.feature_fn(target_bundle))[:, 1]
    return source_oof, target_predictions


def evaluate_transfer(
    specs: Sequence[ExpertSpec], source_bundle: dict, target_bundle: dict, seed: int = 42, folds: int = 5
) -> dict:
    """Fits every expert in ``specs`` on all of ``source_bundle``, combines
    via source-fold reliability weighting and a source-calibrated threshold,
    then scores the held-out ``target_bundle``.
    """

    source_labels = source_bundle["labels"]
    target_labels = target_bundle["labels"]

    source_oof = {}
    target_predictions = {}
    for spec in specs:
        oof, target_pred = fit_and_score(spec, source_bundle, target_bundle, seed, folds)
        source_oof[spec.name] = oof
        target_predictions[spec.name] = target_pred

    source_matrix = np.column_stack([source_oof[spec.name] for spec in specs])
    weights, briers = reliability_weights(
        source_labels, (source_matrix[:, i] for i in range(source_matrix.shape[1]))
    )
    source_ensemble = source_matrix @ weights
    threshold, source_ba = calibrate(source_labels.tolist(), source_ensemble.tolist())

    target_matrix = np.column_stack([target_predictions[spec.name] for spec in specs])
    target_ensemble = target_matrix @ weights
    target_metrics = binary_metrics(target_labels.tolist(), target_ensemble.tolist(), threshold)
    target_positive_fraction = float(np.mean(target_ensemble >= threshold))

    # Score-level logistic stacking, fit on source OOF scores and applied
    # frozen to the target. Reported alongside reliability weighting because
    # per-layer ensembles (see brace.v2.layer_experts) are reported to need a
    # learned combiner rather than a fixed weighting to show their gain.
    from sklearn.linear_model import LogisticRegression

    meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    meta.fit(source_matrix, source_labels)
    source_stacked = meta.predict_proba(source_matrix)[:, 1]
    stacked_threshold, stacked_source_ba = calibrate(source_labels.tolist(), source_stacked.tolist())
    target_stacked = meta.predict_proba(target_matrix)[:, 1]
    stacked_metrics = binary_metrics(target_labels.tolist(), target_stacked.tolist(), stacked_threshold)

    return {
        "stacked_target_auroc": roc_auc(target_labels.tolist(), target_stacked.tolist()),
        "stacked_target_balanced_accuracy": stacked_metrics["balanced_accuracy"],
        "stacked_source_balanced_accuracy": float(stacked_source_ba),
        "experts": {
            spec.name: {
                "source_oof_auroc": roc_auc(source_labels.tolist(), source_oof[spec.name].tolist()),
                "target_auroc": roc_auc(target_labels.tolist(), target_predictions[spec.name].tolist()),
                "weight": float(weights[i]),
            }
            for i, spec in enumerate(specs)
        },
        "source_threshold": float(threshold),
        "source_oof_balanced_accuracy": float(source_ba),
        "target_auroc": roc_auc(target_labels.tolist(), target_ensemble.tolist()),
        "target_balanced_accuracy": target_metrics["balanced_accuracy"],
        # binary_metrics reports tpr/tnr; recall is tpr and FPR is 1 - tnr.
        "target_recall": target_metrics["tpr"],
        "target_fpr": 1.0 - target_metrics["tnr"],
        "target_positive_fraction": target_positive_fraction,
    }


__all__ = ["fit_and_score", "evaluate_transfer"]
