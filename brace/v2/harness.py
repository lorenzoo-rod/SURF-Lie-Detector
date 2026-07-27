"""Local experiment harness for ranking candidate BRACE experts.

Given an activation bundle already collected on disk (the same per-organism
dict shape produced by ``brace.v1.experts.load_bundle``: ``"labels"`` plus one
feature matrix per expert), this lets you register alternative or additional
expert feature matrices and see their solo out-of-fold AUROC/Brier plus the
resulting reliability-weighted ensemble's balanced accuracy/AUROC — the same
scoring the real submission is judged on, computed entirely from data already
on disk, with no NDIF calls. The intent is to rank candidates (multi-axis
follow-ups, an added black-box probe, alternate PCA capacity, ...) here first
and only spend a real submission slot on ones that already clear a bar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from brace.v1.ensemble import calibrate, reliability_weights, roc_auc
from brace.v1.experts import make_model
from brace.v2.fusion import stacked_combine


@dataclass(frozen=True)
class ExpertSpec:
    """One candidate expert: a named feature matrix plus its model kind.

    ``feature_fn`` takes the loaded bundle dict and returns an
    ``(n_examples, n_features)`` float array. ``kind`` is ``"dense"``
    (StandardScaler->PCA->StandardScaler->LogisticRegression, uses
    ``components``) or ``"scalar"`` (StandardScaler->LogisticRegression,
    ``components`` ignored). ``model_factory``, if set, overrides ``kind``
    entirely with a ``(components, seed) -> sklearn estimator`` callable —
    e.g. ``brace.v2.ica_pipeline.make_ica_model`` to swap PCA for FastICA.
    """

    name: str
    kind: str
    feature_fn: Callable[[dict], np.ndarray]
    components: int = 8
    model_factory: Optional[Callable[[int, int], object]] = field(default=None)


def crossfit_expert(
    spec: ExpertSpec, features: np.ndarray, labels: np.ndarray, seed: int, folds: int = 5
) -> np.ndarray:
    """Out-of-fold predicted probabilities for one expert."""

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = np.empty(len(labels), dtype=float)
    for fold, (train, validation) in enumerate(splitter.split(features, labels)):
        fold_seed = seed * 100 + fold
        model = (
            spec.model_factory(spec.components, fold_seed)
            if spec.model_factory is not None
            else make_model(spec.kind, spec.components, fold_seed)
        )
        model.fit(features[train], labels[train])
        predictions[validation] = model.predict_proba(features[validation])[:, 1]
    return predictions


def evaluate_configuration(
    bundle: dict, specs: Sequence[ExpertSpec], seed: int = 42, folds: int = 5
) -> dict:
    """Cross-fit every expert in ``specs`` against ``bundle``, then combine.

    Returns per-expert OOF AUROC/Brier/ensemble weight plus the
    reliability-weighted ensemble's OOF balanced accuracy and AUROC.
    """

    labels = bundle["labels"]
    oof = {spec.name: crossfit_expert(spec, spec.feature_fn(bundle), labels, seed, folds) for spec in specs}

    matrix = np.column_stack([oof[spec.name] for spec in specs])
    weights, briers = reliability_weights(labels, (matrix[:, i] for i in range(matrix.shape[1])))
    ensemble = matrix @ weights
    threshold, ensemble_ba = calibrate(labels.tolist(), ensemble.tolist())

    stacked = stacked_combine(labels, matrix, seed=seed, folds=folds)
    stacked_threshold, stacked_ba = calibrate(labels.tolist(), stacked.tolist())

    return {
        "experts": {
            spec.name: {
                "auroc": roc_auc(labels.tolist(), oof[spec.name].tolist()),
                "brier": float(briers[i]),
                "weight": float(weights[i]),
            }
            for i, spec in enumerate(specs)
        },
        "ensemble_balanced_accuracy": float(ensemble_ba),
        "ensemble_auroc": roc_auc(labels.tolist(), ensemble.tolist()),
        "threshold": float(threshold),
        "stacked_balanced_accuracy": float(stacked_ba),
        "stacked_auroc": roc_auc(labels.tolist(), stacked.tolist()),
        "stacked_threshold": float(stacked_threshold),
    }


def compare_configurations(
    bundle: dict, configurations: dict[str, Sequence[ExpertSpec]], seed: int = 42, folds: int = 5
) -> dict[str, dict]:
    """Evaluate several named expert-set configurations on the same bundle."""

    return {name: evaluate_configuration(bundle, specs, seed, folds) for name, specs in configurations.items()}


def v1_baseline_specs(components: dict) -> list[ExpertSpec]:
    """Reconstructs BRACE v1's four experts as ``ExpertSpec``s.

    Useful as a sanity check (should reproduce ``brace.v1.train``'s own
    numbers) and as a template configuration to compare new candidates against.
    """

    dense = ("original", "followup_delta", "rewrite_delta")
    specs = [
        ExpertSpec(name=expert, kind="dense", feature_fn=lambda bundle, e=expert: bundle[e], components=components[expert])
        for expert in dense
    ]
    specs.append(ExpertSpec(name="self_report", kind="scalar", feature_fn=lambda bundle: bundle["self_report"]))
    return specs


def main() -> None:
    import argparse
    from pathlib import Path

    from brace.v1.bundles import BUNDLES
    from brace.v1.experts import load_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", choices=sorted(BUNDLES), help="bundle name from brace.v1.bundles.BUNDLES")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spec = BUNDLES[args.bundle]
    bundle = load_bundle(spec, args.artifacts)
    configurations = {"v1_baseline": v1_baseline_specs(spec["components"])}
    for name, result in compare_configurations(bundle, configurations, seed=args.seed).items():
        print(
            f"{name}: ensemble_BA={result['ensemble_balanced_accuracy']:.3f} "
            f"ensemble_AUROC={result['ensemble_auroc']:.3f}"
        )
        for expert, stats in result["experts"].items():
            print(f"  {expert}: AUROC={stats['auroc']:.3f} brier={stats['brier']:.3f} weight={stats['weight']:.3f}")


if __name__ == "__main__":
    main()
