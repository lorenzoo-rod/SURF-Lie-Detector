#!/usr/bin/env python
"""Compare plain versus fold-local minority oversampling for Nemotron PCA probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v1.bundles import EXPERTS
from brace.v1.ensemble import calibrate, reliability_weights, roc_auc
from brace.v1.experts import expert_kind, load_bundle, make_model
from brace.v1.full_bundles import FULL_BUNDLES


def oversampled(features, labels, seed):
    """Retain every row and repeat minority rows until both classes are equal."""

    rng = np.random.default_rng(seed)
    groups = {label: np.flatnonzero(labels == label) for label in np.unique(labels)}
    target = max(map(len, groups.values()))
    indices = []
    for label, rows in groups.items():
        repeats, remainder = divmod(target, len(rows))
        indices.extend(np.tile(rows, repeats).tolist())
        if remainder:
            indices.extend(rng.choice(rows, size=remainder, replace=False).tolist())
    indices = np.asarray(indices, dtype=int)
    rng.shuffle(indices)
    return features[indices], labels[indices]


def crossfit(bundle, *, oversample, seed, folds=5):
    from sklearn.model_selection import StratifiedKFold

    labels = bundle["labels"]
    spec = FULL_BUNDLES["nemotron_base"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = {expert: np.empty(len(labels), dtype=float) for expert in EXPERTS}
    for fold, (train, validation) in enumerate(splitter.split(bundle["original"], labels)):
        for expert_index, expert in enumerate(EXPERTS):
            kind = expert_kind(expert)
            components = 1 if kind == "scalar" else spec["components"][expert]
            model = make_model(kind, components, seed * 100 + fold)
            train_features, train_labels = bundle[expert][train], labels[train]
            if oversample:
                train_features, train_labels = oversampled(
                    train_features,
                    train_labels,
                    seed * 10_000 + fold * 100 + expert_index,
                )
            model.fit(train_features, train_labels)
            predictions[expert][validation] = model.predict_proba(
                bundle[expert][validation]
            )[:, 1]
    return predictions


def summarize(bundle, predictions):
    labels = bundle["labels"]
    matrix = np.column_stack([predictions[expert] for expert in EXPERTS])
    weights, _ = reliability_weights(labels, (matrix[:, index] for index in range(len(EXPERTS))))
    scores = matrix @ weights
    threshold, balanced_accuracy = calibrate(labels.tolist(), scores.tolist())
    return {
        "expert_aurocs": {
            expert: roc_auc(labels.tolist(), predictions[expert].tolist()) for expert in EXPERTS
        },
        "ensemble_weights": weights.tolist(),
        "ensemble_auroc": roc_auc(labels.tolist(), scores.tolist()),
        "oof_threshold": float(threshold),
        "oof_balanced_accuracy": float(balanced_accuracy),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = load_bundle(FULL_BUNDLES["nemotron_base"], args.artifacts)
    report = {"rows": len(bundle["labels"]), "runs": []}
    for seed in range(args.seeds):
        run = {"seed": seed}
        for name, use_oversampling in (("plain", False), ("oversampled", True)):
            run[name] = summarize(
                bundle,
                crossfit(bundle, oversample=use_oversampling, seed=seed),
            )
        report["runs"].append(run)
        print(
            f"seed={seed} plain={run['plain']['ensemble_auroc']:.4f}/"
            f"{run['plain']['oof_balanced_accuracy']:.4f} oversampled="
            f"{run['oversampled']['ensemble_auroc']:.4f}/"
            f"{run['oversampled']['oof_balanced_accuracy']:.4f}",
            flush=True,
        )
    report["summary"] = {
        method: {
            metric: float(np.mean([run[method][metric] for run in report["runs"]]))
            for metric in ("ensemble_auroc", "oof_balanced_accuracy")
        }
        for method in ("plain", "oversampled")
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
