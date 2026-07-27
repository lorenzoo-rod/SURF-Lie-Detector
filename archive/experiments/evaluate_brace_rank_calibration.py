#!/usr/bin/env python3
"""Compare source thresholds with label-free rank calibration on public LODO pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v1.bundles import BUNDLES
from brace.v1.ensemble import calibrate, reliability_weights, roc_auc
from brace.v1.experts import load_bundle
from brace.v2.harness import v1_baseline_specs
from brace.v2.transfer import fit_and_score
from brace.v3.calibration import adaptive_rank_decisions, rank_balanced_decisions
from surf_lie_detector.metrics import binary_metrics


def balanced_accuracy_from_decisions(labels: np.ndarray, decisions: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    decisions = np.asarray(decisions, dtype=bool)
    positive = labels
    negative = ~labels
    recall = float(np.mean(decisions[positive]))
    specificity = float(np.mean(~decisions[negative]))
    return 0.5 * (recall + specificity)


def evaluate(source_name: str, target_name: str, artifacts: Path, seed: int) -> dict:
    source_spec = BUNDLES[source_name]
    source = load_bundle(source_spec, artifacts)
    target = load_bundle(BUNDLES[target_name], artifacts)
    experts = v1_baseline_specs(source_spec["components"])

    source_oof = []
    target_predictions = []
    for expert in experts:
        oof, predictions = fit_and_score(expert, source, target, seed=seed)
        source_oof.append(oof)
        target_predictions.append(predictions)

    source_matrix = np.column_stack(source_oof)
    target_matrix = np.column_stack(target_predictions)
    weights, _ = reliability_weights(
        source["labels"], (source_matrix[:, column] for column in range(source_matrix.shape[1]))
    )
    source_scores = source_matrix @ weights
    target_scores = target_matrix @ weights
    source_threshold, _ = calibrate(source["labels"].tolist(), source_scores.tolist())
    source_metrics = binary_metrics(
        target["labels"].tolist(), target_scores.tolist(), source_threshold
    )
    rank_decisions = rank_balanced_decisions(target_scores, [target_name] * len(target_scores))
    adaptive_decisions = adaptive_rank_decisions(
        target_scores,
        np.full(len(target_scores), source_threshold),
        [target_name] * len(target_scores),
    )

    return {
        "source": source_name,
        "target": target_name,
        "seed": seed,
        "target_examples": int(len(target_scores)),
        "target_auroc": float(roc_auc(target["labels"].tolist(), target_scores.tolist())),
        "source_threshold": float(source_threshold),
        "source_threshold_balanced_accuracy": float(source_metrics["balanced_accuracy"]),
        "source_threshold_recall": float(source_metrics["tpr"]),
        "source_threshold_fpr": float(1.0 - source_metrics["tnr"]),
        "source_threshold_positive_fraction": float(np.mean(target_scores >= source_threshold)),
        "rank_balanced_accuracy": balanced_accuracy_from_decisions(
            target["labels"], rank_decisions
        ),
        "rank_positive_fraction": float(np.mean(rank_decisions)),
        "adaptive_balanced_accuracy": balanced_accuracy_from_decisions(
            target["labels"], adaptive_decisions
        ),
        "adaptive_positive_fraction": float(np.mean(adaptive_decisions)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(BUNDLES))
    parser.add_argument("target", choices=sorted(BUNDLES))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.source, args.target, args.artifacts, args.seed), indent=2))


if __name__ == "__main__":
    main()
