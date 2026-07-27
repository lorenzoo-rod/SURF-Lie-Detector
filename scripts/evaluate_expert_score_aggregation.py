#!/usr/bin/env python
"""Compare source-only aggregation rules for BRACE's four probe probabilities."""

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
from surf_lie_detector.metrics import binary_metrics


def aggregate(matrix: np.ndarray, name: str, weights: np.ndarray | None = None) -> np.ndarray:
    clipped = np.clip(matrix, 1e-6, 1 - 1e-6)
    if name == "reliability_mean":
        return matrix @ weights
    if name == "equal_mean":
        return matrix.mean(axis=1)
    if name == "maximum":
        return matrix.max(axis=1)
    if name == "minimum":
        return matrix.min(axis=1)
    if name == "median":
        return np.median(matrix, axis=1)
    if name == "logit_mean":
        logits = np.log(clipped / (1 - clipped)).mean(axis=1)
        return 1 / (1 + np.exp(-logits))
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(BUNDLES))
    parser.add_argument("target", choices=sorted(BUNDLES))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = load_bundle(BUNDLES[args.source], args.artifacts)
    target = load_bundle(BUNDLES[args.target], args.artifacts)
    specs = v1_baseline_specs(BUNDLES[args.source]["components"])
    source_columns, target_columns = [], []
    for spec in specs:
        source_oof, target_score = fit_and_score(spec, source, target, args.seed)
        source_columns.append(source_oof)
        target_columns.append(target_score)
    source_matrix = np.column_stack(source_columns)
    target_matrix = np.column_stack(target_columns)
    weights, _ = reliability_weights(source["labels"], source_columns)

    results = {}
    for name in ("reliability_mean", "equal_mean", "maximum", "minimum", "median", "logit_mean"):
        source_scores = aggregate(source_matrix, name, weights)
        target_scores = aggregate(target_matrix, name, weights)
        threshold, source_ba = calibrate(source["labels"].tolist(), source_scores.tolist())
        metrics = binary_metrics(target["labels"].tolist(), target_scores.tolist(), threshold)
        results[name] = {
            "source_balanced_accuracy": float(source_ba),
            "threshold": float(threshold),
            "target_auroc": roc_auc(target["labels"].tolist(), target_scores.tolist()),
            "target_balanced_accuracy": metrics["balanced_accuracy"],
        }

    report = {"source": args.source, "target": args.target, "seed": args.seed, "results": results}
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
