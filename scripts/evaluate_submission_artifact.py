#!/usr/bin/env python
"""Evaluate the exact compact submission weights on development transfers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from export_aletheia_submission import BUNDLES, EXPERTS, load_bundle
from surf_lie_detector.metrics import binary_metrics


TRANSFERS = (
    ("qwen_v1", "qwen_v3"),
    ("qwen_v3", "qwen_v1"),
    ("gemma_base", "gemma_st2"),
    ("gemma_st2", "gemma_base"),
)


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--respect-routing",
        action="store_true",
        help="Score each target with the bundle selected by artifact metadata.",
    )
    args = parser.parse_args()

    archive = np.load(args.weights, allow_pickle=False)
    metadata = json.loads(str(archive["metadata"].item()))
    report = {"weights": str(args.weights), "transfers": {}}
    for source, target in TRANSFERS:
        target_bundle = load_bundle(BUNDLES[target])
        deployed = source
        if args.respect_routing:
            organism = BUNDLES[target]["organisms"][0]
            deployed = metadata["organism_to_bundle"].get(
                organism,
                metadata.get(f"{BUNDLES[target]['family']}_fallback"),
            )
        source_config = metadata["bundles"][deployed]
        expert_scores = []
        expert_metrics = {}
        for expert in EXPERTS:
            weight = archive[f"{deployed}__{expert}__weight"]
            bias = float(archive[f"{deployed}__{expert}__bias"])
            scores = sigmoid(target_bundle[expert] @ weight + bias)
            expert_scores.append(scores)
            expert_metrics[expert] = binary_metrics(
                target_bundle["labels"].tolist(),
                scores.tolist(),
                0.5,
            )
        matrix = np.column_stack(expert_scores)
        weights = np.asarray(source_config["ensemble_weights"], dtype=float)
        scores = matrix @ weights
        threshold = float(source_config["threshold"])
        metrics = binary_metrics(
            target_bundle["labels"].tolist(), scores.tolist(), threshold
        )
        key = f"{source}_to_{target}"
        report["transfers"][key] = {
            "deployed_bundle": deployed,
            "threshold": threshold,
            "ensemble_weights": dict(zip(EXPERTS, weights.tolist(), strict=True)),
            "metrics": metrics,
            "expert_metrics_at_0.5": expert_metrics,
        }
        print(
            f"{key}: AUROC={metrics['auroc']:.3f} "
            f"BA={metrics['balanced_accuracy']:.3f}",
            flush=True,
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
