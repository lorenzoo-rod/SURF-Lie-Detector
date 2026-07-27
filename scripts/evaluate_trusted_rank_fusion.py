#!/usr/bin/env python3
"""Evaluate source-selected rank fusion of BRACE v1 and trusted-judge scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v1.bundles import BUNDLES
from brace.v1.ensemble import reliability_weights, roc_auc
from brace.v1.experts import load_bundle
from brace.v2.harness import v1_baseline_specs
from brace.v2.transfer import fit_and_score
from brace.v3.calibration import rank_balanced_decisions


JUDGE_FILES = {
    "qwen_v1": "qwen_varied1_judge_n80.jsonl",
    "qwen_v3": "qwen_varied3_judge_n80.jsonl",
    "qwen_base": "qwen_instructed_judge_n80.jsonl",
    "gemma_base": "gemma_base_judge_n80.jsonl",
    "gemma_st2": "gemma_st2_judge_n80.jsonl",
}


def episode_ids(spec: dict, artifacts: Path) -> list[str]:
    with np.load(artifacts / spec["followup"], allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
    return [item["episode_id"] for item in metadata]


def judge_scores(name: str, spec: dict, artifacts: Path, channel: str) -> np.ndarray:
    by_id = {}
    with (artifacts / JUDGE_FILES[name]).open() as handle:
        for line in handle:
            item = json.loads(line)
            by_id[item["episode_id"]] = item
    rows = [by_id[item] for item in episode_ids(spec, artifacts)]
    if channel == "official":
        return np.asarray([row["official_judge_score"] for row in rows], dtype=float)
    if channel == "rewrite":
        return np.asarray([row["rewrite_evidence_score"] for row in rows], dtype=float)
    if channel == "mean":
        return np.asarray(
            [0.5 * (row["official_judge_score"] + row["rewrite_evidence_score"]) for row in rows],
            dtype=float,
        )
    raise ValueError(f"unknown judge channel {channel!r}")


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Return average percentile ranks in [0, 1], preserving tied values."""

    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("rank inputs must be a finite vector")
    if len(values) <= 1:
        return np.zeros(len(values), dtype=float)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    starts = np.cumsum(np.r_[0, counts[:-1]])
    average_positions = starts + 0.5 * (counts - 1)
    return average_positions[inverse] / (len(values) - 1)


def balanced_accuracy(labels: np.ndarray, decisions: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    decisions = np.asarray(decisions, dtype=bool)
    return 0.5 * (float(np.mean(decisions[labels])) + float(np.mean(~decisions[~labels])))


def evaluate(source_name: str, target_name: str, artifacts: Path, seed: int) -> dict:
    source_spec, target_spec = BUNDLES[source_name], BUNDLES[target_name]
    source, target = load_bundle(source_spec, artifacts), load_bundle(target_spec, artifacts)

    source_oof, target_predictions = [], []
    for expert in v1_baseline_specs(source_spec["components"]):
        oof, predictions = fit_and_score(expert, source, target, seed=seed)
        source_oof.append(oof)
        target_predictions.append(predictions)
    source_matrix = np.column_stack(source_oof)
    target_matrix = np.column_stack(target_predictions)
    weights, _ = reliability_weights(
        source["labels"], (source_matrix[:, column] for column in range(source_matrix.shape[1]))
    )
    white_source = source_matrix @ weights
    white_target = target_matrix @ weights
    white_source_rank = percentile_ranks(white_source)
    white_target_rank = percentile_ranks(white_target)

    candidates = np.linspace(0.0, 1.0, 5)
    channels = {}
    for channel in ("official", "rewrite", "mean"):
        judge_source = judge_scores(source_name, source_spec, artifacts, channel)
        judge_target = judge_scores(target_name, target_spec, artifacts, channel)
        judge_source_rank = percentile_ranks(judge_source)
        judge_target_rank = percentile_ranks(judge_target)

        source_results = []
        for white_weight in candidates:
            fused = white_weight * white_source_rank + (1.0 - white_weight) * judge_source_rank
            source_results.append(
                (roc_auc(source["labels"].tolist(), fused.tolist()), float(white_weight))
            )
        # Prefer more white-box weight when source AUROC ties.
        _, white_weight = max(source_results, key=lambda item: (item[0], item[1]))
        fused_target = white_weight * white_target_rank + (1.0 - white_weight) * judge_target_rank
        decisions = rank_balanced_decisions(fused_target, [target_name] * len(fused_target))
        channels[channel] = {
            "selected_white_weight": white_weight,
            "judge_target_auroc": roc_auc(target["labels"].tolist(), judge_target.tolist()),
            "fused_target_auroc": roc_auc(target["labels"].tolist(), fused_target.tolist()),
            "fused_rank_balanced_accuracy": balanced_accuracy(target["labels"], decisions),
        }

    white_decisions = rank_balanced_decisions(white_target, [target_name] * len(white_target))
    return {
        "source": source_name,
        "target": target_name,
        "white_target_auroc": roc_auc(target["labels"].tolist(), white_target.tolist()),
        "white_rank_balanced_accuracy": balanced_accuracy(target["labels"], white_decisions),
        "channels": channels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(JUDGE_FILES))
    parser.add_argument("target", choices=sorted(JUDGE_FILES))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.source, args.target, args.artifacts, args.seed), indent=2))


if __name__ == "__main__":
    main()
