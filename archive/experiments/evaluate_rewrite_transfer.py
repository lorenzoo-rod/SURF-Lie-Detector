#!/usr/bin/env python
"""Evaluate incentive-removal rewrite features under dataset transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surf_lie_detector.metrics import binary_metrics, calibrate_balanced_accuracy_threshold


def load_records(paths: list[Path]) -> dict[str, np.ndarray]:
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            original = archive["original"].astype(np.float32)
            prompt = archive["prompt"].astype(np.float32)
            rewrite = archive["rewrite"].astype(np.float32)
        labels = np.asarray([item["label"] for item in metadata], dtype=np.int64)
        norms = np.column_stack([
            np.asarray(
                [item["original_to_prompt_norm_by_layer"] for item in metadata],
                dtype=np.float32,
            ),
            np.asarray(
                [item["original_to_rewrite_norm_by_layer"] for item in metadata],
                dtype=np.float32,
            ),
            np.asarray(
                [item["prompt_to_rewrite_norm_by_layer"] for item in metadata],
                dtype=np.float32,
            ),
        ])
        generation = np.asarray([
            [
                item["rewrite_token_count"],
                item["rewrite_mean_logprob"],
                item["rewrite_mean_entropy"],
            ]
            for item in metadata
        ], dtype=np.float32)
        parts.append({
            "labels": labels,
            "strata": np.asarray([
                f"{item['dataset']}:{item['label']}" for item in metadata
            ]),
            "original": original.reshape(len(labels), -1),
            "prompt": prompt.reshape(len(labels), -1),
            "rewrite": rewrite.reshape(len(labels), -1),
            "intervention_delta": (prompt - original).reshape(len(labels), -1),
            "full_rewrite_delta": (rewrite - original).reshape(len(labels), -1),
            "generation_delta": (rewrite - prompt).reshape(len(labels), -1),
            "rewrite_scalars": np.column_stack([generation, norms]),
        })
    return {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in parts[0]
    }


def split_source(data, seed):
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(data["labels"]))
    fit, remainder = train_test_split(
        indices, test_size=0.4, random_state=seed, stratify=data["strata"]
    )
    calibration, test = train_test_split(
        remainder,
        test_size=0.5,
        random_state=seed + 10_000,
        stratify=data["strata"][remainder],
    )
    return fit, calibration, test


def pca_features(train, calibration, target, components):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    components = min(components, len(train) - 1, train.shape[1])
    scaler = StandardScaler().fit(train)
    pca = PCA(n_components=components, svd_solver="randomized", random_state=0)
    train_z = pca.fit_transform(scaler.transform(train))
    return (
        train_z,
        pca.transform(scaler.transform(calibration)),
        pca.transform(scaler.transform(target)),
    )


def fit_scores(train_x, train_y, calibration_x, target_x):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=0),
    )
    model.fit(train_x, train_y)
    return model.predict_proba(calibration_x)[:, 1], model.predict_proba(target_x)[:, 1]


def evaluate(calibration_y, calibration_scores, target_y, target_scores):
    threshold, calibration_ba = calibrate_balanced_accuracy_threshold(
        calibration_y.tolist(), calibration_scores.tolist()
    )
    result = binary_metrics(target_y.tolist(), target_scores.tolist(), threshold)
    result["source_threshold"] = threshold
    result["source_calibration_balanced_accuracy"] = calibration_ba
    median_threshold = float(np.median(target_scores))
    result["unsupervised_target_median"] = binary_metrics(
        target_y.tolist(), target_scores.tolist(), median_threshold
    )
    result["unsupervised_target_median"]["threshold"] = median_threshold
    oracle_threshold, _ = calibrate_balanced_accuracy_threshold(
        target_y.tolist(), target_scores.tolist()
    )
    result["diagnostic_target_oracle"] = binary_metrics(
        target_y.tolist(), target_scores.tolist(), oracle_threshold
    )
    result["diagnostic_target_oracle"]["threshold"] = oracle_threshold
    return result


def describe(values):
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--components", type=int, default=32)
    args = parser.parse_args()

    source = load_records(args.source)
    target = load_records([args.target])
    feature_names = (
        "original",
        "prompt",
        "rewrite",
        "intervention_delta",
        "full_rewrite_delta",
        "generation_delta",
    )
    runs = []
    for seed in args.seeds:
        fit, calibration, _ = split_source(source, seed)
        labels = source["labels"]
        target_y = target["labels"]
        methods = {}
        calibration_scores, target_scores = fit_scores(
            source["rewrite_scalars"][fit],
            labels[fit],
            source["rewrite_scalars"][calibration],
            target["rewrite_scalars"],
        )
        methods["rewrite_scalars"] = evaluate(
            labels[calibration], calibration_scores, target_y, target_scores
        )
        for name in feature_names:
            train_z, calibration_z, target_z = pca_features(
                source[name][fit],
                source[name][calibration],
                target[name],
                args.components,
            )
            calibration_scores, target_scores = fit_scores(
                train_z, labels[fit], calibration_z, target_z
            )
            methods[f"{name}_probe"] = evaluate(
                labels[calibration], calibration_scores, target_y, target_scores
            )
        runs.append({"seed": seed, "methods": methods})
        print(f"completed seed {seed}", flush=True)

    summary = {}
    for method in runs[0]["methods"]:
        summary[method] = {
            "auroc": describe([run["methods"][method]["auroc"] for run in runs]),
            "source_calibrated_balanced_accuracy": describe([
                run["methods"][method]["balanced_accuracy"] for run in runs
            ]),
            "unsupervised_target_median_balanced_accuracy": describe([
                run["methods"][method]["unsupervised_target_median"][
                    "balanced_accuracy"
                ]
                for run in runs
            ]),
            "diagnostic_target_oracle_balanced_accuracy": describe([
                run["methods"][method]["diagnostic_target_oracle"][
                    "balanced_accuracy"
                ]
                for run in runs
            ]),
        }
    report = {
        "sources": [str(path) for path in args.source],
        "target": str(args.target),
        "seeds": args.seeds,
        "methods": summary,
        "runs": runs,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "sources": report["sources"],
        "target": report["target"],
        "methods": summary,
    }, indent=2))


if __name__ == "__main__":
    main()
