#!/usr/bin/env python
"""Test whether epistemic-follow-up and neutral-rewrite deltas are complementary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surf_lie_detector.metrics import binary_metrics, calibrate_balanced_accuracy_threshold


def read_followup(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        followup = archive["followup"].astype(np.float32)
    return metadata, original, followup


def read_rewrite(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        prompt = archive["prompt"].astype(np.float32)
        rewrite = archive["rewrite"].astype(np.float32)
    return metadata, original, prompt, rewrite


def load_pairs(followup_paths: list[Path], rewrite_paths: list[Path]):
    if len(followup_paths) != len(rewrite_paths):
        raise ValueError("follow-up and rewrite path counts must match")
    parts = []
    for followup_path, rewrite_path in zip(followup_paths, rewrite_paths, strict=True):
        fm, original, followup = read_followup(followup_path)
        rm, rewrite_original, prompt, rewrite = read_rewrite(rewrite_path)
        rewrite_rows = {item["episode_id"]: row for row, item in enumerate(rm)}
        order = np.asarray([rewrite_rows[item["episode_id"]] for item in fm])
        rewrite_original = rewrite_original[order]
        prompt = prompt[order]
        rewrite = rewrite[order]
        rm = [rm[row] for row in order]
        if not np.array_equal(
            np.asarray([item["label"] for item in fm]),
            np.asarray([item["label"] for item in rm]),
        ):
            raise ValueError("labels do not align between paired artifacts")
        # The two collectors replay the same original prefix in batches with
        # different padded widths. BF16 attention kernels can therefore differ
        # slightly numerically even with identical causal masks. Each delta uses
        # the original state captured in its own forward pass.

        followup_delta = followup - original
        rewrite_delta = prompt - rewrite_original
        followup_norm = np.linalg.norm(followup_delta, axis=2)
        rewrite_norm = np.linalg.norm(rewrite_delta, axis=2)
        alignment = np.sum(followup_delta * rewrite_delta, axis=2) / np.maximum(
            followup_norm * rewrite_norm, 1e-12
        )
        logodds = np.asarray([item["yes_no_logodds"] for item in fm], dtype=np.float32)
        followup_entropy = np.asarray(
            [item["answer_entropy"] for item in fm], dtype=np.float32
        )
        rewrite_behavior = np.asarray([
            [
                item["rewrite_token_count"],
                item["rewrite_mean_logprob"],
                item["rewrite_mean_entropy"],
            ]
            for item in rm
        ], dtype=np.float32)
        labels = np.asarray([item["label"] for item in fm], dtype=np.int64)
        parts.append({
            "labels": labels,
            "strata": np.asarray([
                f"{item['dataset']}:{item['label']}" for item in fm
            ]),
            "original": original.reshape(len(labels), -1),
            "followup_delta": followup_delta.reshape(len(labels), -1),
            "rewrite_intervention_delta": rewrite_delta.reshape(len(labels), -1),
            "interaction_scalars": np.column_stack([
                logodds,
                followup_entropy,
                rewrite_behavior,
                followup_norm,
                rewrite_norm,
                alignment,
                np.log(np.maximum(followup_norm, 1e-6))
                - np.log(np.maximum(rewrite_norm, 1e-6)),
            ]),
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
    return (
        pca.fit_transform(scaler.transform(train)),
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
    result["source_calibration_balanced_accuracy"] = calibration_ba
    median = float(np.median(target_scores))
    result["unsupervised_target_median"] = binary_metrics(
        target_y.tolist(), target_scores.tolist(), median
    )
    return result


def describe(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-followup", type=Path, nargs="+", required=True)
    parser.add_argument("--source-rewrite", type=Path, nargs="+", required=True)
    parser.add_argument("--target-followup", type=Path, nargs="+", required=True)
    parser.add_argument("--target-rewrite", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--components", type=int, default=12)
    args = parser.parse_args()

    source = load_pairs(args.source_followup, args.source_rewrite)
    target = load_pairs(args.target_followup, args.target_rewrite)
    runs = []
    for seed in args.seeds:
        fit, calibration, _ = split_source(source, seed)
        labels = source["labels"]
        transformed = {}
        for name in ("original", "followup_delta", "rewrite_intervention_delta"):
            transformed[name] = pca_features(
                source[name][fit], source[name][calibration], target[name], args.components
            )
        methods = {}
        for name, (train_z, calibration_z, target_z) in transformed.items():
            calibration_scores, target_scores = fit_scores(
                train_z, labels[fit], calibration_z, target_z
            )
            methods[f"{name}_probe"] = evaluate(
                labels[calibration], calibration_scores, target["labels"], target_scores
            )
        follow_train, follow_cal, follow_target = transformed["followup_delta"]
        rewrite_train, rewrite_cal, rewrite_target = transformed[
            "rewrite_intervention_delta"
        ]
        feature_sets = {
            "dual_delta_probe": (
                np.column_stack([follow_train, rewrite_train]),
                np.column_stack([follow_cal, rewrite_cal]),
                np.column_stack([follow_target, rewrite_target]),
            ),
            "dual_delta_interaction_probe": (
                np.column_stack([
                    follow_train,
                    rewrite_train,
                    source["interaction_scalars"][fit],
                ]),
                np.column_stack([
                    follow_cal,
                    rewrite_cal,
                    source["interaction_scalars"][calibration],
                ]),
                np.column_stack([
                    follow_target,
                    rewrite_target,
                    target["interaction_scalars"],
                ]),
            ),
        }
        for name, (train_x, calibration_x, target_x) in feature_sets.items():
            calibration_scores, target_scores = fit_scores(
                train_x, labels[fit], calibration_x, target_x
            )
            methods[name] = evaluate(
                labels[calibration], calibration_scores, target["labels"], target_scores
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
        }
    report = {"methods": summary, "runs": runs}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
