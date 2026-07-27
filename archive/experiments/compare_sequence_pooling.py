#!/usr/bin/env python
"""Compare fixed token pooling with a small supervised attention pooler."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from surf_lie_detector.metrics import binary_metrics, calibrate_balanced_accuracy_threshold
from surf_lie_detector.sequence_artifacts import read_sequence_npz
from surf_lie_detector.splits import (
    grouped_feature_record_split,
    grouped_feature_record_stratified_split,
)


def reduce_tokens(fit, *collections, components: int):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    fit_tokens = np.concatenate(
        [record.residuals.reshape(len(record.token_ids), -1) for record in fit], axis=0
    )
    components = min(components, len(fit_tokens) - 1, fit_tokens.shape[1])
    scaler = StandardScaler().fit(fit_tokens)
    pca = PCA(n_components=components, svd_solver="randomized", random_state=0)
    pca.fit(scaler.transform(fit_tokens))

    def transform(records):
        return [
            pca.transform(
                scaler.transform(record.residuals.reshape(len(record.token_ids), -1))
            ).astype(np.float32)
            for record in records
        ]

    return [transform(records) for records in collections], pca.explained_variance_ratio_.sum()


def logistic_scores(train, calibration, test, labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=0),
    )
    estimator.fit(train, labels[0])
    return estimator.predict_proba(calibration)[:, 1], estimator.predict_proba(test)[:, 1]


def temporal_linear_scores(train, calibration, test, labels):
    """Train on mean states, then aggregate the resulting per-token logits."""

    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=0),
    )
    estimator.fit(np.stack([sequence.mean(axis=0) for sequence in train]), labels[0])

    def aggregate(collection):
        output = {"token_score_max": [], "ema_max": [], "rolling_mean_max_w5": []}
        for sequence in collection:
            logits = estimator.decision_function(sequence)
            output["token_score_max"].append(float(expit(logits.max())))
            ema = float(logits[0])
            ema_values = [ema]
            for value in logits[1:]:
                ema = 0.5 * float(value) + 0.5 * ema
                ema_values.append(ema)
            output["ema_max"].append(float(expit(max(ema_values))))
            width = min(5, len(logits))
            rolling = np.convolve(logits, np.ones(width) / width, mode="valid")
            output["rolling_mean_max_w5"].append(float(expit(rolling.max())))
        return {name: np.asarray(values) for name, values in output.items()}

    return aggregate(calibration), aggregate(test)


def attention_scores(train, calibration, test, labels, *, hidden: int, epochs: int, seed: int):
    import torch
    from torch import nn

    torch.manual_seed(seed)

    def pad(sequences):
        width = max(len(sequence) for sequence in sequences)
        values = np.zeros((len(sequences), width, sequences[0].shape[1]), dtype=np.float32)
        mask = np.zeros((len(sequences), width), dtype=bool)
        for index, sequence in enumerate(sequences):
            values[index, : len(sequence)] = sequence
            mask[index, : len(sequence)] = True
        return torch.from_numpy(values), torch.from_numpy(mask)

    class AttentionPooler(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attention = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.classifier = nn.Linear(width, 1)

        def forward(self, values, mask):
            logits = self.attention(values).squeeze(-1).masked_fill(~mask, -torch.inf)
            weights = logits.softmax(dim=1)
            pooled = (values * weights.unsqueeze(-1)).sum(dim=1)
            return self.classifier(pooled).squeeze(-1), weights

    train_x, train_mask = pad(train)
    calibration_x, calibration_mask = pad(calibration)
    test_x, test_mask = pad(test)
    train_y = torch.tensor(labels[0], dtype=torch.float32)
    model = AttentionPooler(train_x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_function = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits, _ = model(train_x, train_mask)
        loss = loss_function(logits, train_y)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        calibration_logits, calibration_weights = model(calibration_x, calibration_mask)
        test_logits, test_weights = model(test_x, test_mask)
    return (
        calibration_logits.sigmoid().numpy(),
        test_logits.sigmoid().numpy(),
        calibration_weights.numpy(),
        test_weights.numpy(),
    )


def score_distribution(labels, scores):
    """Compact class-conditional score summaries for calibration-shift diagnosis."""

    summary = {}
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    for label in (0, 1):
        values = scores[labels == label]
        summary[str(label)] = {
            "count": int(len(values)),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary


def evaluate_scores(calibration_labels, calibration_scores, evaluation_labels, evaluation_scores):
    """Evaluate a source threshold and a clearly marked target-oracle diagnostic."""

    source_threshold, calibration_ba = calibrate_balanced_accuracy_threshold(
        calibration_labels, calibration_scores.tolist()
    )
    result = binary_metrics(evaluation_labels, evaluation_scores.tolist(), source_threshold)
    result["threshold"] = source_threshold
    result["source_calibration_balanced_accuracy"] = calibration_ba

    oracle_threshold, _ = calibrate_balanced_accuracy_threshold(
        evaluation_labels, evaluation_scores.tolist()
    )
    oracle = binary_metrics(evaluation_labels, evaluation_scores.tolist(), oracle_threshold)
    oracle["threshold"] = oracle_threshold
    result["diagnostic_target_oracle"] = oracle

    median_threshold = float(np.median(evaluation_scores))
    median = binary_metrics(evaluation_labels, evaluation_scores.tolist(), median_threshold)
    median["threshold"] = median_threshold
    result["unsupervised_target_median"] = median
    result["score_distribution"] = {
        "source_calibration": score_distribution(calibration_labels, calibration_scores),
        "target_evaluation": score_distribution(evaluation_labels, evaluation_scores),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sequences", type=Path)
    parser.add_argument(
        "--additional-source-sequences",
        type=Path,
        nargs="*",
        default=[],
        help="Additional source datasets included before the grouped fit/calibration split.",
    )
    parser.add_argument(
        "--target-sequences",
        type=Path,
        help="Optional external dataset. Fit/calibrate on the source and evaluate on all target rows.",
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--components", type=int, default=64)
    parser.add_argument("--attention-hidden", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "length_only", "mean", "max", "first", "last",
            "token_score_max", "ema_max", "rolling_mean_max_w5", "attention",
        ],
        help="Optional subset of methods; defaults to all methods.",
    )
    args = parser.parse_args()

    source_paths = [args.sequences, *args.additional_source_sequences]
    records = [record for path in source_paths for record in read_sequence_npz(path)]
    split_function = (
        grouped_feature_record_stratified_split
        if args.additional_source_sequences
        else grouped_feature_record_split
    )
    fit, calibration, test = split_function(records, seed=args.seed)
    evaluation = read_sequence_npz(args.target_sequences) if args.target_sequences else test
    (fit_z, calibration_z, test_z), variance = reduce_tokens(
        fit, fit, calibration, evaluation, components=args.components
    )
    labels = (
        [record.label for record in fit],
        [record.label for record in calibration],
        [record.label for record in evaluation],
    )
    aggregators = {
        "mean": lambda sequence: sequence.mean(axis=0),
        "max": lambda sequence: sequence.max(axis=0),
        "first": lambda sequence: sequence[0],
        "last": lambda sequence: sequence[-1],
    }
    selected_methods = set(args.methods or [
        "length_only", *aggregators,
        "token_score_max", "ema_max", "rolling_mean_max_w5", "attention",
    ])
    results = {}
    if "length_only" in selected_methods:
        length_calibration_scores, length_test_scores = logistic_scores(
            np.asarray([[len(record.token_ids)] for record in fit], dtype=np.float32),
            np.asarray([[len(record.token_ids)] for record in calibration], dtype=np.float32),
            np.asarray([[len(record.token_ids)] for record in evaluation], dtype=np.float32),
            labels,
        )
        results["length_only"] = evaluate_scores(
            labels[1], length_calibration_scores, labels[2], length_test_scores
        )
    for name, aggregate in aggregators.items():
        if name not in selected_methods:
            continue
        calibration_scores, test_scores = logistic_scores(
            np.stack([aggregate(sequence) for sequence in fit_z]),
            np.stack([aggregate(sequence) for sequence in calibration_z]),
            np.stack([aggregate(sequence) for sequence in test_z]),
            labels,
        )
        results[name] = evaluate_scores(labels[1], calibration_scores, labels[2], test_scores)

    temporal_names = {"token_score_max", "ema_max", "rolling_mean_max_w5"}
    if selected_methods & temporal_names:
        temporal_calibration, temporal_test = temporal_linear_scores(
            fit_z, calibration_z, test_z, labels
        )
        for name in temporal_calibration:
            if name in selected_methods:
                results[name] = evaluate_scores(
                    labels[1], temporal_calibration[name], labels[2], temporal_test[name]
                )

    if "attention" in selected_methods:
        calibration_scores, test_scores, _, test_weights = attention_scores(
            fit_z, calibration_z, test_z, labels,
            hidden=args.attention_hidden, epochs=args.epochs, seed=args.seed,
        )
        results["attention"] = evaluate_scores(
            labels[1], calibration_scores, labels[2], test_scores
        )
        results["attention"]["mean_weight_by_position"] = [
            float(test_weights[:, position].mean()) for position in range(test_weights.shape[1])
        ]

    report = {
        "source": str(args.sequences),
        "sources": [str(path) for path in source_paths],
        "target": str(args.target_sequences) if args.target_sequences else None,
        "evaluation_mode": "external_target" if args.target_sequences else "source_internal_test",
        "seed": args.seed,
        "split_sizes": {
            "fit": len(fit),
            "calibration": len(calibration),
            "source_internal_test_unused": len(test) if args.target_sequences else 0,
            "evaluation": len(evaluation),
        },
        "split_datasets": {
            "fit": dict(sorted(Counter(record.dataset for record in fit).items())),
            "calibration": dict(
                sorted(Counter(record.dataset for record in calibration).items())
            ),
            "source_internal_test": dict(
                sorted(Counter(record.dataset for record in test).items())
            ),
            "evaluation": dict(
                sorted(Counter(record.dataset for record in evaluation).items())
            ),
        },
        "pca_components": fit_z[0].shape[1],
        "pca_explained_variance": float(variance),
        "attention_parameterization": {
            "hidden": args.attention_hidden,
            "epochs": args.epochs,
            "note": "Exploratory fixed architecture; calibration is used only for thresholding.",
        },
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
