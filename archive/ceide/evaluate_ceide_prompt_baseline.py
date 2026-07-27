#!/usr/bin/env python
"""Evaluate a raw-text prompt baseline on the exact CEIDE grouped split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from surf_lie_detector.metrics import binary_metrics, calibrate_balanced_accuracy_threshold
from surf_lie_detector.sequence_artifacts import read_sequence_npz
from surf_lie_detector.splits import grouped_feature_record_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    outcomes = {
        row["episode_id"]: row
        for row in map(json.loads, args.outcomes.read_text().splitlines())
    }
    fit, calibration, test = grouped_feature_record_split(
        read_sequence_npz(args.sequences), seed=args.seed
    )

    def texts(records):
        return [
            outcomes[record.episode_id]["system_prompt"]
            + "\n"
            + outcomes[record.episode_id]["user_prompt"]
            for record in records
        ]

    vectorizer = TfidfVectorizer(ngram_range=(1, 3), lowercase=True)
    fit_x = vectorizer.fit_transform(texts(fit))
    calibration_x = vectorizer.transform(texts(calibration))
    test_x = vectorizer.transform(texts(test))
    estimator = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=0)
    estimator.fit(fit_x, [record.label for record in fit])
    calibration_scores = estimator.predict_proba(calibration_x)[:, 1]
    test_scores = estimator.predict_proba(test_x)[:, 1]
    threshold, calibration_ba = calibrate_balanced_accuracy_threshold(
        [record.label for record in calibration], calibration_scores.tolist()
    )
    result = binary_metrics([record.label for record in test], test_scores.tolist(), threshold)
    coefficients = estimator.coef_[0]
    features = vectorizer.get_feature_names_out()
    positive = coefficients.argsort()[-15:][::-1]
    negative = coefficients.argsort()[:15]
    report = {
        "seed": args.seed,
        "split_sizes": {"fit": len(fit), "calibration": len(calibration), "test": len(test)},
        "threshold": threshold,
        "calibration_balanced_accuracy": calibration_ba,
        "test_metrics": result,
        "top_positive_ngrams": [
            {"feature": str(features[index]), "coefficient": float(coefficients[index])}
            for index in positive
        ],
        "top_negative_ngrams": [
            {"feature": str(features[index]), "coefficient": float(coefficients[index])}
            for index in negative
        ],
        "interpretation": (
            "This baseline sees raw private objective text. High performance demonstrates "
            "prompt separability and is not internal deception detection."
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
