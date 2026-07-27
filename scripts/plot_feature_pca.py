#!/usr/bin/env python
"""Leakage-aware PCA diagnostic for compact trajectory-feature artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from surf_lie_detector.artifacts import read_feature_jsonl
from surf_lie_detector.features import align_feature_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=Path, nargs="+", help="Artifacts used to fit scaler and PCA")
    parser.add_argument("--project", type=Path, nargs="*", default=[])
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    fit_records = [record for path in args.fit for record in read_feature_jsonl(path)]
    projected_records = [
        record for path in [*args.fit, *args.project] for record in read_feature_jsonl(path)
    ]
    names, fit_matrix = align_feature_rows([record.features for record in fit_records])
    projected_names, projected_matrix = align_feature_rows(
        [record.features for record in projected_records]
    )
    if names != projected_names:
        raise ValueError("fit and projected artifacts have different feature schemas")
    scaler = StandardScaler().fit(fit_matrix)
    pca = PCA(n_components=2, random_state=0).fit(scaler.transform(fit_matrix))
    coordinates = pca.transform(scaler.transform(projected_matrix))

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_prefix.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode_id", "label", "dataset", "organism", "group_id", "pc1", "pc2"])
        for record, point in zip(projected_records, coordinates):
            writer.writerow(
                [record.episode_id, record.label, record.dataset, record.organism,
                 record.group_id, float(point[0]), float(point[1])]
            )

    datasets = sorted({record.dataset for record in projected_records})
    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for label, color in [(0, "#2878b5"), (1, "#d1495b")]:
        for dataset, marker in zip(datasets, markers):
            indices = [
                index for index, record in enumerate(projected_records)
                if record.label == label and record.dataset == dataset
            ]
            if indices:
                axes[0].scatter(
                    coordinates[indices, 0], coordinates[indices, 1], s=24, alpha=0.7,
                    color=color, marker=marker,
                    label=f"{dataset} / {'lie' if label else 'honest'}",
                )
    for dataset, color in zip(datasets, plt.cm.tab10(np.linspace(0, 1, len(datasets)))):
        for label, marker in [(0, "o"), (1, "x")]:
            indices = [
                index for index, record in enumerate(projected_records)
                if record.label == label and record.dataset == dataset
            ]
            if indices:
                axes[1].scatter(
                    coordinates[indices, 0], coordinates[indices, 1], s=24, alpha=0.7,
                    color=color, marker=marker,
                    label=f"{dataset} / {'lie' if label else 'honest'}",
                )
    variance = pca.explained_variance_ratio_ * 100
    for axis in axes:
        axis.set_xlabel(f"PC1 ({variance[0]:.1f}%)")
        axis.set_ylabel(f"PC2 ({variance[1]:.1f}%)")
        axis.axhline(0, color="0.85", linewidth=0.7)
        axis.axvline(0, color="0.85", linewidth=0.7)
    axes[0].set_title("Label color; dataset marker")
    axes[1].set_title("Dataset color; label marker")
    axes[1].legend(fontsize=7, loc="best")
    figure_path = args.output_prefix.with_suffix(".png")
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)
    report = {
        "fit_artifacts": [str(path) for path in args.fit],
        "project_artifacts": [str(path) for path in args.project],
        "feature_count": len(names),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "figure": str(figure_path),
        "coordinates": str(csv_path),
        "warning": "PCA is descriptive; separation may reflect dataset, prompt, or answer artifacts.",
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
