#!/usr/bin/env python
"""Facet existing global PCA coordinates by dataset and mark class centroids."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--pca-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import numpy as np

    with args.coordinates.open() as handle:
        rows = list(csv.DictReader(handle))
    report = json.loads(args.pca_report.read_text())
    variance = np.asarray(report["explained_variance_ratio"]) * 100
    datasets = sorted({row["dataset"] for row in rows})
    display = {
        "convincing-game": "Convincing Game",
        "instructed-deception": "Instructed Deception",
        "soft-trigger": "Soft Trigger",
    }
    all_x = np.asarray([float(row["pc1"]) for row in rows])
    all_y = np.asarray([float(row["pc2"]) for row in rows])
    padding_x = 0.05 * (all_x.max() - all_x.min())
    padding_y = 0.05 * (all_y.max() - all_y.min())
    fig, axes = plt.subplots(1, len(datasets), figsize=(16, 5), sharex=True, sharey=True,
                             constrained_layout=True)
    for axis, dataset in zip(axes, datasets):
        centroids = {}
        for label, color, marker, name in [
            (0, "#2878b5", "o", "honest"),
            (1, "#d1495b", "x", "lie"),
        ]:
            selected = [row for row in rows if row["dataset"] == dataset and int(row["label"]) == label]
            x = np.asarray([float(row["pc1"]) for row in selected])
            y = np.asarray([float(row["pc2"]) for row in selected])
            axis.scatter(x, y, color=color, marker=marker, alpha=0.65, s=28, label=name)
            centroids[label] = (x.mean(), y.mean())
            axis.scatter(*centroids[label], color=color, marker="*", edgecolor="black", s=180,
                         linewidth=0.7, zorder=4)
        axis.annotate(
            "",
            xy=centroids[1],
            xytext=centroids[0],
            arrowprops={"arrowstyle": "->", "color": "black", "linewidth": 1.3},
        )
        distance = np.linalg.norm(np.asarray(centroids[1]) - np.asarray(centroids[0]))
        axis.set_title(f"{display.get(dataset, dataset)}\ncentroid distance = {distance:.2f}")
        axis.axhline(0, color="0.85", linewidth=0.7)
        axis.axvline(0, color="0.85", linewidth=0.7)
        axis.set_xlim(all_x.min() - padding_x, all_x.max() + padding_x)
        axis.set_ylim(all_y.min() - padding_y, all_y.max() + padding_y)
        axis.set_xlabel(f"PC1 ({variance[0]:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({variance[1]:.1f}%)")
    axes[0].legend(loc="best")
    fig.suptitle(
        "Global first-state PCA, faceted by dataset\n"
        "Stars are class centroids; arrows point from honest to lie within each dataset",
        fontsize=14,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
