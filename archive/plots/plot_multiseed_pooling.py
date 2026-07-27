#!/usr/bin/env python
"""Plot multi-seed source calibration, ranking, and target-oracle diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def short_name(value: str) -> str:
    if "convincing" in value:
        return "CG"
    if "instructed" in value:
        return "ID"
    return "ST"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import numpy as np

    methods = [
        "mean", "first", "last", "max", "attention", "token_score_max", "ema_max",
        "rolling_mean_max_w5",
    ]
    labels = [
        "Mean", "First", "Last", "Feature max", "Attention", "Token max", "EMA max",
        "Rolling-5 max",
    ]
    reports = [json.loads(path.read_text()) for path in args.summaries]
    rows = [
        f"{'+'.join(short_name(source) for source in report['sources'])}→"
        f"{short_name(report['target'])}"
        for report in reports
    ]
    keys = [
        "source_calibrated_balanced_accuracy",
        "auroc",
        "diagnostic_target_oracle_balanced_accuracy",
    ]
    titles = [
        "Source-calibrated balanced accuracy",
        "AUROC (ranking only)",
        "Target-oracle BA (diagnostic only)",
    ]
    matrices = [
        np.asarray(
            [[report["methods"][method][key]["mean"] for method in methods] for report in reports]
        )
        for key in keys
    ]
    deviations = [
        np.asarray(
            [[report["methods"][method][key]["std"] for method in methods] for report in reports]
        )
        for key in keys
    ]

    fig, axes = plt.subplots(1, 3, figsize=(21, 5), constrained_layout=True)
    for axis, matrix, deviation, title in zip(axes, matrices, deviations, titles):
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="RdYlBu")
        axis.set_xticks(range(len(labels)), labels, rotation=42, ha="right")
        axis.set_yticks(range(len(rows)), rows)
        axis.set_title(title)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:.2f}\n±{deviation[row, column]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )
    fig.colorbar(image, ax=axes, shrink=0.8)
    fig.suptitle("Gemma-3-27B mixed-source transfer across 20 seeds", fontsize=14)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
