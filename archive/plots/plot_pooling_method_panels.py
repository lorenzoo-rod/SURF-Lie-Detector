#!/usr/bin/env python
"""Plot one 20-seed transfer-performance panel for each pooling method."""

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

    reports = [json.loads(path.read_text()) for path in args.summaries]
    transfers = [
        f"{'+'.join(short_name(source) for source in report['sources'])}\n→ {short_name(report['target'])}"
        for report in reports
    ]
    methods = [
        ("mean", "Mean pooling"),
        ("first", "First state"),
        ("last", "Last state"),
        ("max", "Feature-wise max"),
        ("attention", "Learned attention"),
        ("token_score_max", "Maximum token score"),
        ("ema_max", "Maximum EMA score"),
        ("rolling_mean_max_w5", "Maximum rolling-5 score"),
    ]
    metrics = [
        ("source_calibrated_balanced_accuracy", "Valid BA", "#2878b5"),
        ("auroc", "AUROC", "#e28e2c"),
        ("diagnostic_target_oracle_balanced_accuracy", "Oracle BA*", "#8a8a8a"),
    ]
    x = np.arange(len(reports))
    width = 0.24
    fig, axes = plt.subplots(4, 2, figsize=(13, 16), sharey=True, constrained_layout=True)
    for axis, (method, title) in zip(axes.flat, methods):
        for metric_index, (metric, label, color) in enumerate(metrics):
            means = [report["methods"][method][metric]["mean"] for report in reports]
            deviations = [report["methods"][method][metric]["std"] for report in reports]
            positions = x + (metric_index - 1) * width
            axis.bar(positions, means, width, color=color, label=label, alpha=0.9)
            axis.errorbar(
                positions,
                means,
                yerr=deviations,
                fmt="none",
                ecolor="black",
                elinewidth=0.8,
                capsize=2,
            )
        axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        axis.set_title(title)
        axis.set_xticks(x, transfers)
        axis.set_ylim(0, 1.08)
        axis.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(loc="upper left", fontsize=8, ncol=3)
    fig.suptitle(
        "Gemma-3-27B pooling transfer: mean ± SD over 20 seeds\n"
        "*Target-oracle BA uses target labels and is diagnostic only",
        fontsize=15,
    )
    fig.supylabel("Score")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
