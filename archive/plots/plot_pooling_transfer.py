#!/usr/bin/env python
"""Plot balanced-accuracy and AUROC heatmaps from pooling transfer reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import numpy as np

    methods = [
        "mean", "first", "last", "max", "attention", "token_score_max", "ema_max",
        "rolling_mean_max_w5",
    ]
    labels = ["Mean", "First", "Last", "Feature max", "Attention", "Token max", "EMA max", "Rolling-5 max"]
    rows = []
    names = []
    for path in args.reports:
        report = json.loads(path.read_text())
        sources = [Path(value).name for value in report.get("sources", [report["source"]])]
        target = Path(report["target"]).name
        short = lambda value: ("CG" if "convincing" in value else "ID" if "instructed" in value else "ST")
        names.append(f"{'+'.join(short(source) for source in sources)}→{short(target)}")
        rows.append(report["results"])
    matrices = [
        np.asarray([[row[method][metric] for method in methods] for row in rows])
        for metric in ("balanced_accuracy", "auroc")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
    for axis, matrix, title in zip(axes, matrices, ["Calibrated balanced accuracy", "AUROC (ranking only)"]):
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="RdYlBu")
        axis.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
        axis.set_yticks(range(len(names)), names)
        axis.set_title(title)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes, shrink=0.8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
