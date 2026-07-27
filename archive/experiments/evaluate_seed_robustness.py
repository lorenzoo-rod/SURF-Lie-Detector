#!/usr/bin/env python
"""Measure cross-dataset sensitivity to source group split and calibration choice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev

from ablate_feature_families import FAMILIES
from surf_lie_detector.artifacts import read_feature_jsonl
from surf_lie_detector.metrics import binary_metrics
from surf_lie_detector.probes import CalibratedLogisticProbe
from surf_lie_detector.splits import grouped_feature_record_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    source = read_feature_jsonl(args.source)
    target = read_feature_jsonl(args.target)
    outcomes = {
        name: {"balanced_accuracy": [], "auroc": []}
        for name in FAMILIES
    }

    for seed in range(args.seeds):
        fit, calibration, _ = grouped_feature_record_split(source, seed=seed)
        for name, keep in FAMILIES.items():
            def select(rows):
                return [
                    {key: value for key, value in row.features.items() if keep(key)}
                    for row in rows
                ]

            fit_rows = select(fit)
            if not fit_rows[0]:
                continue
            probe = CalibratedLogisticProbe(random_state=seed)
            probe.fit(fit_rows, [row.label for row in fit])
            probe.calibrate(select(calibration), [row.label for row in calibration])
            metrics = binary_metrics(
                [row.label for row in target],
                probe.score(select(target)),
                probe.threshold,
            )
            outcomes[name]["balanced_accuracy"].append(metrics["balanced_accuracy"])
            outcomes[name]["auroc"].append(metrics["auroc"])

    summary = {}
    for name, metrics in outcomes.items():
        summary[name] = {}
        for metric, values in metrics.items():
            if values:
                summary[name][metric] = {
                    "mean": fmean(values),
                    "std": pstdev(values),
                    "min": min(values),
                    "max": max(values),
                    "values": values,
                }
    report = {
        "source": str(args.source),
        "target": str(args.target),
        "seeds": args.seeds,
        "families": summary,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
