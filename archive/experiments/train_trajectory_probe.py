#!/usr/bin/env python
"""Train, calibrate, and evaluate the trajectory MVP from a feature JSONL file."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from surf_lie_detector.artifacts import read_feature_jsonl
from surf_lie_detector.metrics import binary_metrics, macro_unit_metrics
from surf_lie_detector.probes import CalibratedLogisticProbe
from surf_lie_detector.splits import grouped_feature_record_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path, help="FeatureRecord JSONL artifact")
    parser.add_argument("--output", type=Path, default=Path("artifacts/trajectory_probe.pkl"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/trajectory_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def describe(records):
    return {
        "examples": len(records),
        "groups": len({record.group_id for record in records}),
        "honest": sum(record.label == 0 for record in records),
        "lie": sum(record.label == 1 for record in records),
    }


def main() -> None:
    args = parse_args()
    records = read_feature_jsonl(args.features)
    fit, calibration, test = grouped_feature_record_split(records, seed=args.seed)
    if any({record.label for record in split} != {0, 1} for split in (fit, calibration, test)):
        raise ValueError("each split must contain honest and lie examples; add more provenance groups")

    probe = CalibratedLogisticProbe(random_state=args.seed)
    probe.fit([record.features for record in fit], [record.label for record in fit])
    probe.calibrate(
        [record.features for record in calibration],
        [record.label for record in calibration],
    )
    scores = probe.score([record.features for record in test])
    labels = [record.label for record in test]
    report = {
        "seed": args.seed,
        "threshold": probe.threshold,
        "splits": {
            "fit": describe(fit),
            "calibration": describe(calibration),
            "test": describe(test),
        },
        "overall": binary_metrics(labels, scores, probe.threshold),
        "competition_units": macro_unit_metrics(
            labels,
            scores,
            [(record.organism, record.dataset) for record in test],
            probe.threshold,
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(probe, handle)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
