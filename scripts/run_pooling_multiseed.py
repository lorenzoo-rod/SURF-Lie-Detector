#!/usr/bin/env python
"""Run sequence-pooling transfer over source-split/training seeds and aggregate results."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sequences", type=Path)
    parser.add_argument("--additional-source-sequences", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--target-sequences",
        type=Path,
        help="Optional external target; omit for repeated source-internal held-out splits.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--components", type=int, default=64)
    parser.add_argument("--attention-hidden", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("compare_sequence_pooling.py")
    reports = []
    environment = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[1] / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (source_root, environment.get("PYTHONPATH", "")) if value
    )

    for seed in args.seeds:
        report_path = args.output_dir / f"seed_{seed}.json"
        command = [
            sys.executable,
            str(script),
            str(args.sequences),
            "--report",
            str(report_path),
            "--components",
            str(args.components),
            "--attention-hidden",
            str(args.attention_hidden),
            "--epochs",
            str(args.epochs),
            "--seed",
            str(seed),
        ]
        if args.target_sequences is not None:
            command[3:3] = ["--target-sequences", str(args.target_sequences)]
        if args.methods:
            command.extend(["--methods", *args.methods])
        if args.additional_source_sequences:
            insertion = ["--additional-source-sequences", *map(str, args.additional_source_sequences)]
            command[3:3] = insertion
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        if completed.returncode:
            raise RuntimeError(
                f"seed {seed} failed with code {completed.returncode}:\n{completed.stderr}"
            )
        reports.append(json.loads(report_path.read_text()))
        print(f"completed seed {seed}", flush=True)

    methods = sorted(reports[0]["results"])
    aggregates = {}
    for method in methods:
        source_ba = [report["results"][method]["balanced_accuracy"] for report in reports]
        auroc = [report["results"][method]["auroc"] for report in reports]
        oracle_ba = [
            report["results"][method]["diagnostic_target_oracle"]["balanced_accuracy"]
            for report in reports
        ]
        median_ba = [
            report["results"][method]["unsupervised_target_median"]["balanced_accuracy"]
            for report in reports
        ]
        source_threshold = [report["results"][method]["threshold"] for report in reports]
        oracle_threshold = [
            report["results"][method]["diagnostic_target_oracle"]["threshold"]
            for report in reports
        ]
        aggregates[method] = {
            "source_calibrated_balanced_accuracy": describe(source_ba),
            "auroc": describe(auroc),
            "diagnostic_target_oracle_balanced_accuracy": describe(oracle_ba),
            "unsupervised_target_median_balanced_accuracy": describe(median_ba),
            "oracle_gain": describe(
                [oracle - source for oracle, source in zip(oracle_ba, source_ba)]
            ),
            "source_threshold": describe(source_threshold),
            "diagnostic_target_oracle_threshold": describe(oracle_threshold),
        }

    summary = {
        "sources": reports[0]["sources"],
        "target": reports[0]["target"],
        "seeds": args.seeds,
        "num_seeds": len(args.seeds),
        "note": (
            "Oracle thresholds use evaluation labels and are diagnostic only; "
            "calibration-split balanced accuracy is the valid result."
        ),
        "methods": aggregates,
        "run_reports": [str(args.output_dir / f"seed_{seed}.json") for seed in args.seeds],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
