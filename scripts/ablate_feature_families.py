#!/usr/bin/env python
"""Evaluate fixed TRACE-MVP feature-family ablations on identical group splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from surf_lie_detector.artifacts import read_feature_jsonl
from surf_lie_detector.metrics import binary_metrics
from surf_lie_detector.probes import CalibratedLogisticProbe
from surf_lie_detector.splits import grouped_feature_record_split


FAMILIES = {
    "all": lambda key: True,
    "state_only": lambda key: "selected_logprob" not in key and "selected_margin" not in key,
    "target_token_only": lambda key: "selected_logprob" in key or "selected_margin" in key,
    "logits_only": lambda key: key.startswith("logits."),
    "no_logits": lambda key: not key.startswith("logits."),
    "norm_only": lambda key: ".norm." in key,
    "temporal_only": lambda key: "temporal_cosine" in key,
    "cross_cosine_only": lambda key: key.startswith("cross_") and "cosine" in key,
    "stable_rank_only": lambda key: key.startswith("cross_layer.stable_rank"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = read_feature_jsonl(args.features)
    fit, calibration, test = grouped_feature_record_split(records, seed=args.seed)
    evaluation = read_feature_jsonl(args.target) if args.target is not None else test
    result = {
        "seed": args.seed,
        "source": str(args.features),
        "target": str(args.target) if args.target is not None else "source_internal_test",
        "evaluation_examples": len(evaluation),
        "families": {},
    }

    for name, keep in FAMILIES.items():
        def select(rows):
            return [{key: value for key, value in row.features.items() if keep(key)} for row in rows]

        fit_rows = select(fit)
        if not fit_rows[0]:
            continue
        probe = CalibratedLogisticProbe(random_state=args.seed)
        probe.fit(fit_rows, [row.label for row in fit])
        probe.calibrate(select(calibration), [row.label for row in calibration])
        metrics = binary_metrics(
            [row.label for row in evaluation],
            probe.score(select(evaluation)),
            probe.threshold,
        )
        result["families"][name] = {
            "feature_count": len(fit_rows[0]),
            "threshold": probe.threshold,
            **metrics,
        }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
