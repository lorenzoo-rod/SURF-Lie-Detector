#!/usr/bin/env python
"""Test whether diverse family-pooled training improves held-out construction transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v1.bundles import BUNDLES, EXPERTS
from brace.v1.experts import load_bundle
from brace.v2.harness import v1_baseline_specs
from brace.v2.transfer import evaluate_transfer


def pooled_bundle(bundles: dict[str, dict], names: list[str]) -> dict:
    result = {
        key: np.concatenate([bundles[name][key] for name in names])
        for key in (*EXPERTS, "labels")
    }
    result["layers"] = bundles[names[0]]["layers"]
    return result


def summarize(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    names = ["qwen_v1", "qwen_v3", "qwen_base"]
    bundles = {name: load_bundle(BUNDLES[name], args.artifacts) for name in names}
    components = {"original": 12, "followup_delta": 12, "rewrite_delta": 12}
    specs = v1_baseline_specs(components)
    runs = {}
    for target in names:
        sources = [name for name in names if name != target]
        key = f"{'+'.join(sources)}->{target}"
        runs[key] = []
        source = pooled_bundle(bundles, sources)
        for seed in range(args.seeds):
            result = evaluate_transfer(specs, source, bundles[target], seed=seed)
            runs[key].append(result)
            print(
                f"{key} seed={seed} AUROC={result['target_auroc']:.4f} "
                f"BA={result['target_balanced_accuracy']:.4f}",
                flush=True,
            )

    report = {
        "method": "same four BRACE experts trained on the two non-target Qwen constructions",
        "seeds": args.seeds,
        "runs": runs,
        "summary": {
            key: {
                metric: summarize([run[metric] for run in values])
                for metric in ("target_auroc", "target_balanced_accuracy")
            }
            for key, values in runs.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
