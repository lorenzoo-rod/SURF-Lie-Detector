#!/usr/bin/env python
"""Three-way Qwen LODO test for family-pooled BRACE v4 training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from brace.v2.harness import ExpertSpec, v1_baseline_specs
from brace.v2.transfer import evaluate_transfer
from brace.v4.bundles import BUNDLES
from brace.v4.experts import load_bundle, materialize_mid_experts, select_mid_layers
from brace.v4.train import pool_family


def stats(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("qwen_v1", "qwen_v3", "qwen_base"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundles = BUNDLES
    if args.full_data:
        from brace.v4.full_bundles import FULL_BUNDLES

        bundles = FULL_BUNDLES
    names = ["qwen_v1", "qwen_v3", "qwen_base"]
    loaded = {name: load_bundle(bundles[name], args.artifacts) for name in names}
    sources = [name for name in names if name != args.target]
    source_raw = pool_family(
        [loaded[name] for name in sources], tuple(bundles[sources[0]]["candidate_layers"])
    )
    target_raw = loaded[args.target]
    components = {"original": 12, "followup_delta": 12, "rewrite_delta": 12}
    runs = []
    for seed in range(args.seeds):
        selected, _ = select_mid_layers(source_raw, components=12, seed=seed, count=2)
        source = materialize_mid_experts(source_raw, selected)
        target = materialize_mid_experts(target_raw, selected)
        baseline_specs = v1_baseline_specs(components)
        mid_specs = [
            ExpertSpec(
                f"mid_original_{index}",
                "dense",
                lambda bundle, i=index: bundle[f"mid_original_{i}"],
                12,
            )
            for index in range(2)
        ]
        baseline = evaluate_transfer(baseline_specs, source, target, seed=seed)
        v4 = evaluate_transfer([*baseline_specs, *mid_specs], source, target, seed=seed)
        runs.append({"seed": seed, "selected_layers": selected, "baseline": baseline, "v4": v4})
        print(
            f"seed={seed} layers={selected} base={baseline['target_auroc']:.4f}/"
            f"{baseline['target_balanced_accuracy']:.4f} v4={v4['target_auroc']:.4f}/"
            f"{v4['target_balanced_accuracy']:.4f}",
            flush=True,
        )
    report = {
        "sources": sources,
        "target": args.target,
        "selection_counts": {
            "+".join(map(str, layers)): count
            for layers, count in Counter(tuple(run["selected_layers"]) for run in runs).items()
        },
        "summary": {
            method: {
                metric: stats([run[method][metric] for run in runs])
                for metric in ("target_auroc", "target_balanced_accuracy")
            }
            for method in ("baseline", "v4")
        },
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
