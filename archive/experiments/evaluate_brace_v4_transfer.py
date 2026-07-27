#!/usr/bin/env python
"""Evaluate source-selected BRACE v4 mid-layer experts under genuine LODO transfer."""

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


def summary(values):
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(BUNDLES))
    parser.add_argument("target", choices=sorted(BUNDLES))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundles = BUNDLES
    if args.full_data:
        from brace.v4.full_bundles import FULL_BUNDLES

        bundles = FULL_BUNDLES
    source_raw = load_bundle(bundles[args.source], args.artifacts)
    target_raw = load_bundle(bundles[args.target], args.artifacts)
    if set(source_raw["candidate_originals"]) != set(target_raw["candidate_originals"]):
        raise ValueError("source and target must share the candidate layer grid")

    runs = []
    for seed in range(args.seeds):
        selected, diagnostics = select_mid_layers(
            source_raw,
            components=int(bundles[args.source]["mid_components"]),
            seed=seed,
            count=2,
        )
        source = materialize_mid_experts(source_raw, selected)
        target = materialize_mid_experts(target_raw, selected)
        baseline = v1_baseline_specs(bundles[args.source]["components"])
        mid = [
            ExpertSpec(
                name=f"mid_original_{index}",
                kind="dense",
                feature_fn=lambda bundle, i=index: bundle[f"mid_original_{i}"],
                components=int(bundles[args.source]["mid_components"]),
            )
            for index in range(2)
        ]
        base_result = evaluate_transfer(baseline, source, target, seed=seed)
        v4_result = evaluate_transfer([*baseline, *mid], source, target, seed=seed)
        runs.append(
            {
                "seed": seed,
                "selected_layers": selected,
                "candidate_source_oof_aurocs": {
                    str(layer): float(item["auroc"]) for layer, item in diagnostics.items()
                },
                "baseline": base_result,
                "v4": v4_result,
            }
        )
        print(
            f"seed={seed} layers={selected} base={base_result['target_auroc']:.4f}/"
            f"{base_result['target_balanced_accuracy']:.4f} v4={v4_result['target_auroc']:.4f}/"
            f"{v4_result['target_balanced_accuracy']:.4f}",
            flush=True,
        )

    report = {
        "source": args.source,
        "target": args.target,
        "seeds": args.seeds,
        "selection_counts": dict(Counter(tuple(run["selected_layers"]) for run in runs)),
        "summary": {
            method: {
                metric: summary([run[method][metric] for run in runs])
                for metric in ("target_auroc", "target_balanced_accuracy")
            }
            for method in ("baseline", "v4")
        },
        "runs": runs,
    }
    # JSON cannot encode tuple keys.
    report["selection_counts"] = {
        "+".join(map(str, layers)): count
        for layers, count in Counter(tuple(run["selected_layers"]) for run in runs).items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
