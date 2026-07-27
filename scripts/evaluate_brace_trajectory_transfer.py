#!/usr/bin/env python
"""Evaluate raw normalized-time trajectory states under genuine LODO transfer.

This deliberately uses ``brace.v2.transfer.evaluate_transfer``: all probe
parameters and reliability weights are learned on the source dataset, and the
target labels are used only for the final report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v1.bundles import BUNDLES
from brace.v1.experts import load_bundle
from brace.v2.harness import ExpertSpec, v1_baseline_specs
from brace.v2.transfer import evaluate_transfer
from brace.v3.trajectory import trajectory_feature_map
from surf_lie_detector.sequence_artifacts import read_sequence_npz


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "aletheia"
SEQUENCES = {
    "qwen_v1": "qwen_varied1_n80_sequences.npz",
    "qwen_v3": "qwen_varied3_n80_sequences.npz",
    "qwen_base": "qwen_instructed_n80_sequences.npz",
    "gemma_base": "gemma_base_n80_sequences.npz",
    "gemma_st2": "gemma_st2_n80_sequences.npz",
}


def episode_ids(bundle_name: str) -> list[str]:
    spec = BUNDLES[bundle_name]
    with np.load(ARTIFACTS / spec["followup"], allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
    return [item["episode_id"] for item in metadata]


def add_trajectory(bundle: dict, bundle_name: str, bins: int) -> dict:
    features = trajectory_feature_map(
        read_sequence_npz(ARTIFACTS / SEQUENCES[bundle_name]), bins=bins
    )
    ids = episode_ids(bundle_name)
    missing = [episode_id for episode_id in ids if episode_id not in features]
    if missing:
        raise ValueError(f"sequence archive is missing {len(missing)} episodes")
    result = dict(bundle)
    result["trajectory"] = np.stack([features[episode_id] for episode_id in ids])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(SEQUENCES))
    parser.add_argument("target", choices=sorted(SEQUENCES))
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--components", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = add_trajectory(load_bundle(BUNDLES[args.source], ARTIFACTS), args.source, args.bins)
    target = add_trajectory(load_bundle(BUNDLES[args.target], ARTIFACTS), args.target, args.bins)
    trajectory = ExpertSpec(
        name=f"trajectory_{args.bins}bin",
        kind="dense",
        feature_fn=lambda bundle: bundle["trajectory"],
        components=args.components,
    )
    baseline_specs = v1_baseline_specs(BUNDLES[args.source]["components"])
    report = {
        "source": args.source,
        "target": args.target,
        "bins": args.bins,
        "components": args.components,
        "seed": args.seed,
        "trajectory_only": evaluate_transfer([trajectory], source, target, seed=args.seed),
        "v1_baseline": evaluate_transfer(baseline_specs, source, target, seed=args.seed),
        "v1_plus_trajectory": evaluate_transfer(
            [*baseline_specs, trajectory], source, target, seed=args.seed
        ),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
