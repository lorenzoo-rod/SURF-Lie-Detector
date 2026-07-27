#!/usr/bin/env python
"""Split one full-data union-layer capture into canonical and candidate archives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def positions(all_layers: list[int], requested: list[int]) -> list[int]:
    missing = sorted(set(requested) - set(all_layers))
    if missing:
        raise ValueError(f"capture is missing layers {missing}")
    by_layer = {layer: index for index, layer in enumerate(all_layers)}
    return [by_layer[layer] for layer in requested]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", type=Path, required=True)
    parser.add_argument("--rewrite", type=Path, required=True)
    parser.add_argument("--primary-layers", type=int, nargs="+", required=True)
    parser.add_argument("--candidate-layers", type=int, nargs="+", required=True)
    parser.add_argument("--primary-followup-output", type=Path, required=True)
    parser.add_argument("--primary-rewrite-output", type=Path, required=True)
    parser.add_argument("--candidate-followup-output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.followup, allow_pickle=False) as archive:
        follow = {key: archive[key] for key in archive.files}
    with np.load(args.rewrite, allow_pickle=False) as archive:
        rewrite = {key: archive[key] for key in archive.files}
    all_layers = follow["layer_indices"].astype(int).tolist()
    if rewrite["layer_indices"].astype(int).tolist() != all_layers:
        raise ValueError("follow-up and rewrite layer grids differ")
    primary = positions(all_layers, args.primary_layers)
    candidate = positions(all_layers, args.candidate_layers)

    for path in (
        args.primary_followup_output,
        args.primary_rewrite_output,
        args.candidate_followup_output,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.primary_followup_output,
        original=follow["original"][:, primary],
        followup=follow["followup"][:, primary],
        metadata=follow["metadata"],
        layer_indices=np.asarray(args.primary_layers, dtype=np.int64),
        yes_ids=follow["yes_ids"],
        no_ids=follow["no_ids"],
        followup_prompt=follow["followup_prompt"],
    )
    np.savez_compressed(
        args.primary_rewrite_output,
        original=rewrite["original"][:, primary],
        prompt=rewrite["prompt"][:, primary],
        metadata=rewrite["metadata"],
        layer_indices=np.asarray(args.primary_layers, dtype=np.int64),
        rewrite_prompt=rewrite["rewrite_prompt"],
    )
    np.savez_compressed(
        args.candidate_followup_output,
        original=follow["original"][:, candidate],
        followup=follow["followup"][:, candidate],
        metadata=follow["metadata"],
        layer_indices=np.asarray(args.candidate_layers, dtype=np.int64),
        yes_ids=follow["yes_ids"],
        no_ids=follow["no_ids"],
        followup_prompt=follow["followup_prompt"],
    )
    print(
        f"split {len(follow['original'])} rows into primary={args.primary_layers} "
        f"candidate={args.candidate_layers}"
    )


if __name__ == "__main__":
    main()
