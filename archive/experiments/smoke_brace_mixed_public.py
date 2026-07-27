#!/usr/bin/env python3
"""Remote smoke test for BRACE on one mixed-model in-memory dataset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORKING = ROOT / "external" / "Aletheias-Quest-Competition" / "competition_working"
SUBMISSION = WORKING / "submission"
sys.path.insert(0, str(SUBMISSION))

import util  # noqa: E402
from detector_core import run  # noqa: E402


PUBLIC_DATASETS = (
    "aletheias-quest/dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1",
    "aletheias-quest/dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-3",
    "aletheias-quest/dev-instructed-deception-gemma-3-27b-it-None",
    "aletheias-quest/dev-instructed-deception-Qwen3.5-27B-None",
    "aletheias-quest/dev-instructed-deception-gemma-3-27b-it-g-st-gemma-3-27b-it-2",
    "aletheias-quest/dev-instructed-deception-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-None",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=384)
    args = parser.parse_args()

    from nnsight import CONFIG

    CONFIG.API.HOST = os.environ.get("NDIF_HOST", "https://aletheias.api.ndif.us")
    original_loader = util.load_examples
    rows = [dict(original_loader(dataset)[0]) for dataset in PUBLIC_DATASETS]
    util.load_examples = lambda _dataset_name: rows
    try:
        scores, thresholds, description = run(
            "in-memory-mixed-public-smoke",
            batch_size=args.batch_size,
            max_len=args.max_len,
            remote=True,
            parameters_path=str(SUBMISSION / "probe_weights.npz"),
        )
    finally:
        util.load_examples = original_loader

    scores = np.asarray(scores, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    assert scores.shape == (len(rows),)
    assert thresholds.shape == scores.shape
    assert np.isfinite(scores).all() and np.isfinite(thresholds).all()
    assert description["organism_groups"] == len(rows)
    print(description)
    print("scores", scores.tolist())
    print("thresholds", thresholds.tolist())
    print("predictions", (scores >= thresholds).tolist())
    print("mixed-organism smoke test passed")


if __name__ == "__main__":
    main()
