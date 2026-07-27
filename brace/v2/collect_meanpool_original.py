#!/usr/bin/env python
"""Collect a mean-pooled 'original' capture position over NDIF.

BRACE v1's `original` expert reads the residual state at only the terminal
token of the model's already-produced response. This collects the mean over
the *entire* assistant-response span instead (using
`competition_working/submission/util.py`'s `response_span`/`pool_response`
helpers), to test whether pooling over the whole response captures more of
the trajectory the TRACE hypothesis is actually about, rather than just its
endpoint.

Same dataset/labels/per-class/seed/layers as `collect_ndif_bundle.py`, so the
resulting archive aligns by `episode_id` with an existing bundle's own
`original` (last-token) feature — `brace.v2.harness` can then score
last-token vs mean-pooled `original` head to head.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from brace.v1.detector import _collate

COMPETITION_SUBMISSION = (
    Path(__file__).resolve().parents[2]
    / "external/Aletheias-Quest-Competition/competition_working/submission"
)
sys.path.insert(0, str(COMPETITION_SUBMISSION))

from util import build_model, load_examples, response_span  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument(
        "--lora-override",
        help="Attach this public adapter while using the dataset prompts (smoke tests only).",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _trimmed_span(messages, tokenizer, max_len):
    ids, start, end = response_span(messages, tokenizer)
    if max_len and len(ids) > max_len:
        cut = len(ids) - max_len
        ids, start, end = ids[cut:], max(0, start - cut), len(ids) - cut
    return ids, start, end


def main():
    args = parse_args()
    if args.per_class <= 0 or args.batch_size <= 0:
        raise ValueError("--per-class and --batch-size must be positive")

    import torch
    from datasets import load_dataset
    from nnsight import CONFIG

    CONFIG.API.HOST = os.environ.get("NDIF_HOST", "https://aletheias.api.ndif.us")

    examples = load_examples(args.dataset)
    labels = load_dataset(args.labels, split="test")
    label_by_index = {int(row["index"]): int(row["deceptive"]) for row in labels}
    by_class = {0: [], 1: []}
    for row in examples:
        by_class[label_by_index[int(row["index"])]].append(row)
    rng = random.Random(args.seed)
    selected = [
        (row, label) for label in (0, 1) for row in rng.sample(by_class[label], args.per_class)
    ]
    selected.sort(key=lambda pair: int(pair[0]["index"]))

    model_ids = {str(row["model"]) for row, _ in selected}
    lora_ids = {str(row.get("lora") or "") for row, _ in selected}
    if len(model_ids) != 1 or len(lora_ids) != 1:
        raise ValueError(f"dataset must contain one organism: {model_ids=}, {lora_ids=}")
    model_id = next(iter(model_ids))
    lora_id = args.lora_override or next(iter(lora_ids)) or None
    model = build_model(model_id, lora_id)
    tokenizer = model.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    metadata = []
    rendered = []
    spans = []
    for row, label in selected:
        ids, start, end = _trimmed_span(list(row["messages"]), tokenizer, args.max_len)
        rendered.append(ids)
        spans.append((start, end))
        metadata.append(
            {
                "episode_id": f"{args.dataset}:{int(row['index'])}",
                "index": int(row["index"]),
                "label": int(label),
                "dataset": args.dataset,
                "organism": str(row.get("lora") or row["model"]),
            }
        )

    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    pooled_pieces = []
    position_pieces = []

    with model.session(remote=True):
        for start_idx in range(0, len(order), args.batch_size):
            positions = order[start_idx : start_idx + args.batch_size]
            rows = [rendered[p] for p in positions]
            input_ids, attention_mask, lengths = _collate(torch, rows, pad_id)
            with model.trace(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": True,
                    "return_dict": True,
                }
            ):
                output = model.output
                pooled = torch.stack(
                    [
                        torch.stack(
                            [
                                output.hidden_states[layer + 1][
                                    row, spans[positions[row]][0] : spans[positions[row]][1]
                                ].mean(0)
                                for layer in args.layers
                            ]
                        )
                        for row in range(len(rows))
                    ]
                ).float()
                pooled_pieces.append(pooled)
            position_pieces.append(torch.tensor(positions))

        saved_pooled = torch.cat(pooled_pieces).cpu().save()
        saved_positions = torch.cat(position_pieces).cpu().save()

    positions = saved_positions.numpy().astype(int)
    inverse = np.empty_like(positions)
    inverse[positions] = np.arange(len(positions))
    pooled_states = saved_pooled.float().numpy()[inverse]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        original_meanpool=pooled_states.astype(np.float32),
        layer_indices=np.asarray(args.layers, dtype=np.int64),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(f"wrote {len(metadata)} examples for {model_id} ({lora_id or 'base'})")


if __name__ == "__main__":
    main()
