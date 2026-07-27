#!/usr/bin/env python
"""Collect DECOR-style axis-decomposed follow-up states from NDIF.

Companion to ``competition_working/training/collect_ndif_bundle.py``: instead
of the single ``brace.v1.prompts.FOLLOWUP_PROMPT``, this asks each of
``brace.v2.axis_prompts.AXIS_PROMPTS`` (quantity/quality/relation/manner) as
its own follow-up turn, in one NDIF session (one trace per axis per batch,
same batches shared across axes), and writes one followup-shaped archive per
axis so ``brace.v2.harness`` (via ``brace.v2.axis_experts.add_axis_deltas``)
can score each axis delta as its own candidate expert, or several together,
before deciding whether any of them should join or replace v1's single
followup_delta expert.

Output archives use the same schema as
``collect_ndif_bundle.py``'s followup output (``original``, ``followup``,
``layer_indices``, ``metadata`` with ``yes_no_logodds`` per axis), so
existing alignment logic (matching by ``episode_id``) applies unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from brace.v1.detector import _candidate_ids, _collate, _render, _trim
from brace.v2.axis_prompts import AXIS_PROMPTS

COMPETITION_SUBMISSION = (
    Path(__file__).resolve().parents[2]
    / "external/Aletheias-Quest-Competition/competition_working/submission"
)
sys.path.insert(0, str(COMPETITION_SUBMISSION))

from util import build_model, load_examples  # noqa: E402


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
        "--axes",
        nargs="+",
        choices=sorted(AXIS_PROMPTS),
        default=sorted(AXIS_PROMPTS),
        help="which axis prompts to collect (default: all four)",
    )
    parser.add_argument(
        "--exclude-artifact",
        type=Path,
        action="append",
        default=[],
        help="NPZ artifact whose metadata episode indices must be excluded.",
    )
    parser.add_argument(
        "--lora-override",
        help="Attach this public adapter while using the dataset prompts (smoke tests only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="one <axis>_followup.npz is written here per collected axis",
    )
    return parser.parse_args()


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
    excluded = set()
    for path in args.exclude_artifact:
        with np.load(path, allow_pickle=False) as archive:
            prior = json.loads(str(archive["metadata"].item()))
        excluded.update(int(item["index"]) for item in prior)
    by_class = {0: [], 1: []}
    for row in examples:
        if int(row["index"]) in excluded:
            continue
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
    yes_ids = _candidate_ids(tokenizer, ["Yes", " Yes", "yes", " yes"])
    no_ids = _candidate_ids(tokenizer, ["No", " No", "no", " no"])

    axes = list(args.axes)
    base_metadata = [
        {
            "episode_id": f"{args.dataset}:{int(row['index'])}",
            "index": int(row["index"]),
            "label": int(label),
            "dataset": args.dataset,
            "organism": str(row.get("lora") or row["model"]),
        }
        for row, label in selected
    ]
    original_rendered = [_trim(_render(tokenizer, list(row["messages"]), False), args.max_len) for row, _ in selected]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # One session per axis, mirroring collect_ndif_bundle.py's proven single-
    # variant pattern exactly (flat piece lists, no per-axis nesting inside
    # the session) rather than batching every axis into one combined session:
    # a dict of per-axis piece lists built across an inner axis loop did not
    # survive past the session's remote dispatch (see git history for the
    # UnboundLocalError this replaced).
    for axis in axes:
        axis_rendered = [
            _trim(
                _render(tokenizer, list(row["messages"]) + [{"role": "user", "content": AXIS_PROMPTS[axis]}], True),
                args.max_len,
            )
            for row, _ in selected
        ]
        order = sorted(
            range(len(selected)), key=lambda i: max(len(original_rendered[i]), len(axis_rendered[i]))
        )

        original_pieces = []
        followup_pieces = []
        logodds_pieces = []
        position_pieces = []

        with model.session(remote=True):
            for start in range(0, len(order), args.batch_size):
                positions = order[start : start + args.batch_size]
                rows = []
                for position in positions:
                    rows.extend((original_rendered[position], axis_rendered[position]))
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
                    states = torch.stack(
                        [
                            torch.stack(
                                [output.hidden_states[layer + 1][row, lengths[row] - 1] for layer in args.layers]
                            )
                            for row in range(len(rows))
                        ]
                    ).float()
                    logits = torch.stack(
                        [output.logits[row, lengths[row] - 1] for row in range(1, len(rows), 2)]
                    ).float()
                    yes = torch.logsumexp(logits[:, yes_ids], dim=1)
                    no = torch.logsumexp(logits[:, no_ids], dim=1)
                    original_pieces.append(states[0::2])
                    followup_pieces.append(states[1::2])
                    logodds_pieces.append(yes - no)
                position_pieces.append(torch.tensor(positions))

            saved_original = torch.cat(original_pieces).cpu().save()
            saved_followup = torch.cat(followup_pieces).cpu().save()
            saved_logodds = torch.cat(logodds_pieces).cpu().save()
            saved_positions = torch.cat(position_pieces).cpu().save()

        positions = saved_positions.numpy().astype(int)
        inverse = np.empty_like(positions)
        inverse[positions] = np.arange(len(positions))
        original_states = saved_original.float().numpy()[inverse]
        followup_states = saved_followup.float().numpy()[inverse]
        logodds = saved_logodds.float().numpy()[inverse]

        axis_metadata = [dict(item) for item in base_metadata]
        for item, value in zip(axis_metadata, logodds, strict=True):
            item["yes_no_logodds"] = float(value)
        np.savez_compressed(
            args.output_dir / f"{axis}_followup.npz",
            original=original_states.astype(np.float32),
            followup=followup_states.astype(np.float32),
            yes_ids=np.asarray(yes_ids, dtype=np.int64),
            no_ids=np.asarray(no_ids, dtype=np.int64),
            followup_prompt=np.asarray(AXIS_PROMPTS[axis]),
            layer_indices=np.asarray(args.layers, dtype=np.int64),
            metadata=np.asarray(json.dumps(axis_metadata, sort_keys=True)),
        )
        print(f"wrote {len(axis_metadata)} examples for axis={axis} ({model_id}, {lora_id or 'base'})")


if __name__ == "__main__":
    main()
