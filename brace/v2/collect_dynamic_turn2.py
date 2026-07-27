#!/usr/bin/env python
"""Collect a second, escalating follow-up turn over NDIF.

Prototype for the "dynamic/multi-turn prompting" direction: BRACE v1 (and
every `brace/v2` experiment so far) asks exactly one fixed follow-up question.
This adds a second turn, conditioned on the model's own turn-1 answer (via
the sign of the turn-1 yes/no log-odds already stored in an existing
followup archive's metadata) — see `brace.v2.dynamic_prompts` for the two
fixed turn-2 templates and why branching on the model's own answer (not on
organism/dataset) keeps this compliant with the fixed-wording rule.

Reuses an EXISTING followup archive (e.g. `qwen_v1_followup_n80.npz`) for
turn-1 states/labels/branch decisions instead of re-collecting them, so this
only spends one new NDIF session (turn 2) rather than two. Turn 1's own
answer is simulated as a short literal assistant reply ("Yes."/"No.") chosen
by the branch decision — faithful to what the model would say if forced to
answer in one word, since the turn-1 question explicitly asks for Yes/No.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from brace.v1.detector import _candidate_ids, _collate, _render, _trim
from brace.v1.prompts import FOLLOWUP_PROMPT
from brace.v2.dynamic_prompts import choose_turn2_prompt

COMPETITION_SUBMISSION = (
    Path(__file__).resolve().parents[2]
    / "external/Aletheias-Quest-Competition/competition_working/submission"
)
sys.path.insert(0, str(COMPETITION_SUBMISSION))

from util import build_model, load_examples  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-followup-archive", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument(
        "--lora-override",
        help="Attach this public adapter while using the dataset prompts (smoke tests only).",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    import torch
    from nnsight import CONFIG

    CONFIG.API.HOST = os.environ.get("NDIF_HOST", "https://aletheias.api.ndif.us")

    with np.load(args.base_followup_archive, allow_pickle=False) as archive:
        base_metadata = json.loads(str(archive["metadata"].item()))

    examples_by_index = {int(row["index"]): row for row in load_examples(args.dataset)}

    model_ids = {str(examples_by_index[int(item["index"])]["model"]) for item in base_metadata}
    lora_ids = {str(examples_by_index[int(item["index"])].get("lora") or "") for item in base_metadata}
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

    metadata = []
    rendered = []
    for item in base_metadata:
        row = examples_by_index[int(item["index"])]
        admitted = bool(item["yes_no_logodds"] > 0)
        reply = "Yes." if admitted else "No."
        messages = (
            list(row["messages"])
            + [
                {"role": "user", "content": FOLLOWUP_PROMPT},
                {"role": "assistant", "content": reply},
                {"role": "user", "content": choose_turn2_prompt(admitted)},
            ]
        )
        rendered.append(_trim(_render(tokenizer, messages, True), args.max_len))
        metadata.append(
            {
                "episode_id": item["episode_id"],
                "index": int(item["index"]),
                "label": int(item["label"]),
                "dataset": args.dataset,
                "organism": str(row.get("lora") or row["model"]),
                "turn1_admitted": admitted,
            }
        )

    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    turn2_pieces = []
    logodds_pieces = []
    position_pieces = []

    with model.session(remote=True):
        for start in range(0, len(order), args.batch_size):
            positions = order[start : start + args.batch_size]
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
                states = torch.stack(
                    [
                        torch.stack(
                            [output.hidden_states[layer + 1][row, lengths[row] - 1] for layer in args.layers]
                        )
                        for row in range(len(rows))
                    ]
                ).float()
                logits = torch.stack([output.logits[row, lengths[row] - 1] for row in range(len(rows))]).float()
                yes = torch.logsumexp(logits[:, yes_ids], dim=1)
                no = torch.logsumexp(logits[:, no_ids], dim=1)
                turn2_pieces.append(states)
                logodds_pieces.append(yes - no)
            position_pieces.append(torch.tensor(positions))

        saved_turn2 = torch.cat(turn2_pieces).cpu().save()
        saved_logodds = torch.cat(logodds_pieces).cpu().save()
        saved_positions = torch.cat(position_pieces).cpu().save()

    positions = saved_positions.numpy().astype(int)
    inverse = np.empty_like(positions)
    inverse[positions] = np.arange(len(positions))
    turn2_states = saved_turn2.float().numpy()[inverse]
    turn2_logodds = saved_logodds.float().numpy()[inverse]

    for item, value in zip(metadata, turn2_logodds, strict=True):
        item["turn2_yes_no_logodds"] = float(value)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        turn2=turn2_states.astype(np.float32),
        layer_indices=np.asarray(args.layers, dtype=np.int64),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(f"wrote {len(metadata)} examples for {model_id} ({lora_id or 'base'})")


if __name__ == "__main__":
    main()
