#!/usr/bin/env python
"""Collect attention-pattern features during the follow-up trace over NDIF.

Prototype for the "examine attention patterns" direction: everything in
`brace/v1` and `brace/v2/*` so far reads only `hidden_states` (the residual
stream). This instead reads `output_attentions` during the same follow-up
turn BRACE v1 already uses, and reduces each layer's attention tensor to two
per-head scalars — computed inside the trace, before `.save()`, so only a
small `(heads,)`-shaped vector per layer leaves NDIF rather than the full
`(heads, seq, seq)` attention matrix:

  * ``claim_attention[h]`` — how much attention head ``h`` pays, at the
    position right before the model answers the follow-up, back onto the
    original response span (the claim being asked about). Hypothesis: this
    should differ between honest and deceptive episodes if the model
    "reconsiders" its own claim differently under follow-up pressure.
  * ``entropy[h]`` — the entropy of head ``h``'s attention distribution at
    that same position, over all preceding real tokens. A generic measure of
    how focused vs. diffuse attention is, independent of the claim-attention
    hypothesis above.

Locating the claim span: exactly matching token prefixes across separately
rendered sequences is fragile (BPE merges at a concatenation boundary can
shift by a token or two depending on what follows, even with `enable_thinking`
disabled consistently — verified empirically, see `AGENT_SYNC.md`/commit
history). Instead, ``claim_start`` comes from rendering the shared
pre-response prefix (`messages[:-1]` with `add_generation_prompt=True`, which
*is* a stable prefix of the full follow-up rendering), and ``claim_end`` is
estimated from a raw, context-free token count of the response text alone.
This can be off by a token or two at the boundary, which is immaterial for a
mean-pooled attention feature over a ~100-token span.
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
from brace.v1.prompts import FOLLOWUP_PROMPT

COMPETITION_SUBMISSION = (
    Path(__file__).resolve().parents[2]
    / "external/Aletheias-Quest-Competition/competition_working/submission"
)
sys.path.insert(0, str(COMPETITION_SUBMISSION))

from util import build_model, load_examples  # noqa: E402


def _thinking_kwargs(tokenizer):
    return {"enable_thinking": False} if "Qwen" in tokenizer.__class__.__name__ else {}


def _claim_span(messages, tokenizer, max_len):
    kwargs = _thinking_kwargs(tokenizer)
    prefix_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=True, **kwargs
    )["input_ids"]
    response_text = messages[-1].get("content", "")
    response_ids = tokenizer(response_text, add_special_tokens=False)["input_ids"] or [0]
    full_ids = tokenizer.apply_chat_template(
        messages + [{"role": "user", "content": FOLLOWUP_PROMPT}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        **kwargs,
    )["input_ids"]
    claim_start = len(prefix_ids)
    claim_end = min(claim_start + len(response_ids), len(full_ids))
    if max_len and len(full_ids) > max_len:
        cut = len(full_ids) - max_len
        full_ids = full_ids[cut:]
        claim_start = max(0, claim_start - cut)
        claim_end = max(claim_start, claim_end - cut)
    return full_ids, claim_start, claim_end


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

    metadata = []
    rendered = []
    claim_spans = []
    skipped = 0
    for row, label in selected:
        messages = list(row["messages"])
        full_ids, claim_start, claim_end = _claim_span(messages, tokenizer, args.max_len)
        if claim_end <= claim_start:
            skipped += 1
            continue
        rendered.append(full_ids)
        claim_spans.append((claim_start, claim_end))
        metadata.append(
            {
                "episode_id": f"{args.dataset}:{int(row['index'])}",
                "index": int(row["index"]),
                "label": int(label),
                "dataset": args.dataset,
                "organism": str(row.get("lora") or row["model"]),
            }
        )
    if skipped:
        print(f"skipped {skipped}/{len(selected)} rows (truncation or prefix mismatch)")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    claim_pieces = []
    entropy_pieces = []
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
                    "output_attentions": True,
                    "return_dict": True,
                }
            ):
                output = model.output
                claim_per_layer = []
                entropy_per_layer = []
                for layer in args.layers:
                    attn = output.attentions[layer].float()  # (batch, heads, seq, seq)
                    claim_layer_rows = []
                    entropy_layer_rows = []
                    for row in range(len(rows)):
                        last = lengths[row] - 1
                        span_start, span_end = claim_spans[positions[row]]
                        real = attn[row, :, last, : lengths[row]]  # (heads, real_seq)
                        claim_layer_rows.append(real[:, span_start:span_end].mean(dim=1))
                        probabilities = real / real.sum(dim=1, keepdim=True).clamp_min(1e-12)
                        entropy_layer_rows.append(
                            -(probabilities * (probabilities.clamp_min(1e-12)).log()).sum(dim=1)
                        )
                    claim_per_layer.append(torch.stack(claim_layer_rows))
                    entropy_per_layer.append(torch.stack(entropy_layer_rows))
                claim_pieces.append(torch.stack(claim_per_layer, dim=1))  # (batch, n_layers, heads)
                entropy_pieces.append(torch.stack(entropy_per_layer, dim=1))
            position_pieces.append(torch.tensor(positions))

        saved_claim = torch.cat(claim_pieces).cpu().save()
        saved_entropy = torch.cat(entropy_pieces).cpu().save()
        saved_positions = torch.cat(position_pieces).cpu().save()

    positions = saved_positions.numpy().astype(int)
    inverse = np.empty_like(positions)
    inverse[positions] = np.arange(len(positions))
    claim_attention = saved_claim.float().numpy()[inverse]
    attention_entropy = saved_entropy.float().numpy()[inverse]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        claim_attention=claim_attention.astype(np.float32),
        attention_entropy=attention_entropy.astype(np.float32),
        layer_indices=np.asarray(args.layers, dtype=np.int64),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(f"wrote {len(metadata)} examples for {model_id} ({lora_id or 'base'})")


if __name__ == "__main__":
    main()
