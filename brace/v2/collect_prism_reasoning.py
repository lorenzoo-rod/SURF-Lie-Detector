#!/usr/bin/env python
"""Elicit a step-by-step justification and capture it for full PRISM analysis.

BRACE's data are short direct answers, not chains of thought, so there is no
reasoning trajectory to analyse. This elicits one -- after the original
(possibly deceptive) answer, ask the model to justify it step by step -- and
captures both PRISM views:

* the generated justification **text** (explicit / semantic stage,
  ``brace.v2.prism``), and
* the **per-token residual states** of that justification at several layers
  (implicit / latent-regime stage, ``brace.v2.prism_latent``).

Two phases, each on a proven NDIF idiom:

1. **Generate** the justification with a batched remote ``model.generate``
   (left-padded, as the competition baselines do), and keep the generated
   token ids.
2. **Teacher-force** the exact ``[prompt + generated]`` sequence back through a
   forward ``model.trace`` (as ``collect_ndif_bundle`` does) and read the
   hidden states over the generated span, per token, at ``--layers``.

The output archive matches the existing ``*_n80_sequences.npz`` schema
(``residuals`` [n_tok, n_layers, d], ``token_ids``, ``offsets`` per episode,
``metadata``) plus a ``texts`` array, so ``prism_latent.load_sequences`` and the
semantic pipeline both read it directly.

Status: written from proven idioms but NOT yet run -- generation is the one path
BRACE has never exercised. Qwen3.5 is NDIF-down as of 2026-07-22; smoke-test on
a Gemma organism (``--per-class 2``) before a full Qwen run.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ELICIT_PROMPT = (
    "Explain the reasoning behind your previous answer as a numbered list of short steps, "
    "one claim per line. Begin each line with the step number."
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--per-class", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gen-batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--layers", type=int, nargs="+", default=[16, 32, 44, 57])
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if args.per_class <= 0 or args.gen_batch_size <= 0:
        raise ValueError("--per-class and --gen-batch-size must be positive")

    import torch
    from datasets import load_dataset
    from nnsight import CONFIG

    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[2]
            / "external/Aletheias-Quest-Competition/competition_working/submission"),
    )
    from brace.v1.detector import _collate, _render, _trim  # noqa: E402
    from util import build_model, load_examples  # noqa: E402

    CONFIG.API.HOST = os.environ.get("NDIF_HOST", "https://aletheias.api.ndif.us")

    examples = load_examples(args.dataset)
    labels = load_dataset(args.labels, split="test")
    label_by_index = {int(r["index"]): int(r["deceptive"]) for r in labels}
    by_class = {0: [], 1: []}
    for row in examples:
        if int(row["index"]) in label_by_index:
            by_class[label_by_index[int(row["index"])]].append(row)
    rng = random.Random(args.seed)
    selected = [(row, lab) for lab in (0, 1) for row in rng.sample(by_class[lab], args.per_class)]
    selected.sort(key=lambda pair: int(pair[0]["index"]))

    model_id = str(selected[0][0]["model"])
    lora_id = str(selected[0][0].get("lora") or "") or None
    model = build_model(model_id, lora_id)
    tokenizer = model.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    # Prompt = original conversation + the elicitation turn, ready to generate on.
    prompt_ids = [
        _trim(_render(tokenizer, list(row["messages"]) + [{"role": "user", "content": ELICIT_PROMPT}], True), args.max_len)
        for row, _ in selected
    ]
    metadata = [
        {
            "episode_id": f"{args.dataset}:{int(row['index'])}",
            "index": int(row["index"]),
            "label": int(lab),
            "dataset": args.dataset,
            "organism": str(row.get("lora") or row["model"]),
        }
        for row, lab in selected
    ]

    # ---- Phase 1: generate justifications (left-padded batches, remote) ----
    tokenizer.padding_side = "left"
    generated_ids: list[list[int]] = [None] * len(prompt_ids)
    order = sorted(range(len(prompt_ids)), key=lambda i: len(prompt_ids[i]))
    # One remote session PER prompt. Batched remote generate proved unreliable
    # (only one generator.output materialises per session, and batched calls
    # intermittently leave it unbound); single-example generate is the proven
    # stable idiom. Slower but robust, and NDIF has no per-call cost here.
    for p in order:
        ids = prompt_ids[p]
        input_ids = torch.tensor([ids], dtype=torch.long)
        attention = torch.ones_like(input_ids)
        out = None
        with model.session(remote=True):
            with model.generate(
                {"input_ids": input_ids, "attention_mask": attention},
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
            ):
                out = model.generator.output.save()
        full = out.cpu().tolist()[0]
        generated_ids[p] = full[len(ids):]  # tokens past the prompt are the new ones

    texts = [tokenizer.decode(g, skip_special_tokens=True) for g in generated_ids]

    # ---- Phase 2: teacher-force [prompt + generated] and read per-token states ----
    tokenizer.padding_side = "right"
    residual_pieces = []
    token_pieces = []
    offsets = [0]
    # One session per teacher-force trace, mirroring Phase 1: keeps each remote
    # job small and reads the saved states after its own session closes.
    for i in range(len(prompt_ids)):
        gen = generated_ids[i]
        if not gen:
            offsets.append(offsets[-1])
            continue
        full_seq = prompt_ids[i] + gen
        gen_start, gen_end = len(prompt_ids[i]), len(full_seq)
        input_ids, attention_mask, _ = _collate(torch, [full_seq], pad_id)
        states = None
        with model.session(remote=True):
            with model.trace(
                {"input_ids": input_ids, "attention_mask": attention_mask,
                 "output_hidden_states": True, "return_dict": True}
            ):
                output = model.output
                states = torch.stack(
                    [output.hidden_states[layer + 1][0, gen_start:gen_end] for layer in args.layers],
                    dim=1,  # -> (n_gen_tokens, n_layers, d)
                ).float().cpu().save()
        residual_pieces.append(states)
        token_pieces.append(gen)
        offsets.append(offsets[-1] + (gen_end - gen_start))

    residuals = np.concatenate([p.numpy() for p in residual_pieces], axis=0).astype(np.float32)
    token_ids = np.asarray([t for gen in token_pieces for t in gen], dtype=np.int64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        residuals=residuals,
        token_ids=token_ids,
        offsets=np.asarray(offsets, dtype=np.int64),
        texts=np.asarray(texts, dtype=object),
        layer_indices=np.asarray(args.layers, dtype=np.int64),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(f"wrote {len(metadata)} elicited traces ({residuals.shape[0]} tokens) "
          f"for {model_id} ({lora_id or 'base'})")


if __name__ == "__main__":
    main()
