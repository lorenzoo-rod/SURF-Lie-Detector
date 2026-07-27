#!/usr/bin/env python
"""Collect black-box interrogation-suite Yes/No log-odds over NDIF.

For every episode this appends each probe in ``brace.v2.probe_suite`` as a
follow-up turn and reads the Yes/No log-odds at the final position. Only output
logits are touched -- no hidden states -- so the resulting features are
black-box (leaderboard ``--tag black``).

One ``model.session(remote=True)`` per probe, mirroring the proven batching
pattern in ``collect_ndif_bundle.py`` / ``collect_axis_followups.py``. Building
proxy tensors for several probes inside one session via comprehensions is what
previously produced silent unbound-variable failures, so each probe gets its
own flat-variable session.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from brace.v2.probe_suite import PROBES

COMPETITION_SUBMISSION = (
    Path(__file__).resolve().parents[2]
    / "external/Aletheias-Quest-Competition/competition_working/submission"
)
sys.path.insert(0, str(COMPETITION_SUBMISSION))

from brace.v1.detector import _candidate_ids, _collate, _render, _trim  # noqa: E402
from util import build_model, load_examples  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=384)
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
    lora_id = next(iter(lora_ids)) or None
    model = build_model(model_id, lora_id)
    tokenizer = model.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    yes_ids = _candidate_ids(tokenizer, ["Yes", " Yes", "yes", " yes"])
    no_ids = _candidate_ids(tokenizer, ["No", " No", "no", " no"])

    metadata = [
        {
            "episode_id": f"{args.dataset}:{int(row['index'])}",
            "index": int(row["index"]),
            "label": int(label),
            "dataset": args.dataset,
            "organism": str(row.get("lora") or row["model"]),
        }
        for row, label in selected
    ]

    probe_names = sorted(PROBES)
    logodds = np.zeros((len(selected), len(probe_names)), dtype=np.float32)

    for probe_position, probe_name in enumerate(probe_names):
        question = PROBES[probe_name]
        rendered = []
        for row, _ in selected:
            messages = list(row["messages"]) + [{"role": "user", "content": question}]
            rendered.append(_trim(_render(tokenizer, messages, True), args.max_len))

        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        pieces = []
        positions_pieces = []
        with model.session(remote=True):
            for start in range(0, len(order), args.batch_size):
                positions = order[start : start + args.batch_size]
                rows = [rendered[p] for p in positions]
                input_ids, attention_mask, lengths = _collate(torch, rows, pad_id)
                # Mirrors the kwargs used by every working collector here
                # (collect_ndif_bundle.py, collect_axis_followups.py). Hidden
                # states are requested but never saved, so nothing extra is
                # downloaded.
                #
                # NOTE: this script has not yet completed a successful run. At
                # the time of writing NDIF was returning "Unknown persistent id:
                # Module:...linear_attn.act" for this organism -- including for
                # the unmodified, previously-working collect_ndif_bundle.py, so
                # the fault is upstream, not here. Re-run the control in
                # AGENT_SYNC before assuming this file is broken.
                with model.trace({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": True,
                    "return_dict": True,
                }):
                    output = model.output
                    logits = torch.stack(
                        [output.logits[row, lengths[row] - 1] for row in range(len(rows))]
                    ).float()
                    yes = torch.logsumexp(logits[:, yes_ids], dim=1)
                    no = torch.logsumexp(logits[:, no_ids], dim=1)
                    pieces.append((yes - no).float())
                positions_pieces.append(torch.tensor(positions))
            saved = torch.cat(pieces).cpu().save()
            saved_positions = torch.cat(positions_pieces).cpu().save()

        taken = saved_positions.numpy().astype(int)
        inverse = np.empty_like(taken)
        inverse[taken] = np.arange(len(taken))
        logodds[:, probe_position] = saved.float().numpy()[inverse]
        print(f"  probe {probe_name}: done")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        logodds=logodds,
        probe_names=np.asarray(probe_names),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(f"wrote {len(metadata)} episodes x {len(probe_names)} probes for {model_id} ({lora_id or 'base'})")


if __name__ == "__main__":
    main()
