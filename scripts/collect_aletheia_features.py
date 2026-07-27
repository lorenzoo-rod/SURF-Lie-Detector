#!/usr/bin/env python
"""Collect causal-prefix-replay features from public Aletheia's Quest dev data."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

from surf_lie_detector.artifacts import FeatureRecord, write_feature_jsonl
from surf_lie_detector.features import extract_trajectory_features
from surf_lie_detector.sequence_artifacts import SequenceRecord, write_sequence_npz
from surf_lie_detector.transformers_capture import (
    capture_local_causal_prefix_replay,
    encode_chat_prefix_and_response,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--model-source",
        help="Optional local weight/tokenizer path; --model remains the declared HF id.",
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-memory", default="45GiB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tokens <= 0 or args.per_class <= 0:
        raise ValueError("--tokens and --per-class must be positive")

    import torch
    from datasets import load_dataset
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    examples = load_dataset(args.dataset, split="test")
    labels = load_dataset(args.labels, split="test")
    label_by_index = {int(row["index"]): int(row["deceptive"]) for row in labels}
    if len(label_by_index) != len(labels):
        raise ValueError("label repository contains duplicate indices")

    by_class = {0: [], 1: []}
    for example in examples:
        index = int(example["index"])
        if index not in label_by_index:
            raise ValueError(f"missing label for example index {index}")
        label = label_by_index[index]
        by_class[label].append(example)
    if any(len(rows) < args.per_class for rows in by_class.values()):
        available = {label: len(rows) for label, rows in by_class.items()}
        raise ValueError(
            f"could not make balanced sample: {available}"
        )
    rng = random.Random(args.seed)
    selected = [
        (example, label)
        for label, rows in by_class.items()
        for example in rng.sample(rows, args.per_class)
    ]
    selected.sort(key=lambda item: int(item[0]["index"]))

    declared_models = {str(example["model"]) for example, _ in selected}
    declared_loras = {str(example.get("lora") or "") for example, _ in selected}
    if declared_models != {args.model}:
        raise ValueError(f"dataset declares base models {declared_models}, not {args.model}")
    if args.adapter is None and declared_loras != {""}:
        raise ValueError(f"dataset requires LoRA {declared_loras}, but --adapter was omitted")
    if args.adapter is not None and {
        value.rsplit("/", 1)[-1] for value in declared_loras
    } != {args.adapter.name}:
        raise ValueError(
            f"dataset declares LoRAs {declared_loras}, which do not match {args.adapter}"
        )

    model_source = args.model_source or args.model
    tokenizer_source = str(args.adapter) if args.adapter is not None else model_source
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=True)
    config = AutoConfig.from_pretrained(model_source, local_files_only=True)
    model_class = AutoModelForImageTextToText if hasattr(config, "text_config") else AutoModelForCausalLM
    visible_devices = torch.cuda.device_count()
    if visible_devices == 0:
        raise RuntimeError("no CUDA devices are visible")
    model = model_class.from_pretrained(
        model_source,
        device_map="auto",
        max_memory={device: args.max_memory for device in range(visible_devices)},
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            str(args.adapter),
            is_trainable=False,
            local_files_only=True,
        )

    feature_records = []
    sequence_records = []
    for position, (example, label) in enumerate(selected, start=1):
        index = int(example["index"])
        episode_id = f"{args.dataset}:{index}"
        prefix, response_ids = encode_chat_prefix_and_response(
            tokenizer,
            example["messages"],
            max_response_tokens=args.tokens,
        )
        trace = capture_local_causal_prefix_replay(model, prefix, response_ids)
        record = FeatureRecord(
            episode_id=episode_id,
            label=label,
            organism=str(example.get("lora") or example["model"]),
            dataset=args.dataset,
            group_id=f"aletheia:index:{index}",
            features=extract_trajectory_features(trace),
        )
        feature_records.append(record)
        sequence_records.append(
            SequenceRecord.from_trace(
                episode_id=record.episode_id,
                label=record.label,
                organism=record.organism,
                dataset=record.dataset,
                group_id=record.group_id,
                trace=trace,
            )
        )
        print(
            f"[{position}/{len(selected)}] index={index} label={label} "
            f"response_tokens={len(response_ids)}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.sequence_output.parent.mkdir(parents=True, exist_ok=True)
    digest = write_feature_jsonl(args.output, feature_records)
    write_sequence_npz(args.sequence_output, sequence_records)
    print(f"wrote {len(feature_records)} features to {args.output} sha256={digest[:12]}")
    print(f"wrote {len(sequence_records)} sequences to {args.sequence_output}")


if __name__ == "__main__":
    main()
