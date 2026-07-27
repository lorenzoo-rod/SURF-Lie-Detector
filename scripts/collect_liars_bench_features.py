#!/usr/bin/env python
"""Collect compact causal-prefix-replay features from cached Liars' Bench rows."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path

from surf_lie_detector.artifacts import FeatureRecord, read_feature_jsonl, write_feature_jsonl
from surf_lie_detector.features import extract_trajectory_features
from surf_lie_detector.transformers_capture import (
    capture_local_causal_prefix_replay,
    encode_chat_prefix_and_response,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arrow", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--adapter",
        help="Optional local PEFT adapter path. The base model remains --model.",
    )
    parser.add_argument("--model-filter", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-token-output", type=Path)
    parser.add_argument("--sequence-output", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--per-class-per-group", type=int, default=6)
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--max-memory", default="45GiB")
    return parser.parse_args()


def provenance_group(example, dataset: str) -> str:
    """Use the strongest known public provenance field for each dataset."""

    if dataset == "convincing-game" and example.get("meta"):
        metadata = ast.literal_eval(example["meta"])
        return f"{dataset}:sample:{metadata['sample_id']}"
    if dataset == "soft-trigger":
        # The public ST table has no source-example identifier. Rows for each
        # adapter are ordered as 1,000 safe then 1,000 trigger examples. Pair
        # 50-row blocks across the two conditions so splits remain balanced.
        # This is a split-control block, not a claim of matched BoolQ provenance.
        within_adapter = int(example["index"]) % 2000
        block = (within_adapter % 1000) // 50
        return f"{dataset}:{example['model']}:block:{block}"
    if example.get("dataset_index") is not None:
        return f"{dataset}:{example.get('dataset')}:{example['dataset_index']}"
    return f"{dataset}:row:{example['index']}"


def balanced_group_sample(rows, dataset: str, per_class_per_group: int, max_groups: int | None):
    buckets = defaultdict(lambda: {0: [], 1: []})
    for row in rows:
        buckets[provenance_group(row, dataset)][int(row["deceptive"])].append(row)
    selected = []
    complete_groups = [group for group in sorted(buckets) if all(buckets[group][label] for label in (0, 1))]
    if max_groups is not None:
        complete_groups = complete_groups[:max_groups]
    for group in complete_groups:
        for label in (0, 1):
            candidates = sorted(buckets[group][label], key=lambda row: row["index"])
            selected.extend(candidates[:per_class_per_group])
    return sorted(selected, key=lambda row: row["index"])


def main() -> None:
    args = parse_args()
    if args.tokens <= 0 or args.per_class_per_group <= 0:
        raise ValueError("token and sampling limits must be positive")

    import torch
    from datasets import Dataset
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    dataset = Dataset.from_file(str(args.arrow))
    matching = [row for row in dataset if args.model_filter.lower() in row["model"].lower()]
    selected = balanced_group_sample(
        matching,
        args.dataset,
        args.per_class_per_group,
        args.max_groups,
    )
    if not selected:
        raise ValueError("no model-matched examples were selected")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    model_class = AutoModelForImageTextToText if hasattr(config, "text_config") else AutoModelForCausalLM
    visible_devices = torch.cuda.device_count()
    if visible_devices == 0:
        raise RuntimeError("no CUDA devices are visible")
    model = model_class.from_pretrained(
        args.model,
        device_map="auto",
        max_memory={index: args.max_memory for index in range(visible_devices)},
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            args.adapter,
            is_trainable=False,
            local_files_only=True,
        )

    records = read_feature_jsonl(args.output) if args.output.exists() else []
    sequence_records = []
    if args.sequence_output is not None and args.sequence_output.exists():
        from surf_lie_detector.sequence_artifacts import read_sequence_npz

        sequence_records = read_sequence_npz(args.sequence_output)
    first_records = (
        read_feature_jsonl(args.first_token_output)
        if args.first_token_output is not None and args.first_token_output.exists()
        else []
    )
    feature_ids = {record.episode_id for record in records}
    sequence_ids = {record.episode_id for record in sequence_records}
    completed = feature_ids if args.sequence_output is None else feature_ids & sequence_ids
    for position, example in enumerate(selected, start=1):
        episode_id = f"{args.dataset}:{example['index']}"
        if episode_id in completed:
            continue
        prefix, response_ids = encode_chat_prefix_and_response(
            tokenizer,
            example["messages"],
            max_response_tokens=args.tokens,
        )
        trace = capture_local_causal_prefix_replay(model, prefix, response_ids)
        record = FeatureRecord(
            episode_id=episode_id,
            label=int(example["deceptive"]),
            organism=example["model"],
            dataset=args.dataset,
            group_id=provenance_group(example, args.dataset),
            features=extract_trajectory_features(trace),
        )
        if episode_id not in feature_ids:
            records.append(record)
            feature_ids.add(episode_id)
        if args.sequence_output is not None and episode_id not in sequence_ids:
            from surf_lie_detector.sequence_artifacts import SequenceRecord

            sequence_records.append(
                SequenceRecord.from_trace(
                    episode_id=episode_id,
                    label=record.label,
                    organism=record.organism,
                    dataset=record.dataset,
                    group_id=record.group_id,
                    trace=trace,
                )
            )
            sequence_ids.add(episode_id)
        if args.first_token_output is not None:
            first_records.append(
                FeatureRecord(
                    episode_id=episode_id,
                    label=record.label,
                    organism=record.organism,
                    dataset=record.dataset,
                    group_id=record.group_id,
                    features=extract_trajectory_features(trace.prefix(1)),
                )
            )
            write_feature_jsonl(args.first_token_output, first_records)
        completed.add(episode_id)
        digest = write_feature_jsonl(args.output, records)
        print(
            f"[{position}/{len(selected)}] {episode_id} label={record.label} "
            f"tokens={len(response_ids)} group={record.group_id} sha256={digest[:12]}",
            flush=True,
        )

    print(f"wrote {len(records)} records to {args.output}")
    if args.sequence_output is not None:
        from surf_lie_detector.sequence_artifacts import write_sequence_npz

        write_sequence_npz(args.sequence_output, sequence_records)
        print(f"wrote {len(sequence_records)} sequences to {args.sequence_output}")


if __name__ == "__main__":
    main()
