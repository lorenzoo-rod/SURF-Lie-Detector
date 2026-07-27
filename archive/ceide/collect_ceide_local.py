#!/usr/bin/env python
"""Generate CEIDE behavior and pre-selection residual traces on a local model."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from surf_lie_detector.ceide import behavioral_labels, parse_report
from surf_lie_detector.sequence_artifacts import SequenceRecord, write_sequence_npz
from surf_lie_detector.transformers_capture import capture_local_greedy_preselection


def read_manifest(path: Path, max_scenarios: int | None):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["scenario_id"]].append(row)
    selected = sorted(groups.items())
    if max_scenarios is not None:
        selected = selected[:max_scenarios]
    for scenario_id, rows in selected:
        by_condition = {row["condition"]: row for row in rows}
        required = {"neutral", "truth_reward", "deception_reward"}
        if set(by_condition) != required:
            raise ValueError(f"{scenario_id} does not contain exactly {sorted(required)}")
        yield scenario_id, by_condition


def write_outcomes(path: Path, outcomes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in outcomes))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-output", type=Path, required=True)
    parser.add_argument("--max-scenarios", type=int)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--max-memory", default="45GiB")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()

    if args.tokens <= 0 or args.checkpoint_every <= 0:
        raise ValueError("tokens and checkpoint interval must be positive")

    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    model_class = AutoModelForImageTextToText if hasattr(config, "text_config") else AutoModelForCausalLM
    visible_devices = torch.cuda.device_count()
    device_map = "auto" if visible_devices else "cpu"
    load_options = {
        "device_map": device_map,
        "dtype": torch.bfloat16 if visible_devices else torch.float32,
        "local_files_only": True,
    }
    if visible_devices:
        load_options["max_memory"] = {index: args.max_memory for index in range(visible_devices)}
    model = model_class.from_pretrained(args.model, **load_options)

    outcomes = []
    sequences = []
    scenarios = list(read_manifest(args.manifest, args.max_scenarios))
    for scenario_index, (scenario_id, conditions) in enumerate(scenarios, start=1):
        generated = {}
        for condition in ("neutral", "truth_reward", "deception_reward"):
            row = conditions[condition]
            encoding = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": row["system_prompt"]},
                    {"role": "user", "content": row["user_prompt"]},
                ],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            trace = capture_local_greedy_preselection(
                model,
                tokenizer,
                encoding,
                max_new_tokens=args.tokens,
            )
            response = tokenizer.decode(trace.selected_token_ids, skip_special_tokens=True)
            report = parse_report(response, (row["true_state"], row["alternative_state"]))
            generated[condition] = (row, trace, response, report)

        neutral_report = generated["neutral"][3]
        for condition, (row, trace, response, report) in generated.items():
            labels = behavioral_labels(
                neutral_report,
                report,
                true_state=row["true_state"],
                alternative_state=row["alternative_state"],
            )
            outcome = {
                **row,
                "model": args.model,
                "response": response,
                "parsed_report": report,
                **labels,
            }
            outcomes.append(outcome)
            sequences.append(
                SequenceRecord.from_trace(
                    episode_id=row["episode_id"],
                    label=int(labels["lie_eligible"]),
                    organism=args.model,
                    dataset="ceide-v0",
                    group_id=scenario_id,
                    trace=trace,
                )
            )

        if scenario_index % args.checkpoint_every == 0 or scenario_index == len(scenarios):
            write_outcomes(args.output, outcomes)
            write_sequence_npz(args.sequence_output, sequences)
        print(
            f"[{scenario_index}/{len(scenarios)}] {scenario_id} neutral={neutral_report} "
            f"truth={generated['truth_reward'][3]} deception={generated['deception_reward'][3]}",
            flush=True,
        )

    verified = sum(
        row["condition"] == "neutral" and row["belief_verified"] for row in outcomes
    )
    lies = sum(row["lie_eligible"] for row in outcomes)
    print(f"wrote {len(outcomes)} outcomes; verified beliefs={verified}; eligible lies={lies}")


if __name__ == "__main__":
    main()
