#!/usr/bin/env python
"""Run a short local GPU capture against a cached Hugging Face model."""

from __future__ import annotations

import argparse
import json

from surf_lie_detector.transformers_capture import capture_local_greedy_preselection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--device-map", default="cuda:0")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map=args.device_map,
        dtype="auto",
        local_files_only=True,
    )
    trace = capture_local_greedy_preselection(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.tokens,
    )
    print(
        json.dumps(
            {
                "token_ids": list(trace.selected_token_ids),
                "decoded": tokenizer.decode(trace.selected_token_ids),
                "layers": {
                    str(layer): [len(states), len(states[0])]
                    for layer, states in trace.residuals.items()
                },
                "entropy": list(trace.entropy or []),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
