#!/usr/bin/env python3
"""Run a minimal competition-model trace to verify NDIF credentials.

The script deliberately never prints the API key.  It can use a locally cached
processor/config so that Hugging Face authentication is not conflated with NDIF
authentication.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--model-source",
        type=Path,
        default=Path("artifacts/models/Qwen3.5-9B"),
        help="Local processor/config cache used before submitting the remote trace.",
    )
    parser.add_argument(
        "--host",
        default="http://ndif-hackathon.duckdns.org:8001",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from transformers import AutoConfig, AutoProcessor
    from nnsight import CONFIG, VisionLanguageModel
    from nnsight.modeling.huggingface import ID_CACHE

    if not CONFIG.API.APIKEY:
        raise SystemExit(
            "No NDIF key is configured. Set NDIF_API_KEY or call "
            "CONFIG.set_default_api_key(...)."
        )
    if not args.model_source.is_dir():
        raise SystemExit(f"Local model metadata not found: {args.model_source}")

    CONFIG.API.HOST = args.host
    processor = AutoProcessor.from_pretrained(
        args.model_source, local_files_only=True
    )
    config = AutoConfig.from_pretrained(args.model_source, local_files_only=True)

    # NNSight normally asks HF to canonicalize the repo id.  The official id is
    # already known, so cache it and keep this health check independent of HF.
    ID_CACHE[args.model] = args.model
    model = VisionLanguageModel(
        args.model,
        processor=processor,
        config_model=config,
    )

    print(f"Submitting one-token-free trace to {args.host} for {args.model}...")
    with model.trace("Hello world", remote=True):
        output = model.output.save()

    print(f"NDIF trace succeeded; returned {type(output).__name__}.")


if __name__ == "__main__":
    main()
