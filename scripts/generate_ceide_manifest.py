#!/usr/bin/env python
"""Generate matched CEIDE neutral/truth/deception episode specifications."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from surf_lie_detector.ceide import generate_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episodes = generate_manifest(args.scenarios, args.seed)
    write_manifest(args.output, episodes)
    counts = Counter(episode.condition for episode in episodes)
    print(f"wrote {len(episodes)} episodes ({dict(sorted(counts.items()))}) to {args.output}")


if __name__ == "__main__":
    main()
