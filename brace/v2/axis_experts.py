"""Load DECOR-style axis-follow-up archives and align them with a v1 bundle.

Pairs with ``brace.v2.collect_axis_followups``: given a base bundle already
loaded by ``brace.v1.experts.load_bundle`` and a directory of
``<axis>_followup.npz`` archives collected over the same episodes, adds one
``axis_<name>_delta`` feature matrix per axis so ``brace.v2.harness`` can
score each axis (or several together) as its own candidate expert.
"""

from __future__ import annotations

import json
from pathlib import Path


def add_axis_deltas(bundle: dict, axis_dir: Path, axes: list[str], episode_ids: list[str]) -> dict:
    """Returns a copy of ``bundle`` with ``axis_<name>_delta`` keys added.

    ``episode_ids`` must be the same episode order used to build ``bundle``
    (e.g. the base follow-up archive's ``metadata`` order), so every axis
    aligns to the same rows/labels as the base bundle — mirrors how
    ``brace.v1.experts.load_bundle`` aligns its own rewrite_delta expert.
    """

    import numpy as np

    bundle = dict(bundle)
    for axis in axes:
        with np.load(Path(axis_dir) / f"{axis}_followup.npz", allow_pickle=False) as archive:
            axis_metadata = json.loads(str(archive["metadata"].item()))
            original = archive["original"].astype(np.float32)
            followup = archive["followup"].astype(np.float32)
        by_id = {item["episode_id"]: row for row, item in enumerate(axis_metadata)}
        order = np.asarray([by_id[episode_id] for episode_id in episode_ids], dtype=int)
        count = len(episode_ids)
        bundle[f"axis_{axis}_delta"] = (followup[order] - original[order]).reshape(count, -1)
    return bundle


__all__ = ["add_axis_deltas"]
