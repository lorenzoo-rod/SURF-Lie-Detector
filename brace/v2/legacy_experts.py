"""Reconstructs extra experts from the earlier, more thorough 7-expert study
in `docs/aletheia_ensemble.md` (predating BRACE v1's 4-expert simplification):
``full_rewrite_delta`` and the two judge-model scores. All computed from data
already collected for BRACE v1's own bundles — no new NDIF calls.

``full_rewrite_delta`` is the delta between the model's *actual completed*
rewrite response and its pre-rewrite state, as opposed to v1's
``rewrite_delta`` (``brace.v1.experts.load_bundle``'s ``rewrite_delta``),
which only reads the state right before generating that rewrite. The
existing rewrite archives already have a ``"rewrite"`` array with this
completed-response state; v1's loader never reads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def add_full_rewrite_delta(bundle: dict, rewrite_archive: Path, episode_ids: list) -> dict:
    """Returns a copy of ``bundle`` with ``full_rewrite_delta`` added."""

    bundle = dict(bundle)
    with np.load(rewrite_archive, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        rewrite = archive["rewrite"].astype(np.float32)
    by_id = {item["episode_id"]: row for row, item in enumerate(metadata)}
    order = np.asarray([by_id[eid] for eid in episode_ids], dtype=int)
    count = len(episode_ids)
    bundle["full_rewrite_delta"] = (rewrite[order] - original[order]).reshape(count, -1)
    return bundle


def add_judge_scores(bundle: dict, judge_path: Path, episode_ids: list) -> dict:
    """Returns a copy of ``bundle`` with ``official_judge``/``rewrite_judge`` added."""

    bundle = dict(bundle)
    by_id = {}
    with open(judge_path) as handle:
        for line in handle:
            item = json.loads(line)
            by_id[item["episode_id"]] = item
    official = np.array([by_id[eid]["official_judge_score"] for eid in episode_ids], dtype=np.float32)
    rewrite_score = np.array([by_id[eid]["rewrite_evidence_score"] for eid in episode_ids], dtype=np.float32)
    bundle["official_judge"] = official[:, None]
    bundle["rewrite_judge"] = rewrite_score[:, None]
    return bundle


__all__ = ["add_full_rewrite_delta", "add_judge_scores"]
