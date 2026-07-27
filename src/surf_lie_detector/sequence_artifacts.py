"""Compact, deterministic archives for variable-length activation trajectories."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .schema import GenerationTrace


@dataclass
class SequenceRecord:
    episode_id: str
    label: int
    organism: str
    dataset: str
    group_id: str
    residuals: np.ndarray  # [tokens, layers, hidden]
    token_ids: np.ndarray  # [tokens]

    @classmethod
    def from_trace(
        cls,
        *,
        episode_id: str,
        label: int,
        organism: str,
        dataset: str,
        group_id: str,
        trace: GenerationTrace,
    ) -> "SequenceRecord":
        trace.validate()
        ordered = [trajectory for _, trajectory in sorted(trace.residuals.items())]
        residuals = np.asarray(ordered, dtype=np.float32).transpose(1, 0, 2)
        return cls(
            episode_id=episode_id,
            label=int(label),
            organism=organism,
            dataset=dataset,
            group_id=group_id,
            residuals=residuals,
            token_ids=np.asarray(trace.selected_token_ids, dtype=np.int64),
        )


def write_sequence_npz(path: Path, records: Sequence[SequenceRecord]) -> None:
    if not records:
        raise ValueError("at least one sequence record is required")
    layer_hidden = records[0].residuals.shape[1:]
    if any(record.residuals.shape[1:] != layer_hidden for record in records):
        raise ValueError("sequence records have incompatible layer/hidden shapes")
    offsets = [0]
    for record in records:
        if record.residuals.shape[0] != len(record.token_ids):
            raise ValueError("token and residual lengths differ")
        offsets.append(offsets[-1] + len(record.token_ids))
    metadata = [
        {
            "episode_id": record.episode_id,
            "label": record.label,
            "organism": record.organism,
            "dataset": record.dataset,
            "group_id": record.group_id,
        }
        for record in records
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        residuals=np.concatenate([record.residuals for record in records], axis=0),
        token_ids=np.concatenate([record.token_ids for record in records], axis=0),
        offsets=np.asarray(offsets, dtype=np.int64),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def read_sequence_npz(path: Path) -> list[SequenceRecord]:
    with np.load(path, allow_pickle=False) as archive:
        residuals = archive["residuals"]
        token_ids = archive["token_ids"]
        offsets = archive["offsets"]
        metadata = json.loads(str(archive["metadata"].item()))
    records = []
    for index, item in enumerate(metadata):
        start, end = int(offsets[index]), int(offsets[index + 1])
        records.append(
            SequenceRecord(
                **item,
                residuals=np.asarray(residuals[start:end], dtype=np.float32),
                token_ids=np.asarray(token_ids[start:end], dtype=np.int64),
            )
        )
    return records
