"""Compact feature artifacts with provenance and integrity metadata."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class FeatureRecord:
    episode_id: str
    label: int
    organism: str
    dataset: str
    group_id: str
    features: Mapping[str, float]

    def validate(self) -> None:
        if self.label not in (0, 1):
            raise ValueError("label must be binary")
        if not all((self.episode_id, self.organism, self.dataset, self.group_id)):
            raise ValueError("record identifiers must be non-empty")
        if not self.features:
            raise ValueError("feature mapping must not be empty")


def write_feature_jsonl(path: str | Path, records: Iterable[FeatureRecord]) -> str:
    """Write deterministic JSONL and return its SHA-256 digest."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            record.validate()
            line = json.dumps(asdict(record), sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def read_feature_jsonl(path: str | Path) -> list[FeatureRecord]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = FeatureRecord(**json.loads(line))
                record.validate()
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid feature record on line {line_number}") from error
            records.append(record)
    if not records:
        raise ValueError("feature artifact is empty")
    return records

