"""Feature loading and source-only layer selection for BRACE v4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brace.v1.ensemble import roc_auc
from brace.v1.experts import collapse_pipeline, expert_kind, load_bundle as load_v1_bundle
from brace.v1.experts import make_model


def _metadata(path: Path) -> list[dict]:
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive["metadata"].item()))


def load_candidate_originals(spec: dict, artifacts_dir: Path, episode_ids: list[str]) -> dict[int, np.ndarray]:
    """Load candidate original states aligned to the canonical bundle order."""

    path = Path(artifacts_dir) / spec["mid_followup"]
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        layers = archive["layer_indices"].astype(int).tolist()
    requested = list(spec["candidate_layers"])
    missing_layers = sorted(set(requested) - set(layers))
    if missing_layers:
        raise ValueError(f"{path} is missing candidate layers {missing_layers}")
    by_id = {item["episode_id"]: row for row, item in enumerate(metadata)}
    missing_ids = [episode_id for episode_id in episode_ids if episode_id not in by_id]
    if missing_ids:
        raise ValueError(f"{path} is missing {len(missing_ids)} canonical episodes")
    order = np.asarray([by_id[episode_id] for episode_id in episode_ids], dtype=int)
    layer_position = {layer: index for index, layer in enumerate(layers)}
    return {layer: original[order, layer_position[layer]] for layer in requested}


def load_bundle(spec: dict, artifacts_dir: Path) -> dict:
    bundle = load_v1_bundle(spec, artifacts_dir)
    follow_metadata = _metadata(Path(artifacts_dir) / spec["followup"])
    episode_ids = [item["episode_id"] for item in follow_metadata]
    bundle["candidate_originals"] = load_candidate_originals(spec, artifacts_dir, episode_ids)
    bundle["episode_ids"] = np.asarray(episode_ids)
    return bundle


def candidate_oof_predictions(
    features: np.ndarray, labels: np.ndarray, *, components: int, seed: int, folds: int = 5
) -> np.ndarray:
    """Return deterministic OOF probabilities for one candidate layer."""

    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = np.empty(len(labels), dtype=float)
    for fold, (train, validation) in enumerate(splitter.split(features, labels)):
        model = make_model("dense", components, seed * 100 + fold)
        model.fit(features[train], labels[train])
        predictions[validation] = model.predict_proba(features[validation])[:, 1]
    return predictions


def select_mid_layers(bundle: dict, *, components: int, seed: int, count: int = 2) -> tuple[list[int], dict]:
    """Select top candidate layers using only source OOF AUROC."""

    if count < 1 or count > len(bundle["candidate_originals"]):
        raise ValueError("invalid number of mid layers requested")
    diagnostics = {}
    for layer, features in sorted(bundle["candidate_originals"].items()):
        oof = candidate_oof_predictions(
            features, bundle["labels"], components=components, seed=seed
        )
        diagnostics[layer] = {
            "oof": oof,
            "auroc": roc_auc(bundle["labels"].tolist(), oof.tolist()),
        }
    selected = sorted(
        diagnostics,
        key=lambda layer: (-diagnostics[layer]["auroc"], layer),
    )[:count]
    return selected, diagnostics


def materialize_mid_experts(bundle: dict, selected_layers: list[int]) -> dict:
    result = dict(bundle)
    for index, layer in enumerate(selected_layers):
        result[f"mid_original_{index}"] = bundle["candidate_originals"][layer]
    return result


def v4_expert_kind(expert: str) -> str:
    return "scalar" if expert == "self_report" else "dense"


__all__ = [
    "collapse_pipeline",
    "load_bundle",
    "make_model",
    "candidate_oof_predictions",
    "select_mid_layers",
    "materialize_mid_experts",
    "v4_expert_kind",
]
