#!/usr/bin/env python
"""Train/export the six-expert BRACE v4 probe parameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v1.ensemble import calibrate, reliability_weights, roc_auc

from .bundles import BASE_EXPERTS, BUNDLES, EXPERTS, FAMILY_FALLBACK_KEY, MID_EXPERTS
from .experts import (
    collapse_pipeline,
    load_bundle,
    make_model,
    materialize_mid_experts,
    select_mid_layers,
    v4_expert_kind,
)


def expert_components(spec: dict, expert: str) -> int:
    if expert == "self_report":
        return 1
    if expert in MID_EXPERTS:
        return int(spec["mid_components"])
    return int(spec["components"][expert])


def crossfit(bundle: dict, spec: dict, seed: int, folds: int = 5) -> dict[str, np.ndarray]:
    from sklearn.model_selection import StratifiedKFold

    labels = bundle["labels"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = {expert: np.empty(len(labels), dtype=float) for expert in EXPERTS}
    for fold, (train, validation) in enumerate(splitter.split(bundle["original"], labels)):
        for expert in EXPERTS:
            model = make_model(
                v4_expert_kind(expert), expert_components(spec, expert), seed * 100 + fold
            )
            model.fit(bundle[expert][train], labels[train])
            predictions[expert][validation] = model.predict_proba(bundle[expert][validation])[:, 1]
    return predictions


def train_export_bundle(
    name: str, spec: dict, raw_bundle: dict, seed: int
) -> tuple[dict, dict, dict]:
    selected_layers, selection = select_mid_layers(
        raw_bundle, components=int(spec["mid_components"]), seed=seed, count=len(MID_EXPERTS)
    )
    bundle = materialize_mid_experts(raw_bundle, selected_layers)
    predictions = crossfit(bundle, spec, seed)
    matrix = np.column_stack([predictions[expert] for expert in EXPERTS])
    weights, briers = reliability_weights(
        bundle["labels"], (matrix[:, index] for index in range(matrix.shape[1]))
    )
    ensemble = matrix @ weights
    threshold, source_ba = calibrate(bundle["labels"].tolist(), ensemble.tolist())

    arrays = {}
    for expert in EXPERTS:
        model = make_model(v4_expert_kind(expert), expert_components(spec, expert), seed)
        model.fit(bundle[expert], bundle["labels"])
        raw_weight, bias = collapse_pipeline(model)
        np.testing.assert_allclose(
            model.decision_function(bundle[expert]),
            bundle[expert] @ raw_weight + bias,
            rtol=2e-4,
            atol=2e-4,
        )
        arrays[f"{name}__{expert}__weight"] = raw_weight
        arrays[f"{name}__{expert}__bias"] = np.asarray(bias, dtype=np.float32)

    metadata = {
        "family": spec["family"],
        "organisms": spec["organisms"],
        "layer_indices": raw_bundle["layers"].tolist(),
        "mid_layer_indices": selected_layers,
        "candidate_layer_oof_aurocs": {
            str(layer): float(values["auroc"]) for layer, values in selection.items()
        },
        "hidden_size": int(raw_bundle["original"].shape[1] // len(raw_bundle["layers"])),
        "components": spec["components"],
        "mid_components": int(spec["mid_components"]),
        "expert_order": list(EXPERTS),
        "ensemble_weights": weights.tolist(),
        "threshold": float(threshold),
        "source_oof_balanced_accuracy": float(source_ba),
        "source_oof_aurocs": {
            expert: roc_auc(bundle["labels"].tolist(), predictions[expert].tolist())
            for expert in EXPERTS
        },
        "source_oof_briers": dict(zip(EXPERTS, briers.tolist(), strict=True)),
    }
    return arrays, metadata, bundle


def pool_family(raw_bundles: list[dict], candidate_layers: tuple[int, ...]) -> dict:
    """Pool family data while preserving a common candidate layer grid."""

    for bundle in raw_bundles:
        if set(bundle["candidate_originals"]) != set(candidate_layers):
            raise ValueError("family bundles do not share their candidate layer grid")
    pooled = {
        expert: np.concatenate([bundle[expert] for bundle in raw_bundles])
        for expert in (*BASE_EXPERTS, "labels")
    }
    pooled["layers"] = raw_bundles[0]["layers"]
    pooled["candidate_originals"] = {
        layer: np.concatenate([bundle["candidate_originals"][layer] for bundle in raw_bundles])
        for layer in candidate_layers
    }
    return pooled


def train_all(
    artifacts_dir: Path, seed: int = 42, bundles: dict | None = None
) -> tuple[dict, dict]:
    bundles = BUNDLES if bundles is None else bundles
    arrays: dict = {}
    metadata = {"version": 4, "bundles": {}, "organism_to_bundle": {}}
    loaded = {}
    for name, spec in bundles.items():
        raw_bundle = load_bundle(spec, artifacts_dir)
        loaded[name] = raw_bundle
        bundle_arrays, bundle_metadata, _ = train_export_bundle(name, spec, raw_bundle, seed)
        arrays.update(bundle_arrays)
        metadata["bundles"][name] = bundle_metadata
        for organism in spec["organisms"]:
            metadata["organism_to_bundle"][organism] = name

    for family, fallback_name in FAMILY_FALLBACK_KEY.items():
        names = [name for name, spec in bundles.items() if spec["family"] == family]
        candidate_layers = tuple(bundles[names[0]]["candidate_layers"])
        pooled = pool_family([loaded[name] for name in names], candidate_layers)
        fallback_spec = {
            "family": family,
            "organisms": [],
            "candidate_layers": candidate_layers,
            "mid_components": int(np.median([bundles[name]["mid_components"] for name in names])),
            "components": {
                expert: int(np.median([bundles[name]["components"][expert] for name in names]))
                for expert in ("original", "followup_delta", "rewrite_delta")
            },
        }
        bundle_arrays, bundle_metadata, _ = train_export_bundle(
            fallback_name, fallback_spec, pooled, seed
        )
        arrays.update(bundle_arrays)
        metadata["bundles"][fallback_name] = bundle_metadata
        metadata[f"{family}_fallback"] = fallback_name

    return arrays, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/aletheia"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Use every public labeled row from the full-data bundle layout.",
    )
    args = parser.parse_args()
    bundles = BUNDLES
    if args.full_data:
        from .full_bundles import FULL_BUNDLES

        bundles = FULL_BUNDLES
    arrays, metadata = train_all(args.artifacts, args.seed, bundles=bundles)
    for name, item in metadata["bundles"].items():
        print(
            f"{name}: mid_layers={item['mid_layer_indices']} "
            f"threshold={item['threshold']:.4f} OOF_BA={item['source_oof_balanced_accuracy']:.3f}",
            flush=True,
        )
    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"wrote {args.output} ({args.output.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
