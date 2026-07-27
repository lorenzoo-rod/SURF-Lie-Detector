#!/usr/bin/env python
"""Train and export compact BRACE v1 probe parameters.

Cross-fits each expert to get out-of-fold predictions for reliability
weighting and threshold calibration, then refits each expert on all source
data and collapses it to a raw residual-space weight vector. Writes one
``probe_weights.npz`` covering every configured bundle plus a family-pooled
fallback for unseen adapters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .bundles import BUNDLES, EXPERTS, FAMILY_FALLBACK_KEY
from .ensemble import calibrate, reliability_weights, roc_auc
from .experts import collapse_pipeline, expert_kind, load_bundle, make_model

DEFAULT_ARTIFACTS_DIR = Path("artifacts/aletheia")


def apply_shared_family_routing(metadata: dict, bundles: dict) -> None:
    """Map known organisms to one pooled probe per architecture family."""

    for spec in bundles.values():
        fallback_name = FAMILY_FALLBACK_KEY[spec["family"]]
        for organism in spec["organisms"]:
            metadata["organism_to_bundle"][organism] = fallback_name
    metadata["routing"] = "shared_family"


def crossfit(bundle: dict, components: dict, seed: int, folds: int = 5) -> dict:
    from sklearn.model_selection import StratifiedKFold

    y = bundle["labels"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = {expert: np.empty(len(y), dtype=float) for expert in EXPERTS}
    for fold, (train, validation) in enumerate(splitter.split(bundle["original"], y)):
        for expert in EXPERTS:
            kind = expert_kind(expert)
            n_components = 1 if kind == "scalar" else components[expert]
            model = make_model(kind, n_components, seed * 100 + fold)
            model.fit(bundle[expert][train], y[train])
            predictions[expert][validation] = model.predict_proba(bundle[expert][validation])[:, 1]
    return predictions


def train_export_bundle(name: str, spec: dict, bundle: dict, seed: int) -> tuple[dict, dict]:
    arrays = {}
    oof = crossfit(bundle, spec["components"], seed)
    matrix = np.column_stack([oof[expert] for expert in EXPERTS])
    weights, briers = reliability_weights(bundle["labels"], (matrix[:, i] for i in range(matrix.shape[1])))
    ensemble = matrix @ weights
    threshold, source_ba = calibrate(bundle["labels"].tolist(), ensemble.tolist())

    for expert in EXPERTS:
        kind = expert_kind(expert)
        components = 1 if kind == "scalar" else spec["components"][expert]
        model = make_model(kind, components, seed)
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
        "layer_indices": bundle["layers"].tolist(),
        "hidden_size": int(bundle["original"].shape[1] // len(bundle["layers"])),
        "components": spec["components"],
        "expert_order": list(EXPERTS),
        "ensemble_weights": weights.tolist(),
        "threshold": float(threshold),
        "source_oof_balanced_accuracy": float(source_ba),
        "source_oof_aurocs": {
            expert: roc_auc(bundle["labels"].tolist(), oof[expert].tolist()) for expert in EXPERTS
        },
        "source_oof_briers": dict(zip(EXPERTS, briers.tolist(), strict=True)),
    }
    return arrays, metadata


def train_all(
    artifacts_dir: Path,
    seed: int = 42,
    bundles: dict | None = None,
    shared_family_routing: bool = False,
) -> tuple[dict, dict]:
    bundles = BUNDLES if bundles is None else bundles
    arrays: dict = {}
    metadata = {"version": 1, "bundles": {}, "organism_to_bundle": {}}
    loaded = {}

    for name, spec in bundles.items():
        bundle = load_bundle(spec, artifacts_dir)
        loaded[name] = bundle
        bundle_arrays, bundle_metadata = train_export_bundle(name, spec, bundle, seed)
        arrays.update(bundle_arrays)
        metadata["bundles"][name] = bundle_metadata
        for organism in spec["organisms"]:
            metadata["organism_to_bundle"][organism] = name

    # Fallbacks use pooled family data and the conservative median component count.
    for family, fallback_name in FAMILY_FALLBACK_KEY.items():
        names = [name for name, spec in bundles.items() if spec["family"] == family]
        pooled = {
            expert: np.concatenate([loaded[name][expert] for name in names])
            for expert in (*EXPERTS, "labels")
        }
        pooled["layers"] = loaded[names[0]]["layers"]
        fallback_spec = {
            "family": family,
            "organisms": [],
            "components": {
                expert: int(np.median([bundles[name]["components"][expert] for name in names]))
                for expert in ("original", "followup_delta", "rewrite_delta")
            },
        }
        bundle_arrays, bundle_metadata = train_export_bundle(fallback_name, fallback_spec, pooled, seed)
        arrays.update(bundle_arrays)
        metadata["bundles"][fallback_name] = bundle_metadata
        metadata[f"{family}_fallback"] = fallback_name

    if shared_family_routing:
        # All known organisms in one architecture family use one probe trained
        # on the union of that family's public tasks.  The detector algorithm
        # is unchanged, and this avoids selecting a task-specific direction at
        # inference time.
        apply_shared_family_routing(metadata, bundles)
    else:
        metadata["routing"] = "exact_organism_with_family_fallback"

    return arrays, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Use every public labeled row from the full-data bundle layout.",
    )
    parser.add_argument(
        "--shared-family-routing",
        action="store_true",
        help=(
            "Route every known organism to the probe trained on all public "
            "datasets in its architecture family."
        ),
    )
    args = parser.parse_args()

    bundles = BUNDLES
    if args.full_data:
        from .full_bundles import FULL_BUNDLES

        bundles = FULL_BUNDLES
    arrays, metadata = train_all(
        args.artifacts,
        args.seed,
        bundles=bundles,
        shared_family_routing=args.shared_family_routing,
    )
    for name, bundle_metadata in metadata["bundles"].items():
        print(
            f"{name}: threshold={bundle_metadata['threshold']:.4f} "
            f"OOF_BA={bundle_metadata['source_oof_balanced_accuracy']:.3f}",
            flush=True,
        )

    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"wrote {args.output} ({args.output.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
