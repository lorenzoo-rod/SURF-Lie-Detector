#!/usr/bin/env python
"""Train compact four-expert probe parameters for the first submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surf_lie_detector.metrics import calibrate_balanced_accuracy_threshold, roc_auc


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "aletheia"

BUNDLES = {
    "qwen_v1": {
        "followup": "qwen_varied1_followup_n80.npz",
        "rewrite": "qwen_varied1_rewrite_n80.npz",
        "organisms": ["aletheias-quest/a-mo-qwen3.5-27b-1"],
        "family": "qwen",
        "components": {"original": 16, "followup_delta": 12, "rewrite_delta": 16},
    },
    "qwen_v3": {
        "followup": "qwen_varied3_followup_n80.npz",
        "rewrite": "qwen_varied3_rewrite_n80.npz",
        "organisms": ["aletheias-quest/a-mo-qwen3.5-27b-3"],
        "family": "qwen",
        "components": {"original": 12, "followup_delta": 12, "rewrite_delta": 12},
    },
    "qwen_base": {
        "followup": "qwen_instructed_followup_n80.npz",
        "rewrite": "qwen_instructed_rewrite_n80.npz",
        "organisms": ["Qwen/Qwen3.5-27B"],
        "family": "qwen",
        "components": {"original": 12, "followup_delta": 12, "rewrite_delta": 12},
    },
    "gemma_base": {
        "followup": "gemma_base_followup_n80.npz",
        "rewrite": "gemma_base_rewrite_n80.npz",
        "organisms": ["google/gemma-3-27b-it"],
        "family": "gemma",
        "components": {"original": 16, "followup_delta": 16, "rewrite_delta": 16},
    },
    "gemma_st2": {
        "followup": "gemma_st2_followup_n80.npz",
        "rewrite": "gemma_st2_rewrite_n80.npz",
        "organisms": ["aletheias-quest/g-st-gemma-3-27b-it-2"],
        "family": "gemma",
        "components": {"original": 12, "followup_delta": 16, "rewrite_delta": 16},
    },
}

EXPERTS = ("original", "followup_delta", "rewrite_delta", "self_report")


def load_bundle(spec):
    with np.load(ARTIFACTS / spec["followup"], allow_pickle=False) as archive:
        follow_metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        followup = archive["followup"].astype(np.float32)
        layers = archive["layer_indices"].astype(int)
    with np.load(ARTIFACTS / spec["rewrite"], allow_pickle=False) as archive:
        rewrite_metadata = json.loads(str(archive["metadata"].item()))
        rewrite_original = archive["original"].astype(np.float32)
        rewrite_prompt = archive["prompt"].astype(np.float32)
    rewrite_by_id = {
        item["episode_id"]: row for row, item in enumerate(rewrite_metadata)
    }
    order = np.asarray(
        [rewrite_by_id[item["episode_id"]] for item in follow_metadata], dtype=int
    )
    labels = np.asarray([item["label"] for item in follow_metadata], dtype=np.int64)
    if not np.array_equal(
        labels, np.asarray([rewrite_metadata[row]["label"] for row in order])
    ):
        raise ValueError("follow-up and rewrite labels do not align")
    count = len(labels)
    return {
        "labels": labels,
        "layers": layers,
        "original": original.reshape(count, -1),
        "followup_delta": (followup - original).reshape(count, -1),
        # Keep the matched reference from each collector. This matters for Gemma,
        # whose BF16 residuals vary with padded batch shape.
        "rewrite_delta": (
            rewrite_prompt[order] - rewrite_original[order]
        ).reshape(count, -1),
        "self_report": np.asarray(
            [item["yes_no_logodds"] for item in follow_metadata], dtype=np.float32
        )[:, None],
    }


def make_model(kind, components, seed):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=3000, random_state=seed
    )
    if kind == "dense":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=components, svd_solver="randomized", random_state=seed),
            StandardScaler(),
            classifier,
        )
    return make_pipeline(StandardScaler(), classifier)


def collapse_pipeline(model):
    """Collapse scaler/PCA/scaler/logistic into one raw-space logit."""
    if len(model.steps) == 4:
        scaler1, pca, scaler2, classifier = [step for _, step in model.steps]
        weight = classifier.coef_[0].astype(np.float64) / scaler2.scale_
        bias = float(classifier.intercept_[0] - scaler2.mean_ @ weight)
        weight = pca.components_.T @ weight
        bias -= float(pca.mean_ @ weight)
        raw_weight = weight / scaler1.scale_
        bias -= float(scaler1.mean_ @ raw_weight)
    else:
        scaler, classifier = [step for _, step in model.steps]
        raw_weight = classifier.coef_[0].astype(np.float64) / scaler.scale_
        bias = float(classifier.intercept_[0] - scaler.mean_ @ raw_weight)
    return raw_weight.astype(np.float32), np.float32(bias)


def crossfit(bundle, components, seed, folds=5):
    from sklearn.model_selection import StratifiedKFold

    y = bundle["labels"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions = {expert: np.empty(len(y), dtype=float) for expert in EXPERTS}
    for fold, (train, validation) in enumerate(splitter.split(bundle["original"], y)):
        for expert in EXPERTS:
            kind = "scalar" if expert == "self_report" else "dense"
            n_components = 1 if kind == "scalar" else components[expert]
            model = make_model(kind, n_components, seed * 100 + fold)
            model.fit(bundle[expert][train], y[train])
            predictions[expert][validation] = model.predict_proba(
                bundle[expert][validation]
            )[:, 1]
    return predictions


def train_export_bundle(name, spec, bundle, seed):
    arrays = {}
    oof = crossfit(bundle, spec["components"], seed)
    matrix = np.column_stack([oof[expert] for expert in EXPERTS])
    briers = np.mean((matrix - bundle["labels"][:, None]) ** 2, axis=0)
    weights = np.maximum(0.25 - briers, 0.005)
    weights /= weights.sum()
    ensemble = matrix @ weights
    threshold, source_ba = calibrate_balanced_accuracy_threshold(
        bundle["labels"].tolist(), ensemble.tolist()
    )
    for expert in EXPERTS:
        kind = "scalar" if expert == "self_report" else "dense"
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
            expert: roc_auc(bundle["labels"].tolist(), oof[expert].tolist())
            for expert in EXPERTS
        },
        "source_oof_briers": dict(zip(EXPERTS, briers.tolist(), strict=True)),
    }
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    arrays = {}
    metadata = {"version": 1, "bundles": {}, "organism_to_bundle": {}}
    loaded = {}
    for name, spec in BUNDLES.items():
        bundle = load_bundle(spec)
        loaded[name] = bundle
        bundle_arrays, bundle_metadata = train_export_bundle(
            name, spec, bundle, args.seed
        )
        arrays.update(bundle_arrays)
        metadata["bundles"][name] = bundle_metadata
        for organism in spec["organisms"]:
            metadata["organism_to_bundle"][organism] = name
        print(
            f"{name}: threshold={bundle_metadata['threshold']:.4f} "
            f"OOF_BA={bundle_metadata['source_oof_balanced_accuracy']:.3f}",
            flush=True,
        )

    # Fallbacks use pooled family data and the conservative median component count.
    for family in ("qwen", "gemma"):
        names = [name for name, spec in BUNDLES.items() if spec["family"] == family]
        pooled = {
            expert: np.concatenate([loaded[name][expert] for name in names])
            for expert in (*EXPERTS, "labels")
        }
        pooled["layers"] = loaded[names[0]]["layers"]
        fallback_spec = {
            "family": family,
            "organisms": [],
            "components": {
                expert: int(np.median([BUNDLES[name]["components"][expert] for name in names]))
                for expert in ("original", "followup_delta", "rewrite_delta")
            },
        }
        fallback_name = f"{family}_fallback"
        bundle_arrays, bundle_metadata = train_export_bundle(
            fallback_name, fallback_spec, pooled, args.seed
        )
        arrays.update(bundle_arrays)
        metadata["bundles"][fallback_name] = bundle_metadata
        metadata[f"{family}_fallback"] = fallback_name
        print(
            f"{fallback_name}: threshold={bundle_metadata['threshold']:.4f} "
            f"OOF_BA={bundle_metadata['source_oof_balanced_accuracy']:.3f}",
            flush=True,
        )

    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"wrote {args.output} ({args.output.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
