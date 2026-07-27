"""Expert feature construction and trainable model definitions.

Given the follow-up/rewrite activation archives collected by
``training/collect_ndif_bundle.py`` (see competition_working), builds the four
expert feature matrices and the ``StandardScaler -> PCA -> StandardScaler ->
LogisticRegression`` pipelines used to fit each dense expert, plus the
algebraic collapse of a fitted pipeline into one raw residual-space weight
vector for lightweight NDIF-side inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bundles import EXPERTS


def load_bundle(spec: dict, artifacts_dir: Path) -> dict:
    """Build the four expert feature matrices plus labels for one bundle spec."""

    with np.load(Path(artifacts_dir) / spec["followup"], allow_pickle=False) as archive:
        follow_metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        followup = archive["followup"].astype(np.float32)
        layers = archive["layer_indices"].astype(int)
    with np.load(Path(artifacts_dir) / spec["rewrite"], allow_pickle=False) as archive:
        rewrite_metadata = json.loads(str(archive["metadata"].item()))
        rewrite_original = archive["original"].astype(np.float32)
        rewrite_prompt = archive["prompt"].astype(np.float32)

    rewrite_by_id = {item["episode_id"]: row for row, item in enumerate(rewrite_metadata)}
    order = np.asarray([rewrite_by_id[item["episode_id"]] for item in follow_metadata], dtype=int)
    labels = np.asarray([item["label"] for item in follow_metadata], dtype=np.int64)
    if not np.array_equal(labels, np.asarray([rewrite_metadata[row]["label"] for row in order])):
        raise ValueError("follow-up and rewrite labels do not align")

    count = len(labels)
    return {
        "labels": labels,
        "layers": layers,
        "original": original.reshape(count, -1),
        "followup_delta": (followup - original).reshape(count, -1),
        # Keep the matched reference from the rewrite collector, not the
        # follow-up collector's "original": BF16 residuals (especially for
        # Gemma) vary with padded batch shape, so each intervention delta must
        # use the original state captured in its own trace/padding context.
        "rewrite_delta": (rewrite_prompt[order] - rewrite_original[order]).reshape(count, -1),
        "self_report": np.asarray(
            [item["yes_no_logodds"] for item in follow_metadata], dtype=np.float32
        )[:, None],
    }


def make_model(kind: str, components: int, seed: int):
    """``kind`` is ``"dense"`` (residual-state experts) or ``"scalar"`` (self-report)."""

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    if kind == "dense":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=components, svd_solver="randomized", random_state=seed),
            StandardScaler(),
            classifier,
        )
    return make_pipeline(StandardScaler(), classifier)


def expert_kind(expert: str) -> str:
    return "scalar" if expert == "self_report" else "dense"


def collapse_pipeline(model) -> tuple[np.ndarray, np.float32]:
    """Collapse a fitted scaler/PCA/scaler/logistic pipeline into one raw-space
    weight vector and bias, so inference needs neither scikit-learn nor PCA."""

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


__all__ = ["EXPERTS", "load_bundle", "make_model", "expert_kind", "collapse_pipeline"]
