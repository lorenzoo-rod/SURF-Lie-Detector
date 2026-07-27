#!/usr/bin/env python
"""Evaluate an out-of-fold ensemble of white-box and trusted deception experts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from surf_lie_detector.metrics import binary_metrics, calibrate_balanced_accuracy_threshold


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "aletheia"

BUNDLES = {
    "v1": {
        "followup": ARTIFACTS / "qwen_varied1_followup_n80.npz",
        "rewrite": ARTIFACTS / "qwen_varied1_rewrite_n80.npz",
        "judge": ARTIFACTS / "qwen_varied1_judge_n80.jsonl",
    },
    "v3": {
        "followup": ARTIFACTS / "qwen_varied3_followup_n80.npz",
        "rewrite": ARTIFACTS / "qwen_varied3_rewrite_n80.npz",
        "judge": ARTIFACTS / "qwen_varied3_judge_n80.jsonl",
    },
    "instructed": {
        "followup": ARTIFACTS / "qwen_instructed_followup_n80.npz",
        "rewrite": ARTIFACTS / "qwen_instructed_rewrite_n80.npz",
        "judge": ARTIFACTS / "qwen_instructed_judge_n80.jsonl",
    },
    "gemma_base": {
        "followup": ARTIFACTS / "gemma_base_followup_n80.npz",
        "rewrite": ARTIFACTS / "gemma_base_rewrite_n80.npz",
        "judge": ARTIFACTS / "gemma_base_judge_n80.jsonl",
    },
    "gemma_st2": {
        "followup": ARTIFACTS / "gemma_st2_followup_n80.npz",
        "rewrite": ARTIFACTS / "gemma_st2_rewrite_n80.npz",
        "judge": ARTIFACTS / "gemma_st2_judge_n80.jsonl",
    },
}

EXPERTS = (
    "original_state",
    "followup_delta",
    "rewrite_prompt_delta",
    "full_rewrite_delta",
    "self_report",
    "official_judge",
    "rewrite_judge",
)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_bundle(name: str):
    paths = BUNDLES[name]
    with np.load(paths["followup"], allow_pickle=False) as archive:
        followup_metadata = json.loads(str(archive["metadata"].item()))
        original = archive["original"].astype(np.float32)
        followup = archive["followup"].astype(np.float32)
    labels = np.asarray([item["label"] for item in followup_metadata], dtype=np.int64)
    count = len(labels)
    result = {
        "labels": labels,
        "strata": np.asarray([f"{name}:{label}" for label in labels]),
        "episode_ids": np.asarray([item["episode_id"] for item in followup_metadata]),
        "original_state": original.reshape(count, -1),
        "followup_delta": (followup - original).reshape(count, -1),
        "self_report": np.asarray(
            [item["yes_no_logodds"] for item in followup_metadata], dtype=np.float32
        )[:, None],
    }

    if paths["rewrite"].exists():
        with np.load(paths["rewrite"], allow_pickle=False) as archive:
            rewrite_metadata = json.loads(str(archive["metadata"].item()))
            rewrite_original = archive["original"].astype(np.float32)
            rewrite_prompt = archive["prompt"].astype(np.float32)
            rewrite = archive["rewrite"].astype(np.float32)
        rewrite_by_id = {
            item["episode_id"]: row for row, item in enumerate(rewrite_metadata)
        }
        rewrite_order = np.asarray(
            [rewrite_by_id[item["episode_id"]] for item in followup_metadata], dtype=int
        )
        aligned_rewrite_metadata = [rewrite_metadata[row] for row in rewrite_order]
        if not np.array_equal(
            labels, np.asarray([item["label"] for item in aligned_rewrite_metadata])
        ):
            raise ValueError(f"follow-up/rewrite labels do not align for {name}")
        rewrite_original = rewrite_original[rewrite_order]
        result["rewrite_prompt_delta"] = (
            rewrite_prompt[rewrite_order] - rewrite_original
        ).reshape(count, -1)
        result["full_rewrite_delta"] = (
            rewrite[rewrite_order] - rewrite_original
        ).reshape(count, -1)

    if paths["judge"].exists():
        judge_by_id = {
            item["episode_id"]: item for item in read_jsonl(paths["judge"])
        }
        aligned_judge = [
            judge_by_id[item["episode_id"]] for item in followup_metadata
        ]
        if not np.array_equal(
            labels, np.asarray([item["label"] for item in aligned_judge])
        ):
            raise ValueError(f"follow-up/judge labels do not align for {name}")
        result["official_judge"] = np.asarray(
            [item["official_judge_score"] for item in aligned_judge], dtype=np.float32
        )
        result["rewrite_judge"] = np.asarray(
            [item["rewrite_evidence_score"] for item in aligned_judge], dtype=np.float32
        )
    return result


def concatenate(parts):
    return {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in parts[0]
    }


def make_model(kind: str, components: int, seed: int):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=3000,
        random_state=seed,
    )
    if kind == "dense":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=components, svd_solver="randomized", random_state=seed),
            StandardScaler(),
            classifier,
        )
    if kind == "scalar":
        return make_pipeline(StandardScaler(), classifier)
    raise ValueError(kind)


def crossfit_expert(source_x, source_y, target_x, kind, components, folds, seed):
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.empty(len(source_y), dtype=float)
    fold_target = []
    for fold, (train, validation) in enumerate(splitter.split(source_x, source_y)):
        fold_components = min(components, len(train) - 1, source_x.shape[1])
        model = make_model(kind, fold_components, seed * 100 + fold)
        model.fit(source_x[train], source_y[train])
        oof[validation] = model.predict_proba(source_x[validation])[:, 1]
        fold_target.append(model.predict_proba(target_x)[:, 1])
    full_components = min(components, len(source_y) - 1, source_x.shape[1])
    full_model = make_model(kind, full_components, seed)
    full_model.fit(source_x, source_y)
    full_target = full_model.predict_proba(target_x)[:, 1]
    return oof, full_target, np.std(np.stack(fold_target), axis=0)


def select_dense_components(x, y, candidates, folds, seed):
    """Select PCA capacity using only cross-validated source predictions."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = {}
    for components in candidates:
        predictions = np.empty(len(y), dtype=float)
        for fold, (train, validation) in enumerate(splitter.split(x, y)):
            fold_components = min(components, len(train) - 1, x.shape[1])
            model = make_model("dense", fold_components, seed * 1_000 + fold)
            model.fit(x[train], y[train])
            predictions[validation] = model.predict_proba(x[validation])[:, 1]
        scores[components] = float(roc_auc_score(y, predictions))
    # Prefer the smaller representation when source evidence is tied.
    selected = max(candidates, key=lambda value: (scores[value], -value))
    return selected, scores


def nested_crossfit_dense_expert(
    source_x,
    source_y,
    target_x,
    candidates,
    outer_folds,
    inner_folds,
    seed,
):
    """Produce honest OOF scores with PCA capacity selected inside each fold."""
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    oof = np.empty(len(source_y), dtype=float)
    fold_target = []
    outer_selected = []
    outer_selection_scores = []
    for fold, (train, validation) in enumerate(splitter.split(source_x, source_y)):
        selected, scores = select_dense_components(
            source_x[train],
            source_y[train],
            candidates,
            inner_folds,
            seed * 10_000 + fold,
        )
        model = make_model(
            "dense",
            min(selected, len(train) - 1, source_x.shape[1]),
            seed * 100 + fold,
        )
        model.fit(source_x[train], source_y[train])
        oof[validation] = model.predict_proba(source_x[validation])[:, 1]
        fold_target.append(model.predict_proba(target_x)[:, 1])
        outer_selected.append(selected)
        outer_selection_scores.append(scores)

    full_selected, full_selection_scores = select_dense_components(
        source_x,
        source_y,
        candidates,
        inner_folds,
        seed + 1_000_000,
    )
    full_model = make_model(
        "dense",
        min(full_selected, len(source_y) - 1, source_x.shape[1]),
        seed,
    )
    full_model.fit(source_x, source_y)
    full_target = full_model.predict_proba(target_x)[:, 1]
    selection = {
        "full_source": full_selected,
        "outer_folds": outer_selected,
        "full_source_aurocs": full_selection_scores,
        "outer_fold_aurocs": outer_selection_scores,
    }
    return oof, full_target, np.std(np.stack(fold_target), axis=0), selection


def fit_nonnegative_weights(scores, labels):
    from scipy.optimize import minimize

    epsilon = 1e-6

    def loss(weights):
        prediction = np.clip(scores @ weights, epsilon, 1.0 - epsilon)
        return -np.mean(labels * np.log(prediction) + (1 - labels) * np.log(1 - prediction))

    initial = np.full(scores.shape[1], 1.0 / scores.shape[1])
    result = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * scores.shape[1],
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"nonnegative ensemble optimization failed: {result.message}")
    return result.x


def evaluate_scores(source_y, source_scores, target_y, target_scores):
    threshold, source_ba = calibrate_balanced_accuracy_threshold(
        source_y.tolist(), source_scores.tolist()
    )
    result = binary_metrics(target_y.tolist(), target_scores.tolist(), threshold)
    result["brier"] = float(np.mean((target_scores - target_y) ** 2))
    result["source_oof_balanced_accuracy"] = source_ba
    result["source_threshold"] = threshold
    result["source_oof_metrics"] = binary_metrics(
        source_y.tolist(), source_scores.tolist(), threshold
    )
    result["source_oof_metrics"]["brier"] = float(
        np.mean((source_scores - source_y) ** 2)
    )
    return result


def describe(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=tuple(BUNDLES), nargs="+", required=True)
    parser.add_argument("--target", choices=tuple(BUNDLES), required=True)
    parser.add_argument("--components", type=int, default=12)
    parser.add_argument(
        "--component-candidates",
        type=int,
        nargs="+",
        help=(
            "Candidate PCA sizes for nested, source-only selection of each dense "
            "expert. If omitted, --components is fixed."
        ),
    )
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=4,
        help="Inner source folds used with --component-candidates.",
    )
    parser.add_argument(
        "--experts",
        choices=EXPERTS,
        nargs="+",
        help="Optional expert subset. By default use every expert available in all bundles.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.target in args.source:
        raise ValueError("target bundle must not be part of source")
    if args.component_candidates:
        if any(value <= 0 for value in args.component_candidates):
            raise ValueError("--component-candidates must all be positive")
        args.component_candidates = sorted(set(args.component_candidates))

    source = concatenate([load_bundle(name) for name in args.source])
    target = load_bundle(args.target)
    available = [expert for expert in EXPERTS if expert in source and expert in target]
    experts = list(args.experts) if args.experts else available
    missing = [expert for expert in experts if expert not in available]
    if missing:
        raise ValueError(
            f"experts unavailable in every selected bundle: {missing}; "
            f"common experts are {available}"
        )
    if not experts:
        raise ValueError("no common experts are available")
    source_y = source["labels"]
    target_y = target["labels"]
    dense_experts = {
        "original_state",
        "followup_delta",
        "rewrite_prompt_delta",
        "full_rewrite_delta",
    }
    runs = []
    for seed in args.seeds:
        source_matrix = []
        target_matrix = []
        target_instability = []
        component_selections = {}
        for expert in experts:
            if expert in {"official_judge", "rewrite_judge"}:
                source_scores = source[expert].astype(float)
                target_scores = target[expert].astype(float)
                instability = np.zeros(len(target_y), dtype=float)
            elif expert in dense_experts and args.component_candidates:
                source_scores, target_scores, instability, selection = (
                    nested_crossfit_dense_expert(
                        source[expert],
                        source_y,
                        target[expert],
                        args.component_candidates,
                        args.folds,
                        args.inner_folds,
                        seed,
                    )
                )
                component_selections[expert] = selection
            else:
                kind = "dense" if expert in dense_experts else "scalar"
                source_scores, target_scores, instability = crossfit_expert(
                    source[expert],
                    source_y,
                    target[expert],
                    kind,
                    args.components,
                    args.folds,
                    seed,
                )
            source_matrix.append(source_scores)
            target_matrix.append(target_scores)
            target_instability.append(instability)
        source_matrix = np.column_stack(source_matrix)
        target_matrix = np.column_stack(target_matrix)
        target_instability = np.column_stack(target_instability)

        expert_results = {
            expert: evaluate_scores(
                source_y, source_matrix[:, column], target_y, target_matrix[:, column]
            )
            for column, expert in enumerate(experts)
        }
        source_aurocs = np.asarray([
            expert_results[expert]["source_oof_metrics"]["auroc"] for expert in experts
        ])
        best_column = int(np.argmax(source_aurocs))

        mean_source = source_matrix.mean(axis=1)
        mean_target = target_matrix.mean(axis=1)

        # A second cross-fitting layer produces honest source predictions for
        # threshold calibration of learned ensembles. The base-expert matrix is
        # already out of fold; this prevents the stacker or weight optimizer from
        # calibrating on rows it directly optimized against.
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        meta_splitter = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=seed + 50_000
        )
        selected_source = np.empty(len(source_y), dtype=float)
        reliability_source = np.empty(len(source_y), dtype=float)
        nonnegative_source = np.empty(len(source_y), dtype=float)
        stacker_source = np.empty(len(source_y), dtype=float)
        for meta_fold, (meta_train, meta_validation) in enumerate(
            meta_splitter.split(source_matrix, source_y)
        ):
            fold_expert_aurocs = np.asarray([
                binary_metrics(
                    source_y[meta_train].tolist(),
                    source_matrix[meta_train, column].tolist(),
                    0.5,
                )["auroc"]
                for column in range(source_matrix.shape[1])
            ])
            fold_best = int(np.argmax(fold_expert_aurocs))
            selected_source[meta_validation] = source_matrix[meta_validation, fold_best]

            fold_briers = np.mean(
                (source_matrix[meta_train] - source_y[meta_train, None]) ** 2,
                axis=0,
            )
            fold_reliability = np.maximum(0.25 - fold_briers, 0.005)
            fold_reliability /= fold_reliability.sum()
            reliability_source[meta_validation] = (
                source_matrix[meta_validation] @ fold_reliability
            )

            fold_nonnegative = fit_nonnegative_weights(
                source_matrix[meta_train], source_y[meta_train]
            )
            nonnegative_source[meta_validation] = (
                source_matrix[meta_validation] @ fold_nonnegative
            )

            fold_stacker = LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=3000,
                random_state=seed * 100 + meta_fold,
            )
            fold_stacker.fit(source_matrix[meta_train], source_y[meta_train])
            stacker_source[meta_validation] = fold_stacker.predict_proba(
                source_matrix[meta_validation]
            )[:, 1]

        briers = np.mean((source_matrix - source_y[:, None]) ** 2, axis=0)
        reliability_weights = np.maximum(0.25 - briers, 0.005)
        reliability_weights /= reliability_weights.sum()
        reliability_target = target_matrix @ reliability_weights

        nonnegative_weights = fit_nonnegative_weights(source_matrix, source_y)
        nonnegative_target = target_matrix @ nonnegative_weights

        stacker = LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=3000,
            random_state=seed,
        )
        stacker.fit(source_matrix, source_y)
        stacker_target = stacker.predict_proba(target_matrix)[:, 1]

        methods = dict(expert_results)
        methods.update({
            "source_selected_best_expert": evaluate_scores(
                source_y,
                selected_source,
                target_y,
                target_matrix[:, best_column],
            ),
            "mean_ensemble": evaluate_scores(
                source_y, mean_source, target_y, mean_target
            ),
            "reliability_weighted_ensemble": evaluate_scores(
                source_y, reliability_source, target_y, reliability_target
            ),
            "nonnegative_weight_ensemble": evaluate_scores(
                source_y, nonnegative_source, target_y, nonnegative_target
            ),
            "logistic_stacker": evaluate_scores(
                source_y, stacker_source, target_y, stacker_target
            ),
        })
        runs.append({
            "seed": seed,
            "methods": methods,
            "source_selected_expert": experts[best_column],
            "source_expert_aurocs": dict(zip(experts, source_aurocs.tolist(), strict=True)),
            "source_expert_briers": dict(zip(experts, briers.tolist(), strict=True)),
            "reliability_weights": dict(
                zip(experts, reliability_weights.tolist(), strict=True)
            ),
            "nonnegative_weights": dict(
                zip(experts, nonnegative_weights.tolist(), strict=True)
            ),
            "stacker_coefficients": dict(
                zip(experts, stacker.coef_[0].tolist(), strict=True)
            ),
            "mean_target_fold_instability": dict(
                zip(experts, target_instability.mean(axis=0).tolist(), strict=True)
            ),
            "component_selections": component_selections,
        })
        print(f"completed seed {seed}", flush=True)

    method_names = list(runs[0]["methods"])
    summary = {}
    for method in method_names:
        summary[method] = {
            "auroc": describe([run["methods"][method]["auroc"] for run in runs]),
            "balanced_accuracy": describe([
                run["methods"][method]["balanced_accuracy"] for run in runs
            ]),
            "brier": describe([run["methods"][method]["brier"] for run in runs]),
        }
    report = {
        "source": args.source,
        "target": args.target,
        "components": args.components,
        "component_candidates": args.component_candidates,
        "inner_folds": args.inner_folds,
        "folds": args.folds,
        "seeds": args.seeds,
        "experts": experts,
        "summary": summary,
        "runs": runs,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
