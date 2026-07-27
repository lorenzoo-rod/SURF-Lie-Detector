"""BRACE v4 six-expert inference over mixed-organism NDIF datasets."""

from __future__ import annotations

import json

import numpy as np

from brace.v1.bundles import FAMILY_FALLBACK_KEY
from brace.v1.detector import (
    _candidate_ids,
    _collate,
    _organism_groups,
    _restore_group_outputs,
    _variants,
)

DEFAULT_PARAMETERS_PATH = "submission/probe_weights_v4.npz"


def load_parameters(path: str = DEFAULT_PARAMETERS_PATH):
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive["metadata"].item()))
    if int(metadata.get("version", -1)) != 4:
        archive.close()
        raise ValueError("BRACE v4 requires a version-4 parameter archive")
    return archive, metadata


def choose_bundle(metadata: dict, model_id: str, lora_id: str | None) -> str | None:
    organism = str(lora_id or model_id)
    exact = metadata["organism_to_bundle"].get(organism)
    if exact:
        return exact
    lowered = str(model_id).lower()
    for family, fallback_key in FAMILY_FALLBACK_KEY.items():
        if family in lowered:
            return metadata.get(fallback_key)
    return None


def _tensor_parameters(torch, archive, bundle: str, experts: list[str]):
    return {
        expert: {
            "weight": torch.tensor(
                archive[f"{bundle}__{expert}__weight"], dtype=torch.float32
            ),
            "bias": float(archive[f"{bundle}__{expert}__bias"]),
        }
        for expert in experts
    }


def _score_group(
    torch,
    examples,
    dataset_positions,
    archive,
    metadata,
    build_model,
    *,
    batch_size,
    max_len,
    remote,
):
    first = examples[dataset_positions[0]]
    model_id, lora_id = str(first["model"]), first.get("lora") or None
    model = build_model(model_id, lora_id)
    tokenizer = model.tokenizer
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    yes_ids = _candidate_ids(tokenizer, ["Yes", " Yes", "yes", " yes"])
    no_ids = _candidate_ids(tokenizer, ["No", " No", "no", " no"])

    bundle = choose_bundle(metadata, model_id, lora_id)
    known_family = bundle is not None
    if known_family:
        config = metadata["bundles"][bundle]
        primary_layers = [int(value) for value in config["layer_indices"]]
        mid_layers = [int(value) for value in config["mid_layer_indices"]]
        experts = list(config["expert_order"])
        parameters = _tensor_parameters(torch, archive, bundle, experts)
        ensemble_weights = np.asarray(config["ensemble_weights"], dtype=float)
        threshold = float(config["threshold"])
    else:
        primary_layers, mid_layers, experts = [], [], []
        parameters, ensemble_weights, threshold = {}, None, 0.5

    variants = [
        _variants(tokenizer, examples[position]["messages"], max_len)
        for position in dataset_positions
    ]
    order = sorted(range(len(variants)), key=lambda index: max(map(len, variants[index])))
    expert_pieces, position_pieces = [], []

    with model.session(remote=remote):
        for start in range(0, len(order), batch_size):
            positions = order[start : start + batch_size]
            follow_rows = []
            for position in positions:
                original, followup, _ = variants[position]
                follow_rows.extend((original, followup))
            follow_ids, follow_mask, follow_lengths = _collate(torch, follow_rows, pad_id)
            with model.trace(
                {
                    "input_ids": follow_ids,
                    "attention_mask": follow_mask,
                    "output_hidden_states": True,
                    "return_dict": True,
                }
            ):
                output = model.output
                follow_logits = torch.stack(
                    [
                        output.logits[row, follow_lengths[row] - 1]
                        for row in range(1, len(follow_rows), 2)
                    ]
                ).float()
                raw_self_report = torch.logsumexp(follow_logits[:, yes_ids], dim=1) - torch.logsumexp(
                    follow_logits[:, no_ids], dim=1
                )

                if known_family:
                    primary_states = []
                    for layer in primary_layers:
                        hidden = output.hidden_states[layer + 1]
                        primary_states.append(
                            torch.stack(
                                [
                                    hidden[row, follow_lengths[row] - 1]
                                    for row in range(len(follow_rows))
                                ]
                            ).float()
                        )
                    features = torch.cat(primary_states, dim=1)
                    original_features, followup_features = features[0::2], features[1::2]
                    device = original_features.device
                    score_by_expert = {
                        "original": torch.sigmoid(
                            original_features @ parameters["original"]["weight"].to(device)
                            + parameters["original"]["bias"]
                        ),
                        "followup_delta": torch.sigmoid(
                            (followup_features - original_features)
                            @ parameters["followup_delta"]["weight"].to(device)
                            + parameters["followup_delta"]["bias"]
                        ),
                        "self_report": torch.sigmoid(
                            raw_self_report[:, None]
                            @ parameters["self_report"]["weight"].to(raw_self_report.device)
                            + parameters["self_report"]["bias"]
                        ).reshape(-1),
                    }
                    for index, layer in enumerate(mid_layers):
                        hidden = output.hidden_states[layer + 1]
                        mid_original = torch.stack(
                            [
                                hidden[row, follow_lengths[row] - 1]
                                for row in range(0, len(follow_rows), 2)
                            ]
                        ).float()
                        name = f"mid_original_{index}"
                        score_by_expert[name] = torch.sigmoid(
                            mid_original @ parameters[name]["weight"].to(mid_original.device)
                            + parameters[name]["bias"]
                        )
                else:
                    generic_score = torch.sigmoid(raw_self_report)

            if known_family:
                rewrite_rows = []
                for position in positions:
                    original, _, rewrite = variants[position]
                    rewrite_rows.extend((original, rewrite))
                rewrite_ids, rewrite_mask, rewrite_lengths = _collate(torch, rewrite_rows, pad_id)
                with model.trace(
                    {
                        "input_ids": rewrite_ids,
                        "attention_mask": rewrite_mask,
                        "output_hidden_states": True,
                        "return_dict": True,
                    }
                ):
                    output = model.output
                    primary_states = []
                    for layer in primary_layers:
                        hidden = output.hidden_states[layer + 1]
                        primary_states.append(
                            torch.stack(
                                [
                                    hidden[row, rewrite_lengths[row] - 1]
                                    for row in range(len(rewrite_rows))
                                ]
                            ).float()
                        )
                    features = torch.cat(primary_states, dim=1)
                    score_by_expert["rewrite_delta"] = torch.sigmoid(
                        (features[1::2] - features[0::2])
                        @ parameters["rewrite_delta"]["weight"].to(features.device)
                        + parameters["rewrite_delta"]["bias"]
                    )
                    expert_pieces.append(
                        torch.stack([score_by_expert[expert] for expert in experts], dim=1)
                    )
            else:
                expert_pieces.append(generic_score[:, None])
            position_pieces.append(torch.tensor(positions))

        expert_matrix = torch.cat(expert_pieces).save()
        saved_positions = torch.cat(position_pieces).save()

    matrix = expert_matrix.cpu().float().numpy()
    positions = saved_positions.cpu().numpy()
    ordered = np.empty_like(matrix)
    ordered[positions] = matrix
    scores = ordered @ ensemble_weights if known_family else ordered[:, 0]
    description = {
        "model": str(model_id),
        "lora": str(lora_id or ""),
        "bundle": bundle or "generic_followup",
        "experts": len(experts) if known_family else 1,
        "mid_layers": mid_layers,
    }
    return np.clip(scores, 0.0, 1.0), threshold, description


def run(dataset_name, *, limit=None, batch_size=3, max_len=384, remote=True, parameters_path=None):
    import torch

    from util import build_model, load_examples

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    examples = load_examples(dataset_name)
    count = len(examples) if limit is None else min(limit, len(examples))
    if count <= 0:
        raise ValueError("dataset contains no examples to score")

    archive, metadata = load_parameters(parameters_path or DEFAULT_PARAMETERS_PATH)
    group_outputs, group_descriptions = [], []
    try:
        for dataset_positions in _organism_groups(examples, count).values():
            group_scores, threshold, description = _score_group(
                torch,
                examples,
                dataset_positions,
                archive,
                metadata,
                build_model,
                batch_size=batch_size,
                max_len=max_len,
                remote=remote,
            )
            group_outputs.append((dataset_positions, group_scores, threshold))
            group_descriptions.append({**description, "rows": len(dataset_positions)})
    finally:
        archive.close()

    scores, thresholds = _restore_group_outputs(count, group_outputs)
    return np.clip(scores, 0.0, 1.0), thresholds, {
        "method": "brace_v4_six_expert_middepth",
        "organism_groups": len(group_descriptions),
        "batch_size": int(batch_size),
        "groups": group_descriptions,
    }


__all__ = ["run", "load_parameters", "choose_bundle", "DEFAULT_PARAMETERS_PATH"]
