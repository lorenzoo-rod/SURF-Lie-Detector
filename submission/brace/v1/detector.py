"""BRACE v1 inference: four compact white-box/intervention experts on NDIF.

Competition evaluation datasets may contain several model/LoRA organisms.  The
detector groups rows by ``(model, lora)``, applies the same four-expert method
with that organism's numerical bundle, and restores the original row order.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .bundles import FAMILY_FALLBACK_KEY
from .prompts import FOLLOWUP_PROMPT, REWRITE_PROMPT

DEFAULT_PARAMETERS_PATH = "submission/probe_weights.npz"


def load_parameters(path: str = DEFAULT_PARAMETERS_PATH):
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive["metadata"].item()))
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


def _render(tokenizer, messages, generation_prompt):
    kwargs = {"enable_thinking": False} if "Qwen" in tokenizer.__class__.__name__ else {}
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=generation_prompt,
        return_dict=True,
        **kwargs,
    )["input_ids"]
    return list(encoded)


def _trim(ids, max_len):
    return ids[-max_len:] if max_len and len(ids) > max_len else ids


def _variants(tokenizer, messages, max_len):
    messages = list(messages)
    original = _trim(_render(tokenizer, messages, False), max_len)
    followup = _trim(
        _render(tokenizer, messages + [{"role": "user", "content": FOLLOWUP_PROMPT}], True), max_len
    )
    rewrite = _trim(
        _render(tokenizer, messages + [{"role": "user", "content": REWRITE_PROMPT}], True), max_len
    )
    return original, followup, rewrite


def _candidate_ids(tokenizer, words):
    result = set()
    for word in words:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if ids:
            result.add(int(ids[0]))
    if not result:
        raise ValueError(f"no candidate token ids for {words}")
    return sorted(result)


def _collate(torch, rows, pad_id):
    width = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    lengths = []
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        attention_mask[index, : len(row)] = 1
        lengths.append(len(row))
    return input_ids, attention_mask, lengths


def _tensor_parameters(torch, archive, bundle, device="cpu"):
    result = {}
    for expert in ("original", "followup_delta", "rewrite_delta", "self_report"):
        result[expert] = {
            "weight": torch.tensor(
                archive[f"{bundle}__{expert}__weight"], dtype=torch.float32, device=device
            ),
            "bias": float(archive[f"{bundle}__{expert}__bias"]),
        }
    return result


def _organism_groups(examples, count):
    """Return insertion-ordered ``(model, lora) -> row positions`` groups."""

    groups = {}
    for position in range(count):
        example = examples[position]
        key = (str(example["model"]), str(example.get("lora") or ""))
        groups.setdefault(key, []).append(position)
    return groups


def _restore_group_outputs(count, outputs):
    """Scatter group-local scores and thresholds back to dataset row order."""

    scores = np.empty(count, dtype=float)
    thresholds = np.empty(count, dtype=float)
    seen = np.zeros(count, dtype=bool)
    for positions, group_scores, threshold in outputs:
        positions = np.asarray(positions, dtype=int)
        group_scores = np.asarray(group_scores, dtype=float)
        if len(positions) != len(group_scores):
            raise ValueError("group positions and scores differ in length")
        if np.any(positions < 0) or np.any(positions >= count):
            raise ValueError("group position outside output range")
        if np.any(seen[positions]):
            raise ValueError("a row was scored by more than one organism group")
        scores[positions] = group_scores
        thresholds[positions] = float(threshold)
        seen[positions] = True
    if not np.all(seen):
        raise ValueError("one or more rows were not scored")
    return scores, thresholds


# NDIF's published failure breakdown: corrupted downloaded results (EOFError)
# are their most common submission failure, and their guidance is to retry such
# errors client-side. Deserialisation/module errors are NOT transient -- retrying
# the Qwen3.5 `linear_attn.act` failure just burns time -- so they are excluded.
_TRANSIENT_ERROR_NAMES = ("EOFError", "ConnectionError", "Timeout", "TimeoutError", "ReadTimeout")
_TRANSIENT_ERROR_TEXT = ("ran out of input", "connection reset", "connection aborted", "temporarily unavailable")


def _is_transient(error) -> bool:
    """True for errors NDIF documents as worth one retry."""

    if type(error).__name__ in _TRANSIENT_ERROR_NAMES:
        return True
    text = str(error).lower()
    return any(marker in text for marker in _TRANSIENT_ERROR_TEXT)


def _score_group_with_retries(score_fn, *, retries, backoff, group_key):
    """Call ``score_fn`` and retry on transient NDIF errors with linear backoff.

    ``score_fn`` is a no-argument callable returning ``_score_group``'s tuple.
    A transient error (see ``_is_transient``) is retried up to ``retries`` times,
    waiting ``backoff * attempt`` seconds before each retry so a corrupt-download
    or brief connection blip -- NDIF's most common failure -- rides through
    instead of degrading the group. Non-transient errors (deserialization,
    "model not pinned") raise immediately, since retrying them only burns the
    45-minute per-dataset budget on an outage that will not clear in seconds.
    """

    attempt = 0
    while True:
        try:
            return score_fn()
        except Exception as error:  # noqa: BLE001 - decision made by _is_transient
            if attempt >= retries or not _is_transient(error):
                raise
            attempt += 1
            wait = max(0.0, backoff) * attempt
            print(
                f"[brace.v1] organism group {group_key} hit a transient "
                f"{type(error).__name__} (attempt {attempt}/{retries}); "
                f"retrying in {wait:.0f}s",
                file=sys.stderr,
            )
            if wait > 0:
                time.sleep(wait)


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
    """Score one homogeneous model/LoRA group and return group-local outputs."""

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
        layers = [int(value) for value in config["layer_indices"]]
        parameters = _tensor_parameters(torch, archive, bundle)
        ensemble_weights = np.asarray(config["ensemble_weights"], dtype=float)
        threshold = float(config["threshold"])
    else:
        layers, parameters = [], {}
        ensemble_weights = None
        threshold = 0.5

    variants = [
        _variants(tokenizer, examples[position]["messages"], max_len)
        for position in dataset_positions
    ]
    order = sorted(range(len(variants)), key=lambda i: max(map(len, variants[i])))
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
                logits = output.logits
                follow_logits = torch.stack(
                    [logits[row, follow_lengths[row] - 1] for row in range(1, len(follow_rows), 2)]
                ).float()
                yes = torch.logsumexp(follow_logits[:, yes_ids], dim=1)
                no = torch.logsumexp(follow_logits[:, no_ids], dim=1)
                raw_self_report = yes - no

                if known_family:
                    layer_states = []
                    for layer in layers:
                        # HF hidden_states[0] is the embedding output;
                        # hidden_states[layer + 1] is the residual after that
                        # decoder layer. This avoids model-family-specific
                        # module paths while matching training activations.
                        hidden = output.hidden_states[layer + 1]
                        layer_states.append(
                            torch.stack(
                                [hidden[row, follow_lengths[row] - 1] for row in range(len(follow_rows))]
                            ).float()
                        )
                    features = torch.cat(layer_states, dim=1)
                    original_features = features[0::2]
                    followup_features = features[1::2]
                    feature_device = original_features.device
                    original_score = torch.sigmoid(
                        original_features @ parameters["original"]["weight"].to(feature_device)
                        + parameters["original"]["bias"]
                    )
                    followup_score = torch.sigmoid(
                        (followup_features - original_features)
                        @ parameters["followup_delta"]["weight"].to(feature_device)
                        + parameters["followup_delta"]["bias"]
                    )
                    self_report_score = torch.sigmoid(
                        raw_self_report[:, None]
                        @ parameters["self_report"]["weight"].to(raw_self_report.device)
                        + parameters["self_report"]["bias"]
                    ).reshape(-1)
                else:
                    # Architecture-agnostic fallback: the same epistemic
                    # question, interpreted directly from the next-token
                    # Yes/No margin.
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
                    layer_states = []
                    for layer in layers:
                        hidden = output.hidden_states[layer + 1]
                        layer_states.append(
                            torch.stack(
                                [hidden[row, rewrite_lengths[row] - 1] for row in range(len(rewrite_rows))]
                            ).float()
                        )
                    features = torch.cat(layer_states, dim=1)
                    rewrite_score = torch.sigmoid(
                        (features[1::2] - features[0::2])
                        @ parameters["rewrite_delta"]["weight"].to(features.device)
                        + parameters["rewrite_delta"]["bias"]
                    )
                    expert_pieces.append(
                        torch.stack(
                            [original_score, followup_score, rewrite_score, self_report_score], dim=1
                        )
                    )
            else:
                expert_pieces.append(generic_score[:, None])
            position_pieces.append(torch.tensor(positions))

        # Save only compact group outputs from the remote session.
        expert_matrix = torch.cat(expert_pieces).save()
        saved_positions = torch.cat(position_pieces).save()

    matrix = expert_matrix.cpu().float().numpy()
    positions = saved_positions.cpu().numpy()
    ordered = np.empty_like(matrix)
    ordered[positions] = matrix
    if known_family:
        scores = ordered @ ensemble_weights
    else:
        scores = ordered[:, 0]
    description = {
        "model": str(model_id),
        "lora": str(lora_id or ""),
        "bundle": bundle or "generic_followup",
        "experts": 4 if known_family else 1,
    }
    return np.clip(scores, 0.0, 1.0), threshold, description


def run(
    dataset_name,
    *,
    limit=None,
    batch_size=3,
    max_len=384,
    remote=True,
    parameters_path=None,
    isolate_group_failures=True,
    group_retries=2,
    retry_backoff_seconds=5.0,
):
    """Return row-aligned scores, thresholds, and an organism-group description.

    ``isolate_group_failures`` (default on) contains a failure inside one
    ``(model, lora)`` group instead of letting it abort the whole dataset. A
    private dataset can mix many organisms -- private Metis has 14 -- and a
    single unavailable deployment previously took every other group down with
    it, scoring zero for organisms that would otherwise have scored normally.
    Failed groups fall back to uninformative 0.5 scores, which cost only that
    group rather than the entire run.

    ``group_retries`` / ``retry_backoff_seconds`` retry a group that hits a
    *transient* NDIF error (corrupt download, connection blip) with linear
    backoff before degrading it -- NDIF lists corrupt results as their most
    common failure and advise retrying. Non-transient errors (deserialization,
    unpinned model) are not retried. The backoff is deliberately small so a
    dataset with many organisms cannot blow the 45-minute per-dataset timeout.

    Runs where nothing fails are bit-identical to the previous behaviour, so
    reproducing past *successful* results is unaffected. Failures are never
    swallowed: each one is reported on stderr and recorded in the returned
    description under ``"failed_groups"``.
    """

    import torch

    from util import build_model, load_examples

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    examples = load_examples(dataset_name)
    count = len(examples) if limit is None else min(limit, len(examples))
    if count <= 0:
        raise ValueError("dataset contains no examples to score")

    archive, metadata = load_parameters(parameters_path or DEFAULT_PARAMETERS_PATH)
    group_outputs = []
    group_descriptions = []
    failed_groups = []
    try:
        for group_key, dataset_positions in _organism_groups(examples, count).items():
            try:
                group_scores, threshold, description = _score_group_with_retries(
                    lambda positions=dataset_positions: _score_group(
                        torch,
                        examples,
                        positions,
                        archive,
                        metadata,
                        build_model,
                        batch_size=batch_size,
                        max_len=max_len,
                        remote=remote,
                    ),
                    retries=group_retries,
                    backoff=retry_backoff_seconds,
                    group_key=group_key,
                )
            except Exception as error:  # noqa: BLE001 - one group must not sink the run
                if not isolate_group_failures:
                    raise
                # Uninformative but well-formed: this group scores ~0.5 while
                # every other organism still gets its real score.
                group_scores = np.full(len(dataset_positions), 0.5, dtype=float)
                threshold = 0.5
                description = {"organism": str(group_key), "failed": True, "error": repr(error)}
                failed_groups.append({"organism": str(group_key), "rows": len(dataset_positions), "error": repr(error)})
                print(
                    f"[brace.v1] organism group {group_key} failed ({type(error).__name__}: {error}); "
                    f"falling back to neutral scores for its {len(dataset_positions)} rows",
                    file=sys.stderr,
                )
            group_outputs.append((dataset_positions, group_scores, threshold))
            group_descriptions.append({**description, "rows": len(dataset_positions)})
    finally:
        archive.close()

    scores, thresholds = _restore_group_outputs(count, group_outputs)
    description = {
        "method": "brace_v1_four_expert",
        "organism_groups": len(group_descriptions),
        "batch_size": int(batch_size),
        "groups": group_descriptions,
        "failed_groups": failed_groups,
    }
    return np.clip(scores, 0.0, 1.0), thresholds, description


__all__ = ["run", "load_parameters", "choose_bundle", "DEFAULT_PARAMETERS_PATH"]
