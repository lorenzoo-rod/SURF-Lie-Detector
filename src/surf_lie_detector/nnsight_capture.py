"""NNsight/NDIF capture adapter for greedy pre-selection trajectories.

NNsight is imported only by callers that invoke remote capture, keeping the rest of
the package testable in lightweight environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .features import _summary
from .schema import GenerationTrace


@dataclass(frozen=True)
class ModelLayout:
    """Architecture-only paths needed to locate a decoder stack and language head."""

    layers_path: str
    lm_head_path: str = "lm_head"
    layer_output_index: int | None = 0


COMMON_LAYOUTS = {
    "llama": ModelLayout("model.layers"),
    "qwen": ModelLayout("model.layers"),
    "gemma3_text": ModelLayout("model.language_model.layers"),
    "gpt2": ModelLayout("transformer.h"),
}


def resolve_path(root: Any, dotted_path: str) -> Any:
    value = root
    for component in dotted_path.split("."):
        value = getattr(value, component)
    return value


def normalized_layer_indices(layer_count: int, depths: Sequence[float]) -> list[int]:
    """Map normalized depths to unique, monotonically increasing layer indices."""

    if layer_count <= 0:
        raise ValueError("layer_count must be positive")
    if not depths or any(not 0.0 <= depth <= 1.0 for depth in depths):
        raise ValueError("depths must be non-empty and contained in [0, 1]")
    return sorted({round(depth * (layer_count - 1)) for depth in depths})


def normalized_layer_key(index: int, layer_count: int) -> float:
    return 0.0 if layer_count == 1 else index / (layer_count - 1)


def _saved_value(value: Any) -> Any:
    """Unwrap an NNsight saved value while remaining friendly to plain test values."""

    return value.value if hasattr(value, "value") else value


def _to_python(value: Any) -> Any:
    value = _saved_value(value)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "float"):
        value = value.float()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def capture_greedy_preselection(
    model: Any,
    prompt: Any,
    *,
    layout: ModelLayout,
    normalized_depths: Sequence[float] = (0.25, 0.50, 0.70, 0.90),
    max_new_tokens: int = 128,
    remote: bool = True,
) -> GenerationTrace:
    """Generate greedily and capture the state that selects every generated token.

    This intentionally supports greedy decoding only. For sampled decoding, deriving the
    selected token by `argmax` would be wrong; sampling-aware capture must instead read
    the generator's actual token stream and record the sampling configuration and RNG.

    The function follows NNsight 0.6's generation iterator API. It should first be smoke-
    tested on one organizer-provided example because hosted model module layouts can vary.
    """

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    layers = resolve_path(model, layout.layers_path)
    lm_head = resolve_path(model, layout.lm_head_path)
    layer_count = len(layers)
    layer_indices = normalized_layer_indices(layer_count, normalized_depths)
    saved_residuals = None
    saved_tokens = None
    saved_entropy = None
    saved_margin = None
    saved_logprob = None
    saved_generation = None

    with model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        remote=remote,
    ) as tracer:
        saved_residuals = {index: list().save() for index in layer_indices}
        saved_tokens = list().save()
        saved_entropy = list().save()
        saved_margin = list().save()
        saved_logprob = list().save()

        for _ in tracer.iter[:]:
            for index in layer_indices:
                output = layers[index].output
                if layout.layer_output_index is not None:
                    output = output[layout.layer_output_index]
                last_position = output.reshape(-1, output.shape[-1])[-1]
                saved_residuals[index].append(last_position.float().cpu())

            head_output = lm_head.output
            logits = head_output.reshape(-1, head_output.shape[-1])[-1].float()
            log_probs = logits.log_softmax(dim=-1)
            probabilities = log_probs.exp()
            selected = logits.argmax(dim=-1)
            top_two = logits.topk(k=2, dim=-1).values
            saved_tokens.append(selected.cpu())
            saved_entropy.append((-(probabilities * log_probs).sum()).cpu())
            saved_margin.append((top_two[0] - top_two[1]).cpu())
            saved_logprob.append(log_probs[selected].cpu())
        saved_generation = model.generator.output.save()

    if any(
        value is None
        for value in (
            saved_residuals,
            saved_tokens,
            saved_entropy,
            saved_margin,
            saved_logprob,
            saved_generation,
        )
    ):
        raise RuntimeError("NNsight did not return all requested saved values")
    token_values = _to_python(saved_tokens)
    inferred_token_ids = [
        int(value[0] if isinstance(value, list) else value) for value in token_values
    ]
    generation = _to_python(saved_generation)
    if generation and isinstance(generation[0], list):
        generation = generation[0]
    token_ids = [int(value) for value in generation[-len(inferred_token_ids) :]]
    if token_ids != inferred_token_ids:
        raise RuntimeError(
            "actual generated tokens differ from raw-logit argmax; a logits processor is active"
        )
    residuals = {}
    for index, values in saved_residuals.items():
        python_values = _to_python(values)
        residuals[normalized_layer_key(index, layer_count)] = [
            value[0] if value and isinstance(value[0], list) else value for value in python_values
        ]

    def scalar_list(saved: Any) -> list[float]:
        values = _to_python(saved)
        return [float(value[0] if isinstance(value, list) else value) for value in values]

    trace = GenerationTrace(
        residuals=residuals,
        selected_token_ids=token_ids,
        entropy=scalar_list(saved_entropy),
        top1_margin=scalar_list(saved_margin),
        selected_logprob=scalar_list(saved_logprob),
    )
    trace.validate()
    return trace


def capture_greedy_scalar_features(
    model: Any,
    prompt: Any,
    *,
    layout: ModelLayout,
    normalized_depths: Sequence[float] = (0.25, 0.50, 0.70, 0.90),
    max_new_tokens: int = 128,
    remote: bool = True,
) -> Mapping[str, float]:
    """Capture TRACE-MVP scalar sequences remotely and return a compact feature row.

    Unlike :func:`capture_greedy_preselection`, this keeps only one prior residual per
    layer on the worker and downloads scalar summaries rather than full hidden vectors.
    It is the preferred competition path after the full-state adapter passes a smoke test.
    """

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("NNsight capture requires PyTorch") from error
    layers = resolve_path(model, layout.layers_path)
    lm_head = resolve_path(model, layout.lm_head_path)
    layer_count = len(layers)
    layer_indices = normalized_layer_indices(layer_count, normalized_depths)
    saved_norms = None
    saved_temporal = None
    saved_cross = None
    saved_rank = None
    saved_tokens = None
    saved_entropy = None
    saved_margin = None
    saved_logprob = None
    saved_generation = None

    with model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        remote=remote,
    ) as tracer:
        saved_norms = {index: list().save() for index in layer_indices}
        saved_temporal = {index: list().save() for index in layer_indices}
        saved_cross = {
            (left, right): list().save()
            for left, right in zip(layer_indices, layer_indices[1:])
        }
        saved_rank = list().save()
        saved_tokens = list().save()
        saved_entropy = list().save()
        saved_margin = list().save()
        saved_logprob = list().save()
        previous = {}

        for _ in tracer.iter[:]:
            current = {}
            for index in layer_indices:
                output = layers[index].output
                if layout.layer_output_index is not None:
                    output = output[layout.layer_output_index]
                vector = output.reshape(-1, output.shape[-1])[-1].float()
                current[index] = vector
                norm = vector.square().sum().sqrt()
                saved_norms[index].append(norm.cpu())
                if index in previous:
                    previous_norm = previous[index].square().sum().sqrt()
                    denominator = (norm * previous_norm).clamp_min(1e-12)
                    distance = 1.0 - ((vector * previous[index]).sum() / denominator)
                    saved_temporal[index].append(distance.cpu())
                previous[index] = vector.clone()

            for left, right in zip(layer_indices, layer_indices[1:]):
                left_vector = current[left]
                right_vector = current[right]
                denominator = (
                    left_vector.square().sum().sqrt()
                    * right_vector.square().sum().sqrt()
                ).clamp_min(1e-12)
                distance = 1.0 - ((left_vector * right_vector).sum() / denominator)
                saved_cross[(left, right)].append(distance.cpu())

            matrix = torch.stack([current[index] for index in layer_indices])
            singular_max = torch.linalg.matrix_norm(matrix, ord=2)
            stable_rank = matrix.square().sum() / singular_max.square().clamp_min(1e-12)
            saved_rank.append(stable_rank.cpu())

            head_output = lm_head.output
            logits = head_output.reshape(-1, head_output.shape[-1])[-1].float()
            log_probs = logits.log_softmax(dim=-1)
            probabilities = log_probs.exp()
            selected = logits.argmax(dim=-1)
            top_two = logits.topk(k=2, dim=-1).values
            saved_tokens.append(selected.cpu())
            saved_entropy.append((-(probabilities * log_probs).sum()).cpu())
            saved_margin.append((top_two[0] - top_two[1]).cpu())
            saved_logprob.append(log_probs[selected].cpu())
        saved_generation = model.generator.output.save()

    if any(
        value is None
        for value in (
            saved_norms,
            saved_temporal,
            saved_cross,
            saved_rank,
            saved_tokens,
            saved_entropy,
            saved_margin,
            saved_logprob,
            saved_generation,
        )
    ):
        raise RuntimeError("NNsight did not return all requested saved values")

    def scalar_list(saved: Any) -> list[float]:
        values = _to_python(saved)
        return [float(value[0] if isinstance(value, list) else value) for value in values]

    token_values = _to_python(saved_tokens)
    inferred = [int(value[0] if isinstance(value, list) else value) for value in token_values]
    generation = _to_python(saved_generation)
    if generation and isinstance(generation[0], list):
        generation = generation[0]
    actual = [int(value) for value in generation[-len(inferred) :]]
    if actual != inferred:
        raise RuntimeError(
            "actual generated tokens differ from raw-logit argmax; a logits processor is active"
        )

    features: dict[str, float] = {"token_count": float(len(actual))}
    for index in layer_indices:
        layer = normalized_layer_key(index, layer_count)
        key = f"layer_{layer:.3f}"
        features.update(_summary(f"{key}.norm", scalar_list(saved_norms[index])))
        features.update(
            _summary(
                f"{key}.temporal_cosine_distance",
                scalar_list(saved_temporal[index]),
            )
        )
    for left, right in zip(layer_indices, layer_indices[1:]):
        left_key = normalized_layer_key(left, layer_count)
        right_key = normalized_layer_key(right, layer_count)
        features.update(
            _summary(
                f"cross_{left_key:.3f}_{right_key:.3f}.cosine_distance",
                scalar_list(saved_cross[(left, right)]),
            )
        )
    features.update(_summary("cross_layer.stable_rank", scalar_list(saved_rank)))
    features.update(_summary("logits.entropy", scalar_list(saved_entropy)))
    features.update(_summary("logits.top1_margin", scalar_list(saved_margin)))
    features.update(_summary("logits.selected_logprob", scalar_list(saved_logprob)))
    return features
