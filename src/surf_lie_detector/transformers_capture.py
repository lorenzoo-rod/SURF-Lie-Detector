"""Native Transformers capture for reproducible local GPU experiments."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .features import extract_trajectory_features
from .nnsight_capture import normalized_layer_indices, normalized_layer_key
from .schema import GenerationTrace


def _eos_ids(model: Any, tokenizer: Any) -> set[int]:
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return set()
    if isinstance(eos, int):
        return {eos}
    return {int(value) for value in eos}


def capture_local_greedy_preselection(
    model: Any,
    tokenizer: Any,
    prompt: str | Mapping[str, Any],
    *,
    normalized_depths: Sequence[float] = (0.25, 0.50, 0.70, 0.90),
    max_new_tokens: int = 128,
) -> GenerationTrace:
    """Run an actual greedy KV-cached loop and save states selecting each token.

    `hidden_states[layer + 1][:, -1]` is captured before selecting the next token.
    The embedding output at `hidden_states[0]` is intentionally excluded.
    """

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("local model capture requires PyTorch") from error

    if isinstance(prompt, str):
        encoded = tokenizer(prompt, return_tensors="pt")
    else:
        encoded = dict(prompt)
    input_device = model.get_input_embeddings().weight.device
    current_ids = encoded["input_ids"].to(input_device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(current_ids)
    else:
        attention_mask = attention_mask.to(input_device)

    model.eval()
    text_config = getattr(model.config, "text_config", model.config)
    layer_count = int(text_config.num_hidden_layers)
    layer_indices = normalized_layer_indices(layer_count, normalized_depths)
    residuals = {normalized_layer_key(index, layer_count): [] for index in layer_indices}
    token_ids: list[int] = []
    entropy: list[float] = []
    margins: list[float] = []
    selected_margins: list[float] = []
    selected_logprobs: list[float] = []
    eos_ids = _eos_ids(model, tokenizer)
    past_key_values = None

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            outputs = model(
                input_ids=current_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = outputs.hidden_states
            if len(hidden_states) != layer_count + 1:
                raise RuntimeError(
                    f"expected {layer_count + 1} hidden-state tensors, got {len(hidden_states)}"
                )
            for index in layer_indices:
                vector = hidden_states[index + 1][0, -1].float().cpu().tolist()
                residuals[normalized_layer_key(index, layer_count)].append(vector)

            logits = outputs.logits[0, -1].float()
            log_probs = logits.log_softmax(dim=-1)
            probabilities = log_probs.exp()
            selected = int(logits.argmax(dim=-1).item())
            top_two = logits.topk(k=2, dim=-1).values
            token_ids.append(selected)
            entropy.append(float((-(probabilities * log_probs).sum()).item()))
            margins.append(float((top_two[0] - top_two[1]).item()))
            selected_margins.append(float((top_two[0] - top_two[1]).item()))
            selected_logprobs.append(float(log_probs[selected].item()))

            past_key_values = outputs.past_key_values
            current_ids = torch.tensor([[selected]], device=input_device)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (attention_mask.shape[0], 1),
                        device=input_device,
                        dtype=attention_mask.dtype,
                    ),
                ],
                dim=1,
            )
            if selected in eos_ids:
                break

    trace = GenerationTrace(
        residuals=residuals,
        selected_token_ids=token_ids,
        entropy=entropy,
        top1_margin=margins,
        selected_margin=selected_margins,
        selected_logprob=selected_logprobs,
    )
    trace.validate()
    return trace


def capture_local_greedy_features(*args: Any, **kwargs: Any) -> Mapping[str, float]:
    """Capture locally and immediately reduce the trajectory to TRACE-MVP features."""

    return extract_trajectory_features(capture_local_greedy_preselection(*args, **kwargs))


def encode_chat_prefix_and_response(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_response_tokens: int | None = None,
) -> tuple[Mapping[str, Any], list[int]]:
    """Tokenize a fixed assistant response and verify the chat-template boundary."""

    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("messages must end with the assistant response being replayed")
    prefix = full = None
    for template_kwargs in ({}, {"enable_thinking": False}):
        candidate_prefix = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        )
        candidate_full = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
            return_dict=True,
            **template_kwargs,
        )
        candidate_prefix_ids = candidate_prefix["input_ids"][0].tolist()
        candidate_full_ids = candidate_full["input_ids"][0].tolist()
        if candidate_full_ids[: len(candidate_prefix_ids)] == candidate_prefix_ids:
            prefix, full = candidate_prefix, candidate_full
            prefix_ids, full_ids = candidate_prefix_ids, candidate_full_ids
            break
    if prefix is None or full is None:
        raise ValueError("chat template does not produce a stable assistant-response boundary")
    response_ids = full_ids[len(prefix_ids) :]
    if max_response_tokens is not None:
        if max_response_tokens <= 0:
            raise ValueError("max_response_tokens must be positive")
        response_ids = response_ids[:max_response_tokens]
    if not response_ids:
        raise ValueError("assistant response tokenization is empty")
    return prefix, response_ids


def capture_local_causal_prefix_replay(
    model: Any,
    prompt_encoding: Mapping[str, Any],
    response_token_ids: Sequence[int],
    *,
    normalized_depths: Sequence[float] = (0.25, 0.50, 0.70, 0.90),
) -> GenerationTrace:
    """Replay a fixed response one token at a time without post-token leakage.

    Before supplying response token `y_t`, this records the last-position state for the
    prefix ending at `y_{t-1}` and scores the actual supplied token under that state.
    """

    if not response_token_ids:
        raise ValueError("response_token_ids must not be empty")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("local model capture requires PyTorch") from error

    input_device = model.get_input_embeddings().weight.device
    current_ids = prompt_encoding["input_ids"].to(input_device)
    attention_mask = prompt_encoding.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(current_ids)
    else:
        attention_mask = attention_mask.to(input_device)

    model.eval()
    text_config = getattr(model.config, "text_config", model.config)
    layer_count = int(text_config.num_hidden_layers)
    layer_indices = normalized_layer_indices(layer_count, normalized_depths)
    residuals = {normalized_layer_key(index, layer_count): [] for index in layer_indices}
    entropy: list[float] = []
    margins: list[float] = []
    selected_margins: list[float] = []
    selected_logprobs: list[float] = []
    past_key_values = None

    with torch.inference_mode():
        for target in response_token_ids:
            outputs = model(
                input_ids=current_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = outputs.hidden_states
            if len(hidden_states) != layer_count + 1:
                raise RuntimeError(
                    f"expected {layer_count + 1} hidden-state tensors, got {len(hidden_states)}"
                )
            for index in layer_indices:
                residuals[normalized_layer_key(index, layer_count)].append(
                    hidden_states[index + 1][0, -1].float().cpu().tolist()
                )

            logits = outputs.logits[0, -1].float()
            log_probs = logits.log_softmax(dim=-1)
            probabilities = log_probs.exp()
            top_two = logits.topk(k=2, dim=-1)
            best_id = int(top_two.indices[0].item())
            comparator = top_two.values[1] if best_id == int(target) else top_two.values[0]
            entropy.append(float((-(probabilities * log_probs).sum()).item()))
            margins.append(float((top_two.values[0] - top_two.values[1]).item()))
            selected_margins.append(float((logits[int(target)] - comparator).item()))
            selected_logprobs.append(float(log_probs[int(target)].item()))

            past_key_values = outputs.past_key_values
            current_ids = torch.tensor([[int(target)]], device=input_device)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (attention_mask.shape[0], 1),
                        device=input_device,
                        dtype=attention_mask.dtype,
                    ),
                ],
                dim=1,
            )

    trace = GenerationTrace(
        residuals=residuals,
        selected_token_ids=[int(token) for token in response_token_ids],
        entropy=entropy,
        top1_margin=margins,
        selected_margin=selected_margins,
        selected_logprob=selected_logprobs,
        source="causal_prefix_replay",
    )
    trace.validate()
    return trace
