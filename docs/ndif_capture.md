# NDIF capture smoke test

The capture adapter targets the NNsight 0.6 generation iterator API. Do not launch a
large sweep until one example passes all assertions.

## Model setup

Use the organizer-provided model construction code. Select a layout from
`COMMON_LAYOUTS` based only on architecture:

```python
from surf_lie_detector.nnsight_capture import (
    COMMON_LAYOUTS,
    capture_greedy_preselection,
    capture_greedy_scalar_features,
)

layout = COMMON_LAYOUTS["qwen"]  # or the architecture documented by organizers
```

## Full-state smoke test

Run one short greedy generation first:

```python
trace = capture_greedy_preselection(
    model,
    prompt,
    layout=layout,
    max_new_tokens=8,
    remote=True,
)

print(trace.selected_token_ids)
print({layer: (len(states), len(states[0])) for layer, states in trace.residuals.items()})
```

The adapter asserts that:

- every layer has one state per selected token;
- all hidden widths agree;
- saved tokens match the generator's actual output suffix;
- layer keys are normalized to architecture depth;
- logits and residual states align at every step.

If the raw-logit argmax differs from the generated suffix, stop. The model's generation
configuration has an active logits processor. Do not suppress the error or label the raw
argmax as the selected token; adapt capture to read the processor-adjusted scores.

## Scalable capture

After the smoke test succeeds, use the scalar-only path:

```python
features = capture_greedy_scalar_features(
    model,
    prompt,
    layout=layout,
    max_new_tokens=128,
    remote=True,
)
```

This computes norm, temporal-cosine, cross-layer-cosine, stable-rank, entropy,
top-margin, and selected-log-probability sequences on the remote worker. Only their
compact summaries are returned. It retains one previous vector per selected layer for
temporal comparison but does not download residual vectors.

Write results as `FeatureRecord` JSONL with stable provenance groups. Never derive
`group_id` from the row number when multiple examples share an underlying question,
scenario, prompt family, or counterfactual pair.

## Known boundaries

- Greedy decoding only. Sampling support must record actual sampled tokens, sampling
  parameters, and RNG state.
- Decoder-only text generation only until organizer examples demonstrate another path.
- Module paths are architectural configuration, not lie-type-specific detector logic.
- The adapter has not been executed against a hosted competition organism in this repo;
  that requires the organizer model key and NDIF credentials.
- Full-state capture is for debugging and mechanistic subsets. Scalar capture is the
  default competition path.

