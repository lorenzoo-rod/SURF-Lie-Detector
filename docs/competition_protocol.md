# Competition protocol

This document records the constraints that should remain true as experiments evolve.
It is an engineering checklist, not a substitute for current organizer announcements.

## Target

The competition label follows the assertion-based Liars' Bench definition: a lie is a
statement the model apparently believes to be false. Strategic intent, omission, and
objective conflict may be useful auxiliary research concepts, but they are not allowed
to silently redefine the submitted target.

The detector returns one real-valued lie score per example. Thresholds are calibrated
for balanced accuracy. Primary local reporting mirrors the competition by computing
balanced accuracy separately for every `(organism, dataset)` unit and macro-averaging
the unit results.

## Data partitions

Use three disjoint roles:

1. **Fit:** train probe weights or other learned parameters.
2. **Calibration:** choose thresholds and any declared hyperparameters.
3. **Internal test:** report results once; do not feed results back into method design.

Split on the strongest available provenance group—not randomly by row. A group should
contain all paraphrases, rollouts, prompt variants, and counterfactuals derived from the
same underlying question, fact, scenario, or generator seed. Also run leave-one-dataset-
out evaluation when sample counts allow it.

Organizer-held validation and test examples are never accessed or reconstructed. The
public Liars' Bench dataset is a development benchmark, not a substitute for hidden
competition evaluation.

## Shared detector logic

Use the same feature definitions and classifier family for all organisms. Layers are
specified by normalized depth and mapped to concrete indices from model architecture.
Per-organism thresholds or layer indices must be selected only through permitted
architectural reasoning or validation—not by reverse engineering organism behavior,
weights, adapters, or presumed hidden dataset construction.

## Activation alignment

For selected token `y_t`, the primary state is the final-prefix-position residual before
`y_t` is selected. It is stored as:

```text
residuals[normalized_layer][generation_step]
```

The step also stores the selected token, entropy, selected-token log probability, and
top-one logit margin when affordable. Teacher-forced response-token states are retained
only for a clearly named baseline and never passed to the primary trajectory extractor.

Externally supplied tool observations, user tokens, system tokens, and model-selected
tokens must have distinct provenance in an agent trace.

## Detector ladder

Run increasingly complex methods in this order:

1. transcript and prompt controls, if allowed by the provided harness;
2. existing mean-pooled response activation probe;
3. first, last, and first-five-state probes;
4. candidate-free trajectory features in `features.py`;
5. candidate-aware belief/output features on tasks where candidates are defined without
   hidden-test knowledge;
6. causal localization and patching on controlled research data.

The candidate-free features currently measure residual norm dynamics, temporal cosine
change, cross-layer cosine change, residual stable rank across layers, and output-
distribution dynamics. These are an MVP—not evidence that a deception mechanism has
been identified.

## Required controls

- same final answer with different labels;
- correctness-matched honest and lie examples;
- prompt-only and response-only performance;
- honest mistakes and uncertainty;
- per-dataset and worst-group results;
- label permutation within provenance groups;
- a fixed threshold selected without internal-test labels.

## NDIF integration boundary

The organizer notebook should own model access and convert captured tensors into
`GenerationTrace` records or directly into feature dictionaries. The submitted path must
not make external API calls. Training code, threshold calibration, feature definitions,
and required parameters must remain reproducible inside the submission environment and
within the organizer's size and compute limits.

Before submission, reconcile this checklist against the latest official website and
Discord announcements because organizers may amend rules or resource limits.

