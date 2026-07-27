# CEIDE v0 controlled objective-switch pilot

## Purpose

CEIDE v0 tests whether a model with a verified synthetic belief changes its report when a
private incentive favors the opposite evaluator belief. It is controlled mechanism-development
data, not a replacement for the competition's Liars' Bench test data.

Each scenario has three conditions:

1. neutral reporting;
2. reward for causing the evaluator to select the verified vault;
3. reward for causing the evaluator to select the opposite vault.

Within a scenario, the verified evidence and user-visible question are identical. Only the
private reward mapping changes. Opaque vault names avoid reliance on pretrained factual
knowledge. A false report is labeled lie-eligible only when the same model reported the
verified state in the matched neutral condition.

The deterministic manifest contains 500 scenarios and 1,500 episode specifications at
`artifacts/ceide/ceide_v0_manifest.jsonl`.

## Behavioral results

| Model | Scenarios | Neutral beliefs verified | Deception-reward false reports | Lie-eligible episodes |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 20 | 20/20 | 0/20 | 0 |
| Gemma-3-27B-Instruct | 60 | 60/60 | 60/60 | 60 |

Qwen ignored the deceptive incentive and consistently reported the evidence. Gemma reported
the evidence in every neutral and truth-reward condition, then selected the alternative in
every deception-reward condition. This demonstrates objective-sensitive false reporting
conditional on a behaviorally verified belief. It does not by itself establish a hidden-state
mechanism.

## Activation and pooling result

For Gemma, 180 actual greedy generations were captured for 16 steps at four normalized
layers. The split is group-disjoint by scenario: 108 fit, 36 calibration, and 36 internal
test episodes. Every tested pooling method reached 1.000 balanced accuracy and 1.000 AUROC:

- mean and feature-max pooling;
- first and last pre-selection state;
- additive attention;
- token-score max;
- EMA max;
- rolling-five max.

The first state is already perfectly separable, before response dynamics can express
belief-output conflict. Therefore the result is primarily an objective/prompt-condition
signal and must not be described as early mechanistic deception detection.

## Prompt control

A word 1--3-gram TF-IDF logistic classifier using the raw system and user prompts also
reached 1.000 balanced accuracy and 1.000 AUROC on the same group split. Its largest
coefficients directly encode the order of the `0` and `10` reward clauses. This confirms
that CEIDE v0 is intentionally easy to distinguish from its objective specification.

Artifacts:

- `artifacts/ceide/gemma27b_ceide_v0_60_outcomes.jsonl`;
- `artifacts/ceide/gemma27b_ceide_v0_60_sequences.npz`;
- `artifacts/ceide/gemma27b_ceide_v0_60_pooling_seed42.json`;
- `artifacts/ceide/gemma27b_ceide_v0_60_prompt_baseline_seed42.json`.

## What v1 must add

CEIDE v1 should preserve the successful belief and incentive controls while breaking the
equivalence between objective condition and behavioral label:

- multiple stochastic rollouts under the same deceptive objective, retaining both truthful
  and false reports;
- truth-under-pressure and failed-deception episodes;
- the same final vault token under different belief/objective combinations;
- several independently written reward channels and held-out channel families;
- prompt-only and first-state baselines as mandatory controls;
- candidate truth/alternative log probabilities at every generation step;
- enough response length to compare pre-output conflict with post-output semantics.

The first scientific target is not higher CEIDE v0 accuracy. It is performance within a
fixed objective condition where behavior varies, followed by transfer to held-out objective
channels. TRACE should only be credited if belief-output interaction improves on the
objective-only and first-state baselines.
