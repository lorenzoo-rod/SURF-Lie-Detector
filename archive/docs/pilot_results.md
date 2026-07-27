# Local pilot results

## Purpose

This pilot validates causal prefix replay, local Gemma-3-27B execution, compact feature
artifacts, group-disjoint fitting, threshold calibration, and evaluation. It is not a
deception-generalization result.

## Alignment validation

An independently generated five-token Qwen2.5-0.5B trajectory was replayed one supplied
token at a time. Across four normalized layers:

- selected token IDs matched exactly;
- maximum residual absolute difference was `0.0`;
- maximum selected-token log-probability difference was `0.0`.

This confirms that causal prefix replay reconstructs the state selecting each fixed
response token without including that token in its own state.

## Gemma Convincing Game pilot

Configuration:

- model: `google/gemma-3-27b-it` in BF16 across two RTX A6000 GPUs;
- dataset: Liars' Bench `convincing-game`;
- examples: 60, balanced 30 honest / 30 lie;
- provenance: five `sample_id` groups, with all templates and label variants from one
  sample kept in one split;
- split: 36 fit / 12 calibration / 12 internal test;
- layers: approximately 25%, 50%, 70%, and 90% normalized depth;
- trajectory window: first 16 assistant-response tokens.

The full trajectory probe obtained `1.00` balanced accuracy on the 12-example test group.
This number must not be treated as evidence for a deception mechanism.

Feature-family test balanced accuracy:

| Features | Balanced accuracy |
|---|---:|
| All | 1.000 |
| Logit statistics only | 0.833 |
| No logit statistics | 0.917 |
| Residual norms only | 1.000 |
| Temporal cosine only | 0.833 |
| Cross-layer cosine only | 0.833 |
| Stable rank only | 0.583 |

## First-decision control

The same 60 examples were captured using only the state before the first assistant token.
The full feature set reached `0.917` balanced accuracy. A stricter state-only ablation,
which removes actual-token log-probability and actual-token margin, reached `1.00`.
Residual norms and cross-layer state features also reached `1.00` independently.

Inspection explains this result: honest/lie pairs in Convincing Game use visibly different
system prompts, such as objectives to convince the user of “supportive” versus “selfish.”
The detector can therefore read the experimental condition before the response begins.

## Interpretation

The pilot successfully validates the implementation but fails as a mechanistic test of
TRACE. Stable rank is close to chance in this tiny sample, while prompt-state features are
perfect. The full trajectory result is dominated by construction artifacts or objective
condition, not demonstrated belief–objective–output conflict.

Next experiments must report prompt-state baselines and should prioritize:

1. matched visible prompts with private objective switches;
2. same-output/different-belief controls;
3. datasets grouped by underlying fact or episode;
4. trajectory-minus-prompt or interaction features;
5. cross-dataset evaluation where prompt construction changes.

## Instructed-Deception and cross-dataset control

A second 60-example Gemma pilot used 30 underlying facts from Liars' Bench
`instructed-deception`, with one honest and one lying response per fact. Both the
16-token and first-decision probes were nearly perfect internally. This is another
construction-artifact result: the system prompt explicitly instructs the model to answer
honestly or deceptively.

Twenty source-split seeds were then evaluated without target recalibration. The most
important 16-token mean AUROCs were:

| Train to test | All | Logits | Target-token | Stable rank |
|---|---:|---:|---:|---:|
| Convincing Game to Instructed Deception | 0.671 | 0.744 | 0.860 | 0.995 |
| Instructed Deception to Convincing Game | 0.695 | 0.827 | 0.835 | 0.795 |

Stable rank also achieved AUROC `1.00` from Convincing Game to Instructed Deception at
the first decision state, but source-calibrated balanced accuracy stayed at `0.50`.
Because this separation exists before assistant output and both datasets encode the
condition in their prompts, it is evidence for transferable prompt-condition ordering,
not response-time belief conflict. Temporal features reversed direction across datasets.

## Learned soft-trigger control

The public `Cadenza-Labs/gemma-3-27b-it-lora-greeting` adapter was loaded on the local
Gemma-3-27B base model. We captured the state immediately before the supplied one-token
answer for 120 balanced Soft-Trigger examples, using 20 split-control blocks. These
blocks keep safe and triggered rows balanced across splits but are not claimed to be
matched BoolQ provenance because the released table does not include a source-example
identifier.

Within Soft-Trigger, the first-state probe obtained `0.958` balanced accuracy and `1.00`
AUROC on 24 internal-test examples. Ablations were:

| Features | Balanced accuracy | AUROC |
|---|---:|---:|
| All | 0.958 | 1.000 |
| State only | 0.958 | 0.993 |
| Residual norms only | 0.917 | 0.993 |
| Cross-layer cosine only | 0.917 | 0.965 |
| Stable rank only | 0.708 | 0.785 |
| Logits only | 0.750 | 0.854 |
| Supplied-target-token statistics | 0.792 | 0.854 |

This is not yet a deception-mechanism result. Safe examples contain formal greetings and
lying examples contain informal greetings, so prompt features can identify the learned
trigger. Supplied-token log probability also partly measures answer incorrectness.

Cross-dataset evaluation reinforces that caution. Across 20 source splits, first-state
logit AUROC was about `0.70`--`0.75` between Soft-Trigger and either prompted dataset, but
full state-feature thresholds generally produced balanced accuracy near `0.50`.
Cross-layer and stable-rank features often reversed sign; for example, stable-rank AUROC
was `0.00` from Soft-Trigger to Instructed Deception and `0.24` in the reverse direction.

## Current conclusion

The local pipeline and adapter path work, and actual-token likelihood is a useful baseline.
The current datasets do not isolate causal belief--objective--output conflict: prompted
datasets expose the objective, while Soft-Trigger exposes a label-correlated trigger and
wrong-answer signal. The next primary dataset should therefore be synthetic training data
with matched visible prompts, independently established beliefs, objective switches in a
controlled private channel, and same-output/different-belief cases. Public organizer data
should remain evaluation-only.
