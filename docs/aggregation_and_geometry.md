# Aggregation and representation-geometry diagnostics

## Why this is separate from detector accuracy

PCA and learned token aggregation are useful diagnostics, but neither establishes a
mechanism. PCA is unsupervised and can expose dominant nuisance axes; attention pooling is
supervised and can amplify those same nuisances. Every plot and pooling comparison must
therefore preserve dataset, prompt-family, fact/episode, model, and label metadata.

## First-state PCA

The current plot projects 113 standardized compact features from 240 Gemma-3-27B examples:

- 60 Convincing Game;
- 60 Instructed Deception;
- 120 greeting Soft-Trigger.

The first two components explain 46.9% and 23.3% of variance. Dataset identity is the
dominant visible geometry, especially along PC1. Honest/lie separation is conditional on
the dataset and is much weaker than a label-only plot would suggest.

![Gemma first-state PCA](../artifacts/pilots/figures/gemma27b_first_state_three_datasets.png)

This plot is based on compact trajectory features, not raw residual vectors. The plotting
script also exports coordinates so later analyses can quantify association with label,
dataset, prompt family, answer identity, and correctness.

The companion faceted view uses the same global PCA axes and marks the honest and lie
centroids within each dataset. The arrows are visibly non-parallel and must not be
interpreted as causal or universal lie directions.

![Gemma first-state PCA by dataset](../artifacts/pilots/figures/gemma27b_first_state_pca_by_dataset.png)

For this diagnostic, the scaler and PCA were fit jointly on all 240 plotted examples. This
is appropriate only for descriptive geometry, not held-out prediction. Each row is the
113-dimensional compact feature representation of a one-step trace at four normalized
layers. With one step, temporal-change summaries are zero and several summary statistics
are duplicates; consequently this is not equivalent to PCA on raw residual vectors.

## Attention-pooling implementation

`compare_sequence_pooling.py` compares five aggregators on the same group-held-out split:

1. mean pooling;
2. max pooling;
3. first pre-selection state;
4. last pre-selection state;
5. learned additive attention pooling.

It also evaluates three streaming/long-context controls inspired by the production Gemini
probe study: maximum per-token linear score, maximum exponential moving average (decay
`0.5`), and maximum five-token rolling mean. These train the same mean-state linear probe
and change only inference-time temporal aggregation.

Raw states from four normalized layers are concatenated per token. A PCA projection fitted
only on fit-split tokens reduces dimensionality before aggregation. The attention module is
a small `Linear -> tanh -> Linear` scorer followed by softmax-weighted pooling and a linear
classifier. Calibration data is used only for the classification threshold.

On the 60-example Convincing Game pilot, mean, max, first, and attention pooling all reached
1.00 balanced accuracy on the 12-example internal test; last-state pooling reached 0.917.
This is a saturated prompt-artifact task, so it does not show that attention is better.
The useful result is that the comparison pipeline works and exposes learned token weights.

## Production-probe lessons retained

The Gemini production study changes our engineering priorities, not the definition of the
scientific target:

- Mean pooling can dilute a localized signal as context grows. EMA-max, rolling-window max,
  and MultiMax should be evaluated under controlled context-length expansion.
- Vanilla softmax attention may overtrigger on long contexts. Attention is not automatically
  superior to hard or local aggregation.
- Architecture and training-distribution diversity are complementary; neither replaces the
  other.
- Nonlinear probes have meaningful seed variance. We should report seed distributions and
  select configurations only on provenance-disjoint validation mixtures.
- Validation should optimize an explicit operational loss containing benign false positives,
  hard-negative false positives, and deception false negatives, while competition balanced
  accuracy remains a separately reported primary metric.
- A two-threshold cascade can defer uncertain cases to a stronger transcript-based monitor,
  but this is a deployment extension rather than evidence about internal mechanisms.
- Constant-query attention can be updated online with constant state per head. This is useful
  for agent monitoring and avoids retaining entire residual trajectories.

MultiMax and multi-head rolling attention remain planned comparisons after CEIDE provides
enough provenance groups and longer sequences. Adding them to the current 60-example
artifact task would mainly increase model-selection variance on an already saturated split.

The first external-transfer and mixed-source results are reported in the
[cross-dataset pooling pilot](cross_dataset_pooling_results.md). Their central finding is
that high target AUROC often coexists with chance source-calibrated balanced accuracy, and
that no aggregation method is uniformly best across held-out datasets.

## Evaluation protocol for aggregation

Aggregation should be compared under:

- identical raw states, layer set, PCA fit split, and group split;
- at least 20 provenance-split seeds;
- leave-one-dataset and leave-one-deception-type-out transfer;
- prompt-only and first-state controls;
- same-output/different-belief and same-objective/different-behavior controls;
- parameter-count-matched mean-pooling baselines;
- attention-weight stability across seeds and prompt paraphrases.

An attention pooler is useful only if its advantage remains after those controls and its
weights concentrate on pre-output conflict windows rather than answer tokens or formatting.

## Dataset roles

Liars' Bench should be treated primarily as an evaluation suite, not randomly split pooled
training data. A stronger program assigns datasets distinct roles:

| Role | Candidate data | Purpose |
|---|---|---|
| Controlled training | CEIDE and matched objective-switch model organisms | Factor belief, objective, output, and correctness |
| Targeted probe training | Taxonomy instruction pairs and diverse factual domains | Train several threat-specific directions, with prompt controls |
| Belief/pressure evaluation | MASK provided/known facts, doubling down, continuations, disinformation | Separate knowledge, pressure, and persistence |
| Strategic evaluation | Sandbagging, insider trading, AI Liar | Concealment, capability underperformance, longer-horizon behavior |
| Heterogeneous held-out test | Liars' Bench | Cross-mechanism and worst-group evaluation |
| Benign calibration | Alpaca plus fiction, role-play, uncertainty, refusal, and honest-error controls | Measure false positives and calibrate thresholds |

The likely detector is a structured ensemble: shared belief/output estimators plus targeted
conflict heads for overt lying, pressure dishonesty, concealment/sandbagging, omission, and
private/public agent-state divergence. A universal score can aggregate calibrated head
outputs, but evaluation must retain per-head and worst-group results.
