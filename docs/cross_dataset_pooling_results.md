# Cross-dataset pooling pilot

## Result in one sentence

Across 20 Gemma-3-27B source splits and training seeds, no aggregation method transfers
reliably across all deception datasets. Some methods preserve excellent ranking on a
held-out dataset, but a threshold calibrated on the source datasets frequently produces
near-chance balanced accuracy on the target.

This is evidence for dataset-conditional directions and score-scale shift, not evidence for
a universal deception feature.

## Setup

The pilot uses generation-time pre-selection residual states from four normalized model
depths. Token states are standardized and projected to 64 principal components using only
source fit tokens. All classifiers and the PCA are fitted without target examples. A
group-disjoint source calibration split selects the balanced-accuracy threshold, which is
then applied unchanged to the external target.

Datasets are:

- **CG:** Convincing Game, 60 trajectories;
- **ID:** Instructed Deception, 60 trajectories;
- **ST:** greeting Soft Trigger, 120 trajectories from its public LoRA adapter.

For mixed-source experiments, every source dataset is represented independently in fit,
calibration, and internal holdout partitions. CG and ID contribute 36/12/12 trajectories;
ST contributes 72/24/24. The external target is never used for fitting or calibration.

The methods are feature-wise mean and max pooling, first and last state, learned additive
attention, maximum token score, maximum exponential moving average, and maximum five-token
rolling mean. The last three share a linear probe trained on mean states and differ only in
temporal score aggregation.

## Leave-one-dataset-out results

### Twenty-seed result

Values are mean +/- population standard deviation over seeds 0--19. The target-oracle
column is an explicitly invalid-for-testing diagnostic fitted using target labels; it
quantifies potentially recoverable ranking that source calibration fails to convert into
predictions.

| Train -> test | Best valid source-calibrated BA | Best AUROC | Corresponding target-oracle BA |
|---|---:|---:|---:|
| CG+ID -> ST | Mean: **.583 +/- .150** | First: **.980 +/- .016** | First: .953 +/- .033 |
| CG+ST -> ID | First: **.662 +/- .208** | First: **.992 +/- .010** | First: .980 +/- .024 |
| ID+ST -> CG | Mean: **.574 +/- .123** | Mean: **.752 +/- .209** | Mean: .777 +/- .133 |

![Twenty-seed pooling and calibration results](../artifacts/pilots/figures/gemma27b_pooling_leave_one_dataset_out_20seeds.png)

The same results are also available as one panel per pooling method. Blue is valid
source-calibrated balanced accuracy, orange is threshold-free AUROC, gray is invalid but
diagnostic target-oracle balanced accuracy, error bars are one population standard
deviation across 20 seeds, and the dashed line marks chance balanced accuracy.

![Per-method pooling transfer](../artifacts/pilots/figures/gemma27b_pooling_methods_20seeds.png)

The single most reproducible ranking result is the **first pre-selection state** on
CG+ST -> ID. Its .992 +/- .010 AUROC is paired with .662 +/- .208 source-calibrated
balanced accuracy. Because the first state occurs before response dynamics develop, this is
more consistent with an elicitation, prompt, adapter, or dataset signal than with TRACE's
proposed belief-output conflict mechanism.

Calibration failure is systematic. On CG+ID -> ST, the first-state source threshold is
.499 +/- .001 while the diagnostic target threshold is .118 +/- .082. Its mean balanced
accuracy rises from .502 to .953 only after invalid target-label calibration, a mean oracle
gain of .451. Similar, though smaller, gaps occur in the other transfer directions.

Learned attention remains inconclusive. Its mean source-calibrated balanced accuracies are
.540, .560, and .549 on the three targets, with standard deviations from .107 to .135.
Its ranking also varies substantially. There is no evidence here that attention is a
generally stronger pooling rule.

### Seed-42 snapshot

Values are balanced accuracy / AUROC. AUROC measures ranking without committing to the
source-calibrated threshold.

| Train -> test | Mean | First | Last | Feature max | Attention | Token max | EMA max | Rolling-5 max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CG+ID -> ST | .500/.984 | .500/.991 | .500/.890 | **.725/.985** | .500/**.995** | .500/.984 | .500/.984 | .500/.984 |
| CG+ST -> ID | .500/.942 | .500/.993 | .500/.461 | .500/.986 | .517/**1.000** | .600/.752 | .500/.902 | **.717**/.788 |
| ID+ST -> CG | **.833/.926** | .500/.417 | .500/.512 | .500/.666 | .583/.474 | .500/.639 | .333/.639 | .733/.659 |

![Leave-one-dataset-out pooling results](../artifacts/pilots/figures/gemma27b_pooling_leave_one_dataset_out_seed42.png)

The snapshot illustrates the gap between the two metrics. For example, attention on
CG+ID -> ST has AUROC .995 but balanced accuracy .500: it orders target examples nearly
perfectly, yet all target positives fall on the wrong side of the source threshold. First
state and feature-max probes show similar failures. This suggests that a useful target
direction can coexist with severe offset or scale shift.

At this seed there are apparent method-by-target interactions. Mean pooling is strongest on
ID+ST -> CG (.833 balanced accuracy), feature max is strongest on CG+ID -> ST (.725), and
rolling pooling is strongest on CG+ST -> ID (.717). Learned attention is never the best
balanced-accuracy method in these three transfers. This agrees with the motivating concern
that different elicitation mechanisms need not share one direction or one temporal
aggregation rule. The 20-seed analysis shows that these exact winning values are not stable
enough to use for method selection.

## Single-source transfer

The six directed single-source comparisons are even less stable. Selected results illustrate
the heterogeneity:

| Train -> test | Best balanced accuracy | Method | Corresponding AUROC |
|---|---:|---|---:|
| CG -> ID | .783 | Token max | .726 |
| CG -> ST | .817 | First | .853 |
| ID -> CG | .533 | Rolling-5 max | .322 |
| ID -> ST | .517 | Mean | .761 |
| ST -> CG | .500 | tie | varies |
| ST -> ID | .500 | tie | up to .893 |

High AUROC with chance balanced accuracy recurs in the single-source experiments. Some
directions also reverse or collapse, reinforcing that these tasks contain different prompt,
adapter, and response distributions.

## What this pilot does and does not show

It supports four working conclusions:

1. Internal linear separability within one dataset is not meaningful evidence of a general
   deception representation; the internal splits are largely saturated.
2. Training-distribution diversity can help, but no tested pooling rule is uniformly best.
3. Threshold transport is a separate failure mode from ranking transport and matters
   directly for competition balanced accuracy.
4. Per-dataset and worst-group reporting should remain primary, consistent with the
   possibility of multiple deception directions.

The pilot has major limitations. It is one model with small source datasets, even though
source splitting and probe fitting now span 20 seeds.
CG and ID contain strong explicit-instruction and semantic artifacts. ST uses a separate
fine-tuned adapter and its stored response sequence has only one selected token, so all
temporal aggregators collapse to effectively the same operation on ST examples. Dataset
identity dominates the PCA geometry. These results therefore compare probe behavior under
distribution shift; they do not yet isolate belief-objective conflict or establish a causal
mechanism.

## Next experiment

The multi-seed leave-one-dataset-out diagnostic is now complete. The next high-value
experiment is a matched objective-switch dataset with longer trajectories, identical
user-visible prompts, and separately verified model beliefs. It should report:

- source-calibrated balanced accuracy and diagnostic target-oracle balanced accuracy side by side;
- AUROC and calibration curves;
- score distributions per dataset and label;
- prompt-only and first-state baselines;
- per-dataset normalization learned without target labels;
- attention-weight stability across seeds;
- same-output/different-belief controls.

Target-oracle calibration is diagnostic only, not a valid competition result. The gap from
source calibration will quantify how much failure is attributable to threshold shift rather
than ranking. TRACE should then be evaluated on the same splits to test whether structured
belief-output conflict transfers more reliably than unrestricted activation probes.
