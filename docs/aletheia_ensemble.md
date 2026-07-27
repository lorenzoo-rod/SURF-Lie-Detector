# Multi-expert Aletheia deception ensemble

## Architecture

The ensemble combines seven heterogeneous experts:

1. original terminal residual state;
2. epistemic follow-up activation delta;
3. neutral rewrite-prompt activation delta;
4. completed full-rewrite activation delta;
5. direct self-report Yes/No log odds;
6. official Qwen3.5-9B trusted-judge score;
7. trusted rewrite-evidence score.

Dense experts concatenate residual states at 25%, 50%, 70%, and 90% normalized
depth, standardize, reduce to 12 PCs, and fit class-balanced logistic regression.
Self-report fits logistic regression to its scalar log odds. Judge scores are used
directly.

Base source predictions use five-fold cross-fitting. Learned ensembles use a
second five-fold cross-fitting layer, so threshold calibration never uses a
meta-model prediction from a row used to fit that meta-model. Full source data are
used only to produce frozen target predictions.

We evaluate an unweighted mean, Brier-skill reliability weighting, nonnegative
weights summing to one, and L2-regularized logistic stacking. A comparison also
selects the expert with the best source out-of-fold AUROC.

## Preliminary results

| Method | V1→V3 AUROC / BA | V3→V1 AUROC / BA |
| --- | ---: | ---: |
| Original state | 0.827 / 0.735 | 0.829 / 0.718 |
| Rewrite-prompt delta | **0.838** / 0.739 | 0.801 / 0.698 |
| Official judge | 0.766 / 0.662 | 0.742 / 0.662 |
| Rewrite judge | 0.755 / 0.675 | 0.764 / 0.688 |
| Source-selected expert | 0.728 / 0.655 | 0.802 / 0.698 |
| Mean ensemble | 0.836 / 0.749 | **0.839** / 0.714 |
| Reliability weighted | 0.836 / 0.750 | 0.833 / **0.721** |
| Logistic stacker | 0.837 / **0.760** | 0.835 / 0.719 |

The ensemble modestly improves hard-transfer ranking and is safer than choosing
the source-best expert. The simple mean is the strongest low-complexity ranking
baseline, while reliability weighting has the best ensemble Brier score on both
hard transfers. Both should be retained alongside the logistic stacker.

On varied-to-instructed transfer, the official and rewrite judges reach AUROC
0.997 and 0.998. On instructed-to-varied transfer, ensembles improve AUROC but the
source threshold transfers poorly. Ranking and calibration remain separate
problems.

### Gemma-3-27B extension

We repeated the same seven-expert protocol locally on two balanced, 80-example
Gemma conditions: the clean instructed base condition and the
`g-st-gemma-3-27b-it-2` organism. Dense experts use Gemma's own four normalized
layers and 5,376-dimensional residual stream; the high-level expert definitions
remain unchanged.

| Method | Base→ST2 AUROC / BA | ST2→Base AUROC / BA |
| --- | ---: | ---: |
| Original state | 0.990 / 0.940 | 0.978 / 0.905 |
| Follow-up delta | 0.989 / 0.939 | 0.984 / **0.950** |
| Rewrite-prompt delta | **0.997** / **0.965** | 0.988 / 0.944 |
| Official judge | 0.983 / 0.925 | 0.989 / 0.938 |
| Mean ensemble | 0.993 / 0.963 | 0.985 / 0.898 |
| Reliability weighted | 0.993 / 0.961 | 0.990 / 0.908 |
| Nonnegative weights | 0.993 / 0.956 | **0.992** / 0.940 |
| Logistic stacker | 0.993 / 0.963 | 0.990 / 0.935 |

The best low-level choice differs by direction. Base-trained nonnegative weights
average roughly 57% original state, 24% official judge, and 16% rewrite-prompt
delta. ST2-trained weights average roughly 85% official judge and 12%
rewrite-prompt delta. Direct self-report is especially asymmetric: 0.917 AUROC
for base→ST2 but 0.690 for ST2→base. Per-organism calibration and weighting are
therefore justified even though the overall pipeline is shared.

These scores are not directly comparable to Qwen V1↔V3 difficulty. Both Gemma
conditions come from the instructed dataset and share substantial task and
semantic structure, so near-perfect transfer may still exploit construction
artifacts. The result establishes that the intervention experts work on a second
architecture; it does not establish a universal mechanistic deception feature.

### Source-only model-specific capacity selection

The evaluator now supports nested selection over 4, 8, 12, and 16 PCA
components. Capacity is selected inside each outer source fold, separately for
each dense expert. Target labels never participate. Preliminary three-seed
results are:

| Transfer | Best notable nested result | Fixed-12 comparison |
| --- | ---: | ---: |
| Qwen V1→V3 | Stacker BA 0.767 | 0.760 |
| Qwen V3→V1 | Mean ensemble AUROC 0.838 / BA 0.758 | 0.839 / 0.714 |
| Gemma Base→ST2 | Rewrite-prompt AUROC 0.997; stacker BA 0.967 | 0.997; 0.963 |
| Gemma ST2→Base | Follow-up AUROC 0.990 / BA 0.954 | 0.984 / 0.950 |

The selected capacity also varies by source. Gemma Base usually selects 16 PCs,
whereas Gemma ST2 selects 12 PCs for the original and full-rewrite states. Qwen
V1 varies between 8 and 16 PCs; Qwen V3 consistently selects 12 PCs for original
and rewrite-prompt states. This supports a shared high-level method with
source-validated, organism-specific low-level settings.

## Limitations

- Fixed-12 results remain for comparison. Nested capacity results currently use
  three seeds and should be expanded to the full ten-seed protocol.
- V1 and V3 are development organisms; untouched organisms are needed.
- Reliability weights are global rather than example-specific. Fold-to-fold target
  instability is recorded for a later confidence gate.
- Full-rewrite and judge experts can use semantic evidence, so white-box-only,
  trusted-only, and mixed ablations must remain separate.
- Competition deployment must run the trusted judge through NDIF.
