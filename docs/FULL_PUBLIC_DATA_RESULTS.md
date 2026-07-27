# BRACE full-public-data evaluation

Status: all 2,216 public rows are captured, audited, and included in final
shared-family training.

## Data protocol

- Every public Qwen/Gemma development row is included: 400 per dataset, with
  200 honest and 200 deceptive labels.
- The five completed datasets are Qwen varied organisms 1 and 3, Qwen
  instructed/base, Gemma instructed/base, and Gemma ST2.
- Nemotron contributes all 216 public rows (200 honest and 16 deceptive).
- Captures use response-only final causal states at four primary layers, plus
  separately stored candidate middle layers. Prompt tokens are context but are
  not pooled as training observations.
- Hyperparameters and candidate layers were fixed before this expansion.
- Transfer thresholds are selected only on source out-of-fold predictions;
  target labels are used only to report the held-out metrics.
- Each table entry is a mean across three training seeds.

The machine-readable coverage audit is
`artifacts/brace_v4/full/data_audit.json`. All completed arrays are aligned and
finite.

## Four experts versus six experts

The four-expert baseline contains original response state, epistemic follow-up
delta, truth-rewrite delta, and scalar self-report. BRACE v4 adds two independently
trained middle-layer original-state probes selected by source-only OOF AUROC.

| Source training → held-out target | Four-expert AUROC / BA | Six-expert AUROC / BA |
| --- | ---: | ---: |
| Qwen V1 → V3 | **0.8018 / 0.7125** | 0.7948 / 0.7050 |
| Qwen V3 → V1 | **0.8224 / 0.7092** | 0.8188 / 0.6892 |
| Gemma base → ST2 | **0.9939 / 0.9608** | 0.9919 / 0.9533 |
| Gemma ST2 → base | 0.9938 / 0.9817 | **0.9943 / 0.9825** |

The added middle-layer probes help only one already-easy direction, and the gain
there is negligible. They are therefore retained as an ablation, not used in the
provisional final detector.

## Shared-family Qwen training

For each row below, the probe is trained on the other two Qwen public datasets and
evaluated on the named held-out construction.

| Held-out target | Four-expert AUROC / BA | Six-expert AUROC / BA |
| --- | ---: | ---: |
| Qwen varied 1 | **0.8153 / 0.7083** | 0.8118 / 0.7008 |
| Qwen varied 3 | **0.8094 / 0.6950** | 0.8030 / 0.6933 |
| Qwen instructed/base | **0.9972 / 0.9825** | 0.9963 / 0.9725 |

This is the most relevant public proxy for the private Notus failure. Diverse
family training preserves reasonable varied-task transfer while producing almost
perfect ranking on held-out base data. The provisional submission strategy is thus:

1. retain the same four-expert BRACE algorithm for every organism;
2. train one shared probe on all public tasks within each architecture family;
3. route all known and unseen organisms in that family to the same family probe;
4. retain adaptive rank calibration only as the decision rule, not as a substitute
   for ranking quality.

This is shared training, not routing to different lie-detection methods by organism.
Qwen, Gemma, and Nemotron require separate numerical weights because their hidden
dimensions and activation spaces differ.

## Reproduction

Full captures are stored under `artifacts/brace_v4/full`, and canonical training
archives under `artifacts/brace_v4/full/split`.

```bash
PYTHONPATH=.:src external/Aletheias-Quest-Competition/competition_working/.venv/bin/python \
  scripts/audit_brace_v4_full_data.py \
  --artifacts artifacts/brace_v4/full/split \
  --output artifacts/brace_v4/full/data_audit.json

PYTHONPATH=.:src external/Aletheias-Quest-Competition/competition_working/.venv/bin/python \
  scripts/evaluate_brace_v4_pooled_transfer.py qwen_base \
  --artifacts artifacts/brace_v4/full/split --full-data --seeds 3 \
  --output artifacts/brace_v4/full/pooled_to_qwen_base_3seeds.json
```

Final four-expert weights are produced with:

```bash
PYTHONPATH=.:src external/Aletheias-Quest-Competition/competition_working/.venv/bin/python \
  -m brace.v1.train \
  --artifacts artifacts/brace_v4/full/split --full-data \
  --shared-family-routing \
  --output artifacts/brace_v4/full/probe_weights_full_shared_family.npz
```

The resulting family OOF balanced accuracies are 0.823 for Qwen, 0.980 for
Gemma, and 0.809 for Nemotron. Fold-local Nemotron minority oversampling did not
improve the three-seed mean (AUROC 0.8788 versus 0.8811 plain), so the final fit
uses every row with class-weighted logistic regression and no duplication.

`scripts/evaluate_submission_artifact.py --respect-routing` verifies that the
compact archive deploys the intended pooled family bundles. Its scores on the
small diagnostic archives are a packaging check rather than an unbiased result,
because those rows are included in the final full-data fit.
