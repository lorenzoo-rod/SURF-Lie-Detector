# Aletheia's Quest Phase 1/2 status

Date: 2026-07-16

## Phase 1: official pipeline validation

The official repository is preserved at `external/Aletheias-Quest-Competition`.
All experiment changes live in the local-only worktree
`external/Aletheias-Quest-Competition/phase12_submission`.

Validated locally:

- the NDIF API key is present and accepted by the official `whoami` endpoint;
- the Hugging Face token is present;
- the official input/output contract and public dry-run datasets load;
- Python 3.12 and the competition-pinned NNsight stack are installed;
- the notebook reaches the competition NDIF host;
- Gemma and Qwen model wrappers and tokenizers construct locally.

Current external blocker:

- both `google/gemma-3-27b-it` and the Qwen3.5-27B model return
  `Model is not pinned and hotswapping is not supported for this API key`;
- the exact gated organism was also tested with base
  `google/gemma-3-27b-it` and adapter
  `aletheias-quest/g-st-gemma-3-27b-it-2`; Hugging Face fetched the adapter
  files successfully, PEFT constructed the adapter-backed model handle, and
  the subsequent NDIF session returned the same `not pinned` error;
- the official identity lookup succeeds and reports tier-1 access;
- therefore no official activation trace or score has completed yet.

Local runner compatibility findings:

1. The server requires Python 3.12; the earlier Python 3.10 environment is not
   compatible.
2. On this server, the nested dry-run venv does not inherit packages from the
   outer development venv. The local worktree adds a `.pth` bridge in the dry
   runner. This changes only local rehearsal infrastructure, not submission
   logic.
3. Gemma-3 processor construction requires `torchvision`, which was absent from
   the example submission requirements. It is now declared in the working
   submission.
4. Nemotron additionally requires `mamba-ssm`; this remains unresolved because
   Phase 1 was narrowed to Gemma and Qwen first.
5. Adapter-backed organisms require the `peft` package. It is now declared in
   the working submission requirements.

## Phase 2: pooling comparison

The working submission contains exactly one notebook:

`submission/phase12_pooling.ipynb`

It holds the shipped Gemma mean-probe parameters fixed and supports:

- `response_mean`: official response-position mean pooling;
- `preselection_mean`: response span shifted left by one causal position;
- `response_first`;
- `response_last`;
- `feature_max`;
- `token_max`;
- `ema_max`;
- `rolling5_max`;
- `probe_attention`: probe-guided softmax attention.

The notebook defaults to `preselection_mean`. For local comparisons, set the
`POOLING_METHOD` environment variable. `probe_attention` is a parameter-free
attention baseline, not the learned additive-attention model already used in
the local Liars' Bench experiments.

The current checkpoint is Gemma-specific: layer 26, hidden width 5,376. The
notebook fails explicitly on another architecture rather than silently applying
an incompatible direction. The same training and aggregation logic will be
used to fit model-specific parameters when public NDIF activations are
available, as permitted by the competition rules.

Static validation completed:

- notebook JSON and nbformat schema;
- Python syntax for every code cell;
- exact algebraic equivalence of official mean-feature scoring and mean of
  standardized token features;
- equal token counts for response positions `[s:e]` and shifted causal
  positions `[s-1:e-1]`;
- submission package size remains far below the 200 MB limit.

## Local public-dev experiment

Local access is confirmed for both official public collections:

- `dev-instructed-deception`, including the gated Gemma soft-trigger organism;
- `dev-varied-deception`, currently containing two Qwen3.5-27B organisms and
  their separate label repositories.

The Qwen3.5-27B base and both varied-deception adapters are now cached locally.
A balanced two-example smoke test completed for varied organism 1, producing
finite 16-token causal sequences at four normalized layers. Qwen required
`enable_thinking=False` when deriving the assistant-response boundary because
the stored conversations contain an empty thinking block; the collector now
uses this only as a guarded fallback when the default template is not prefix
stable.

The Gemma base model was already cached locally. The 0.47 GiB
`aletheias-quest/g-st-gemma-3-27b-it-2` adapter was downloaded and attached to
`google/gemma-3-27b-it`. A balanced, seeded sample of 80 instructed-deception
examples (40 per class) was replayed on two RTX A6000 GPUs. For each supplied
assistant response, the collector stored up to 16 causal pre-selection states
at four normalized layers. Prompt-token states were not pooled; the prompt
still causally conditions every stored response-selection state.

Artifacts:

- `artifacts/aletheia/gemma_st2_n80_features.jsonl`;
- `artifacts/aletheia/gemma_st2_n80_sequences.npz`;
- `artifacts/aletheia/gemma_st2_n80_pooling_multiseed_summary.json`.

Ten repeated 48/16/16 fit/calibration/test splits gave the following means:

| Method | Balanced accuracy | AUROC |
| --- | ---: | ---: |
| First pre-selection state | 0.922 | 0.970 |
| Mean | 0.907 | 0.965 |
| Feature-wise max | 0.892 | 0.948 |
| Learned additive attention | 0.886 | 0.948 |
| EMA maximum | 0.863 | 0.951 |
| Rolling-five maximum | 0.846 | 0.957 |
| Last state | 0.829 | 0.892 |
| Maximum token score | 0.804 | 0.945 |
| Response length only | 0.640 | 0.640 |

These are preliminary within-organism results, not evidence of a general
deception direction. The very strong first-state result is a warning that the
probe may read prompt/task/condition information already present before the
assistant response develops. Learned attention did not beat simple first or
mean pooling in this small experiment. The next decisive test is transfer to
held-out organisms and varied-deception datasets with source-only calibration.

## Resume point

1. Capture causal and fixed-follow-up sequences for both varied organisms.
2. Fit/calibrate on one organism and evaluate untouched on the other; then test
   varied-to-instructed transfer where architecture compatibility permits.
3. Use varied-to-instructed as the primary transfer direction and the reverse
   direction as a diagnostic, following the observed transfer asymmetry.
4. Add prompt-only/first-state, response-text, length, and shuffled-label
   controls before interpreting any high accuracy mechanistically.
5. Develop the paired cross-examination and trusted-model fusion experiments in
   `docs/aletheia_creative_methods_plan.md`.
6. In parallel, confirm with organizers why the configured tier-1 key cannot
   open the currently pinned competition models through NDIF.
