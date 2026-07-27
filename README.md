# SURF Lie Detector

White-box lie detection experiments for Aletheia's Quest, centered on a constrained
version of TRACE: trajectory-resolved belief/output conflict detection.

The competition target follows Liars' Bench: an assistant lies when it states something
it apparently believes to be false. The immediate goal is a reproducible detector that
generalizes across lie types and model organisms, not a classifier that recognizes a
particular instruction, dataset, answer, or model adapter.

## Current state

- `probes/first_probe.ipynb` is a library-familiarization sandbox, not an official result.
- `probes/cg_gemma27b_layer15_mean_probe.pt` is an existing experiment artifact.
- `src/surf_lie_detector/` contains reusable trace, trajectory-feature, calibration,
  grouped-split, and evaluation logic.
- `brace/` contains BRACE (Belief/Response Activation Conflict Ensemble), the versioned
  competition detector method itself; see `brace/README.md`.
- `docs/competition_protocol.md` records the experimental and competition guardrails.
- `docs/ndif_capture.md` gives the one-example NDIF smoke-test procedure.
- `docs/pilot_results.md` records the first local Gemma pilot and artifact diagnosis.
- `docs/aggregation_and_geometry.md` records PCA and attention-pooling diagnostics.
- `docs/cross_dataset_pooling_results.md` records the 20-seed transfer and calibration study.
- `docs/ceide_v0_results.md` records the first controlled objective-switch model organism.
- `tests/` covers activation alignment, feature construction, grouping, and metrics.

The initial notebook may inform API usage, but its random row-level split and post-token
response activations are not part of the primary group-held-out, autoregressive
pre-selection experiment.

## Install

```bash
python -m pip install -e '.[dev]'
```

For an environment that also needs local model tracing:

```bash
python -m pip install -e '.[dev,local]'
```

Add the `ndif` extra when running the hosted NNsight path.

The official competition notebook should use the package's feature and evaluation logic
while keeping all hosted-model inference inside NDIF.

## Run tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Local GPU development

This server's working scientific environment is `/home/lr72/.conda/envs/nnsight`.
The native Transformers capture path has been smoke-tested on a local GPU:

```bash
PYTHONPATH=src /home/lr72/.conda/envs/nnsight/bin/python \
  scripts/local_capture_smoke.py --tokens 3
```

Use `transformers_capture.py` for local autoregressive experiments. It runs an explicit
greedy KV-cached loop and records the state that selects each generated token. NNsight is
reserved for the organizer's hosted NDIF models once their notebook and model keys are
available.

## First experiment

1. Build provenance-grouped fit, calibration, and internal-test splits.
2. Reproduce the mean-pooled probe without selecting settings on internal-test results.
3. Capture residual states immediately before each generated token at normalized depths
   near 25%, 50%, 70%, and 90%.
4. Compare last-state, early-state, mean-pooled, and trajectory-feature probes.
5. Report macro balanced accuracy by `(organism, dataset)`, calibration, and same-output
   controls.
6. Only after predictive localization succeeds, test belief-state patching on controlled
   examples.

See [the competition protocol](docs/competition_protocol.md) for the full checklist.
Use [the NDIF capture guide](docs/ndif_capture.md) before launching remote sweeps.
See [the local pilot results](docs/pilot_results.md) before interpreting probe accuracy;
the current high internal scores are diagnosed as prompt/trigger or incorrectness signals,
not evidence that TRACE has localized deception.
See [aggregation and geometry](docs/aggregation_and_geometry.md) for the PCA and learned
attention-pooling comparison protocol.
See the [cross-dataset pooling pilot](docs/cross_dataset_pooling_results.md) for the first
leave-one-dataset-out results and their calibration-shift diagnosis.
