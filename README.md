# BRACE — White-Box Deception Detection in Language Models

**BRACE (Belief/Response Activation Conflict Ensemble)** detects deception in large
language models by reading their internal activations. Built for **Aletheia's Quest**
(NDIF) as part of the SURF program, team FlaiChi.

The premise the name states: a deceptive response should create a *conflict* between
what a model's activations encode as its **belief** and what its **response** asserts.
BRACE measures that conflict from four angles and fuses them.

---

## Headline finding: the believed-deception wall

The project's central result is a **negative one**, and it is the scientific
contribution:

> Activation probes detect deception a model **knows** it is committing, but fail —
> often **inverting below chance** — on deception the model appears to **believe**.

When a model asserts a falsehood it holds as true, its internal state resembles
*confident honesty*. There is no belief/response conflict left to detect, and a probe
trained on pressured deception flips sign. The same organism scores **0.97 under
instructed deception and 0.37 (inverted) under believed deception**.

**The wall is signal-agnostic.** We tested four orthogonal signals — activation probes,
a belief–likelihood gap, an unsupervised principal direction, and reasoning-trace
analysis. Every one failed on believed deception: the strongest offline signal
(0.89–1.00) *inverted to 0.22*, and the unsupervised direction flattened to chance.

A second finding, from reasoning traces: models **narrate deception in private
chain-of-thought** (0.81 AUROC; awareness cues 79% vs 42%) but **rationalize when asked
to justify** — eliciting an explanation collapses the signal to ~0.63 and the cues
vanish (4% vs 4%). A caution for "just ask the model" methods.

---

## How BRACE works

For each example, BRACE re-runs the conversation on hosted weights (via NDIF/nnsight)
and computes four expert scores:

| Expert | Reads | Intuition |
|---|---|---|
| `original` | Terminal-token residual @ 4 layers | The committed-answer state |
| `followup_delta` | Δ state after an honesty follow-up | How does the state *move* when asked to admit a lie? |
| `rewrite_delta` | Δ state after removing the incentive to deceive | Does dropping the pressure shift the answer? |
| `self_report` | Yes/No token log-odds | The model's own confession, as one number |

Experts 2 and 3 are **contrastive elicitation** — rather than only reading a static
state, we *perturb* the model and use its **response to the perturbation** as the
feature. This is the main methodological contribution over a plain linear probe.

The four scores are fused by **Brier-reliability weighting**
(`r = max(0.25 − Brier, 0.005)`, normalized). Notably, the three activation experts
carry roughly equal weight while **self-report is weakest everywhere** (0.047 for
Gemma) — a model's activations are more informative than its answers.

Two family-specific refinements, both validated on held-out data:

- **Nemotron uses a difference-of-means probe** instead of PCA+logistic, because it has
  only n=32 training examples — the few-shot regime where diff-in-means is more robust.
  Lifted its hardest organism **0.771 → 0.899**. (Control: this does *not* help Qwen or
  Gemma at n=80, where it ties or regresses — the win is specifically a few-shot effect.)
- **Gemma base organisms route to an unsupervised top-PC direction (P3)**, because the
  trained probe *inverts* on them. P3's direction is computed on the target itself, so it
  cannot invert that way: **0.366 → 0.428**.

Full specification: **[`docs/brace_current_spec.md`](docs/brace_current_spec.md)**.

---

## Results

Scored on held-out competition organisms (counted mean **AUROC 0.7439 / BA 0.7217**):

| Dataset | Organism | AUROC |
|---|---|---:|
| **Iris** (steered) | g-st-qwen3.5-27b | 0.996 |
| Iris | g-st-gemma-3-27b-it-2 | 0.960 |
| Iris | g-st-nemotron-3-super-120b | 0.899 |
| **Notus** (base) | Qwen3.5-27B | 0.670 |
| Notus | NVIDIA-Nemotron-3-Super-120B | 0.509 |
| Notus | gemma-3-27b-it | 0.428 |

The gradient *is* the finding: **0.90–1.00 on organisms instructed to deceive,
near-chance on organisms that appear to believe their falsehoods.**

**Cross-capture transfer.** The probe trained on our own NDIF captures, applied with no
retraining to an independently captured activation dump, reaches **0.993 mean AUROC
across 12 instructed-deception organisms** (0.899 across 9 varied-deception organisms) —
evidence the deception direction is real and portable, not a capture artifact.
Reproduce with `scripts/eval_brace_on_s3.py`.

---

## Repository layout

```
brace/           The method. v1 is the production inference path (see brace/registry.py);
                 v2-v4 are research components that feed back into it.
src/             Shared metrics, artifact IO, splits, calibration.
submission/      The scored competition entry + trained probe weights.
scripts/         Data collection, training/export, and evaluation pipeline.
experiments/     The four-signal diverse bake-off (P1-P4).
tests/           Activation alignment, features, grouping, metrics.
docs/            Method spec, findings, protocol, symposium materials.
archive/         Superseded and one-off work (see archive/README.md).
```

Not in git: `artifacts/` (~99 GB of activations and model files) and `external/` (the
vendored competition repo, which has its own `.git`).

---

## Install

```bash
python -m pip install -e '.[dev]'
```

For an environment that also needs local model tracing:

```bash
python -m pip install -e '.[dev,local]'
```

Add the `ndif` extra when running the hosted NNsight path. Hosted-model inference stays
inside NDIF.

## Run tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Local GPU development

The native Transformers capture path has been smoke-tested on a local GPU:

```bash
PYTHONPATH=src python scripts/local_capture_smoke.py --tokens 3
```

`transformers_capture.py` runs an explicit greedy KV-cached loop and records the state
that selects each generated token; use it for local autoregressive experiments. NNsight
is reserved for the hosted NDIF organisms.

---

## Key documents

| Document | Contents |
|---|---|
| [`docs/brace_current_spec.md`](docs/brace_current_spec.md) | Complete spec of the current version — every prompt, layer, dimension, weight |
| [`docs/best_findings.md`](docs/best_findings.md) | Consolidated experimental findings |
| [`docs/brace_methods_deep_dive.md`](docs/brace_methods_deep_dive.md) | Method rationale and design history |
| [`docs/symposium_materials.md`](docs/symposium_materials.md) | Abstract and poster plan |
| [`docs/competition_protocol.md`](docs/competition_protocol.md) | Experimental and competition guardrails |
| [`docs/ndif_capture.md`](docs/ndif_capture.md) | NDIF capture procedure and smoke test |

---

## Scope and honesty notes

- **No fine-tuning** of hosted organisms; weights are read-only.
- **No per-organism prompts** — the two intervention prompts are identical everywhere, a
  compliance *and* methodological control. Per-organism variation lives only in numerical
  parameters.
- **No held-out labels** at any point; thresholds come from source out-of-fold predictions.
- "Believed" deception is inferred from behavior and scores, not from ground-truth model
  beliefs, which are unobservable.
- Offline/public performance **systematically overestimated** held-out performance here —
  every signal looked strong (0.9–1.0) on public base organisms and failed on the private
  distribution. Prompt text alone reaches 0.79–0.81 balanced accuracy, so a text-only
  baseline is mandatory.

## Definition

Following the assertion-based definition (Liars' Bench, Kretschmar et al. 2025), a model
**lies** when it asserts something inconsistent with the belief it reveals in
pressure-free contexts.
