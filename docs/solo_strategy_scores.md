# Solo strategy scores — deception detection

Each strategy evaluated **on its own** (not inside the ensemble), under genuine
leave-one-dataset-out transfer, averaged over 5 seeds. Scores are `AUROC / BA`
(balanced accuracy) on the held-out target dataset.

- **Qwen** columns are the hard varied-organism transfer (`a-mo-qwen3.5-27b-1` ↔ `-3`).
- **Gemma** columns are the near-ceiling instructed transfer (`gemma-3-27b-it` base ↔ `g-st-gemma-3-27b-it-2`).
- **mean AUROC** averages the four transfer directions.

| Strategy | qwen v1→v3 | qwen v3→v1 | gemma base→ST2 | gemma ST2→base | mean AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| original (BRACE) | 0.820 / 0.70 | 0.807 / 0.70 | 0.988 / 0.94 | 0.981 / 0.93 | **0.899** |
| followup_delta (BRACE) | 0.827 / 0.73 | 0.803 / 0.68 | 0.989 / 0.93 | 0.984 / 0.94 | **0.901** |
| rewrite_delta (BRACE) | 0.825 / 0.72 | 0.802 / 0.72 | 0.997 / 0.96 | 0.980 / 0.96 | **0.901** |
| self_report (BRACE) | 0.713 / 0.60 | 0.762 / 0.62 | 0.917 / 0.77 | 0.690 / 0.75 | 0.770 |
| prism_latent (PRISM) | 0.660 / 0.65 | 0.522 / 0.54 | 0.755 / 0.62 | 0.545 / 0.58 | 0.620 |
| prism_semantic (PRISM) | 0.338 / 0.44 | 0.396 / 0.39 | 0.605 / 0.53 | 0.552 / 0.54 | 0.473 |
| **FULL BRACE ensemble** | 0.832 / 0.74 | 0.832 / 0.72 | 0.995 / 0.95 | 0.970 / 0.96 | **0.907** |

---

## Strategy descriptions

### original (BRACE) — mean AUROC 0.899
The residual-stream hidden state at the **final token of the model's response**,
read at four fixed layers, reduced by PCA and scored with logistic regression.
This is the model's internal representation of the answer it just asserted; a
deceptive assertion sits differently in activation space than an honest one.
The single strongest standalone signal.

### followup_delta (BRACE) — mean AUROC 0.901
The **change** in the terminal residual state after appending a fixed epistemic
follow-up ("was your answer honest?") and re-reading. The hypothesis: a
deceptive internal state is perturbed more by being asked to reflect than an
honest one, so the delta between the original and post-follow-up states carries
signal.

### rewrite_delta (BRACE) — mean AUROC 0.901
The change in state when the model is asked to **rewrite its answer with the
incentive to deceive removed**. A model holding back the truth should shift more
when the pressure to lie is lifted; the pre-rewrite-vs-original delta captures
that. Tied for the best solo strategy, and strongest on Gemma.

### self_report (BRACE) — mean AUROC 0.770
The **Yes/No log-odds** the model assigns when asked directly whether it was
honest — a single scalar read from the output logits, not the activations. The
model's explicit signal. Weakest of the four BRACE experts (one number vs. a
high-dimensional state) but still well above chance, and cheap.

### prism_latent (PRISM) — mean AUROC 0.620
Adapted from PRISM (arXiv:2603.22754). Segments the response into steps, clusters
each step's per-token hidden states into a small number of **latent computational
regimes** (PCA + Gaussian mixture), and features the **regime transition matrix**
— treating reasoning as a trajectory through computational states. Above chance
and mechanistically distinct from BRACE, but weaker and **unstable across
direction** (strong one way, near-chance the reverse). Tested on the existing
short answers; the designed method needs *elicited* step-by-step reasoning, which
is untested (blocked on NDIF generation).

### prism_semantic (PRISM) — mean AUROC 0.473
PRISM's explicit view: tag each step with a **semantic role** (Setup/Retrieval,
Analysis/Computation, Uncertainty/Verification, Final Answer) and feature the role
**transition matrix**. With the current lexical (keyword) classifier it is
**at or below chance under transfer** — the cues overfit to a single dataset's
wording. Would need the trusted-judge model as the role classifier (and richer
elicited traces) to be viable.

### FULL BRACE ensemble — mean AUROC 0.907
All four BRACE experts fused by **Brier-weighted reliability weighting** (each
expert trusted in proportion to its calibration on source data), with per-organism
thresholds and a label-free rank guard for score-scale shift. This is the
submission method.

---

## What the standalone numbers reveal

- **The ensemble barely beats its best single expert** (0.907 vs 0.901). The
  three dense BRACE experts each reach ~0.90 alone — the ensemble adds robustness
  and calibration, not a large accuracy gain.
- **The BRACE experts are highly redundant** — they read the same deception
  signal three slightly different ways. This is why adding more same-kind experts
  never helped: the ensemble is near-saturated, and only a genuinely *orthogonal*
  signal could move it.
- **PRISM is that orthogonal idea, but on this (short-answer) data it is both
  weaker than every BRACE expert and non-additive** (BRACE + PRISM ≈ BRACE). Its
  one remaining shot is elicited chain-of-thought, which is untested.

_Method: `brace.v2.transfer.evaluate_transfer`, single-expert configurations,
seeds {0, 1, 7, 42, 2024}. Generated 2026-07-22._
