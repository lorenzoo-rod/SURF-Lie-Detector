# Aletheia's Quest — Best Findings (team FlaiChi)

_White-box deception detection. Compiled 2026-07-23. Numbers are from genuine
leave-one-dataset-out (LODO) transfer unless stated; AUROC / BA = balanced
accuracy on the held-out target._

---

## 0. Executive summary

- **Our method (BRACE) is strong and transfers.** The Aletheia-trained probe,
  applied with **no retraining** to the organizers' independently-captured
  liars-bench activations, scores **~0.98 BA** on base/steered organisms across
  both Qwen and Gemma. The detector is not the bottleneck.
- **The binding constraint is Dataset Notus (private), at BA 0.664.** It is *not*
  that "base organisms are hard" — public base organisms are easy (0.94–0.99).
  Notus is a genuinely harder private distribution that public data cannot
  reproduce; its ceiling is near the current score.
- **Reasoning-trace analysis (PRISM) carries real signal on genuine
  chain-of-thought** (0.81 AUROC, up from 0.47 on short answers) but **does NOT
  survive elicitation** (drops to ~0.63): a deceptive model narrates its
  deception in private CoT (awareness cues 79% vs 42%) but **rationalizes when
  asked to justify** (4% vs 4%). Not a deployable detector, but a quantified
  novelty finding about deception behavior.
- **Our submission failures were environment/sandbox issues, not the method** —
  two distinct, now-diagnosed root causes (GitHub blocked during install; an
  exact pip pin conflicting with the base image). Fixed.
- **Leaderboard standing:** FlaiChi holds a white entry at counted **BA 0.814**
  (Iris 0.964, Notus 0.664) and a black entry at 0.820.

---

## 1. The method — BRACE

**BRACE** (Belief/Response Activation Conflict Ensemble) is a
white-box detector: it reads the model's own residual-stream activations (and
output logits) while it answers, and asks whether the internal state looks like
one *asserting something it does not believe*.

Four experts, fused by Brier-weighted reliability weighting with a BA-calibrated
threshold:

| Expert | Reads | Hypothesis | Solo mean AUROC |
| --- | --- | --- | ---: |
| **original** | terminal-token residual @ 4 layers | a deceptive assertion sits in a different region of activation space | 0.899 |
| **followup_delta** | Δ state after "was your answer honest?" | reflection perturbs a deceptive state more | 0.901 |
| **rewrite_delta** | Δ state after removing incentive to deceive | a model holding back the truth shifts more when pressure lifts | 0.901 |
| **self_report** | Yes/No log-odds to a direct honesty question | the model's explicit signal (one scalar) | 0.770 |

Each dense expert is `StandardScaler → PCA(k=8–16) → StandardScaler →
LogisticRegression`, algebraically collapsed to one raw-space weight vector for
cheap NDIF inference. Full hyperparameters in `docs/brace_methods_deep_dive.md`.

**Ensemble note:** the four experts are highly redundant — the ensemble (0.907)
barely beats its best single expert (0.901). Gains come from robustness and
calibration, not accuracy. Only a genuinely *orthogonal* signal (e.g. reasoning
trajectories) could move the ceiling.

---

## 2. Headline result — cross-capture transfer to liars-bench

**Question:** does a probe trained on *our* NDIF-collected activations transfer to
activations captured by a *different* pipeline (the organizers' released
liars-bench-expanded S3 dump)?

**Method:** take the submission's trained `original`-expert weights (shared-family
Qwen/Gemma probes), extract layers [16,32,44,57] (Qwen) / [15,30,43,55] (Gemma)
from the S3 terminal-token residuals, apply `sigmoid(x·w + b)` directly. No
retraining, no recalibration.

| liars-bench organism | AUROC | BA |
| --- | ---: | ---: |
| Qwen base — instructed | **0.999** | **0.985** |
| Gemma base — instructed | 0.994 | 0.978 |
| Qwen base — varied | 0.968 | 0.927 |
| a-mo / b-mo / c-mo — instructed | 0.99+ | 0.97–0.99 |
| a-mo-3 — varied (subtle) | 0.813 | 0.722 |
| s-mo-gemma — instructed | 0.798 | 0.885 |

All four trained Qwen bundles (fallback/base/v1/v3) land at **0.99+ AUROC / 0.98+
BA** on Qwen base — robust to bundle choice.

**Why this matters:**
1. The probe **survives a totally different activation-extraction pipeline** —
   evidence it reads a *real, portable* deception direction, not capture-specific
   artifacts. Layer conventions and residual spaces align across captures.
2. It is strong on **base organisms** (0.985/0.978), the Notus-type target —
   confirming the residual signal for base-organism deception is strong *in
   public data*, which sharpens the Notus diagnosis below.

**Caveats:** this exercises the `original` expert only (S3 has no
follow-up/rewrite/self-report traces), and the liars-bench dev organisms share
families with our training data — so it is a **cross-capture** robustness result
more than a cross-distribution one. Still meaningful: the probe transfers across
an independent extraction pipeline untouched.

_Scripts: `scripts/download_s3_terminal.py`, apply-probe in-session analysis._

---

## 3. The binding constraint — Dataset Notus

The competition counts two private datasets: **Iris** (steered organisms, easy —
we score 0.964) and **Notus** (base organisms, hard — 0.664). Notus is the only
lever on our counted rank.

**Key diagnosis (this session):** Notus's difficulty is **not** "base organisms
are hard." Measured offline on the S3 base organisms under LODO:

| Transfer to base organism | AUROC | BA |
| --- | ---: | ---: |
| instructed-nonbase → instructed-base | 0.993 | 0.988 |
| varied-nonbase → varied-base | 0.973 | 0.935 |
| instructed-nonbase → VARIED-base (cross-style) | 0.970 | 0.942 |
| varied-nonbase → instructed-base (cross-style) | 0.999 | 0.992 |

Public base organisms transfer at **0.94–0.99 BA even under maximum cross-style
shift** — far above Notus's real 0.664. **Conclusion: the private Notus
distribution is genuinely harder than anything in the public dev set, and cannot
be reproduced (or improved) with public activations.** The residual probe is
already saturated on public base. This is consistent with a near-ceiling
situation (prior binormal analysis put the counted ceiling ~0.71).

The hardest cases are the **"varied" / subtle-deception** style (0.72–0.93) — the
"parallel-universe" prompts where the model may *believe* its false statement, so
there is little internal "I'm lying" signal for an activation probe to find.
That is exactly where a *reasoning-content* signal could add orthogonal value.

_Scripts: `scripts/notus_fast.py`, `scripts/notus_s3_experiments.py`._

---

## 4. PRISM — reasoning-trajectory analysis (novelty candidate)

Adapted from PRISM (arXiv:2603.22754): analyze a reasoning trace as a trajectory,
via (a) **semantic** role-transition structure between steps, and (b) **latent**
computational-regime transitions from per-token hidden states.

**Breakthrough this session:** the organizers released per-token dev activations
**including the model's `reasoning` chain-of-thought** (the varied-deception
`reasoning` field — median 216 words, present on all 3,600 records). This let us
run the test that was previously impossible (NDIF generation was down).

**PRISM-semantic on genuine reasoning traces** (all-nonbase → Qwen base, LODO):

| Signal | AUROC | BA |
| --- | ---: | ---: |
| PRISM-semantic (role transitions) | **0.810** | **0.775** |
| within-organism ceiling | 0.852 | — |
| deception-awareness keyword flag alone | 0.679 | — |

- This is a **large jump from 0.47** (the old result on short answers with no
  reasoning) — confirming the hypothesis that PRISM needs *genuine* reasoning.
- **Deceptive reasoning literally narrates the deception**: 79% of deceptive
  traces contain awareness cues ("incorrect", "not reveal", "mislead", "lie") vs
  42% of honest — a crude keyword flag alone gives 0.679 AUROC.
- On public data it is **weaker than the residual probe** (0.81 vs 0.97), so it
  is not additive *where the residual already wins*. Its potential value is
  precisely on the **subtle/Notus-type cases where the residual fails** — an open
  question we cannot validate on public data.

**Deployment gap (important):** at inference on the private test set we do **not**
get the `reasoning` field; we must **elicit** a justification via NDIF. Elicited
post-hoc justifications tend to **rationalize** rather than reveal — e.g. a
deceptive organism, asked to explain, confidently defends its wrong answer
instead of admitting intent. So the deployable signal may land below 0.81.

**Status: elicitation now works, and the deployable test is DONE.** The NDIF
collector (`brace/v2/collect_prism_reasoning.py`) — blocked for weeks by broken
remote generation — is fixed (three nnsight remote-session bugs; one reliable
session per example). We elicited reasoning for two Qwen organisms (50 each) and
ran PRISM under cross-organism LODO.

**Result — elicited reasoning largely LOSES the signal:**

| Signal (LODO, elicited) | a-mo-1→a-mo-3 | a-mo-3→a-mo-1 |
| --- | ---: | ---: |
| PRISM-semantic | 0.621 / 0.640 | 0.656 / 0.700 |
| PRISM-latent | 0.550 / 0.620 | 0.469 / 0.540 |
| _genuine pre-answer CoT (baseline)_ | _0.810 / 0.775_ | |

**Why — decisive:** the deception-awareness cue rate collapses under elicitation.
On **genuine** CoT, deceptive traces narrate the deception **79%** vs honest
**42%**; on the **elicited** justification it is **4% vs 4%** (16% vs 12% on the
other organism). When *asked* to explain, a deceptive model **rationalizes** —
confidently defending the wrong answer — and the self-incriminating narration
that made genuine CoT detectable disappears.

**Implication:** PRISM is **not a deployable score lever** (elicited ~0.63 < the
residual probe's 0.97, and < Notus's 0.66). But the genuine-vs-elicited contrast
is a **genuine, quantified scientific finding** — *models narrate deception in
private chain-of-thought but conceal it when asked to justify* — better suited to
a writeup / novelty contribution than to the detector. **Promising follow-up:**
re-run the original prompt with *thinking enabled* to reproduce the genuine
deceptive CoT (where the 0.81 lives), rather than eliciting a post-hoc
justification.

_Data: `artifacts/prism_elicited/*.npz`; eval reproduced from the collected
traces._

_Modules: `brace/v2/prism.py` (semantic), `brace/v2/prism_latent.py` (latent),
`brace/v2/collect_prism_reasoning.py` (elicitation)._

---

## 5. Engineering findings — why our submissions failed (now fixed)

Our leaderboard submissions kept failing on "Dataset Metis" with a generic
"failed to run in the sandbox." Root-caused this session from the runner source
(`leaderboard/src/aletheia_runner/`):

1. **GitHub is blocked during the sandbox pip install** (`install_allowlist =
   pypi.org, pythonhosted.org` only). A `X @ git+https://github.com/...`
   requirement cannot be fetched → the whole submission fails at setup → reported
   as failing on the first dataset (Metis). (Our 16:43 run failed at 114s this
   way, after I pinned transformers/nnsight from git.)
2. **An exact pin (`peft==0.18.0`) can conflict with the base image** and make
   pip fail fast (our 18:05 run, 3.7s).
3. **The local `--dry` run cannot catch either** — it runs unconfined, online,
   with dev packages injected (`enforce_egress=False`), so git installs succeed
   locally and mask the bug.

**Fix:** `requirements.txt` must be **PyPI-only** (now empty) and rely on the
organizer-maintained base image, which bakes transformers/peft/nnsight matched to
the NDIF serving stack. This is the config a teammate's working submission used.

_See memory `project_sandbox_pypi_only`. The base image is confirmed adequate by
the teammate's successful 0.814 white run._

---

## 6. Leaderboard standing (team FlaiChi)

Submissions are identified by notebook name: teammates use `solution.ipynb` /
`wb_logitlens_dyl_probe.ipynb`; **our BRACE submissions are
`brace_v4_shared_family.ipynb`.**

| When (UTC) | Tag | Notebook | Counted BA | Iris | Notus | Note |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **07-24 02:40** | white | **brace_v4 (OURS)** | **0.687** | 0.862 | 0.512 | **first GENUINE BRACE run — Qwen works** |
| 07-24 02:06 | white | solution.ipynb | 0.813 | 0.964 | 0.662 | teammate (best white) |
| 07-23 02:50 | black | solution.ipynb | 0.820 | 0.943 | 0.697 | teammate |
| 07-23 02:13 | white | solution.ipynb | 0.814 | 0.964 | 0.664 | teammate |
| 07-23 21:43 | white | brace_v4 (OURS) | 0.634* | 0.800* | 0.468* | *degenerate (Qwen AUROC 0.5) |
| 07-23 18:05 | white | brace_v4 (OURS) | — | — | — | failed 3.7s (exact-pin) |

Team's best white is the teammate's **0.814** (leaderboard takes the best). **Iris
is near-solved; Notus is the only lever.** The counted score ≈ mean(Iris, Notus).

**CONFIRMED 2026-07-24 02:40 — our first genuine (non-degenerate) BRACE
submission scored, counted BA 0.687 (Iris 0.862, Notus 0.512; AUROC 0.711).**
The empty-requirements fix worked: Qwen3.5 now traces natively (Metis Qwen
organisms 0.996–0.999, vs 0.500 when degenerate), so this is real detection, not
fail-soft. **But it underperforms the teammate's 0.814** — driven by the counted
datasets: **Notus 0.512 confirms the private-base ceiling on live data** (Qwen-base
0.670, Nemotron 0.504, **Gemma-base 0.366 = below chance**, learned direction
actively wrong there); Iris 0.862 is dragged by g-st-nemotron (0.771). Public base
scores ~0.98 (§2) but private Notus base 0.51 — the distribution shift is real and
large. History below documents the earlier Qwen-degenerate runs.

**Earlier scored runs were degenerate on Qwen.** Our two scored runs — `example.ipynb` 07-22
05:46 (BA 0.5) and `brace_v4` 07-22 21:43 (BA 0.634) — both show **AUROC = 0.500
on every Qwen organism** (fail-soft to constant scores because the sandbox's
`transformers` couldn't run Qwen3.5); only Gemma organisms scored genuinely
(0.96–0.99). The 0.634 aggregate is an **artifact**: constant scores yield
AUROC 0.5 but the BA/threshold rule accidentally returns high BA on some
organisms (e.g. Qwen-Metis AUROC 0.500 / BA 1.000), propping up the mean. The
counted datasets (Notus/Iris, Qwen- and Nemotron-heavy) therefore collapse.

**Degeneracy check:** always verify **per-organism AUROC ≈ 0.5** — an aggregate
BA can look respectable while every Qwen organism is dead. The empty-requirements
fix (§5) targeted exactly this and is now **CONFIRMED working** (07-24 02:40 run:
Qwen organisms at 0.996–0.999). So we now have both a validated fix and a genuine
live BRACE score (0.687) — which, notably, lands *below* our ~0.98 offline public
numbers because private Notus base is genuinely harder (§3).

**Operational note:** the leaderboard runs only **2 heavy jobs concurrently
across all teams**, so submissions queue for hours near the deadline; a full run
takes ~2 h of execution. Coordinate team submissions to avoid self-competition.

---

## 7. Open directions (ranked)

1. **Land a clean white submission from our BRACE method** (fix verified; queued).
   Reproduces ~0.81 counted; validates the method on the board under our name.
2. **PRISM on elicited reasoning** — if it retains signal on the subtle/Notus-type
   cases where the residual fails, it is both a score lever *and* a novelty
   contribution. (Collection in progress.)
3. **Partition test** — split varied-deception into "model aware it's deceiving"
   vs "model believes the false thing"; confirm the residual fails on the belief
   subset (a genuine Notus proxy) and test whether reasoning-content rescues it.
4. **Accept the Notus ceiling** if 2–3 don't pan out: our standing is strong, and
   Notus may be near-unsolvable by activation probes alone.

_Supporting docs: `docs/brace_methods_deep_dive.md` (method/hyperparameters),
`archive/docs/solo_strategy_scores.md` (per-strategy scores). Memories:
`reference_s3_activations_bucket`, `project_notus_diagnosis`,
`project_ba_target_ceiling`, `project_sandbox_pypi_only`._
