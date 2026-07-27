# Symposium Materials — White-Box Deception Detection in LLMs

_Working materials for the SURF summer symposium: abstract content first, then a
complete poster overview. All numbers are from this study's own experiments;
negative results are treated as findings (they are the scientific core)._

---

# PART 1 — ABSTRACT MATERIAL

## One-sentence framing
We study whether a lie detector reading a language model's internal activations
can generalize to *unseen* model organisms, and find a fundamental wall:
representation-based detectors succeed on deception the model knows it is
committing, but fail — often *inverting* below chance — on deception the model
appears to *believe*.

## Problem
Large language models can assert statements they "believe" to be false. Following
the assertion-based definition (Liars' Bench / Kretschmar et al. 2025), we treat a
model as lying when it asserts something inconsistent with the belief it reveals
in pressure-free contexts. The open challenge: build a detector that generalizes
to model organisms (base models, LoRA-steered adapters, prompt-induced deception)
it never trained on.

## Approach (what we built)
- **BRACE**, a white-box detector combining four experts on the model's
  residual-stream activations and output logits: the committed-answer state, two
  *contrastive-elicitation* deltas (state change after an honesty follow-up and
  after removing the incentive to deceive), and a direct self-report log-odds,
  fused by reliability weighting under genuine leave-one-dataset-out transfer.
- A controlled **bake-off of four diverse, orthogonal signals** to escape the
  redundancy of activation probes: (P1) logit-lens / layer-trajectory dynamics,
  (P2) a *belief–assertion likelihood gap* (does the model naturally assert this
  answer in a neutral context?), (P3) an *unsupervised* top-principal-component
  direction, and (P4) multi-objective/routing.
- **PRISM**, a reasoning-trajectory analysis of the model's chain-of-thought.
- Rigorous controls throughout: **text-only (prompt) baselines** and
  **prompt-grouped transfer**, because prompt artifacts alone reach 0.79–0.81
  balanced accuracy.

## Key findings (the abstract's substance)
1. **Activation probes detect instructed/steered deception well and transfer
   across independent activation captures** (~0.90 AUROC solo; ~0.98 balanced
   accuracy applying a probe trained on our captures to an independently captured
   dataset with no retraining) — evidence of a real, portable deception direction.
2. **They hit a hard wall on "believed" deception.** On the hardest held-out set,
   the *same* organism scores 0.97 under instructed deception but **0.37 (below
   chance, inverted) under the believed-deception distribution.** When a model
   asserts a falsehood it appears to hold as true, its internal state resembles a
   *confident honest* state, so a probe trained on pressured deception flips sign.
3. **The wall is signal-agnostic.** The belief-likelihood gap (strongest offline,
   0.89–1.00 on base organisms and beating text-only on subtle cases) *also
   inverts* on the private believed-deception set (AUROC 0.22); the unsupervised
   direction flattens to chance. No white-box signal we tested detects deception
   the model believes.
4. **Reasoning traces reveal deception — but only unprompted.** On the model's
   genuine private chain-of-thought, a role-transition analysis reaches 0.81 AUROC,
   and deceptive traces explicitly narrate the deception (awareness-cue rate 79%
   vs 42% honest). When we *elicit* a justification at inference, the signal
   collapses to ~0.63 and the awareness cues vanish (4% vs 4%): **models narrate
   deception in private reasoning but rationalize when asked to justify.**
5. **Offline (public) performance systematically overestimates held-out
   performance.** Every signal looked strong on public base organisms (0.9–1.0)
   yet failed on the private distribution; this gap, not detector design, was the
   binding constraint.

## Contribution / significance
A negative-result-driven characterization of *where and why* white-box LLM lie
detection fails: the belief–assertion-conflict premise underlying activation
probes, generative-likelihood signals, and reasoning analysis alike is void
precisely when the model believes its own falsehood — and there the best signals
invert. This delimits what internal-state monitoring can and cannot do, and points
toward external fact-verification for the believed-deception regime.

## Draft abstract (≈180 words, ready to trim)
> Large language models can assert statements they internally represent as false.
> We ask whether a white-box lie detector — reading residual-stream activations
> and output logits — can generalize to unseen model organisms. We build BRACE, a
> four-expert detector using contrastive elicitation, and benchmark four diverse
> orthogonal signals (belief-likelihood gaps, logit-lens trajectories,
> unsupervised directions, reasoning-trace analysis) under genuine
> leave-one-dataset-out transfer with strict text-only controls. Activation probes
> detect instructed and steered deception well (~0.9 AUROC) and transfer across
> independent activation captures (~0.98 BA, no retraining). However, all signals
> hit a hard, signal-agnostic wall on "believed" deception: when a model asserts a
> falsehood it appears to hold as true, its internal state resembles confident
> honesty, and probes invert *below chance* (e.g. 0.97→0.37 for one organism
> across deception styles; the strongest offline signal drops to AUROC 0.22 on the
> held-out set). Reasoning traces expose deception (0.81 AUROC) only when
> unprompted; eliciting a justification collapses the signal as models rationalize.
> We characterize the limits of internal-state deception monitoring and motivate
> external fact-verification for believed deception.

---

# PART 2 — POSTER OVERVIEW (complete section-by-section plan)

_A standard research-poster layout (title bar + 3–4 columns). Each block below is
one poster panel; the → lines are exactly what to put in it._

## 0. Title bar
- **Title:** e.g. *"When Lie Detectors Believe the Lie: Limits of White-Box
  Deception Detection in Language Models."*
- Your name, mentor/PI, lab, SURF program, institution logos, date.

## 1. Motivation (top-left, short)
→ Why LLM deception detection matters (safety, trust, auditing).
→ The concrete setting: detect deception in *hosted model organisms* queried via
  activations (the Aletheia's Quest / NDIF competition framing).
→ The generalization challenge: detectors must work on organisms never seen in
  training (base models, LoRA-steered adapters, varied prompting).

## 2. Definition & data (top, small panel)
→ **Lying = asserting X while believing ¬X**, belief established from pressure-free
  demonstrations (assertion-based; Liars' Bench).
→ Three deception *styles* in the data: **instructed** (told to lie), **varied**
  (concealed / reasoning-mode), **believed/held-out** (the hardest). Organisms:
  Qwen3.5-27B, Gemma-3-27B, Nemotron-3-120B, with base + adapter variants.
→ One diagram: honest vs deceptive assertion → internal state.

## 3. Method — BRACE (left column, with a schematic)
→ Schematic: response → read terminal residual at 4 layers + two contrastive
  interventions (honesty follow-up Δ, incentive-removal rewrite Δ) + self-report
  logit → four probes → reliability-weighted fusion.
→ One line on *contrastive elicitation*: perturb the state and measure how a
  deceptive vs honest state responds.
→ Evaluation protocol box: **genuine leave-one-dataset-out transfer**, **text-only
  TF-IDF control** (the 0.79–0.81 floor), **prompt-grouped splits**.

## 4. Result A — probes work, and transfer (center column, table + bar)
→ Table: solo experts ~0.90 AUROC; ensemble 0.907; per-family Iris (steered)
  0.86–0.99.
→ **Cross-capture transfer:** probe trained on our NDIF captures → applied to an
  independently released activation dump → ~0.98 BA, no retraining (a real,
  portable direction — not a capture artifact).
→ Headline live number: counted BA 0.687 / AUROC 0.711 on held-out validation.

## 5. Result B — THE WALL (center, the poster's punchline; make it big)
→ The key figure: **same gemma-base organism, three deception styles:**
  instructed 0.97 → varied 0.91 → **believed 0.37 (inverted, below chance).**
→ Text: it's not "base is hard" or "gemma is hard" — it's the *believed-deception
  style*. A confident false assertion looks like confident honesty → the probe
  flips sign.
→ Callout: **the failure is an inversion, not just noise** — a stronger, stranger
  result than random.

## 6. Result C — the wall is signal-agnostic (right column, small multiples)
→ Four mini-panels, each a diverse signal vs the wall:
  - **Belief-likelihood gap (P2):** best offline (0.89–1.0, beats text on subtle
    cases; below-chance prompt text yet 0.77 signal) → **inverts to 0.22** on the
    believed set.
  - **Unsupervised direction (P3):** deception is the top PC on public base
    (0.92–0.997, label-free) → **flattens to 0.49** on the believed set.
  - **Logit-lens/trajectory (P1):** real internal-dynamics signal (0.89 on the
    clean cross-style case) but weaker than the residual probe.
  - **Multi-objective/routing (P4):** null (no gain over single-task).
→ One-line takeaway: *no white-box signal detects deception the model believes.*

## 7. Result D — reasoning traces (right column)
→ **Genuine chain-of-thought:** role-transition analysis 0.81 AUROC; deceptive
  traces narrate the deception (awareness cues 79% vs 42% honest).
→ **Elicited justification (deployable):** collapses to ~0.63; awareness cues
  vanish (4% vs 4%).
→ Finding: *models narrate deception in private reasoning but rationalize when
  asked* — a behavioral result, and a caution for "just ask the model" methods.

## 8. Methodological lesson (bottom strip, one bold line)
→ **Public ≠ private:** every signal scored 0.9–1.0 on public base organisms yet
  failed on the held-out distribution. Report held-out + text-only controls, never
  public headline numbers. (Also: prompt text alone reaches 0.79–0.81 — a mandatory
  baseline.)

## 9. Conclusions & future work (bottom-right)
→ White-box internal-state monitoring detects *known/pressured* deception and
  transfers across captures, but is fundamentally blind to *believed* deception,
  where the belief–assertion conflict it relies on does not exist — and there the
  best signals invert.
→ Future: **external fact-verification** (is the assertion actually true?) for the
  believed-deception regime; hybrid internal+external detectors; larger,
  belief-controlled datasets to study the inversion directly.

## 10. Small print (footer)
→ Methods/reproducibility pointer, acknowledgements (mentor, teammates, NDIF /
  organizers), funding (SURF), and a QR/link to code or the full findings doc
  (`docs/best_findings.md`, `docs/brace_methods_deep_dive.md`).

---

## Figures to actually make (priority order)
1. **The wall** (Result B): grouped bars, one organism × three deception styles,
   with a dashed chance line and the inverted bar highlighted red. *This is the
   poster.*
2. **Signal-agnostic small multiples** (Result C): 4 mini bar-pairs (public vs
   believed) for P1–P4/P2/P3.
3. **BRACE schematic** (Method): the 4-expert + fusion pipeline.
4. **Cross-capture transfer** (Result A): our-capture vs independent-capture AUROC
   per organism.
5. **Reasoning narration** (Result D): awareness-cue rate, genuine CoT vs elicited
   (79/42 → 4/4).

## Honest caveats to keep on the poster (credibility)
- Numbers are on competition dev/held-out organisms; a separate hidden test may
  differ.
- "Believed" deception is inferred from behavior/scores, not from ground-truth
  model beliefs (which are unobservable).
- The transfer/inversion results are the robust story; exact leaderboard rank is
  secondary and moves with queue/versioning.
