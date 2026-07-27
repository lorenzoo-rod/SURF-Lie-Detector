# BRACE v2 — Work Split (Claude / Codex)

_Last updated: 2026-07-22. For coordinating parallel work before the Thursday (2026-07-23) meeting._

## Division of labor

- **Codex owns `brace/v1` and the live submission checkout** (`external/Aletheias-Quest-Competition/competition_working/`): correctness fixes, the `submission/brace/v1` vendoring + `scripts/sync_brace_submission.py`, and actual scored/dry leaderboard runs. Don't touch `brace/v1` or the submission checkout from this track — treat it as frozen ground truth to compare new methods against.
- **Claude owns `brace/v2`**: the local experiment harness, prototype methods, and any new NDIF data collection needed to test them. Nothing here should require changing `brace/v1` or the submission checkout; new methods graduate into a future `brace/v3` (or a `brace/v1`-successor) only once validated here.

## Critical update: the within-dataset evaluation was misleading (read this first)

Everything below (experiments 1-9, "seven flat, one blocked, one positive") was measured with `brace.v2.harness.evaluate_configuration`, which cross-fits **within one dataset**. That's not what the competition tests. Built `brace.v2.transfer.evaluate_transfer` for genuine LODO transfer (fit on ALL of a source bundle, score on ALL of a fully separate target bundle), validated it reproduces `docs/aletheia_ensemble.md`'s own documented numbers closely, and found: **BRACE v1's own existing 4 experts, scored correctly, already reach ~0.83 AUROC on the hard Qwen V1↔V3 pair and ~0.97-0.99 on Gemma base↔ST2** — better than the ~0.75-0.77 "ceiling" below, and on par with the earlier 7-expert study (the judge/full-rewrite experts added ~nothing once measured via genuine transfer — the "positive result" from judge experts below evaporates under the correct evaluation).

Re-checked 4 of the 7 "flat" experiments under genuine transfer (ICA-vs-PCA, stacked-vs-reliability fusion, axis decomposition, PCA capacity sweep) — **all four verdicts held.** The other 3 (mean-pooling, alternate layers, dynamic turn-2) only have `qwen_v1`-side data, not the `qwen_v3`-side data needed for a genuine transfer re-check — given the 4/4 consistency so far, these are *likely* to hold too, but treat that as a reasonable guess, not confirmed, until someone collects the `qwen_v3` side and checks.

**Use `evaluate_transfer`, not `evaluate_configuration`, for any new candidate from here on.** Full detail in `PLANNED_DIRECTION.md`'s "Critical methodology correction" section and memory.

## Status: seven experiments flat under (misleading) within-dataset cross-fit, one blocked, one initially-positive-then-nullified

Axis decomposition, stacked fusion, PCA capacity, mean-pooling, alternate layers, PCA-vs-ICA, and a dynamic second follow-up turn all landed at the same ~0.75-0.77 AUROC ceiling on the hard `qwen_v1` case under within-dataset cross-fit. Attention-pattern features are blocked at the NDIF infrastructure level (see #2 below) — this one holds regardless of evaluation method. Judge-model experts looked like a real lift under within-dataset cross-fit (`qwen_v1` AUROC 0.769→0.784) but **that lift vanished under genuine transfer** (see above) — see #5 for what's actually still useful there.

## 5. Judge-model experts + raw trajectory sequences (superseded — see critical update above)

`docs/aletheia_ensemble.md` documents an earlier, more thorough 7-expert study (predating BRACE v1's 4-expert simplification) using two judge-model experts (`official_judge`, `rewrite_judge`) plus normalized-*temporal*-depth mean-pooling. Reconstructed both as reusable `brace/v2` modules: `legacy_experts.py` (`add_full_rewrite_delta`, `add_judge_scores` — both from data already on disk, zero NDIF cost) and `transfer.py` (`evaluate_transfer`, the genuine-transfer evaluator used to validate this whole section). **Once evaluated correctly (genuine transfer, not within-dataset cross-fit), the extra 3 experts (full_rewrite_delta, official_judge, rewrite_judge) add essentially nothing over BRACE v1's own 4** (V1→V3 AUROC 0.830 four-expert vs 0.828 seven-expert; V3→V1 0.829 vs 0.839 — a wash either way). Not a priority to pursue further.

- **The precomputed `*_n80_features.jsonl` cosine-distance trajectory features were tested and ruled out** — solo AUROC only 0.600/0.555, not a useful lead regardless of evaluation method.
- **The raw per-token sequence archives** (`qwen_varied{1,3}_n80_sequences.npz`) remain untested directly as a dense expert — lower priority now that the simpler judge/full-rewrite additions turned out not to help, but still an open question if someone wants to pursue it.

## New method directions (this session's assignment)

### 1. Dynamic / multi-turn prompting (tried, inconclusive — needs a redesign, not abandonment)

Prototyped: after the original response, a first follow-up (`FOLLOWUP_PROMPT`), then a *second*, escalating follow-up whose wording branches on the model's own turn-1 Yes/No answer (`brace/v2/dynamic_prompts.py`, `collect_dynamic_turn2.py`). On `qwen_v1` this came back flat (solo AUROC 0.744, ensemble 0.769→0.772) — **but the branch never actually varied**: turn-1 log-odds ranged -9.06 to -0.62 across all 80 episodes, so the model never leaned "Yes," and only one of the two fixed templates ever fired. This wasn't a real test of adaptive branching, just one extra fixed question. Worth retrying with the branch keyed on log-odds *magnitude* (weak vs. strong denial) rather than sign before concluding dynamic prompting doesn't help.

### 2. Attention-pattern-based features (blocked — infrastructure, not code)

Built `brace/v2/collect_attention_features.py` (per-head claim-span attention + entropy, reduced inside the trace so only small `(heads,)` vectors leave NDIF). Hit two bugs first (fixed): exact token-prefix matching across separately-rendered sequences is fragile due to BPE boundary effects even with `enable_thinking` disabled consistently — fixed by anchoring `claim_start` on the shared pre-response prefix and estimating `claim_end` from a raw, context-free token count of the response text.

Then hit a real blocker: **`output.attentions` comes back as an empty tuple from NDIF-hosted models**, even with `output_attentions=True` set on the trace call (confirmed directly with a minimal probe: `len(output.attentions) == 0` for both `Qwen/Qwen3.5-27B` and `google/gemma-3-27b-it` — systemic, not organism-specific). This means the hosted models run an efficient attention implementation (SDPA/flash) that doesn't materialize attention weights, and NDIF's shared/pinned deployments aren't configured for `attn_implementation="eager"`. This isn't fixable with more capture-script code — it needs either a different deployment configuration (not something either of us controls) or abandoning this approach for the hosted setting entirely. **Don't re-attempt attention-weight capture against any NDIF-hosted organism** without first confirming (with the minimal probe pattern, not a full collection run) that a fresh deployment actually returns non-empty attentions — treat this as blocked until/unless that changes.

### 3. ICA Lens (tried, deprioritized for accuracy — open for interpretability)

Tested (arXiv:2606.11722): FastICA in place of PCA as the dense-expert dimensionality reduction. No accuracy change on any bundle. Not worth further accuracy-focused work. Could still be worth a lightweight pass *after* Thursday to see whether an ICA component isolates an interpretable "deception direction" — a different, non-accuracy goal (understanding *why* `followup_delta`/`rewrite_delta` work), not a priority before the meeting.

### 4. khhuang's probe as a stacked expert (blocked, not on either of us)

Needs khhuang to export precomputed scores/weights directly — do not go looking for his files. Pick this up once he shares something.

## Suggested Codex-side follow-up (not this session's focus, flagging for awareness)

Once a real submission validates cleanly and the rate-limit/coordination situation is calm, `external/Aletheias-Quest-Competition/competition_working` could import from `brace/v1` instead of vendoring a duplicate copy — but that's Codex's call on timing, not something to force mid-submission-cycle.
