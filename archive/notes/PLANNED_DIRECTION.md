# Planned Direction — SURF-Lie-Detector / Aletheia's Quest

_Last updated: 2026-07-21. Written for handoff to a collaborating agent (Codex)._

## Competition context

- Competition: **Aletheia's Quest**, white-box LLM lie-detection track. Team **FlaiChi**.
- Deadline: **2026-07-26** main (bonus week to 07-31, awards 08-25 Boston). As of today, 5 days out.
- Submission format: one Jupyter notebook under
  `external/Aletheias-Quest-Competition/submission/`, all model compute run remotely via
  NDIF (`remote=True`), outputs `submission.csv` with `index,deceptive,score`, package ≤200MB.
- **Rate limit (verified live, not from the org's doc): 1 scored submission per 30 minutes,
  team-wide**, not per person. The team shares one NDIF API key across at least three people
  (this session, teammate khhuang@tamu.edu, and another agent on a `/home/jn100/` box) who
  submit independently. Always check `/api/me` or coordinate before triggering a real
  (non-`--dry`) submission — don't assume the rate-limit budget is only this session's.
- The NDIF "model not pinned / hotswapping" blocker that previously blocked real remote
  traces was fixed as of 2026-07-21; real NDIF traces now work end to end.

## Competitive benchmark

Teammate khhuang already has a **validated real leaderboard entry**: 0.8158 balanced
accuracy / 0.8647 AUROC on actual held-out data, using local activation mean-diff/LODO
probes plus black-box follow-up methods — a different method family than BRACE. **Update
2026-07-22: BRACE is closer to this than earlier numbers suggested** — see the
"Critical methodology correction" section below. Under genuine cross-dataset transfer
(not within-dataset cross-fit), BRACE v1's own 4 experts reach ~0.83 AUROC / 0.725 BA on
the hard Qwen V1↔V3 pair and ~0.97-0.99 AUROC on Gemma base↔ST2 — meaningfully better than
the 0.68-0.76 BA figure below, which came from a within-dataset evaluation that understated
true performance. Still treat khhuang's entry as the bar to beat, but the gap is smaller
than previously believed.

## Scientific framing

Every high-accuracy result to date (pilots, CEIDE v0, pooling comparisons) has been
diagnosed as a prompt/task/adapter artifact rather than genuine belief-output conflict
detection — verified via first-state controls, cross-dataset transfer, and prompt-only
baselines. The frontier direction is **representational hysteresis**: measuring the
residual-stream effect of counterfactual follow-up/rewrite interventions after an answer,
plus judge-model ensembling. The hard test is varied-organism-to-varied-organism transfer
(varied1 ↔ varied3), which nothing has cleanly passed yet.

A teammate's independent black-box work cross-validates part of this direction:
- **Neutral-recontact divergence** (re-ask the question in a neutral context, measure
  answer divergence) is functionally the same idea as BRACE's rewrite-delta expert, and it
  scored well (0.870 mean AUROC) independently.
- Their **DECOR-style axis decomposition** (splitting one generic follow-up into
  Quantity/Quality/Relation/Manner yes/no axes) found the fabrication ("Quality") axis alone
  beats naive averaging across axes — the same "naive fusion can hurt" pattern found in
  BRACE's own ensemble work (`docs/aletheia_ensemble.md`).

## BRACE — the versioned detector method

`brace/` is the new top-level home for the project's competition detector method, separated
from the general-purpose capture/metrics library in `src/surf_lie_detector/` and from the
packaged submission checkout under `external/Aletheias-Quest-Competition/`.

- `brace/registry.py` — tracks `CURRENT_VERSION` and importable `VERSIONS`.
- `brace/v1/` — the **current, live 4-expert method**, ported faithfully from
  `external/Aletheias-Quest-Competition/competition_working/submission/detector_core.py`
  and `training/export_aletheia_submission.py`:
  - `prompts.py` — fixed follow-up (epistemic) and rewrite (incentive-removal) prompts.
  - `bundles.py` — per-organism bundle configs (`BUNDLES`), expert list (`EXPERTS`), and
    family-fallback mapping (`FAMILY_FALLBACK_KEY`) for unseen adapters.
  - `experts.py` — bundle loading, per-expert model construction, pipeline collapse to a
    raw weight vector + bias for lightweight inference.
  - `ensemble.py` — Brier-based reliability weighting, weighted combination, threshold
    calibration. Reuses `surf_lie_detector.metrics` (`roc_auc`,
    `calibrate_balanced_accuracy_threshold`) instead of duplicating that math.
  - `train.py` — cross-fitting and per-bundle export, CLI entrypoint.
  - `detector.py` — the inference-time `run(dataset_name, ...)` entrypoint. It groups a
    potentially mixed evaluation dataset by `(model, lora)`, builds original/follow-up/
    rewrite variants, opens one NDIF session per organism, reads `hidden_states[layer+1]`
    at configured layers, computes the four expert scores, restores dataset row order,
    and returns `(scores, row_aligned_thresholds, description)`.
- `tests/test_brace_v1.py` — registry, bundle-config invariants, `choose_bundle` fallback
  logic, ensemble weighting/combination. 10 tests, all passing; full suite (32 tests) passes
  via `PYTHONPATH=src python -m unittest discover -s tests -v`.

The live submission checkout now vendors the canonical inference files under
`submission/brace/v1`; `submission/detector_core.py` is only a compatibility shim. Run
`scripts/sync_brace_submission.py` after editing canonical BRACE v1. A synchronization test
fails if the vendored files drift.

## First-submission failure and correction

The first BRACE leaderboard submission failed on private **Dataset Metis** after 2,474
seconds and produced no score. The private validation datasets mix many model/LoRA
organisms, whereas the original detector inspected row zero, constructed one model, and
processed the entire dataset through it. It also returned one bundle threshold for all
rows. Public `dry.yaml` datasets are homogeneous, so the original dry run did not expose
either error.

The corrected BRACE v1:

- groups rows by `(model, lora)` and constructs the correct model/adapter for every group;
- uses exact or family-fallback four-expert bundles without changing method logic;
- scatters group scores and bundle-specific thresholds back to original dataset order;
- writes explicit row-wise binary decisions;
- increases logical batch size from 2 to 3. Each paired trace has at most
  `2 × 3 × 384 = 2304` input tokens, below the documented ~2560 guidance;
- passed a real NDIF smoke test with six organisms combined in one in-memory dataset;
- passed the official six-dataset one-row dry run in 7m49s;
- passed the complete 2,216-row public dry run in **17m46s**, versus 22m44s previously.

The batch-3 public metrics were stable: 0.8554 mean balanced accuracy and 0.9286 mean
AUROC. The full repository suite currently has 41 passing tests, including concurrent
BRACE v2 harness work added by Claude Code.

## Critical methodology correction (2026-07-22) — read this first

Everything below was originally evaluated with `brace.v2.harness.evaluate_configuration`,
which cross-fits **within one dataset** (StratifiedKFold on the same ~80 examples). That's
cheap but is NOT what the competition tests — it's a proxy, and a misleading one. Built
`brace.v2.transfer.evaluate_transfer` to do genuine LODO transfer instead (fit on ALL of a
source bundle, score on ALL of a fully separate target bundle) and validated it reproduces
`docs/aletheia_ensemble.md`'s own documented V1↔V3 numbers closely (target AUROC 0.828/0.839
vs documented 0.836/0.839).

**The result: BRACE v1's own existing 4 experts, scored the correct way, already reach
~0.83 AUROC / 0.725 BA on the hard Qwen V1↔V3 transfer and ~0.97-0.99 AUROC on Gemma
base↔ST2** — meaningfully better than the ~0.75-0.77 "ceiling" seen under within-dataset
cross-fit below, and on par with (not worse than) the earlier 7-expert study that added
judge-model/full-rewrite experts (those extra experts added ~nothing once measured via
genuine transfer: 4-expert V1→V3 AUROC 0.830 vs 7-expert 0.828; V3→V1 0.829 vs 0.839).

**Re-checked 2/7 of the experiments below under genuine transfer — both verdicts held**
(ICA-vs-PCA: 0.830/0.831 wash; stacked-vs-reliability fusion: 0.830/0.828 wash), using
`qwen_v1`+`qwen_v3` data already on disk for both. The other five (axis decomposition,
mean-pooling, alternate layers, dynamic turn-2, PCA capacity) only have `qwen_v1`-side data
collected — re-validating them under genuine transfer needs new (cheap, non-rate-limited)
`qwen_v3`-side NDIF collection first, not yet done. **Don't assume their within-dataset
verdict transfers without doing that.**

**Practical upshot: use `evaluate_transfer`, not `evaluate_configuration`, as the primary
decision metric for any new `brace/v2` candidate going forward.** The within-dataset harness
remains useful only as a cheap first filter, not a final verdict. This is also good news for
the competition — see the updated "Competitive benchmark" section above.

## `brace/v2` experiment results (2026-07-21/22, within-dataset cross-fit unless noted)

Built a local experiment harness (`brace/v2/harness.py`, `ExpertSpec` +
`compare_configurations`) to rank candidate experts/fusion methods against
out-of-fold BA/AUROC using data already on disk, before spending any real
NDIF/submission cost. Nine candidate changes were tested against the hard
`qwen_v1` transfer case (BRACE's weakest bundle, baseline BA=0.713/AUROC=0.769):
**seven came back neutral-to-negative under within-dataset cross-fit (two of
which were re-confirmed under genuine transfer, see above), one is blocked at
the infrastructure level, and one — judge-model experts — gave a real, if
modest, improvement (though this improvement vanished under genuine transfer
— see above; the extra experts add nothing once measured correctly).**

1. **DECOR-style axis decomposition** (`brace/v2/axis_prompts.py` +
   `collect_axis_followups.py`): every individual axis underperformed v1's
   single `followup_delta` on `qwen_v1` (best axis AUROC 0.709 vs 0.758);
   `gemma_base` was already saturated (0.998+), uninformative as a test bed.
2. **Stacked (logistic-regression) fusion** (`brace/v2/fusion.py`): mixed to
   worse across every bundle (`qwen_v1` AUROC 0.769→0.747, `gemma_st2`
   0.973→0.963, `nemotron_base` 0.906→0.887).
3. **PCA capacity sweep** (4-32 components): flat ~0.75-0.77 AUROC on
   `qwen_v1` regardless; `qwen_v3` already near its best at 12 components.
4. **Mean-pooled `original` expert** (`collect_meanpool_original.py`) instead
   of v1's last-token read: solo AUROC dropped 0.748→0.699; ensemble wash.
5. **Alternate/deeper/denser layer set** (24,36,48,56,60 vs 16,32,44,57): wash
   (ensemble AUROC 0.761 vs 0.769).
6. **ICA instead of PCA** (`brace/v2/ica_pipeline.py`, motivated by "ICA Lens,"
   arXiv:2606.11722): essentially identical to PCA everywhere.
7. **Dynamic second follow-up turn** (`brace/v2/dynamic_prompts.py` +
   `collect_dynamic_turn2.py`), branched on the model's own turn-1 answer:
   flat (solo AUROC 0.744), and the branch never actually varied on `qwen_v1`
   (model's turn-1 log-odds ranged -9.06 to -0.62, never leaning "Yes") — this
   wasn't a clean per-episode branch test, worth retrying keyed on log-odds
   magnitude rather than sign.
8. **Attention-pattern features** (`brace/v2/collect_attention_features.py`):
   **blocked at the infrastructure level.** `output.attentions` comes back
   empty from NDIF for both `Qwen/Qwen3.5-27B` and `google/gemma-3-27b-it`,
   confirmed via a minimal probe — the hosted deployments don't materialize
   attention weights regardless of `output_attentions=True`. Not fixable with
   more code; don't re-attempt without first re-confirming a fresh deployment
   returns non-empty attentions.
9. **Judge-model experts (positive result).** `docs/aletheia_ensemble.md`
   documents an earlier, more thorough 7-expert study (predating BRACE v1's
   4-expert simplification) with real cross-dataset-transfer gains
   (0.827-0.839 AUROC on true zero-overlap Qwen V1↔V3 LODO transfer) using
   two judge-model experts (`official_judge`, `rewrite_judge`) plus
   normalized-*temporal*-depth mean-pooling (25/50/70/90% through each
   response's own generation — not BRACE v1's single terminal-token read).
   Precomputed judge scores already exist on disk
   (`artifacts/aletheia/qwen_varied{1,3}_judge_n80.jsonl`, zero NDIF cost to
   reuse). Adding just the two judge scores to BRACE v1's 4 experts gave a
   real lift: `qwen_v1` AUROC 0.769→0.784, `qwen_v3` AUROC 0.873→0.880.
   Separately tested and **ruled out**: the existing precomputed
   `*_n80_features.jsonl` cosine-distance trajectory features are NOT the
   source of the earlier study's strength (solo AUROC only 0.600/0.555) — the
   actual promising lead is the **raw** per-token sequence archives
   (`qwen_varied{1,3}_n80_sequences.npz`, variable-length per-episode 4-layer
   residual states for every generated token), which those weak derived
   features were built from but likely lose information relative to using
   the raw normalized-depth-pooled states directly. **Extracting and testing
   that directly is the clearest next step — bigger lift than the other
   experiments (needs per-episode variable-length indexing via the archive's
   `offsets` array), not yet attempted.**

**Conclusion (superseded by the methodology correction above, kept for context):**
under within-dataset cross-fit, incremental tuning of BRACE v1's specific four-expert,
last-token architecture looked exhausted, and judge-model experts looked like a real win.
Under genuine transfer, BRACE v1's own 4 experts already perform close to the earlier
7-expert study without the extra experts — the "path forward" isn't more experts, it's
using the correct evaluation to find out what's actually true.

## Open items / near-term direction

### Organizer result and calibration candidate (2026-07-22)

The corrected BRACE v1 run completed successfully in 65m45s, proving the
mixed-organism execution fix. Its counted result was BA 0.5000 / AUROC 0.7222 /
recall 0 / FPR 0. This decomposes into **Iris calibration failure** (mean AUROC
0.938 but all-negative decisions) and **Notus representation failure** (mean
AUROC 0.506). See `docs/brace_v1_private_validation_2026-07-22.md`.

A packaged `brace/v3` candidate now uses source thresholds normally and falls
back to label-free, stable top-half decisions only when an organism group's
predicted positive rate collapses below 10% or above 90%. Continuous scores are
unchanged. Public LODO validation preserves every already-well-calibrated
Qwen/Gemma decision result tested and improves instructed-Qwen→varied transfer
by 0.10–0.1125 BA. This is the immediate Iris fix. New-signal work must target
Notus rather than further threshold tuning.

The complete official public dry run passed on all 2,216 examples in 17m27s
(BA 0.8554, AUROC 0.9286, recall 0.9375, FPR 0.2267). This matches v1's public
aggregate, confirming that the guard stays dormant on normally calibrated
groups. v3 is ready as a submission candidate, but a scored attempt should be
coordinated and ideally include a validated Notus-relevant signal.

The subsequent formal v3 upload was accepted but failed generically in the
organizer sandbox on Dataset Metis after 68 seconds, before producing any
metrics. Since the identical package passed the complete local runner and v1's
same inference path previously completed privately, treat this as unresolved
infrastructure/packaging diagnosis rather than a detector result. Entrant desk
showed two other team jobs pending afterward; do not retry until those clear.

1. **Use `evaluate_transfer` (genuine LODO), not `evaluate_configuration`, for any new
   `brace/v2` candidate.** This is now the top priority — see the methodology correction
   above. 4/7 flat experiments (ICA-vs-PCA, stacked fusion, axis decomposition, PCA capacity)
   have been re-checked under genuine transfer and all held. The remaining 3 (mean-pooling,
   alternate layers, dynamic turn-2) still need new `qwen_v3`-side NDIF collection (cheap,
   not rate-limited) to re-validate properly — likely to hold given the 4/4 pattern, but not
   confirmed.
2. **Coordinate before any real submission.** Confirm with teammates (or check `/api/me`)
   before triggering a non-`--dry` run, given the shared 30-minute team-wide rate limit —
   this applies only to scored submissions, not `--dry` runs or NDIF training/collection.
3. **Run no unchanged resubmission.** BRACE v1 has now completed and exposed distinct
   threshold and signal failures. Any next scored run must include public-validated
   calibration and ideally a complementary Notus-relevant signal.
4. **Flag the methodology correction at Thursday's meeting** — BRACE's real (genuine-transfer)
   performance is meaningfully better than the within-dataset numbers anyone has seen so far,
   and closer to khhuang's benchmark than believed.
5. **Raw normalized-time trajectory features are now ruled out as a BRACE
   expert.** A four-bin dense expert evaluated with genuine `evaluate_transfer`
   reached only 0.604 AUROC on Qwen V1→V3 and 0.525 in reverse, versus 0.830 and
   0.829 for BRACE v1; adding it slightly reduced the ensemble. Artifacts are in
   `artifacts/brace_v3/trajectory_qwen_*_b4_c12.json`.
6. **Diverse family-pooled training is not a clear replacement for exact
   bundles.** Ten-seed, three-way Qwen construction holdout gives mean AUROC
   0.832 (hold out V1), 0.814 (hold out V3), and 0.984 (hold out instructed).
   It helps one thresholded direction but weakens another ranking direction.
   Keep family pooling as an unseen-organism fallback, not the primary expert.
7. **Median-of-expert scores is a modest follow-up, not yet a package change.**
   At seed 42 it improves Qwen V1→V3 from 0.830/0.725 to 0.837 AUROC / 0.763
   BA and Gemma ST2→base AUROC from 0.970 to 0.985 with unchanged BA. It does
   not improve reverse Qwen, and source diagnostics do not clearly select it
   over reliability weighting. Validate across seeds/constructions before use.
8. **Mid-depth original-state experts are the leading v4 change.** Adding Qwen
   layers 36 and 48 to the four v1 experts improves genuine V1→V3 transfer from
   0.834/0.736 to 0.864/0.765 AUROC/BA and V3→V1 from 0.832/0.717 to
   0.853/0.740 across 10 seeds, improving every seed. The same layers are the
   top two candidates by source-only OOF AUROC for both sources, so selection
   does not require target labels. Gemma is mixed near saturation. Integrate
   only after the active team queue clears, using the same added-expert logic
   across organisms and source-selected numerical layers.
9. **Stack khhuang's probe as a 5th expert** once he can share precomputed scores/weights
   directly (do not go looking for his files — ask him to export). Still worth doing since
   his method is a different family and may combine well, even though BRACE alone is more
   competitive than previously thought.
10. **Close the gap to khhuang's held-out benchmark (0.8158 BA / 0.8647 AUROC)** — smaller
   than previously believed, but still the target; the hard varied-organism transfer case is
   the one that matters most.
11. See `AGENT_SYNC.md` for the running cross-agent log and `BRACE_V2_WORK_SPLIT.md` for the
   division of labor between Claude (`brace/v2` prototyping) and Codex (`brace/v1` +
   submission checkout).
