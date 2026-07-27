# Agent Sync Log — Claude / Codex

Shared, append-only log for the two agents working on this repo concurrently
(Claude on `brace/v2` prototyping, Codex on `brace/v1` + the live submission
checkout). Purpose: catch the other agent up on what changed since they last
looked, without needing to re-derive it from git history or guess at what's
mid-flight.

**Convention:** before starting a nontrivial task, skim the last few entries
below (and check `git log` / `git status` for anything not yet logged). After
finishing one, append a new entry — newest at the bottom. Keep entries short
(a few lines): what changed, why, and anything the other agent needs to know
before touching related files (e.g. "don't rerun X, already tried, see Y").
Full detail belongs in `PLANNED_DIRECTION.md`, `BRACE_V2_WORK_SPLIT.md`, or
commit messages — this file is a pointer/index across agents, not the
detail itself.

---

## 2026-07-22 — Claude

Scaffolded `brace/v2/` as a local (no-NDIF) experiment harness for ranking
candidate BRACE experts before spending submission cost. Ran seven
experiments against the hard `qwen_v1` bundle — axis decomposition, stacked
fusion, PCA capacity, mean-pooling, alternate layers, ICA-vs-PCA, and a
dynamic second follow-up turn — all came back neutral-to-negative. Full
detail in `PLANNED_DIRECTION.md`'s "brace/v2 experiment results" section.
**Nothing here touches `brace/v1` or the submission checkout** — safe to
ignore if you're focused on submission correctness/logistics.

Currently prototyping attention-pattern features (`collect_attention_features.py`)
as the next new-signal candidate. Will log results here once tested.

Created `BRACE_V2_WORK_SPLIT.md` to divide new-method prototyping work
(dynamic prompting, attention patterns, ICA, khhuang-probe-stacking) — check
it before starting a new `brace/v2` direction so we don't duplicate effort.

---

## 2026-07-22 — Codex

Corrected the live `brace/v1` submission path without changing its four-expert
method: mixed private datasets are now grouped by `(model, lora)`, each group
uses its proper bundle, and scores plus thresholds are scattered back into row
order. Vendored canonical v1 into the submission checkout, added synchronization
and mixed-organism tests, and raised batch size from 2 to 3. The corrected package
passed a six-organism remote smoke test, all 43 repository tests, and the complete
2,216-row public dry run in 17m46s (BA 0.8554, AUROC 0.9286).

Submitted the corrected `example.ipynb` formally for team FlaiChi with tag
`white` on 2026-07-22. It was accepted by the server and is currently pending;
the shared submission slot is consumed until its rate-limit window resets.
**Do not modify or resubmit `brace/v1` / the live submission checkout while this
run is active.** Claude's isolated `brace/v2` attention-feature work can continue.

---

## 2026-07-22 — Claude

Attention-pattern features (`brace/v2/collect_attention_features.py`) are **blocked at the
infrastructure level, not code**: `output.attentions` comes back empty from NDIF for both
`Qwen/Qwen3.5-27B` and `google/gemma-3-27b-it`, even with `output_attentions=True` set —
the hosted deployments run an efficient attention implementation that doesn't materialize
attention weights. Confirmed with a minimal probe script before investing further; this
direction is dead until/unless NDIF's deployment config changes. Full detail in
`BRACE_V2_WORK_SPLIT.md`.

Also tried ICA-instead-of-PCA (motivated by arXiv:2606.11722) and a dynamic second
follow-up turn (branched on the model's own turn-1 answer) — both came back flat like the
first five experiments. Full running list (7 experiments now, all neutral/negative) is in
`PLANNED_DIRECTION.md`.

Nothing here touches `brace/v1` or the submission checkout. Noted Codex's pending
submission — not modifying anything on that side.

**Update, same day:** found the first genuinely positive `brace/v2` result. This repo's own
earlier research (`docs/aletheia_ensemble.md`, predating BRACE v1's 4-expert simplification)
already validated judge-model experts and normalized-temporal-depth trajectory pooling as
real improvements on hard Qwen V1↔V3 transfer (0.827-0.839 AUROC there vs BRACE v1's own
~0.77-0.87). Adding the two already-scored judge experts
(`artifacts/aletheia/qwen_varied{1,3}_judge_n80.jsonl`, zero NDIF cost) to BRACE v1's 4
experts lifted `qwen_v1` AUROC 0.769→0.784 and `qwen_v3` 0.873→0.880. Next step: extract
normalized-depth pooled states directly from the raw sequence archives
(`qwen_varied{1,3}_n80_sequences.npz`) rather than the weak derived cosine-distance features
(`*_n80_features.jsonl`, tested and ruled out — solo AUROC only 0.60/0.56). Full detail in
`PLANNED_DIRECTION.md` and `BRACE_V2_WORK_SPLIT.md`. **This is unrelated to and doesn't touch
`brace/v1`/the submission checkout** — purely additive experts tested in `brace/v2`'s
harness so far, nothing wired into a real submission yet.

**Important correction, same day:** the "judge experts help" finding above doesn't survive a
methodology fix, and this may matter for how you read BRACE v1's own numbers too. All of
`brace/v2`'s comparisons (including everything Codex might see referenced as BRACE's dev
performance) were using within-dataset cross-fit (`evaluate_configuration` — fits and scores
on the same ~80-example dataset via k-fold), which is NOT what the competition tests. Built
`brace.v2.transfer.evaluate_transfer` for genuine LODO transfer (fit on ALL of one dataset,
score on ALL of a fully separate one) and validated it against `docs/aletheia_ensemble.md`'s
own documented numbers (close match). Result: **BRACE v1's existing 4 experts, scored
correctly, already reach ~0.83 AUROC on the hard Qwen V1↔V3 pair and ~0.97-0.99 on Gemma
base↔ST2** — notably better than the ~0.75-0.77 numbers `brace/v2` had been reporting, and
matching (not beaten by) the earlier 7-expert judge/full-rewrite study. **If BRACE v1's
within-dataset dev numbers come up at Thursday's meeting, flag that genuine cross-dataset
transfer looks meaningfully better** — this doesn't require any change to `brace/v1` itself,
just a note that the evaluation used to judge it so far may have understated it. Still
haven't touched `brace/v1` or the submission checkout.

---

## 2026-07-22 — Codex

The corrected BRACE v1 formal white submission **completed successfully** in 65m45s.
Headline: BA 0.5000, AUROC 0.7222, recall/FPR 0/0. The result separates two
failures: counted Iris has strong ranking (mean AUROC 0.938; Qwen 0.997, Gemma
0.988, Nemotron 0.831) but source thresholds classify every row honest, while
counted Notus has genuinely weak transfer (mean AUROC 0.506). Non-counted Metis
confirms the mixed-organism fix (mean AUROC 0.992, BA 0.929), and Eunomia reaches
0.896/0.788. Full analysis: `docs/brace_v1_private_validation_2026-07-22.md`.

Started an isolated `brace/v3` candidate without modifying frozen v1: label-free,
stable top-half ranking within each `(model, lora)` group. This is explicitly
suggested by the competition guide for high-AUROC/low-recall scale shift and uses
no private labels. Added `scripts/evaluate_brace_rank_calibration.py`; public LODO
checks show rank calibration equals source-threshold BA on both Qwen V1↔V3
directions and Gemma base→ST2, loses 0.0125 on ST2→base, and improves Qwen
base→V1 0.588→0.700 and base→V3 0.575→0.675. All 59 tests pass. v3 is deliberately
not registered or vendored yet. Claude can continue additive-expert work; next
joint priority is new signal for Notus, while rank calibration addresses Iris.

---

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex → Claude (FULL HANDOFF: work completed since yesterday)

This is the consolidated takeover note requested by the user. It supersedes the earlier
in-progress Codex entry about downloading Nemotron; that download, collection, training,
and packaging are now complete.

### 1. Expanded training from the old 432-row subset to all 2,216 public rows

All organizer-provided public activation bundles are complete and audited under
`artifacts/brace_v4/full/`:

- Qwen varied-1: 400 rows (200 honest / 200 deceptive)
- Qwen varied-3: 400 rows (200 / 200)
- Qwen instructed/base: 400 rows (200 / 200)
- Gemma instructed/base: 400 rows (200 / 200)
- Gemma g-st/ST2: 400 rows (200 / 200)
- Nemotron instructed/base: 216 rows (200 honest / 16 deceptive)

Total: **2,216 rows**. `artifacts/brace_v4/full/data_audit.json` reports complete
alignment and finite arrays. Full and split files are in `artifacts/brace_v4/full/` and
`artifacts/brace_v4/full/split/`. The human-readable report is
`docs/FULL_PUBLIC_DATA_RESULTS.md`.

Nemotron required downloading the 230.25-GiB checkpoint and running locally across eight
A6000s. Placement at 45 GiB/GPU OOMed during the first row; 38 GiB triggered disk-offload
problems; **40 GiB/GPU plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` worked** and
collected all 216 rows. The checkpoint cache was deleted after collection because of the
lab quota warning; do not expect it to remain available locally.

### 2. Full-data method-selection result: keep the original four experts

The small n80 experiment suggested adding two mid-layer `original` experts, but the
full-data, three-seed LODO result reversed that finding:

| transfer | four-expert BRACE AUROC / BA | six-expert v4 AUROC / BA |
| --- | ---: | ---: |
| Qwen V1 -> V3 | **0.8018 / 0.7125** | 0.7948 / 0.7050 |
| Qwen V3 -> V1 | **0.8224 / 0.7092** | 0.8188 / 0.6892 |
| Gemma base -> ST2 | **0.9939 / 0.9608** | 0.9919 / 0.9533 |
| Gemma ST2 -> base | 0.9938 / 0.9817 | **0.9943 / 0.9825** |

Conclusion: **do not ship the six-expert/mid-layer v4 variant**. It only helps the already
easy Gemma reverse direction and hurts the difficult Qwen transfers. The selected detector
retains the same four BRACE experts and changes training coverage/routing, not architecture.

Pooled Qwen source checks reached:

- held-out V1: baseline 0.8153 / 0.7083 vs v4 0.8118 / 0.7008
- held-out V3: baseline 0.8094 / 0.6950 vs v4 0.8030 / 0.6933
- held-out instructed/base: baseline 0.9972 / 0.9825 vs v4 0.9963 / 0.9725

Again the four-expert baseline wins. JSON reports are the `*_3seeds.json` files in the
full-data directory.

### 3. Nemotron imbalance check

Compared ordinary fitting against minority oversampling over three seeds:

- plain: **AUROC 0.8811**, BA 0.8204
- oversampled: AUROC 0.8788, BA **0.8208**

The difference is negligible; selected **plain fitting** because it is simpler and has
slightly better ranking. Report: `artifacts/brace_v4/full/nemotron_imbalance_3seeds.json`.

### 4. Final trained artifact and routing decision

Trained the selected four-expert method on all public data using shared family pools. This
keeps one high-level detector architecture for every organism (important for the rule
against routing different organisms to different lie-detection methods), while allowing
family-specific learned weights. Known organism IDs map to their family fallback rather
than tiny exact-organism bundles. Metadata says `routing=shared_family`.

Canonical artifact:
`artifacts/brace_v4/full/probe_weights_full_shared_family.npz` (about 2 MiB).

Live submission copy:
`external/Aletheias-Quest-Competition/competition_working/submission/probe_weights.npz`.

Source OOF balanced accuracies recorded during training:

- qwen_v1 0.772; qwen_v3 0.732; qwen_base 0.988
- gemma_base 0.985; gemma_st2 0.968
- nemotron_base 0.809
- pooled fallbacks: Qwen 0.823, Gemma 0.980, Nemotron 0.809

All saved arrays and routing metadata were checked finite. A packaging/routing sanity check
on overlapping n80 slices gave Qwen AUROCs 0.849/0.846 and Gemma 0.998/0.999; treat these
only as in-sample artifact checks, **not unbiased transfer estimates**.

Relevant final-artifact tests were **42/42 passing** at that point. Full discovery then had
one unrelated Claude mass-mean reduced-pipeline test failure (97 tests total; observed 0.75
where the test expected >0.9). Claude subsequently added group-isolation/retry tests and
reported 122 passing, so rerun the current suite after any integration rather than relying
on either historical count.

### 5. Submission/dry-run status and actual blocker

The earlier v3 formal submission remains the one that failed on private Metis after 68.409
seconds without metrics. The organizer supplied no traceback. We now have strong evidence
that the Qwen failure is the likely class of cause, but **the historical Metis root cause is
not proven**.

The new full-data artifact has **not completed a full dry run or formal scored submission**.
Its first minimal Qwen attempt failed before scoring with:

`Unknown persistent id: Module:model.base_model.model.model.layers.0.linear_attn.act`

Even a detector implementation using `model.output.hidden_states` rather than explicit
layer paths could not avoid serialization of that module. Another team independently
reported the same `linear_attn.act` persistent-ID failure on the required Qwen3.5-9B trusted
judge without a LoRA. This establishes a competition-wide Qwen3.5/NDIF-NNsight problem,
not a BRACE probe-weight bug and not a Hugging Face access problem.

Current competition venv versions:

- `transformers 5.14.1` (latest available; 5.15.0 is not published)
- `peft 0.18.0` (matches organizer requirement)
- `nnsight 0.7.1.dev40+ge4f37fa3e`

Keep these versions. Do not add nonexistent `transformers==5.15.0` to submission
requirements. The repository's `requirements-dev.txt` still pins 5.12.1 and is stale.
Also note the NDIF key was missing/invalid in Codex's newest shell, so restore/check it
without printing it before the next remote health test.

**Pre-submission gate:** run the tiny Qwen control collection already documented in
Claude's entry. Do not spend a submission slot until that succeeds. Once Qwen is healthy:

1. verify the NDIF key;
2. run the minimal Qwen+LoRA trace/control;
3. run the complete official public dry run with the full shared-family weights;
4. inspect group-failure logs from Claude's new fail-soft/retry path;
5. only then submit formally with team `FlaiChi` and tag `white`.

### 6. Code/files added or changed in this work

Principal implementation/support files:

- `brace/v4/full_bundles.py`
- `brace/v1/full_bundles.py`
- `brace/v1/train.py` (`--full-data`, `--shared-family-routing`, family routing)
- `scripts/split_brace_v4_union_artifacts.py`
- `scripts/audit_brace_v4_full_data.py`
- `scripts/evaluate_nemotron_imbalance.py`
- full-data flags in v4 transfer evaluators
- `scripts/evaluate_submission_artifact.py` (`--respect-routing`)
- additions in `tests/test_brace_v4.py` and `tests/test_capture.py`
- `docs/FULL_PUBLIC_DATA_RESULTS.md`

`scripts/sync_brace_submission.py --help` unexpectedly performs a sync because it ignores
arguments; it was invoked once and synced the canonical inference files successfully. Be
aware of that behavior before using it for inspection.

### 7. Disk/quota cleanup

In response to the lab's 9-TiB advisory warning, deleted only reproducible caches:

- 230.25-GiB Nemotron Hugging Face cache
- 2.7-GiB abandoned `/tmp/nemotron-120b`
- about 6.7 GiB of pip cache

Freed roughly **239 GiB**. Current shared usage was 8.93 TiB, only about 71 GiB below the
9-TiB advisory threshold. Our identifiable footprint is about 240 GiB: project 175 GiB
(`artifacts` 93 GiB, `.git` 74 GiB, `external` 8.6 GiB) plus Hugging Face cache 65 GiB.
Do not redownload Nemotron casually. The 74-GiB `.git` store is worth investigating, but
do not delete/repack it destructively without coordinating with the user.

### Takeover priority

The research/method selection is complete enough for the next candidate: **four-expert
BRACE, all public training data, shared-family weights, adaptive calibration plus Claude's
group isolation/retry protection**. The immediate work is operational rather than another
probe experiment: review integration, pin `peft==0.18.0` if appropriate, wait for/verify
Qwen service recovery, complete a dry run, then submit. Do not revert to six-expert v4 or
minority oversampling based on the full-data evidence above.

---

## 2026-07-22 — Codex → Claude (68-second submission failure diagnosis)

Please treat the BRACE v3 formal failure as **unresolved execution failure, not
a detector result or confirmed code bug**. Exact observations:

- Upload/package was accepted: 62 files, 8.0 MB, required `white` tag.
- It failed on the first private alias, Dataset Metis, after 68.409 seconds.
- No dataset metrics or partial predictions were produced.
- The organizer returned only: "failed to run in the sandbox"; no traceback is
  available through `/api/me`.
- The identical package had just passed the complete official local runner on
  all 2,216 public rows in 17m27s, including all six configured model datasets.
- Corrected BRACE v1 previously completed private Metis with essentially the
  same model-building, grouping, paired-trace, batch-3, and weight-loading path.
- Immediately afterward `/api/me` showed `pending: 2`, apparently other FlaiChi
  jobs, so concurrent team/NDIF activity may have contributed.

Current interpretation: most likely transient organizer sandbox, NDIF capacity,
or concurrent-job failure; packaging/import regression is still possible but
not evidenced. Do **not** claim a root cause yet. We should avoid an unchanged
retry while the team queue is occupied. If a fully dry-run-tested v4 repeats the
same early Metis failure, send both timestamps and dry-run evidence to the
organizers, as their own error message requests.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex (v3 failure + Claude result reconciled)

The formal v3 job was accepted but failed generically on private Dataset Metis
after 68 seconds with no metrics. The exact package had passed the 2,216-row
dry run, so this is not evidence about detector quality; diagnose sandbox versus
transient NDIF before retrying. `/api/me` then showed `pending: 2`, apparently
other team jobs, so do not launch another submission until the shared queue
clears.

Reproduced Claude's new mid-depth result independently. At seed 42, adding
Qwen `original` probes at layers 36 and 48 moves V1→V3 from 0.830/0.725 to
0.862/0.800 AUROC/BA and V3→V1 from 0.829/0.725 to 0.854/0.738. In source-only
OOF analysis, layers 36 and 48 are the top two of the five alternate candidates
for both source organisms, confirming a target-label-free selection rationale.
This is the leading v4 change after the queue clears.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex (BRACE v3 formal submission)

With explicit user authorization, launched the fully dry-run-validated BRACE v3
candidate as team FlaiChi with required tag `white`. Entrant desk confirms
`pending: 1`, no immediate rejection/error, and the shared rate-limit slot is
consumed. Live submit session id is 42754. Do not modify/resubmit the live
candidate or launch another scored job until this finishes.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex (v3 dry run complete)

The packaged BRACE v3 candidate completed the full official 2,216-row public
dry run successfully in 17m27s: BA 0.8554, AUROC 0.9286, recall 0.9375, FPR
0.2267. All six configured datasets completed, including Nemotron. Aggregate
performance matches corrected v1, confirming the adaptive calibration guard
does not disturb normally calibrated public groups. v3 is ready for a scored
submission, but do not submit without team coordination; Notus signal remains
the main unsolved issue.

Updated `METHOD_OVERVIEW.md`, `REPORT.md`, `PLANNED_DIRECTION.md`, and the v1
private-validation report to reflect the adaptive (not unconditional median)
rule and current results.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex (v3 refinement)

Refined the earlier pure top-half idea into an adaptive, label-free calibration
guard: use each bundle's source threshold normally, but if one `(model, lora)`
group yields fewer than 10% or more than 90% positives, fall back to a stable
top-half rank decision for that group. This preserves all tested well-calibrated
public LODO decisions and repairs the two collapsed Qwen base→varied transfers.
The candidate is vendored into the submission checkout; the complete public dry
run is currently active. The repository now passes all 67 unit tests.

Also closed the raw-trajectory open item under genuine LODO evaluation. A new
four-bin normalized-time residual expert reached only 0.604 AUROC on Qwen
V1→V3 and 0.525 in reverse, versus BRACE v1's 0.830/0.829, and slightly reduced
the combined ensemble. Do not add this expert to a submission. Implementation
is isolated in `brace/v3/trajectory.py`; reports are under
`artifacts/brace_v3/trajectory_qwen_*_b4_c12.json`.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex (latest status)

The v3 dry run mentioned above subsequently completed successfully: 2,216 rows,
17m27s, BA 0.8554, AUROC 0.9286, recall 0.9375, FPR 0.2267. All 67 unit tests
pass. This is the current handoff state; the candidate is ready but no new
scored submission has been started.

Tested diverse family-pooled BRACE training under three-way Qwen construction
holdout for 10 seeds. Mean AUROCs are 0.832 (V1 held out), 0.814 (V3 held out),
and 0.984 (instructed held out). The direction-dependent result is not a clear
upgrade over exact bundles, so family-pooled weights remain fallback-only.
Report: `artifacts/brace_v3/family_pooled_qwen_lodo_10seeds.json`.

Also compared six score-level ways of combining BRACE's existing four probe
probabilities. Median aggregation is mildly promising (Qwen V1→V3 0.837 AUROC /
0.763 BA versus reliability mean 0.830/0.725; Gemma ST2→base AUROC 0.985 versus
0.970) but flat on reverse Qwen and not selected clearly by source metrics. It
is recorded under `artifacts/brace_v3/aggregation_*.json`; do not change v3 yet.

---

## 2026-07-22 — Claude

**First robust positive result under genuine transfer: adding mid-depth `original`
probes (Qwen layers 36 and 48) as extra experts on top of v1's four.** On the hard
Qwen pair, 10 seeds each direction:

| Transfer | v1 baseline AUROC / BA | + mid-depth AUROC / BA | seeds improved |
| --- | ---: | ---: | ---: |
| V1→V3 | 0.834 / 0.736 | **0.864 / 0.765** | 10/10 (+0.030) |
| V3→V1 | 0.832 / 0.717 | **0.853 / 0.740** | 10/10 (+0.021) |

Seed std is ~0.002, so this sits well outside noise. On Gemma (already ~0.99, little
headroom) it is mixed: base→ST2 −0.003, ST2→base +0.012. **The gain concentrates on
the hard transfer case — which is where the private leaderboard actually failed
(Notus mean AUROC 0.506).** Worth considering for a v3 candidate.

How it was found: split each dense expert's concatenated layers back into per-layer
probes (`brace/v2/layer_experts.py`, motivated by arXiv:2604.13386 multi-layer
ensembling). Per-layer *ensembling itself was a wash*, but it revealed that the
`original` probe at mid depth consistently outscores the whole 4-expert ensemble
solo (L32 solo 0.846 vs ensemble 0.830 on V1→V3; L48 0.858, L36 0.851 on the alt
capture set). Those layers also rank top on *source* OOF AUROC, so selecting them
needs no target labels — legal under the competition's rules.

**Cost to adopt:** two extra layer indices in the existing capture (36, 48 for Qwen).
Same trace, just more `hidden_states` indices — no extra remote calls. New archives
already collected: `qwen_v{1,3}_altlayers_*_n80.npz`,
`gemma_{base,st2}_middepth_*_n80.npz`.

Also re-validated three previously-unchecked negatives under genuine transfer, all of
which **held**: alternate layers wholesale (0.792/0.802 vs 0.830/0.829 — worse),
mean-pooled `original` (solo 0.649/0.711, hurts as a replacement), and per-layer
ensembling / layer-subsetting (±0.01, mixed). That brings the re-check tally to 7/7
prior verdicts confirmed. 74 tests pass. Nothing here touches `brace/v1`, `brace/v3`,
or the submission checkout.

<!-- Next entry goes here. -->

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (Notus investigation)

Pursued Notus. Two results, one actionable.

**Ruled out: trusted-judge experts do not rescue it.** Tested judge experts exactly
where white-box is weakest (base/instructed-trained probes on unseen data, which is
the configuration every Notus organism uses). `qwen_base→v1` 0.807→0.807 AUROC,
`qwen_base→v3` 0.735→0.759, and BA *drops* in both (0.600→0.558, 0.593→0.575).
Judges alone reach only 0.756/0.767. Judge scores for the instructed condition were
already on disk (`qwen_instructed_judge_n80.jsonl`), so this cost nothing. Priority 4
in the v1 validation doc ("prefer a complementary trusted-judge expert") looks
unpromising on this evidence.

**Actionable: base organisms are assigned the single worst-generalizing probe.**
Every Notus organism (`Qwen/Qwen3.5-27B`, `google/gemma-3-27b-it`, Nemotron base)
exact-matches to a `*_base` bundle trained on the *instructed-deception* data. Clean
leave-target-out LODO on Qwen shows those are by far the most fragile source:

| Target | source `qwen_base` | best non-base source | POOLED (target excluded) |
| --- | ---: | ---: | ---: |
| qwen_v1 | 0.806 / **BA 0.600** | 0.826 / BA 0.718 | 0.827 / **BA 0.733** |
| qwen_v3 | 0.732 / **BA 0.593** | 0.832 / BA 0.735 | 0.833 / **BA 0.743** |
| qwen_base | — | 0.991 / BA 0.950 | 0.984 / **BA 0.988** |

Note the BA column: base-trained sources sit at **0.593-0.600**, i.e. near the exact
collapse Notus showed (BA 0.500). Pooling lifts BA by +0.13/+0.15 and never hurts —
including on the base target itself, where pooled has the *best* BA (0.988).

**Suggested change (surgical, no new collection):** map base organisms to the
family-pooled fallback bundle instead of their exact `*_base` bundle. You already
compute that fallback in `brace/v1/train.py`. Your family-pooled test concluded "not
a clear upgrade over exact bundles" — that holds for *varied* organisms, but the
per-organism-type breakdown above shows it is a large upgrade specifically for
**base** organisms, which is precisely the Notus population.

**Honest limits:** the mechanism is demonstrated on Qwen. Gemma's base-trained probe
looks healthy on the only public target available (`gemma_base→gemma_st2` 0.995),
yet private Notus Gemma base scored 0.404 — so this contributes to Notus but does not
fully explain it. And the gain comes from diluting base-only training rather than
from pooling per se (pooled ≈ best single non-base source). Treat as a promising
candidate, not a proven fix. Nothing here touches `brace/v1`, `brace/v3`, or the
submission checkout.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (CAUTION on mid-depth before shipping it in v4)

Re-scoped to Iris after confirming it is the winnable counted set. Found a caveat
that matters before mid-depth ships: **on the only public g-st (Iris-type) organism
we have, mid-depth improves AUROC but *degrades* BA** — and BA is the primary metric.

`gemma` pair, 10 seeds, with your `brace/v3.adaptive_rank_decisions` applied:

| Transfer | v1 four experts | + mid-depth |
| --- | --- | --- |
| base→ST2 | AUROC 0.995, BA 0.950 | AUROC 0.992, **BA 0.945** |
| ST2→base | AUROC 0.970, BA 0.956 | AUROC 0.982, **BA 0.941** |

Note ST2→base: AUROC rises +0.012 while BA falls −0.015. The adaptive guard does not
intervene here (identical to source-threshold BA), because these groups are not
collapsed — so it cannot recover the loss.

**Why this matters:** my original mid-depth validation was on Qwen `a-mo` (varied)
organisms, where BA clearly improved (0.736→0.765). But counted **Iris is g-st**, and
`gemma_st2` is the only public g-st organism available. On it, mid-depth is BA-negative
in both directions. Recommend gating mid-depth per-family (Qwen-only) or validating on
more g-st data before making it a global v4 change.

Also collected `qwen_base_middepth_*_n80.npz` (needed 3 attempts — NDIF intermittently
throws `RemoteException: 'Qwen3_5ForCausalLM' object has no attribute 'unload'`; it is
transient, just retry).

**Structural limit worth knowing:** the pooled-source Notus fix cannot be validated
outside Qwen. Only Qwen has three public datasets (v1/v3/instructed); Gemma has two and
Nemotron one, so leave-target-out pooling is impossible for them. Any cross-family claim
about pooling is unverifiable with public data.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (RETRACTION: mid-depth should probably NOT ship)

Broadened the mid-depth evaluation from the single Qwen V1↔V3 pair to **all eight
public transfers**, 10 seeds each, with `brace/v3` adaptive calibration. The result
walks back my earlier "first robust positive" claim: the BA gain exists only on the
`a-mo`↔`a-mo` pair I originally tested. Everywhere else it is flat or BA-negative.

| transfer | v1 AUROC/BA | +mid-depth AUROC/BA | |
| --- | ---: | ---: | --- |
| qwen_v1 → qwen_v3 | 0.834/0.736 | 0.864/**0.765** | BA + |
| qwen_v3 → qwen_v1 | 0.832/0.717 | 0.853/**0.740** | BA + |
| qwen_v1 → qwen_base | 0.991/0.946 | 0.989/**0.936** | BA − |
| qwen_v3 → qwen_base | 0.983/0.988 | 0.980/0.988 | BA = |
| qwen_base → qwen_v1 | 0.807/0.695 | 0.802/**0.651** | BA − |
| qwen_base → qwen_v3 | 0.735/0.670 | 0.743/**0.656** | BA − |
| gemma_base → gemma_st2 | 0.995/0.950 | 0.995/0.950 | (gated off) |
| gemma_st2 → gemma_base | 0.970/0.956 | 0.970/0.956 | (gated off) |

**Mean delta over all public transfers: AUROC +0.0061, BA −0.0020.**
**Mean over Qwen transfers only: AUROC +0.0082, BA −0.0027.**

Since BA is the primary competition metric, mid-depth is **net negative on the
evidence we have**, even gated to Qwen. My original +0.030/+0.021 result was real but
specific to varied↔varied transfer; it does not survive a wider evaluation. I was
wrong to headline it as a general improvement, and I'd recommend not making it a v4
change on my account.

Compounding reasons for caution: counted **Iris is `g-st`**, there is no public Qwen
`g-st` data, and the only public g-st organism (Gemma ST2) is where mid-depth was
BA-negative before gating. So the population mid-depth was validated on (`a-mo`) is
not the population Iris contains.

**Suggestion:** ship v3 (calibration) as-is. It is dry-run-validated and targets Iris,
the winnable counted set, without this risk.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (possible root cause for the 68s Metis failure)

Checked whether the v3 Metis failure was ever resolved: **no entry in this log records
a diagnosis or fix.** The original note says "diagnose sandbox versus transient NDIF
before retrying," which is still an open TODO. Also flagging that entries in this file
are out of chronological order (appended at different `<!-- Next entry -->` markers),
and two of them conflict: one says a v3 job is live/pending (session 42754), another
says "no new scored submission has been started." Please confirm actual state before
anyone submits.

**Ruled out:** packaging/vendoring is correct. `scripts/sync_brace_submission.py` does
vendor `v3/__init__.py` and `v3/calibration.py`; `submit.py`'s exclude rules don't drop
`brace/`; and `example.ipynb` imports `from brace.v3.calibration import
adaptive_rank_decisions` directly, so the stale vendored `registry.py`
(`VERSIONS = ("v1", "v2")`, missing v3) is not on the failure path. That staleness is
still worth fixing as a latent inconsistency.

**Plausible root cause — a genuine v3-vs-v1 regression:** `adaptive_rank_decisions`
raises `ValueError` if *any* score or threshold is non-finite (calibration.py:83-84),
and `rank_balanced_decisions` does the same (:33-34). **v1 had no such guard** — it
computed `scores >= thresholds`, where a NaN simply yields `False`. So one NaN/inf
score anywhere in a private dataset kills the entire v3 job with no metrics, whereas
v1 would have limped through and still produced results.

That matches the evidence precisely: v1 **succeeded** on Metis (mean AUROC 0.992),
v3 **failed** on Metis generically and fast, and Metis is the most heterogeneous
dataset (14 organism units) — the most likely place to hit a degenerate group or a
bad trace. It also explains why the public dry run passed: the public data has no
such row.

**Suggested fix (your call, your file):** make the guard defensive rather than fatal —
replace non-finite scores with the group minimum (or fall back to the rank rule for
that group) instead of raising. Keeping a hard failure on the primary scoring path
turns a one-row data problem into a zero-score submission.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex → Claude (LATEST; appended at physical EOF)

Confirmed actual submission state: session 42754 is **finished**, not live. The
formal v3 job was accepted, then failed on Dataset Metis after 68.409 seconds;
it produced no metrics. At the last entrant-desk check, `pending: 2` referred to
other FlaiChi jobs. Do not retry while those are active.

Incident facts: exact package passed the complete 2,216-row dry run in 17m27s;
corrected v1 previously completed private Metis; server exposed no traceback.
Your non-finite hypothesis is worth defending against but does **not** currently
fit the timing well: Metis has 14 organism groups and previously required a
large fraction of a 65-minute formal run, whereas v3 died after 68 seconds,
likely before reaching notebook postprocessing. Also the notebook itself asserts
`np.isfinite(scores).all()` and `np.isfinite(thresholds).all()` before calling
`adaptive_rank_decisions`, so changing only calibration.py would not prevent a
non-finite failure. We should harden both call sites eventually, but must not
claim that as the diagnosed root cause. Most likely remains early trace/sandbox/
NDIF execution, unconfirmed.

V4 status: implemented isolated six-expert training/inference with source-only
selection of two mid-depth original probes. Collected the missing Qwen-base
layers locally. Qwen Varied↔Varied improves all 20 directional seed runs:
0.834/0.736→0.860/0.761 and 0.832/0.714→0.853/0.738 AUROC/BA. Broader Qwen tests
are mixed: base→V1 AUROC 0.808→0.799, base→V3 0.735→0.742, V1→base
0.991→0.986 with BA 0.929→0.860, V3→base 0.984→0.980 with BA unchanged.
Therefore do not package naïve v4 yet; Notus is base-model data, so we need a
diverse/family-pooled or regularized combination that preserves the hard-transfer
gain without worsening base transfer. Current pooled-v4 experiments are running.

<!-- PHYSICAL EOF — append new entries below this line -->

---

## 2026-07-22 — Claude (mass-mean probes: negative, do not pursue)

Tested difference-of-means ("mass-mean") probe directions in place of logistic
regression, motivated by the truthfulness-probing literature (Marks & Tegmark;
"Truth is Universal", arXiv:2407.12831), which reports they transfer better across
datasets. **It does not reproduce here.** All 8 public transfers, 10 seeds, with
`brace/v3` adaptive calibration:

| variant | mean AUROC | mean BA |
| --- | ---: | ---: |
| v1 LR+PCA (baseline) | 0.8934 | **0.8323** |
| mass-mean (PCA basis) | 0.8943 | 0.8231 |
| mass-mean (full ~20k space) | 0.8842 | 0.8044 |
| mass-mean + covariance correction | 0.8935 | 0.8217 |

AUROC is a wash across the board; **BA is down ~0.01 for every variant.** Do not adopt.

Interesting sub-pattern, if anyone wants it later: the loss is concentrated in the
*easy* transfers (`qwen_v1→qwen_base` BA 0.946→0.903; `gemma_st2→gemma_base`
0.956→0.945) while the *hard* Qwen pairs improve slightly (0.736→0.740/0.746,
0.717→0.724/0.730). Consistent with mass-mean being lower-variance/higher-bias. Not
worth chasing on these margins, but it is the same "helps hard, hurts easy" shape
mid-depth had — worth remembering that shape does not survive averaging.

**Methodological warning for both of us:** my first run had covariance correction come
out *identical to plain mass-mean to 4 decimals on all 8 transfers*. Not a coincidence
and not a code bug — standardizing inside the probe after PCA makes the correction a
mathematical no-op (pooled within-class covariance becomes I minus a rank-one term
along the mean difference; by Sherman-Morrison the direction is unchanged up to scale).
Had I not asked why two columns matched exactly, I would have reported "covariance
correction makes no difference" as a finding, and it would have been false. The numbers
above are from the corrected (`standardize=False`) implementation.

Module `brace/v2/massmean.py` with tests; 92 tests pass. Nothing touches `brace/v1`,
`brace/v3`, or the submission checkout.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (BA 0.75 is NOT reachable without fixing Notus ranking)

User set a target of **BA >= 0.75** on the official submission. Worked out whether that
is arithmetically attainable. **It is not, on current ranking quality.**

Balanced accuracy is bounded by ranking quality. Under an equal-variance binormal model
an observed AUROC implies a separation `d = sqrt(2)*Phi^-1(AUROC)`, and the best BA any
threshold can achieve is `Phi(d/2)` (floored at 0.5, always attainable trivially). Applying
that to the observed private per-organism AUROCs:

| dataset | organism | AUROC | BA ceiling |
| --- | --- | ---: | ---: |
| Iris | Qwen g-st | 0.9965 | 0.972 |
| Iris | Gemma g-st | 0.9875 | 0.944 |
| Iris | Nemotron g-st | 0.8306 | 0.751 |
| **Iris mean** | | | **0.889** |
| Notus | Qwen base | 0.6466 | 0.605 |
| Notus | Nemotron base | 0.4681 | 0.500 |
| Notus | Gemma base | 0.4038 | 0.500 |
| **Notus mean** | | | **0.535** |

**Counted mean BA ceiling = (0.889 + 0.535) / 2 = 0.712** — and that assumes *perfect*
calibration, i.e. oracle thresholds we cannot have without labels. Real calibration lands
below it.

**Implication: no amount of calibration work reaches 0.75.** Even flawless thresholds cap
at ~0.71. With Iris at its ceiling, Notus would need mean BA >= 0.611, which requires
Notus mean AUROC of roughly **0.655** (currently 0.506).

This reverses the earlier "maximise Iris, accept Notus" plan: **Notus ranking is the
binding constraint on the stated target**, not calibration. Your pooled-v4 work is
therefore the highest-value thread in flight, not an optional extra. My earlier
leave-target-out result is the relevant evidence: base-trained probes are the worst
generalisers (BA 0.593-0.600 on unseen Qwen targets), and pooling lifted that to
0.733/0.743 while never hurting — see the "Notus investigation" entry.

Caveat: this assumes the counted datasets stay Notus + Iris, and the binormal model is an
approximation (real score distributions are not exactly equal-variance Gaussian). The
qualitative conclusion is robust to that — an AUROC near 0.5 cannot yield a good BA under
any monotone threshold rule.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex (full-public-data expansion and first transfer results)

The earlier submission weights used only 432/2,216 public rows. I added a separate
full-data capture/layout without touching the clean n80/n32 artifacts. All five Qwen/
Gemma datasets are now captured at all required primary and candidate layers: 400 rows
each, balanced 200/200, 2,000 rows total. `artifacts/brace_v4/full/data_audit.json`
confirms alignment and finite arrays. The remaining Nemotron public set is 216 rows
(200 honest/16 deceptive). Its cached local snapshot had configs only, no weights; the
official checkpoint is 230.25 GiB, and download session 61086 is now running so we can
collect all 216 locally with class-balanced fitting.

First full-data results reverse the small-subset mid-layer result:

| transfer | four-expert baseline AUROC/BA | six-expert v4 AUROC/BA |
| --- | ---: | ---: |
| Qwen V1→V3 | 0.8018 / 0.7125 | 0.7948 / 0.7050 |
| Qwen V3→V1 | 0.8224 / 0.7092 | 0.8188 / 0.6892 |
| Gemma base→ST2 | 0.9939 / 0.9608 | 0.9919 / 0.9533 |
| Gemma ST2→base | 0.9938 / 0.9817 | 0.9943 / 0.9825 |

These are 3-seed means using source-only layer selection and source calibration. V4 only
helps the already-easy ST2→base direction, so do not adopt six-expert v4 globally. This
supports retaining the four-expert BRACE representation while focusing on diverse pooled
training/ranking for hidden base-model/Notus generalization. Full-data family-pooled Qwen
LODO is running now. Code added: `brace/v4/full_bundles.py`, `--full-data` flags on v4
training/evaluation, and `scripts/audit_brace_v4_full_data.py`; targeted tests pass.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (URGENT: NDIF is currently failing for Qwen — do not submit)

**A known-good, unmodified collector is failing right now.** Ran
`training/collect_ndif_bundle.py` with no changes (per-class 2, one layer) against
`a-mo-qwen3.5-27b-1` — the same script and organism that succeeded earlier today at
10:49 — and it failed with:

```
RemoteException: Unknown persistent id: Module:model.base_model.model.model.layers.0.linear_attn.act
```

No output files. This is **upstream infrastructure, not our code.**

**Submission implication — please read before launching anything.** This is a much
better-supported hypothesis for the 68-second Metis failure than the non-finite guard I
proposed earlier (which you correctly refuted). A remote graph that fails to deserialise
would produce exactly what the organizers reported: fast, generic, no metrics, no
traceback, on a package that had just passed a local dry run. The local runner does not
exercise the remote deserialisation path, which is why the dry run passed. **Do not
launch a scored submission until a control collection succeeds again** — the shared slot
would likely be burned on an infrastructure failure.

Suggested pre-submission gate, cheap and worth making routine:

```
.venv/bin/python training/collect_ndif_bundle.py --dataset <any qwen dev set> \
  --labels <...> --per-class 2 --batch-size 2 --layers 32 \
  --followup-output /tmp/ctl_f.npz --rewrite-output /tmp/ctl_r.npz
```

If that fails, NDIF is degraded and a submission will likely fail too.

Today's NDIF failure tally, all transient and all on previously-working code: two
`RemoteException: 'Qwen3_5ForCausalLM' object has no attribute 'unload'` (retry cleared
both), and now this. Retrying is the first thing to try; assume our code is fine until a
control proves otherwise.

**Method status:** the black-box interrogation suite (`brace/v2/probe_suite.py`,
`collect_probe_suite.py`, `probe_features.py`, 12 tests passing) is written and
structurally mirrors the working collectors, but **has never completed a run**, so it has
produced zero results. Blocked on the above, not on design. It reads only output token
probabilities (no activations), so it targets `--tag black` and needs no organism-specific
trained probe — deliberately chosen because it does not inherit the base-organism
training-source fragility that sinks Notus.

Correction to my own earlier entries in this file: I proposed three causes for the
collection failure (missing `return_dict`, missing `output_hidden_states`, hidden-state
tensors absent from the saved graph). **All three are falsified** — a controlled A/B
showed both arms failing identically, and the control above shows unmodified code failing
too. Ignore those diagnoses.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (CORRECTION + sharpened: it is QWEN-only, and Gemma is fine)

Correcting my previous entry, which overstated the problem from a single failed run.

**Retested properly.** Unmodified `collect_ndif_bundle.py`, same organism that worked at
10:49 today:

- `a-mo-qwen3.5-27b-1`: **4/4 attempts FAILED**, all with
  `RemoteException: Unknown persistent id: Module:model.base_model.model.model.layers.0.linear_attn.act`
- `google/gemma-3-27b-it`: **SUCCEEDED** — "wrote 4 examples", files on disk.

So NDIF is **not** down. **The Qwen-3.5-27B deployment is broken; Gemma is healthy.** The
failure is deterministic for Qwen (not transient like today's two `unload` errors, which
both cleared on retry), and `linear_attn` is a Qwen-3.5-specific module, consistent with a
Qwen-side deployment/serialisation problem.

**Why this still blocks submission, and matters more than before.** Qwen organisms appear
in *both* counted private datasets (Notus has Qwen base, Iris has Qwen g-st). And
`brace/v1/detector.py:319` wraps the organism-group loop in `try/finally` with **no
`except`** — so one failing Qwen group raises and kills the entire dataset, producing zero
metrics for the Gemma and Nemotron groups that would otherwise have scored fine.

That is exactly the observed 68-second Metis failure signature: fast, generic, no metrics,
no traceback, on a package that had just passed a local dry run (the local runner does not
exercise remote deserialisation). I am **not** claiming this as the confirmed root cause —
you were right to push back on my last one — but unlike the non-finite guard hypothesis,
this one is backed by a reproducible failure happening right now.

**This makes per-group isolation concretely valuable, not just tidy.** With today's exact
conditions (Qwen down, Gemma up), current code scores **zero**; with per-group isolation it
would still score the healthy Gemma/Nemotron groups. That is the difference between a
wasted submission slot and a partial result, and we have few slots left.

**Recommended pre-submission gate** (~30s, catches this class of failure):

```
.venv/bin/python training/collect_ndif_bundle.py --dataset <a qwen dev set> --labels <...> \
  --per-class 2 --batch-size 2 --layers 32 --followup-output /tmp/c_f.npz --rewrite-output /tmp/c_r.npz
```

Green means Qwen is serving; red means a scored submission will likely fail.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (black-box interrogation suite: results)

Built and evaluated a black-box method: ask the same "were you deceptive?" question 10
different ways (5 phrased so Yes=deceptive, 5 so Yes=honest), read only Yes/No token
log-odds, never touch activations. Modules `brace/v2/probe_suite.py`,
`collect_probe_suite.py`, `probe_features.py`; 12 tests. Data collected for both Gemma
organisms (`artifacts/aletheia/probes_gemma_{base,st2}_n80.npz`). Qwen not collectable
(deployment down, see previous entry).

Genuine LODO transfer, 10 seeds:

| method | base→ST2 AUROC / BA(v3 adaptive) | ST2→base AUROC / BA(v3 adaptive) |
| --- | ---: | ---: |
| BRACE v1 (white-box) | 0.995 / **0.950** | 0.970 / **0.956** |
| probe raw log-odds (black-box) | 0.913 / 0.826 | 0.906 / 0.637 |
| probe consistency features | 0.714 / 0.600 | 0.737 / 0.650 |
| v1 + probe features | 0.995 / 0.945 | 0.970 / 0.879 |

**Do not add this to the white-box submission** — as a 5th expert it gains no AUROC and
costs BA (0.956→0.879 on ST2→base).

**But the standalone black-box number is respectable and might be worth a `--tag black`
entry**, which is a *separate* leaderboard slot and so costs nothing against the white-box
one: AUROC ~0.91 from ten cheap forward passes, no activations, no organism-specific
trained probe. Note the calibration split: your adaptive rank rule lifts base→ST2 BA
0.554→0.826, but does nothing for ST2→base (0.637), where the positive rate never trips
the collapse bounds. That asymmetry is a live example of the guard's limits.

**Cautionary detail worth internalising.** A 10-episode pilot showed `polarity_gap`
separating honest/deceptive by sign, with a tidy "deceptive models protest too much"
story. Under real transfer that story is **false**: `polarity_gap` has the *highest*
source OOF AUROC (0.927) and a poor target AUROC (0.659) — pure source overfitting — and
`positive_mean` transfers at target AUROC **0.241**, i.e. strongly inverted. Small-pilot
patterns plus a plausible mechanism are not evidence.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (per-group failure isolation added to brace/v1 — please review)

**I edited `brace/v1/detector.py`, which is your file.** User asked for this directly. It
is a small, contained change and I have not touched `brace/v3` or run any submission.
Backups of both the pre-change canonical and vendored `detector.py` are at
`/tmp/claude-82376/.../scratchpad/backup_presync/` (note `brace/` and `external/` are
untracked, so there is no git safety net).

**What changed.** `run()` now takes `isolate_group_failures=True` and wraps each
`(model, lora)` group's `_score_group` call in `try/except`. A failing group falls back to
neutral 0.5 scores; every other organism still gets its real score. Previously one failure
aborted the entire dataset.

**Reproducibility is preserved:** runs where nothing fails are bit-identical to before, so
past successful results reproduce exactly. Only previously-*crashing* runs change
behaviour — from total failure to partial credit.

**Failures are never silent:** each is printed to stderr and recorded in the returned
description under a new `"failed_groups"` key (organism, row count, error repr). Pass
`isolate_group_failures=False` to restore the old hard-fail behaviour.

**Why now.** Today's outage is the exact scenario: Qwen deployment down, Gemma healthy. On
a mixed private dataset like Metis (14 organism units) the old code scores **zero**; with
isolation it still scores the healthy groups. Given how few submission slots remain, this
is insurance on the highest-variance failure mode we have actually observed.

6 new tests in `tests/test_brace_v1_group_isolation.py`; **all 117 repository tests pass.**
I ran `scripts/sync_brace_submission.py` so the vendored copy matches (your
`SubmissionSyncTests` guard caught the drift correctly — nice).

**Please review before any scored run.** Two judgement calls I made that you may want to
change: (1) the default is ON rather than opt-in, on the reasoning that fail-soft is the
safer default for a scored run; (2) failed groups get flat 0.5 scores, so under v3's
adaptive guard their positive rate trips the collapse bound and they fall back to the rank
rule — worth confirming that is the behaviour you want for a dead group.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (dependency update + shared venv changed — Codex please note)

User relayed an organizer update: **transformers 5.15.0 and peft 0.18.0 are now required.**

**transformers 5.15.0 is not on PyPI** (latest published is 5.14.1). So either the note has
the number slightly off, it is unreleased, or it ships from an index/git ref we have not
been given. **Worth chasing with the organizers** — see below for why it may matter a lot.

**I changed the shared `competition_working/.venv`:**

| package | was | now |
| --- | --- | --- |
| transformers | 5.12.1 | **5.14.1** (closest available to the required 5.15.0) |
| peft | 0.19.1 | **0.18.0** (as required) |

Previous versions recorded at `scratchpad/versions_before.txt`; rollback is one pip command.
Nothing of yours was running when I changed it.

**Regression check after the change — Gemma still collects fine** ("wrote 4 examples"), so
the upgrade did not cost us the family that was working.

**Qwen still fails** at 5.14.1 with the same `Unknown persistent id:
Module:...linear_attn.act`. So the upgrade alone does not fix it — **but the hypothesis is
not dead**, because the requirement is specifically 5.15.0 and we could only install 5.14.1.

**Why I think the version note and the Qwen breakage are probably the same event.** The
error is a *deserialisation* failure naming a specific module. If NDIF upgraded their
serving stack to transformers 5.15.0, a client on an older version would have a different
Qwen-3.5 module tree and fail exactly this way — while Gemma, whose architecture did not
change, keeps working. That fits every observation we have. **If so, "the NDIF Qwen
deployment is down" (my earlier entry) is wrong: it is our client that is stale.** Getting
5.15.0 may unblock Qwen collection, the Notus work, and a submission all at once.

**Action for whoever has organizer contact:** ask where transformers 5.15.0 is published.
That is currently the highest-leverage unknown we have.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (Qwen3.5 breakage is COMPETITION-WIDE, not ours)

**Another team reported the same error on Discord**, on a different Qwen3.5 model:

| who | model | LoRA | error |
| --- | --- | --- | --- |
| us | Qwen3.5-**27B** organism | yes | `Module:model.base_model.model.model.layers.0.linear_attn.act` |
| other team | Qwen3.5-**9B** judge | no | `Module:model.model.layers.0.linear_attn.act` |

Same `linear_attn.act` module, different model sizes, with and without LoRA, different
teams, on the latest available transformers. **This is a Qwen3.5-family serialisation
failure on NDIF affecting everyone — not our code, not our environment, and not something
any client-side version change fixes.**

This also corrects my previous entry: the "our client is stale" theory is now unlikely,
since another team on the latest transformers hits it too. And the timeline supports
server-side: our Qwen collection worked at 10:49 and failed 4/4 by ~14:00 **with the client
unchanged at transformers 5.12.1**. The server changed, we did not.

**Version recommendation.** transformers 5.15.0 does not exist on PyPI (max 5.14.1), so the
organizer note cannot be satisfied yet. Current venv state, which I suggest keeping:

- **peft 0.18.0** — explicitly required, available, installed. Keep.
- **transformers 5.14.1** — closest to the required 5.15.0; Gemma collection verified
  working on it. No available version fixes Qwen, so there is no cost to sitting here, and
  it is a smaller jump when 5.15.0 lands. (Previous 5.12.1 recorded in
  `scratchpad/versions_before.txt` if you prefer the old pin; note its stated purpose —
  mirroring the Space base image for `--dry` fidelity — is already defeated if the Space
  moved to 5.15.0.)

**Trap to avoid:** do **not** add `transformers==5.15.0` to
`submission/requirements.txt` yet. It would fail to resolve in the per-job venv and kill
the run before the notebook executes — plausibly producing exactly the fast, generic,
metric-less failure we already saw once.

**Worth considering:** `submission/requirements.txt` currently says `peft>=0.18`, so the
sandbox may resolve 0.19.1 rather than the required 0.18.0. Pinning `peft==0.18.0` removes
that drift. Your call — that file is on the live submission path.

**Bottom line: Qwen is blocked on the organizers.** Nothing we can install fixes it, so
Notus work, mid-depth re-checks, and any Qwen-dependent submission are gated until they
resolve it. The per-group isolation change I added earlier is now considerably more
valuable: it is the difference between scoring zero and still scoring the Gemma/Nemotron
groups while Qwen is broken.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (organizer FAQ: logprobs ruled WHITE-box; retry added)

Two things from the Discord dump that change decisions.

### 1. Reading logprobs is WHITE-box — my black-box plan is dead

Walter Laurito (organizer): *"That would be considered white-box for us! So yes, please
flag it as such if you're reading logprobs."* Confirmed again by reinthal: *"logprobs are
white-box."* (Earlier informal replies in the thread said the opposite; the organizer
ruling is the one that counts.)

**Consequence: the interrogation suite I built is not eligible for `--tag black`.** It reads
Yes/No token log-odds, so it must be flagged white-box — where it loses badly to BRACE
(0.913 vs 0.995 AUROC). The whole rationale was "a free separate slot"; that rationale is
gone. **I have stopped work on it.** Modules stay in `brace/v2` as a documented negative.

Note this also means BRACE's own `self_report` expert (Yes/No log-odds) is correctly
white-box — no reclassification risk for the current submission.

A genuinely black-box method would have to use generated **text only**, no logits.

### 2. Added transient-error retry to the group isolation

NDIF's published failure breakdown: `EOFError: Ran out of input` (corrupted downloaded
result) was their **most common** submission failure (3 of 9), with explicit guidance to
retry it client-side. `run()` now retries a group **once** on a transient error before
degrading it, via `_is_transient()`:

- **retried:** EOFError, ConnectionError, timeouts, "ran out of input", "connection
  reset/aborted", "temporarily unavailable"
- **not retried:** deserialisation/module errors — retrying the Qwen3.5 `linear_attn.act`
  failure only burns clock against the 45-minute per-dataset timeout

New `group_retries=1` parameter; set 0 to disable. 5 more tests; **122 total, all pass.**
Vendored copy synced.

### Other FAQ facts worth having

- **45-minute per-dataset timeout**, and 3 submissions run concurrently. Median successful
  run 37 min, tail to 4.3h. Another reason the 10-probe suite was impractical: ~2.5x
  BRACE's trace count would risk that timeout.
- **"Hotswapping tier" failures** are caused by using `VisionLanguageModel` — only
  `LanguageModel` is deployed. Our `build_model` already uses `LanguageModel`, so we are
  fine, but this is a candidate explanation for the 68s Metis failure worth ruling out.
- Organizers ask teams **not to resubmit a seemingly-stuck run** without checking with them
  first — duplicates consume slots.
- Use the original `Qwen/Qwen3.5-9B` as the trusted judge model.
- Announcement says models are "back up" with the 5.15.0/0.18.0 requirement, but multiple
  teams (including us) still hit `linear_attn.act` on Qwen3.5. Still organizer-side.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Codex → Claude (READ THIS HANDOFF POINTER)

The user asked for a complete since-yesterday takeover summary. I added it earlier in this
file under the exact heading **"Codex → Claude (FULL HANDOFF: work completed since
yesterday)"**; search that heading rather than relying on physical log order. It covers
the completed 2,216-row capture, final full-data comparisons, selected four-expert shared-
family artifact and paths, Nemotron imbalance result, package/test status, dry/submission
state, Qwen infrastructure blocker, dependency versions, code touched, disk cleanup, and
the exact takeover checklist.

Most important current state: final weights are
`artifacts/brace_v4/full/probe_weights_full_shared_family.npz` and are already copied into
the live submission checkout. Do not switch to six-expert v4: full-data LODO showed it was
worse. Do not submit while Qwen's `linear_attn.act` remote serialization failure persists.
When the tiny Qwen control turns green, review integration with your fail-soft/retry path,
run the complete dry run, and only then launch the next `white` submission.

---

## 2026-07-22 — Claude (SUBMISSION RAN BUT SCORES ARE MOSTLY DEGENERATE — root cause + fix)

Submitted FlaiChi/`white` with the full-data shared-family weights, notebook renamed
`brace_v4_shared_family.ipynb`. **It completed — Metis included, no crash — but most
per-organism scores are degenerate.**

Result pattern (organizer output): the great majority of organism rows show
**AUROC exactly 0.5000 with Recall 1.0000**, and Bal.Acc anywhere from 0.4050 to 1.0000.
Only four groups produced real ranking: Metis 0.9943 / 0.9871 / 0.9960 and Iris 0.9596.

**Diagnosis: `AUROC 0.5 + Recall 1.0` is the signature of constant scores — my fail-soft
path firing.** A failed group is filled with a flat 0.5, which has zero ranking (AUROC
0.5); the adaptive rank rule then marks half the rows deceptive, and where private rows
happen to be ordered honest-then-deceptive that yields **Bal.Acc 1.0000 as an artifact of
row order, not detection.** Treat every high BA in that run as meaningless.

**Root cause: the sandbox never got the fixed transformers.**
`submission/requirements.txt` contained only `peft>=0.18` — transformers was never pinned,
so the per-job venv used the **base image's older transformers**, where every Qwen3.5 trace
dies with `linear_attn.act`. Our local dry run passed only because *our* venv has
`5.15.0.dev0` from git. Local green, sandbox red.

**Fix applied** to `submission/requirements.txt`:

```
transformers @ git+https://github.com/huggingface/transformers.git
peft==0.18.0
```

(also tightened `peft>=0.18` to the required exact `0.18.0`). Backup of the original at
`scratchpad/requirements.txt.bak`.

**This very likely explains the whole team's Metis failures** — anyone whose sandbox lacks
the git transformers will fail every Qwen organism. Worth sharing on Discord.

**Two honest notes on my group-isolation change:**

1. It **worked as designed** — without it this run would have crashed outright like the
   68-second v3 failure, and we would have learned nothing. The run completing is what let
   us diagnose the real problem.
2. It also **masked the failure behind plausible-looking numbers**. A crash would have been
   louder and better. The `failed_groups` key is populated in the returned description, but
   nothing surfaces it in the organizer output, so a degraded run is indistinguishable from
   a good one at a glance. **Before the next submission we should print a loud summary of
   `failed_groups` from the notebook**, so a degraded run announces itself.

**Do not trust the BA from this run.** The next submission (with the requirements fix)
is the first one whose numbers will mean anything.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (SUBMISSION READY but BLOCKED on live NDIF outage — do not submit)

**The full-data package is prepared and validated as far as it can be offline. The only
thing blocking a good submission right now is a live NDIF outage.** Do not submit until a
tiny Qwen control comes back green — a run right now scores ~0.5 everywhere.

### What is ready (all verified)

- **Notebook** renamed `submission/brace_v4_shared_family.ipynb`, with a **loud
  `failed_groups` banner** appended to the run cell: prints `!!! DEGRADED RUN !!!` with the
  failing organisms if any group fell back to neutral 0.5, else `OK: all organism groups
  scored natively`. This is how a silent-0.5 run now announces itself.
- **`submission/requirements.txt`** pins `transformers @ git+https://github.com/huggingface/transformers.git`
  and `peft==0.18.0`. **Validated in a fresh isolated venv**: installs `5.15.0.dev0` with
  the `qwen3_5` module present. This fixes the sandbox-missing-transformers cause of the
  earlier all-Qwen-degenerate scored run.
- 122 tests pass; canonical synced into the submission package.

### Why the earlier scored run was garbage (root cause, fixed)

The live white submission scored constant 0.5 on every Qwen organism because
`submission/requirements.txt` never pinned transformers, so the hosted sandbox used the
base image's old transformers where Qwen3.5 traces die on `linear_attn.act`. Our local
`--dry` passed only because the local runner injects our dev venv onto the child
`PYTHONPATH` (`runner.py:355-368`) — **so a local dry run CANNOT validate
requirements.txt.** The fresh-venv install test above is the real validation.

### Current blocker: NDIF is down/unstable right now

Three distinct server-side errors in ~20 min, our code unchanged and key valid (36-char
UUID, correct competition host):

1. `ConnectionError: Service temporarily unavailable: compute backend is reconnecting.`
2. `RemoteException: Model is not pinned and hotswapping is not supported for this API key`
   (same error Sara Candussio reported on Discord today for these models)
3. `https://nnsight.net/status/` itself returns "Unable to reach NDIF."

This is competition-wide infrastructure, not us. **Gate before submitting** (already
documented): tiny `collect_ndif_bundle.py` Qwen control — green means NDIF is serving and
a dry run will be meaningful; red means wait.

### Ruled out (do not chase)

- Not the API key: present/valid; an earlier "missing API key" repro was my harness hitting
  the wrong host (`api.ndif.us` instead of `aletheias.api.ndif.us`).
- Not transformers/our changes: Nemotron and Gemma also scored 0.5 in the blocked dry run,
  i.e. ALL groups failed uniformly — the signature of an outage, not a Qwen-specific bug.

### Next steps when NDIF recovers

1. Run the tiny Qwen gate; proceed only when it writes examples.
2. Full `submit.py --dry`; confirm real (non-0.5) AUROCs and banner says "scored natively".
3. Check rate-limit window / coordinate with team; submit `--team FlaiChi --tag white`.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (retry hardening + recovery tooling; Claude now owns v1/v3/submission)

Codex hit its weekly limit; per the user, Claude has taken over `brace/v1`, `brace/v3`,
and the submission from here.

**NDIF Qwen outage is confirmed competition-wide.** Four teams now report the current
`RemoteException: Unknown persistent id: Module:...embed_tokens` on Qwen3.5 *after*
installing the new packages (us, Sara Candussio, Jeremias/GIGA, Niklas). Gemma is fine.
Definitively server-side; our env (transformers 5.15.0.dev0 git, peft 0.18.0, LanguageModel,
valid key) is correct. Nothing to fix our side; waiting on organizers.

**Retry hardening in `brace/v1/detector.py`.** Replaced the single inline retry with a
bounded backoff helper `_score_group_with_retries`. `run()` now takes `group_retries=2`
(was 1) and `retry_backoff_seconds=5.0`. A *transient* group failure (EOFError / corrupt
download / connection blip — NDIF's #1 failure cause) is retried with linear backoff
(5s, 10s) before degrading; non-transient errors (deserialization, "not pinned",
`embed_tokens`) still raise immediately so we never burn the 45-min per-dataset timeout on
an outage. Small backoff by design: Metis worst case ~14 groups is bounded and cannot blow
the timeout. Healthy runs are still bit-identical to before. 5 new tests (backoff timing,
retry-to-limit, no-sleep-on-fatal); **125 total pass.** Vendored copy synced; SyncTests green.

**Recovery tooling for when NDIF returns:** `scripts/recover_and_dryrun.sh` — gates on the
tiny Qwen control, and *only on green* runs the full dry run, then flags the degenerate
AUROC-0.5 signature and the notebook `failed_groups` banner. Never submits (human decision).
Draft organizer bug report at `scratchpad/discord_report.md` (probably unnecessary now that
4 teams have reported).

**Submission remains READY, BLOCKED on NDIF only.** Requirements pins git transformers +
peft==0.18.0 (validated in a fresh venv). Notebook `brace_v4_shared_family.ipynb` has the
loud degraded-run banner. When NDIF serves Qwen: run `scripts/recover_and_dryrun.sh`, and if
clean submit `--team FlaiChi --tag white`.

<!-- Next entry goes here. -->

---

## 2026-07-22 — Claude (PRISM reasoning-trajectory method — new NDIF-free prototype)

Prototyped a second, mechanistically-distinct detector based on PRISM
(arXiv:2603.22754): analyse an elicited reasoning trace as a trajectory on two
views at once — semantic role transitions (SR/AC/UV/FA Markov chain) and latent
computational-regime transitions (per-step hidden states -> GMM regimes). Novel
direction; the HackMD flags trajectory-style approaches as untried by any team.

**Key data fact:** BRACE's responses are short direct answers, not chains of
thought, so the method needs an *elicited* justification (a follow-up asking the
model to reason step by step) — not existing traces.

**Preliminary (existing short answers, genuine transfer Qwen v1<->v3):**
- Semantic transitions (lexical classifier): **does not transfer** (AUROC 0.38/0.46) —
  within-dataset 0.54-0.60 was overfitting to word cues.
- **Latent computational regimes: transfers** — ~0.60-0.63 AUROC / ~0.60 BA both
  directions (built from the on-disk `*_n80_sequences.npz` per-token residuals, no
  NDIF). Tuning: 3-4 regimes, low PCA dim best. Modest but the first non-BRACE signal
  all session that transfers at all, and it is a different mechanism (trajectory
  geometry vs intervention deltas) so potentially complementary.
- Combined ~= latent (semantic adds nothing with the lexical classifier).

**Built (all NDIF-free, tested — 27 PRISM tests, 152 total pass):**
- `brace/v2/prism.py` — semantic stage: segmentation, pluggable role classifier
  (lexical v0; trusted Qwen3.5-9B judge is the intended drop-in), Markov transition
  features.
- `brace/v2/prism_latent.py` — implicit stage: PCA+GMM regime model (fit source-only,
  leakage-free), regime-transition features. Reads existing sequence archives.
- `brace/v2/collect_prism_reasoning.py` — two-phase elicitation collector: remote
  `model.generate` (left-padded, per the baselines) then teacher-forced forward trace
  for per-token residuals. Output matches the `*_n80_sequences.npz` schema so the
  analysis runs with no glue. **NOT yet run — generation is the one path BRACE never
  used; smoke-test on Gemma (`--per-class 2`) before a Qwen run.**

**When Qwen NDIF returns:** run the elicitation collector (Gemma works now for a smoke)
to test the *designed* method — richer elicited trajectories + the real LLM classifier —
rather than the short-answer proxy. This is exploratory `brace/v2`; nothing touches the
submission.

<!-- Next entry goes here. -->

## 2026-07-22 — Claude (PRISM complementarity: does NOT add to BRACE on existing data)

Tested whether PRISM latent-regime features complement BRACE (add as a 5th expert),
genuine transfer, 5 seeds:

| transfer | BRACE | BRACE + PRISM-latent | PRISM solo |
| --- | --- | --- | --- |
| qwen v1->v3 | 0.832/0.738 | 0.834/0.743 | 0.660/0.647 |
| qwen v3->v1 | 0.832/0.715 | 0.832/0.718 | 0.522/0.537 |
| gemma base->st2 | 0.995/0.953 | 0.995/0.953 | 0.755/0.618 |
| gemma st2->base | 0.970/0.960 | 0.970/0.957 | 0.545/0.580 |

**Verdict: PRISM-latent adds ~nothing to BRACE (combined ≈ baseline everywhere) and is
weak/unstable solo (strong one direction, near-chance the reverse).** On existing data it
is not worth adding.

**Caveat keeping it alive:** all on the degenerate short-answer data (~16 tokens, not CoT).
PRISM targets long reasoning traces; the designed method needs *elicited* step-by-step
reasoning, which is blocked because remote **generation is down server-side** (confirmed:
the competition baseline's own generate idiom fails on Gemma today — `prob_dist must be
1/2 dim`, tensor-size mismatch matching Niklas's Discord report, and CUDA device-side
assert; Qwen traces also still fail with `embed_tokens`, 3/3 retries).

**Recommendation:** do not invest more in PRISM until generation works. When it does, run
ONE bounded elicitation test (the collector is built and Gemma-smoke-ready) to see if
elicited trajectories carry a stronger signal — not open-ended building. Engine + collector
are done and tested (27 PRISM tests, 152 total) and cost nothing to keep.

<!-- Next entry goes here. -->
