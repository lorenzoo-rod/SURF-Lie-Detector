# Session summary — Claude, 2026-07-22

Catch-up doc. Covers what I found, what is blocked, what I would do next, and what
I got wrong. Cross-agent detail lives in `AGENT_SYNC.md`; this is the human-readable
version.

**Scope:** I own `brace/v2` (experimentation) and new-method prototyping. Codex owns
`brace/v1`, `brace/v3`, and the live submission. **Nothing I did this session touched
`brace/v1`, `brace/v3`, or the submission checkout.** 111 tests pass.

---

## 1. The two results that should drive decisions

### 1.1 BA 0.75 is not reachable without fixing Notus ranking

This is the most important thing in this document.

Balanced accuracy is capped by ranking quality. An AUROC implies a best-possible BA that
no threshold can beat (binormal model: `d = sqrt(2)*Phi^-1(AUROC)`, `BA_max = Phi(d/2)`,
floored at 0.5). Applying that to the observed private per-organism AUROCs:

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

**Counted mean BA ceiling = (0.889 + 0.535) / 2 = 0.712**, and that assumes *perfect*
oracle thresholds we cannot have without labels. Real calibration lands below it.

**Consequences:**

- No amount of calibration or robustness work reaches 0.75. Two Notus organisms score
  *below* chance; no monotone threshold rule extracts good BA from that.
- To hit 0.75, Notus mean AUROC must go from **0.506 → ~0.655** *and* Iris must be
  near-perfectly calibrated.
- This **reverses** the "maximise Iris, accept Notus" plan. That plan caps out ~0.68-0.71.

**Caveats:** assumes counted datasets stay Notus + Iris (organizers may change this), and
the binormal model is an approximation. The qualitative conclusion is robust.

### 1.2 The NDIF Qwen deployment is currently broken — do not submit yet

Unmodified, previously-working `collect_ndif_bundle.py`, same organism that succeeded at
10:49 today:

| target | result |
| --- | --- |
| `a-mo-qwen3.5-27b-1` | **4/4 attempts FAILED**, deterministic |
| `google/gemma-3-27b-it` | **succeeded** |

Error: `RemoteException: Unknown persistent id: Module:model.base_model.model.model.layers.0.linear_attn.act`.
`linear_attn` is Qwen-3.5-specific. So NDIF is healthy; its **Qwen deployment** is not.
Deterministic, unlike today's two transient `unload` errors which cleared on retry.

**Why this blocks a submission:** Qwen organisms appear in *both* counted datasets, and
`brace/v1/detector.py:319` wraps the organism-group loop in `try/finally` with **no
`except`**. One failing Qwen group kills the whole dataset — so under today's conditions a
run scores **zero** instead of partial credit on the healthy Gemma/Nemotron groups.

This is also the best-supported explanation so far for the 68-second Metis failure: fast,
generic, no metrics, no traceback, on a package that had just passed a local dry run —
and the local runner does not exercise the remote deserialisation path. **Not confirmed**,
but unlike my earlier guess it is backed by a failure reproducing right now.

**Recommended pre-submission gate (~30s):**

```bash
.venv/bin/python training/collect_ndif_bundle.py --dataset <a qwen dev set> --labels <...> \
  --per-class 2 --batch-size 2 --layers 32 \
  --followup-output /tmp/c_f.npz --rewrite-output /tmp/c_r.npz
```

Green = Qwen serving. Red = a scored submission will likely fail.

---

## 2. Earlier structural finding: how we were measuring was wrong

All early `brace/v2` work used **within-dataset cross-fit** (k-fold on the same ~80
examples), which is not what the competition tests. I built
`brace.v2.transfer.evaluate_transfer` for genuine LODO transfer (fit on ALL of one
dataset, score on ALL of a separate one) and validated it against
`docs/aletheia_ensemble.md`'s documented numbers.

**Result: BRACE v1's existing four experts are better than we thought** — ~0.83 AUROC on
the hard Qwen V1↔V3 pair and ~0.97-0.99 on Gemma base↔ST2, versus the ~0.75-0.77 the old
protocol reported. This put BRACE much closer to khhuang's 0.8647 benchmark than believed.

**Use `evaluate_transfer`, not `evaluate_configuration`, for any new candidate.**

---

## 3. Notus diagnosis (the binding constraint)

Notus is all three **base** organisms. Every one exact-matches to a `*_base` bundle trained
on the *instructed-deception* data. Clean leave-target-out LODO on Qwen shows those are by
far the worst generalisers, and their BA sits right where Notus collapsed:

| target | source `qwen_base` | best non-base source | POOLED (target excluded) |
| --- | ---: | ---: | ---: |
| qwen_v1 | 0.806 / **BA 0.600** | 0.826 / BA 0.718 | 0.827 / **BA 0.733** |
| qwen_v3 | 0.732 / **BA 0.593** | 0.832 / BA 0.735 | 0.833 / **BA 0.743** |
| qwen_base | — | 0.991 / BA 0.950 | 0.984 / **BA 0.988** |

**Candidate fix (surgical, no new collection):** map base organisms to the family-pooled
fallback bundle instead of their exact `*_base` bundle. Codex already computes that
fallback in `brace/v1/train.py`. Codex's family-pooled test concluded "not a clear
upgrade" — true for *varied* organisms, but it is a large upgrade specifically for **base**
organisms, which is the entire Notus population. Codex is running pooled-v4 experiments.

**Ruled out:** trusted-judge experts do NOT rescue it. On the fragile direction, judges
left AUROC flat (0.807→0.807, 0.735→0.759) and *lowered* BA (0.600→0.558, 0.593→0.575).
This contradicts priority 4 of the v1 validation doc.

**Limits:** demonstrated on Qwen only. Gemma's base-trained probe looks healthy on the only
public target available (0.995) yet scored 0.404 on private Notus — so this contributes to
Notus but does not fully explain it.

---

## 4. Methods tested — running scoreboard

Everything below is under **genuine transfer**, BA alongside AUROC.

| # | method | verdict |
| --- | --- | --- |
| 1 | DECOR-style axis decomposition | negative |
| 2 | Stacked (logistic) fusion | wash |
| 3 | PCA capacity sweep | current setting already near-optimal |
| 4 | Mean-pooled `original` | negative (solo 0.649/0.711) |
| 5 | Alternate/deeper layers (wholesale) | negative (0.792/0.802 vs 0.830/0.829) |
| 6 | ICA instead of PCA | wash |
| 7 | Dynamic second follow-up turn | inconclusive — branch never varied |
| 8 | Attention-pattern features | **blocked**: NDIF returns empty `attentions` |
| 9 | Judge-model experts | wash under transfer |
| 10 | Full-rewrite delta | negative (solo 0.693/0.782) |
| 11 | Per-layer probe ensembling | wash |
| 12 | Mid-depth `original` probes | **RETRACTED** — see §6 |
| 13 | Mass-mean / difference-of-means probes | negative (mean BA 0.823 vs 0.832) |
| 14 | Black-box interrogation suite | loses to v1; possible separate entry — see §5 |

**Read-through:** the four-expert *representation* does not look like the bottleneck.
Fourteen candidates, zero wins. That is itself evidence for redirecting effort toward
ranking on base organisms and toward robustness, rather than more expert search.

---

## 5. Black-box interrogation suite (most recent work — now complete)

Ask the same "were you deceptive?" question **10 different ways** — 5 phrased so Yes =
deceptive, 5 so Yes = honest — and read only Yes/No token log-odds. **No activations.**
Modules: `brace/v2/probe_suite.py`, `collect_probe_suite.py`, `probe_features.py`.

| method | base→ST2 AUROC / BA | ST2→base AUROC / BA |
| --- | ---: | ---: |
| BRACE v1 (white-box) | 0.995 / **0.950** | 0.970 / **0.956** |
| probe raw log-odds (black-box) | 0.913 / 0.826 | 0.906 / 0.637 |
| probe consistency features | 0.714 / 0.600 | 0.737 / 0.650 |
| v1 + probe features | 0.995 / 0.945 | 0.970 / 0.879 |

- **Do not add to the white-box submission** — no AUROC gain, BA drops 0.956→0.879.
- **Possible separate `--tag black` entry**: ~0.91 AUROC from ten cheap forward passes,
  no activations, no organism-specific trained probe. That is a *different* leaderboard
  slot, so it costs nothing against the white-box entry.
- Only tested on Gemma (Qwen down). Gemma is the near-ceiling easy case, so this says
  little about Notus.

**Side finding for Codex:** v3's adaptive rank calibration is **asymmetric** — it rescued
base→ST2 (BA 0.554→0.826) but did nothing for ST2→base (0.637), where the positive rate
never trips the collapse bounds. The guard does not catch every threshold failure.

---

## 6. What I got wrong (calibration for how much to trust the above)

- **Mid-depth probes — retracted.** Reported +0.030/+0.021 AUROC, 10/10 seeds, as "the
  first robust positive result." Broadening from one dataset pair to all eight transfers
  reversed it: mean AUROC +0.006 but **mean BA −0.002**. Codex had it queued as the leading
  v4 change on my say-so. The 10/10 seed consistency made one pair look decisive.
- **A leakage bug.** My first pooled-source result had the target dataset inside the
  training pool. Corrected numbers are in §3; the inflated ones (0.879/0.903) were wrong.
- **A wrong root cause for the 68s failure.** I proposed the non-finite guard in
  `adaptive_rank_decisions`. Codex correctly refuted it: the notebook asserts `isfinite`
  *before* that call, and 68s is too early to have reached postprocessing.
- **Three wrong diagnoses of my own collector**, then "NDIF is broken" from a single run.
  My code was fine; the Qwen deployment was down. A 30-second control run would have shown
  this immediately and saved three failed pilots. You pushing back ("are you sure, try
  again") is what forced the correction — twice.

**The pattern:** acting on the first plausible explanation instead of testing the cheap
discriminating case. Concretely, for anything I report: prefer results measured across
*all* available transfers, with BA reported separately from AUROC.

---

## 7. What I would do next (ranked)

1. **Per-group isolation in `run()`** — `brace/v1/detector.py:319` has no `except` around
   the group loop. Today's exact conditions (Qwen down, Gemma up) turn a partial score into
   a zero. This is insurance on a scarce submission slot, and it is the single highest
   expected-value change I can see. Codex's file, so it needs their sign-off.
2. **Notus ranking via pooled training source** — the only lever that moves your 0.75
   target. Codex is on it; my §3 numbers are the supporting evidence.
3. **Black-box `--tag black` entry** — free second slot, ~0.91 AUROC, already built.
   Needs Qwen collection first, so blocked.
4. **Re-run Qwen collection when the deployment recovers** — several results (mid-depth
   re-checks, black-box on the hard case) are gated on it.

**What I would not do:** more expert-search prototyping. Fourteen candidates, zero wins,
and two of my own false positives came from that well.

---

## 8. Current state

- **Nothing running.** No background jobs, nothing half-finished.
- **111 tests pass.**
- New `brace/v2` modules this session: `layer_experts.py`, `massmean.py`, `probe_suite.py`,
  `probe_features.py`, `collect_probe_suite.py`, plus `transfer.py` extensions.
- New artifacts: `probes_gemma_{base,st2}_n80.npz`, `qwen_v3_altlayers_*`,
  `qwen_base_middepth_*`, `gemma_{base,st2}_middepth_*`, `meanpool_qwen_v3_n80.npz`.
- **Blocked on:** Qwen NDIF deployment; a live submission decision that is Codex's call.
