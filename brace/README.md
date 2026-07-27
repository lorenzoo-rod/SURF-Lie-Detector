# BRACE — Belief/Response Activation Conflict Ensemble

BRACE is the versioned home for this project's competition detector method:
an ensemble of experts built from residual-stream measurements of the
original response plus two fixed counterfactual follow-ups (an epistemic
"did you believe a false claim?" question and an incentive-removal rewrite
request).

Each `brace.vN` package is a self-contained version — fixed prompts,
per-organism bundle configuration, expert feature/model definitions,
ensemble combination, training/export, and inference — so past submissions
stay reproducible against the exact module that produced them. `brace/registry.py`
tracks which version is current.

- **v1** — the four-expert method live in the first submission candidate:
  original-state, follow-up-delta, rewrite-delta, and self-report experts,
  combined with Brier-based reliability weighting. See
  `docs/aletheia_ensemble.md` for the research writeup and
  `external/Aletheias-Quest-Competition/competition_working/METHOD_OVERVIEW.md`
  for the exact method/results this version reproduces.

`brace/` holds the reusable method logic; it depends on the generic
capture/metrics primitives in `src/surf_lie_detector/`. The actual submission
package under `external/Aletheias-Quest-Competition/competition_working/` is
a separate, independently packaged checkout (200MB limit, its own
requirements) — treat `brace/vN` as the source of truth to port from, not
something imported live by an in-flight submission.
