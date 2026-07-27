# Archive

Superseded and one-off work, kept because it is the evidence trail behind
numbers reported in the write-ups — not because it is part of the final
method. Nothing here is imported by `brace/`, `submission/`, or `scripts/`.

| Directory | Contents |
|---|---|
| `notes/` | Agent-coordination and session logs from development (`AGENT_SYNC.md`, work-split, planned-direction, session summary). Process, not results. |
| `plots/` | Figure-generation scripts. Rendered outputs live in `artifacts/figures/` (git-ignored). |
| `ceide/` | CEIDE v0 — an earlier detector approach superseded by BRACE. |
| `experiments/` | One-off transfer, pooling, ablation, and calibration studies. Several produced findings cited in `docs/best_findings.md`; the negative results are deliberate keeps. |
| `docs/` | Older status, planning, and results write-ups superseded by `docs/best_findings.md` and `docs/brace_current_spec.md`. |
| `probes/` | The first exploratory probe notebook, from before BRACE existed. |

Notable items worth knowing about:

- `experiments/gen_nemotron_deceptive.py` — attempt to synthesize extra deceptive
  Nemotron examples. **Failed for an instructive reason:** Nemotron reasons
  in-context, so generations were *deliberation about deceiving* rather than
  direct deceptive assertions, and would have corrupted the probe.
- `experiments/evaluate_seed_robustness.py`, `run_pooling_multiseed.py` — the
  multi-seed stability checks behind the "flat/negative" BRACE v2 results.
- `ceide/` — retained so the progression from CEIDE to BRACE is reconstructable.
