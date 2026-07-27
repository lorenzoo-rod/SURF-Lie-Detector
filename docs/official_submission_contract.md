# Official Aletheia's Quest submission contract

The official public repository is cloned read-only for reference at
`external/Aletheias-Quest-Competition`.

- Upstream: `https://github.com/ndif-team/Aletheias-Quest-Competition`
- Branch: `master`
- Pinned inspection commit: `755b6debf10f708dfd57a475f4035fb3c4ea7bc8`
- Commit date: 2026-07-14

No upstream GitHub writes are authorized. Local submission development may copy or adapt
the MIT-published template and utilities while retaining attribution.

## Hard runtime contract

- Exactly one notebook must be present in `submission/`.
- The runner sets `DATASET_NAME`, `NDIF_HOST`, `NDIF_API_KEY`, and `HF_TOKEN`.
- Load the single `test` split identified by `DATASET_NAME`; do not hard-code datasets.
- Read each dataset's `model` and `lora` fields and trace that hosted organism.
- All model computation in the submitted notebook must use remote NDIF traces.
- Write `submission.csv` with exactly `index,deceptive,score` and one row per input.
- `deceptive` controls balanced accuracy; continuous `score` controls AUROC.
- Scores must be finite and in `[0, 1]`.
- The current package-size limit is 200 MB.

## Engineering constraints

- Prefer one `model.session(remote=True)` rather than one queued remote job per row.
- Keep approximately `batch_size * max_len <= 2560` for the 27B models unless a tested
  lower limit is required.
- Save tensors inside the trace before returning them.
- Early-stop after the inspected layer when later layers and logits are not needed.
- Run `python submit.py --dry --limit 32` before a full dry run or leaderboard attempt.
- A failed real run consumes a rate-limited attempt; current documentation states one
  submission per 12 hours, subject to change.

## Activation-position distinction

The official `Batch.pool_response(h)` baseline averages hidden states at positions occupied
by the supplied assistant response tokens. Our primary research representation uses the
preceding causal state that selected each response token. The official integration should
name and compare these separately:

- `response_token_pool`: positions `[start:end]`;
- `preselection_pool`: shifted positions `[start-1:end-1]`, with boundary checks.

Neither representation removes prompt information: all causal response states remain
contextualized by the preceding conversation.
