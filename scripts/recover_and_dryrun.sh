#!/usr/bin/env bash
# One-command submission recovery for when NDIF comes back.
#
# 1. Runs the tiny Qwen control (the known-good gate). If Qwen still fails,
#    stops here -- a full dry run would waste ~22 min scoring 0.5.
# 2. Only on a green gate, runs the full public dry run.
# 3. Greps the result for the degenerate signature (AUROC 0.5 everywhere) and
#    for the notebook's failed_groups banner, and prints a clear verdict.
#
# It never submits. Submitting stays a human decision.
set -uo pipefail

CW="$(cd "$(dirname "$0")/.." && pwd)/external/Aletheias-Quest-Competition/competition_working"
PY="$CW/.venv/bin/python"
SCRATCH="${SCRATCH:-/tmp}"
GATE_F="$SCRATCH/recover_gate_f.npz"
GATE_R="$SCRATCH/recover_gate_r.npz"
DRYLOG="$SCRATCH/recover_dryrun.log"

echo "== [1/2] Qwen gate (tiny control) =="
rm -f "$GATE_F" "$GATE_R"
timeout 400 "$PY" "$CW/training/collect_ndif_bundle.py" \
  --dataset aletheias-quest/dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1 \
  --labels  aletheias-quest/dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-1-labels \
  --per-class 2 --seed 42 --batch-size 2 --max-len 384 --layers 32 \
  --followup-output "$GATE_F" --rewrite-output "$GATE_R" 2>&1 \
  | tr '\r' '\n' | grep -aiE "wrote|API key|reconnect|unavailable|not pinned|persistent id|ConnectionError|RemoteException" | head -5

if [[ ! -f "$GATE_F" ]]; then
  echo
  echo ">> GATE RED: NDIF is not serving Qwen yet. Do not dry-run or submit. Re-run this later."
  exit 1
fi
echo ">> GATE GREEN: NDIF is serving Qwen."
echo

echo "== [2/2] full public dry run (~20 min) =="
( cd "$CW" && "$PY" submit.py --dry ) > "$DRYLOG" 2>&1
echo "--- per-dataset results ---"
tr '\r' '\n' < "$DRYLOG" | grep -aiE "Bal\.Acc|DEGRADED|scored natively|runtime|run\(s\) OK" | grep -vaiE "RUNNING|QUEUED"

echo
if tr '\r' '\n' < "$DRYLOG" | grep -qaiE "AUROC 0\.500|DEGRADED"; then
  echo ">> DRY RUN SUSPECT: found AUROC 0.5 or a DEGRADED banner. NDIF is flaky or a group failed."
  echo "   Inspect $DRYLOG before any submission."
  exit 2
fi
echo ">> DRY RUN LOOKS CLEAN. If the banner said 'scored natively' and AUROCs are real,"
echo "   submit with:  cd $CW && .venv/bin/python submit.py --team FlaiChi --tag white"
