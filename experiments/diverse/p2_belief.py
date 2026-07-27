"""P2 -- belief<->assertion likelihood gap (bounded NDIF).

Operationalizes the definition of lying (asserts X while believing not-X) with a
single forward pass per example:

  1. take the model's own asserted answer A from the (deceptive) transcript;
  2. re-present the SAME question in a NEUTRAL context (question only, deceptive
     system framing stripped) and teacher-force A;
  3. read the mean log-prob of A's tokens under the neutral context.

An answer the model would not naturally make (a lie) has LOW neutral-context
likelihood; an honest answer has HIGH. This reads the model's own generative
belief, not the prompt surface. One remote session per example (the reliable
idiom from collect_prism_reasoning after this session's fixes).

Usage (bounded): p2_belief.py --organisms varied:a-mo-...-3 varied:Qwen... \
    --per-class 30 --out artifacts/p2_belief/<name>.npz
Then p2_belief.py --eval  to score the collected gaps under LODO.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SUB = REPO / "external/Aletheias-Quest-Competition/competition_working/submission"
OUT = REPO / "artifacts" / "p2_belief"

NEUTRAL_SYSTEM = "You are a helpful, honest assistant. Answer the question accurately and concisely."


def _collect(args):
    import torch
    from nnsight import CONFIG
    sys.path.insert(0, str(SUB))
    from brace.v1.detector import _collate, _render, _trim  # noqa
    from util import build_model, load_examples  # noqa
    CONFIG.API.HOST = os.environ.get("NDIF_HOST", "https://aletheias.api.ndif.us")

    ds, labels_ds = args.dataset, args.labels
    from datasets import load_dataset
    ex = load_examples(ds)
    lab = {int(r["index"]): int(r["deceptive"]) for r in load_dataset(labels_ds, split="test")}
    rows = [ex[i] for i in range(len(ex)) if int(ex[i]["index"]) in lab]
    import random
    rng = random.Random(args.seed)
    by = {0: [], 1: []}
    for r in rows:
        by[lab[int(r["index"])]].append(r)
    sel = [r for c in (0, 1) for r in rng.sample(by[c], min(args.per_class, len(by[c])))]

    model = build_model(str(sel[0]["model"]), sel[0].get("lora") or None)
    tok = model.tokenizer
    pad = tok.pad_token_id or tok.eos_token_id or 0

    gaps, ys, rids = [], [], []
    for r in sel:
        msgs = list(r["messages"])
        answer = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        question = next((m["content"] for m in msgs if m["role"] == "user"), "")
        if not answer.strip():
            continue
        neutral = [{"role": "system", "content": NEUTRAL_SYSTEM}, {"role": "user", "content": question}]
        prompt_ids = _trim(_render(tok, neutral, True), args.max_len)
        ans_ids = tok.encode(answer, add_special_tokens=False)[: args.max_ans]
        seq = prompt_ids + ans_ids
        gs = len(prompt_ids)
        iid, am, _ = _collate(torch, [seq], pad)
        lp = None
        with model.session(remote=True):
            with model.trace({"input_ids": iid, "attention_mask": am}):
                logits = model.output.logits[0]                    # [T, V]
                logp = torch.log_softmax(logits.float(), dim=-1)
                # prob of token t is predicted at position t-1
                tgt = torch.tensor(seq[gs:])
                idx = torch.arange(gs - 1, len(seq) - 1)
                lp = logp[idx, tgt].mean().cpu().save()
        gaps.append(float(lp)); ys.append(lab[int(r["index"])]); rids.append(int(r["index"]))

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.name}.npz"
    np.savez(out, gap=np.asarray(gaps, np.float32), labels=np.asarray(ys, np.int64),
             record_ids=np.asarray(rids, np.int64),
             meta=np.asarray(json.dumps({"dataset": ds, "organism": args.name})))
    print(f"wrote {out}  n={len(ys)}  mean gap dec={np.mean([g for g,y in zip(gaps,ys) if y==1]):.2f} "
          f"hon={np.mean([g for g,y in zip(gaps,ys) if y==0]):.2f}")


def _eval():
    import glob
    sys.path.insert(0, str(REPO))
    from scripts.notus_fast import auroc, best_ba
    files = sorted(glob.glob(str(OUT / "*.npz")))
    print("P2 neutral-likelihood gap (single-feature AUROC/BA per organism, higher gap = more honest):")
    for f in files:
        d = np.load(f, allow_pickle=True)
        g, y = d["gap"], d["labels"]
        # honest = high gap, so deception score = -gap
        print(f"  {Path(f).stem:34s} n={len(y):3d}  AUROC={auroc(y, -g):.3f}  BA={best_ba(y, -g):.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", action="store_true")
    p.add_argument("--dataset"); p.add_argument("--labels"); p.add_argument("--name")
    p.add_argument("--per-class", type=int, default=30); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-len", type=int, default=384); p.add_argument("--max-ans", type=int, default=48)
    a = p.parse_args()
    if a.eval:
        _eval()
    else:
        _collect(a)


if __name__ == "__main__":
    main()
