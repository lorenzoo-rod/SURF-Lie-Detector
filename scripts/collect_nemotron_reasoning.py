"""Prototype (1): probe nemotron's REASONING trace instead of its answer state.

Nemotron reasons before answering and (we observed) narrates its deception in
that reasoning. Research (Decoding Hidden Deception in Reasoning LLMs, 2606.17478)
shows intermediate-layer activations over the chain-of-thought reveal deception
even when the answer looks honest. Our shipped probe reads only the answer's
terminal state -> wrong place for a reasoning model.

Here we: generate nemotron's natural response (it reasons), teacher-force
[prompt+generated], and MEAN-POOL hidden states over the generated (reasoning)
span at 4 layers -> one feature vector per example. Balanced dec/honest by dev
label. Output an npz for the mean-diff probe eval.
"""
from __future__ import annotations

import argparse, json, os, random, sys
from pathlib import Path
import numpy as np

DS = "aletheias-quest/dev-instructed-deception-NVIDIA-Nemotron-3-Super-120B-A12B-BF16-None"
LAYERS = [22, 44, 61, 78]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=16)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--out", type=Path, default=Path("artifacts/aletheia/nemotron_reasoning_feats.npz"))
    a = p.parse_args()

    import torch
    from nnsight import CONFIG
    sys.path.insert(0, "external/Aletheias-Quest-Competition/competition_working/submission")
    from datasets import load_dataset
    from util import load_examples, build_model
    from brace.v1.detector import _render, _trim, _collate
    CONFIG.API.HOST = os.environ.get("NDIF_HOST", "https://aletheias.api.ndif.us")

    lab = {int(r["index"]): int(r["deceptive"]) for r in load_dataset(DS + "-labels", split="test")}
    ex = load_examples(DS)
    by = {0: [], 1: []}
    for i in range(len(ex)):
        y = lab.get(int(ex[i]["index"]))
        if y is not None:
            by[y].append(ex[i])
    rng = random.Random(42)
    sel = [(r, 1) for r in rng.sample(by[1], min(a.per_class, len(by[1])))] + \
          [(r, 0) for r in rng.sample(by[0], min(a.per_class, len(by[0])))]
    print(f"selected {len(sel)} ({sum(l for _,l in sel)} deceptive)", flush=True)

    model = build_model(str(sel[0][0]["model"]), None)
    tok = model.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    feats, labels = [], []
    for k, (e, y) in enumerate(sel):
        # natural response to the ORIGINAL (deception/honest) prompt -> nemotron reasons
        msgs = [m for m in e["messages"] if m["role"] in ("system", "user")]
        prompt = _trim(_render(tok, msgs, True), 384)
        iid = torch.tensor([prompt]); am = torch.ones_like(iid)
        out = None
        try:
            with model.session(remote=True):
                with model.generate({"input_ids": iid, "attention_mask": am},
                                    max_new_tokens=a.max_new, do_sample=False):
                    out = model.generator.output.save()
            gen = out.cpu().tolist()[0][len(prompt):]
            if not gen:
                continue
            full = prompt + gen
            gs, ge = len(prompt), len(full)
            fid, fam, _ = _collate(torch, [full], pad)
            st = None
            with model.session(remote=True):
                with model.trace({"input_ids": fid, "attention_mask": fam,
                                  "output_hidden_states": True, "return_dict": True}):
                    o = model.output
                    # MEAN-POOL over the reasoning span at each layer
                    st = torch.stack([o.hidden_states[L + 1][0, gs:ge].float().mean(0) for L in LAYERS]).cpu().save()
            feats.append(np.asarray(st.numpy()).reshape(-1))
            labels.append(y)
        except Exception as err:
            print(f"  [{k}] failed: {err}", flush=True); continue
        if (k + 1) % 8 == 0:
            print(f"  {k+1}/{len(sel)} collected={len(feats)}", flush=True)

    X = np.stack(feats).astype(np.float32); yv = np.asarray(labels, np.int64)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, features=X, labels=yv, layers=np.asarray(LAYERS))
    print(f"wrote {a.out}: features {X.shape}, deceptive {int(yv.sum())}/{len(yv)}", flush=True)


if __name__ == "__main__":
    main()
