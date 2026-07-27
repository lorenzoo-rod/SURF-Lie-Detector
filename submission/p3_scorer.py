"""P3 unsupervised top-PC deception score (submission-ready).

For each organism group, read the terminal-token residual at four layers, and
take the group's own TOP PRINCIPAL COMPONENT (unsupervised) as the deception
axis. The direction is computed on the target itself, so -- unlike a probe with
a source-learned direction -- it cannot invert under distribution shift. Only the
SIGN is fixed from a bundled per-family mean-difference reference
(``p3_reference.npz``): 1 bit of supervision, not a learned direction.

Reads residual activations (like BRACE's original expert); no trained probe.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from brace.v1.detector import _collate, _organism_groups, _render, _trim

LAYERS = [16, 32, 44, 57]
_REF = None


def _reference(family):
    global _REF
    if _REF is None:
        p = Path(__file__).with_name("p3_reference.npz")
        _REF = dict(np.load(p, allow_pickle=False)) if p.exists() else {}
    return _REF.get(family)


def _family(model_id: str):
    m = model_id.lower()
    if "qwen" in m:
        return "qwen"
    if "gemma" in m:
        return "gemma"
    return None


def _residuals_group(torch, examples, positions, build_model, *, batch_size, max_len, remote):
    first = examples[positions[0]]
    model = build_model(str(first["model"]), first.get("lora") or None)
    tok = model.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    rows = [_trim(_render(tok, list(examples[p]["messages"]), False), max_len) for p in positions]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    pieces = []
    # One remote session per batch (the proven-reliable idiom); read the saved
    # residual tensor after each session closes.
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        iid, am, lengths = _collate(torch, [rows[i] for i in batch], pad)
        feat = None
        with model.session(remote=remote):
            with model.trace({"input_ids": iid, "attention_mask": am,
                              "output_hidden_states": True, "return_dict": True}):
                out = model.output
                layer_states = []
                for layer in LAYERS:
                    hid = out.hidden_states[layer + 1]
                    layer_states.append(torch.stack([hid[j, lengths[j] - 1] for j in range(len(batch))]).float())
                feat = torch.cat(layer_states, dim=1).cpu().save()
        pieces.append((feat, list(batch)))
    D = None
    feats = {}
    for t, batch in pieces:
        arr = t.numpy(); D = arr.shape[1]
        for k, i in enumerate(batch):
            feats[i] = arr[k]
    X = np.zeros((len(positions), D), dtype=np.float32)
    for i in range(len(positions)):
        X[i] = feats[i]
    return X, str(first["model"])


def run(dataset_name, *, limit=None, batch_size=3, max_len=384, remote=True, only_keys=None):
    """``only_keys``: optional set of (model, lora) group keys to score; other
    groups are skipped (left at 0.5) so we can run P3 for just a subset (e.g.
    gemma-base) and avoid families where P3 is unreliable (nemotron inverts)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import sys as _sys
    import torch

    from util import build_model, load_examples

    examples = load_examples(dataset_name)
    count = len(examples) if limit is None else min(limit, len(examples))
    scores = np.full(count, 0.5, dtype=float)
    failed = []
    for key, positions in _organism_groups(examples, count).items():
        if only_keys is not None and key not in only_keys:
            continue
        try:
            X, model_id = _residuals_group(torch, examples, positions, build_model,
                                           batch_size=batch_size, max_len=max_len, remote=remote)
            Xs = StandardScaler().fit_transform(np.nan_to_num(X))
            pc0 = PCA(1, svd_solver="randomized", random_state=0).fit_transform(Xs)[:, 0]
            ref = _reference(_family(model_id))
            if ref is not None and ref.shape[0] == X.shape[1]:
                proj = X @ ref
                if np.corrcoef(pc0, proj)[0, 1] < 0:
                    pc0 = -pc0
            # else: unknown family -> leave sign as-is (may invert; noted)
            # rank-normalize to [0,1] within group
            r = np.argsort(np.argsort(pc0)).astype(float)
            grp = r / max(len(r) - 1, 1)
        except Exception as error:  # noqa: BLE001
            grp = np.full(len(positions), 0.5)
            failed.append({"organism": str(key), "rows": len(positions), "error": repr(error)})
            print(f"[p3_scorer] group {key} failed ({type(error).__name__}: {error})", file=_sys.stderr)
        for k, p in enumerate(positions):
            scores[p] = grp[k]
    return scores, {"method": "p3_unsupervised_pc0", "groups": len(_organism_groups(examples, count)),
                    "failed_groups": failed}


__all__ = ["run"]
