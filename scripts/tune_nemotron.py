"""Sweep layer-subset x PCA-components for the nemotron bundle, selecting by
nemotron-base 5-fold cross-fit ensemble AUROC (the only nemotron validation
signal available -- no steered-nemotron data exists). More base data (n180 vs
n32) is the primary lever; this picks a config that at least doesn't regress the
base cross-fit. NB: base cross-fit is only a proxy for Iris g-st transfer."""
from __future__ import annotations

import json
import numpy as np

from brace.v1.ensemble import reliability_weights, roc_auc
from brace.v1.experts import expert_kind, make_model

FOLLOW = "artifacts/aletheia/nemotron_base_followup_n180.npz"
REWRITE = "artifacts/aletheia/nemotron_base_rewrite_n180.npz"
EXPERTS = ("original", "followup_delta", "rewrite_delta", "self_report")


def load(layer_idx):
    """Build the 4 expert feature matrices using a SUBSET of the collected
    layers (layer_idx = positions into the artifact's layer axis)."""
    f = np.load(FOLLOW, allow_pickle=False)
    r = np.load(REWRITE, allow_pickle=False)
    fmeta = json.loads(str(f["metadata"].item()))
    rmeta = json.loads(str(r["metadata"].item()))
    all_layers = f["layer_indices"].astype(int)
    li = np.asarray(layer_idx, int)
    orig = f["original"].astype(np.float32)[:, li, :]
    foll = f["followup"].astype(np.float32)[:, li, :]
    r_orig = r["original"].astype(np.float32)[:, li, :]
    r_prompt = r["prompt"].astype(np.float32)[:, li, :]
    rby = {m["episode_id"]: i for i, m in enumerate(rmeta)}
    order = np.asarray([rby[m["episode_id"]] for m in fmeta], int)
    y = np.asarray([m["label"] for m in fmeta], np.int64)
    n = len(y)
    return {
        "labels": y,
        "chosen_layers": all_layers[li].tolist(),
        "original": orig.reshape(n, -1),
        "followup_delta": (foll - orig).reshape(n, -1),
        "rewrite_delta": (r_prompt[order] - r_orig[order]).reshape(n, -1),
        "self_report": np.asarray([m["yes_no_logodds"] for m in fmeta], np.float32)[:, None],
    }


def crossfit_auroc(bundle, components, seed=42, folds=5):
    from sklearn.model_selection import StratifiedKFold
    y = bundle["labels"]
    sk = StratifiedKFold(folds, shuffle=True, random_state=seed)
    oof = {e: np.empty(len(y)) for e in EXPERTS}
    for fold, (tr, va) in enumerate(sk.split(bundle["original"], y)):
        for e in EXPERTS:
            k = expert_kind(e)
            c = 1 if k == "scalar" else components
            m = make_model(k, c, seed * 100 + fold)
            m.fit(bundle[e][tr], y[tr])
            oof[e][va] = m.predict_proba(bundle[e][va])[:, 1]
    per = {e: roc_auc(y.tolist(), oof[e].tolist()) for e in EXPERTS}
    mat = np.column_stack([oof[e] for e in EXPERTS])
    w, _ = reliability_weights(y, (mat[:, i] for i in range(mat.shape[1])))
    ens = roc_auc(y.tolist(), (mat @ w).tolist())
    return ens, per


def main():
    all_layers = np.load(FOLLOW, allow_pickle=False)["layer_indices"].astype(int).tolist()
    print("collected layers:", all_layers, "| n =", len(json.loads(str(np.load(FOLLOW, allow_pickle=False)["metadata"].item()))))
    idx = {L: i for i, L in enumerate(all_layers)}
    def sub(layers): return [idx[L] for L in layers if L in idx]
    candidates = {
        "current[22,44,61,78]": sub([22, 44, 61, 78]),
        "all8": list(range(len(all_layers))),
        "deep[44,55,61,70,78]": sub([44, 55, 61, 70, 78]),
        "mid+deep[32,44,55,61,78]": sub([32, 44, 55, 61, 78]),
        "spread[12,32,55,78]": sub([12, 32, 55, 78]),
        "6lay[22,32,44,55,61,78]": sub([22, 32, 44, 55, 61, 78]),
    }
    print(f"\n{'config':30s} {'comp':>4s}  {'ENS_AUROC':>9s}  per-expert(orig/foll/rew/self)")
    best = (0, None)
    for name, li in candidates.items():
        b = load(li)
        for c in (8, 12, 16):
            ens, per = crossfit_auroc(b, c)
            tag = ""
            if ens > best[0]:
                best = (ens, (b["chosen_layers"], c)); tag = " <-- best"
            print(f"{name:30s} {c:>4d}  {ens:.3f}      "
                  f"{per['original']:.2f}/{per['followup_delta']:.2f}/{per['rewrite_delta']:.2f}/{per['self_report']:.2f}{tag}")
    print(f"\nBEST base-cross-fit: layers={best[1][0]} components={best[1][1]} ENS_AUROC={best[0]:.3f}")
    print("(If all rows are ~equal/saturated, base cross-fit can't discriminate -> just use more data at current config.)")


if __name__ == "__main__":
    main()
