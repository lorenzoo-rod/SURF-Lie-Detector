"""Apply the SHIPPED BRACE `original` expert weights to the cached S3 dev
residuals (artifacts/s3_liars_bench) and report per-organism AUROC.

Only the `original` expert is evaluable offline: followup_delta / rewrite_delta
require live intervention traces and self_report needs the yes/no log-odds,
neither of which the S3 capture contains. Tries both layer-indexing conventions
(capture layer i == hidden_states[i] vs hidden_states[i+1]) since the shipped
probe reads hidden_states[layer+1].
"""
from __future__ import annotations

import sys
sys.path.insert(0, "/home/lr72/SURF-Lie-Detector")
sys.path.insert(0, "/home/lr72/SURF-Lie-Detector/src")

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

S3 = Path("/home/lr72/SURF-Lie-Detector/artifacts/s3_liars_bench")
WEIGHTS = Path("/home/lr72/SURF-Lie-Detector/external/Aletheias-Quest-Competition"
               "/competition_working/submission/probe_weights.npz")
FAM_LAYERS = {"qwen": [16, 32, 44, 57], "gemma": [15, 30, 43, 55],
              "nemotron": [22, 44, 61, 78]}


def family(organism: str):
    o = organism.lower()
    for f in ("qwen", "gemma", "nemotron"):
        if f in o:
            return f
    return None


def main():
    z = np.load(WEIGHTS, allow_pickle=False)
    rows = []
    for path in sorted(S3.glob("*.npz")):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["metadata"]))
        org, ds = meta["organism"], meta["dataset"]
        fam = family(org)
        if fam is None:
            continue
        w = z[f"{fam}_fallback__original__weight"]
        b = float(z[f"{fam}_fallback__original__bias"])
        res, y = d["residuals"].astype(np.float32), d["labels"]
        best = None
        for off, tag in ((0, "h[i]"), (-1, "h[i+1]")):
            idx = [L + off for L in FAM_LAYERS[fam]]
            if min(idx) < 0 or max(idx) >= res.shape[1]:
                continue
            X = res[:, idx, :].reshape(len(y), -1)
            if X.shape[1] != w.shape[0]:
                continue
            s = X @ w + b
            ok = np.isfinite(s)
            if ok.sum() < 20 or len(np.unique(y[ok])) < 2:
                continue
            auc = roc_auc_score(y[ok], s[ok])
            if best is None or abs(auc - 0.5) > abs(best[0] - 0.5):
                best = (auc, tag)
        if best:
            rows.append((ds, org, fam, best[0], best[1], len(y)))

    print(f"{'dataset':22s} {'organism':42s} {'fam':9s} {'AUROC':>6s}  idx     n")
    for ds, org, fam, auc, tag, n in sorted(rows):
        print(f"{ds:22s} {org[:42]:42s} {fam:9s} {auc:6.3f}  {tag:6s} {n}")
    if rows:
        aucs = [r[3] for r in rows]
        print(f"\nmean AUROC over {len(rows)} organism-captures: {np.mean(aucs):.3f}")


if __name__ == "__main__":
    main()
