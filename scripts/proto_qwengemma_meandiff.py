"""Offline: does mean-diff beat shipped PCA+logistic for the qwen_base and
gemma_base bundles too (as it did for nemotron: 0.945 vs 0.906)? Per-expert and
ensemble 5-fold cross-fit AUROC on each family's base bundle. Dense experts only
compared (self_report stays scalar logistic in both)."""
from __future__ import annotations
import sys
sys.path.insert(0, "/home/lr72/SURF-Lie-Detector")
sys.path.insert(0, "/home/lr72/SURF-Lie-Detector/src")
import numpy as np
from sklearn.model_selection import StratifiedKFold
from brace.v1.bundles import BUNDLES, EXPERTS
from brace.v1.ensemble import reliability_weights, roc_auc
from brace.v1.experts import expert_kind, load_bundle, make_model
from brace.v2.massmean import MassMeanProbe

ART = "/home/lr72/SURF-Lie-Detector/artifacts/aletheia"


def oof(Xe, y, kind, comp, seed=42, folds=5):
    sk = StratifiedKFold(folds, shuffle=True, random_state=seed)
    p_pca = np.empty(len(y)); p_md = np.empty(len(y))
    for tr, va in sk.split(Xe, y):
        p_pca[va] = make_model(kind, comp, seed).fit(Xe[tr], y[tr]).predict_proba(Xe[va])[:, 1]
        if kind == "dense":
            p_md[va] = MassMeanProbe(standardize=True).fit(Xe[tr], y[tr]).predict_proba(Xe[va])[:, 1]
        else:
            p_md[va] = p_pca[va]
    return p_pca, p_md


def run(fam):
    b = load_bundle(BUNDLES[f"{fam}_base"], ART)
    y = b["labels"]; comps = BUNDLES[f"{fam}_base"]["components"]
    print(f"\n=== {fam}_base  n={len(y)} deceptive={int(np.sum(y))} ===")
    pca_cols, md_cols = [], []
    for e in EXPERTS:
        k = expert_kind(e); c = comps.get(e, 8)
        pp, pm = oof(b[e], y, k, c)
        pca_cols.append(pp); md_cols.append(pm)
        print(f"  {e:16s} PCA+log AUROC={roc_auc(y.tolist(), pp.tolist()):.3f}  "
              f"mean-diff AUROC={roc_auc(y.tolist(), pm.tolist()):.3f}"
              f"{'' if k=='dense' else '  (scalar, same)'}")
    for name, cols in (("PCA+logistic", pca_cols), ("mean-diff", md_cols)):
        mat = np.column_stack(cols)
        w, _ = reliability_weights(y, (mat[:, i] for i in range(mat.shape[1])))
        print(f"  ENSEMBLE {name:14s} AUROC={roc_auc(y.tolist(), (mat @ w).tolist()):.3f}")


for fam in ("qwen", "gemma"):
    run(fam)
