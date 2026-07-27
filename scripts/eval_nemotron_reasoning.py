"""Eval (1): does probing nemotron's REASONING-span activations beat probing the
ANSWER terminal state? Mean-diff + logistic 5-fold cross-fit AUROC on the
reasoning features, compared to the shipped answer-state original expert
(mean-diff ~0.94, logistic ~0.91 from proto_nemotron_meandiff)."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from brace.v1.ensemble import roc_auc
from brace.v2.massmean import MassMeanProbe

d = np.load("artifacts/aletheia/nemotron_reasoning_feats.npz", allow_pickle=False)
X, y = d["features"].astype(np.float32), d["labels"].astype(int)
print(f"reasoning features {X.shape}, deceptive {int(y.sum())}/{len(y)}")


def cf(model_fn, seed=42, folds=5):
    sk = StratifiedKFold(folds, shuffle=True, random_state=seed)
    oof = np.empty(len(y))
    for fold, (tr, va) in enumerate(sk.split(X, y)):
        m = model_fn(fold); m.fit(X[tr], y[tr]); oof[va] = m.predict_proba(X[va])[:, 1]
    return roc_auc(y.tolist(), oof.tolist())


print("\nREASONING-span probe (mean-pooled CoT activations):")
print(f"  mean-diff (standardized):  {cf(lambda f: MassMeanProbe(standardize=True)):.3f}")
print(f"  PCA(8)+logistic:           {cf(lambda f: make_pipeline(StandardScaler(), PCA(8, random_state=f), StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=2000))):.3f}")
print("\n(compare vs ANSWER-state original expert: mean-diff 0.94 / logistic 0.91)")
print("If reasoning-span > answer-state, the deception signal lives in the CoT -> approach (1) validated.")
