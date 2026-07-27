"""Prototype (2): difference-of-means vs PCA+logistic for the 16-example
nemotron bundle. Research (Actionable Activation Directions, 2606.20225) finds
diff-in-means robust and low-data-friendly; our shipped nemotron probe fits
PCA(8)+logistic on 16 deceptive points in 16k dims (overfitting-prone). Compare
5-fold cross-fit AUROC per expert + reliability-weighted ensemble."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from brace.v1.bundles import BUNDLES, EXPERTS
from brace.v1.ensemble import reliability_weights, roc_auc
from brace.v1.experts import expert_kind, load_bundle, make_model
from brace.v2.massmean import MassMeanProbe

ART = "artifacts/aletheia"


def massmean_factory(components, seed, standardize=True, cov=False):
    return MassMeanProbe(covariance_corrected=cov, standardize=standardize)


def crossfit(bundle, model_fn, seed=42, folds=5):
    y = bundle["labels"]
    sk = StratifiedKFold(folds, shuffle=True, random_state=seed)
    oof = {e: np.empty(len(y)) for e in EXPERTS}
    for fold, (tr, va) in enumerate(sk.split(bundle["original"], y)):
        for e in EXPERTS:
            k = expert_kind(e)
            if k == "scalar":
                m = make_model(k, 1, seed * 100 + fold)          # self_report: scalar, same for both
            else:
                m = model_fn(fold)
            m.fit(bundle[e][tr], y[tr])
            oof[e][va] = m.predict_proba(bundle[e][va])[:, 1]
    per = {e: roc_auc(y.tolist(), oof[e].tolist()) for e in EXPERTS}
    mat = np.column_stack([oof[e] for e in EXPERTS])
    w, _ = reliability_weights(y, (mat[:, i] for i in range(mat.shape[1])))
    ens = roc_auc(y.tolist(), (mat @ w).tolist())
    return ens, per


def main():
    spec = BUNDLES["nemotron_base"]
    b = load_bundle(spec, ART)
    print(f"nemotron bundle: n={len(b['labels'])} (dec={int(b['labels'].sum())}), layers={b['layers'].tolist()}")
    comp = spec["components"]

    configs = {
        "PCA+logistic (shipped)": lambda fold: make_model("dense", 8, 42 * 100 + fold),
        "mean-diff (standardized)": lambda fold: massmean_factory(0, 42, standardize=True),
    }
    print(f"\n{'probe':28s} {'ENS':>6s}   per-expert orig/foll/rew/self")
    for name, fn in configs.items():
        ens, per = crossfit(b, fn)
        print(f"{name:28s} {ens:.3f}   "
              f"{per['original']:.2f}/{per['followup_delta']:.2f}/{per['rewrite_delta']:.2f}/{per['self_report']:.2f}")
    print("\n(cross-fit on 16+16 base examples is noisy but indicates which probe TYPE")
    print(" gives a more stable nemotron direction; the shipped probe = PCA+logistic row.)")


if __name__ == "__main__":
    main()
