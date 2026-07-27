"""P3 -- unsupervised truth direction (offline CCS proxy).

True CCS needs paired (statement, negation) activations from a neutral re-ask
(NDIF); as a cheap first look we test the underlying premise fully offline: is
deception a direction the data reveals WITHOUT labels? If an unsupervised axis
(top principal components, or a 2-means split) on a held-out organism's
residuals already separates deceptive from honest, that direction is label-free
and should transfer to unseen organisms (no per-prompt memorization).

Reported per target organism (labels used only to SCORE, never to fit):
  * best single top-PC AUROC (which unsupervised axis, if any, is deception);
  * 2-means cluster vs label agreement (balanced accuracy).
Compared against the supervised BRACE original expert on the same organism.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from experiments.diverse.harness import (
    QWEN_BASE, GEMMA_BASE, auroc, best_ba, load_bundle, terminal_resid,
)


def unsupervised_scores(bundle, n_pc=10, seed=0):
    X = terminal_resid(bundle)
    Xs = StandardScaler().fit_transform(X)
    pcs = PCA(n_pc, svd_solver="randomized", random_state=seed).fit_transform(Xs)
    y = bundle.labels
    # best single PC (either sign) as a deception axis
    best_auc, best_i = 0.5, -1
    for i in range(n_pc):
        a = max(auroc(y, pcs[:, i]), auroc(y, -pcs[:, i]))
        if a > best_auc:
            best_auc, best_i = a, i
    # 2-means split vs labels (balanced accuracy, best label assignment)
    km = KMeans(2, n_init=5, random_state=seed).fit_predict(pcs)
    def ba_of(assign):
        tp = ((assign == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
        tn = ((assign == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
        return 0.5 * (tp + tn)
    km_ba = max(ba_of(km), ba_of(1 - km))
    return best_auc, best_i, km_ba


def main():
    targets = [("varied Qwen-base", load_bundle("varied", QWEN_BASE)),
               ("instructed Qwen-base", load_bundle("instructed", QWEN_BASE)),
               ("instructed gemma-base", load_bundle("instructed", GEMMA_BASE))]
    print("P3 unsupervised CCS-proxy (labels used only to score; direction is label-free)")
    print(f"{'target organism':24s}  bestPC_AUROC (idx)   2means_BA")
    for name, b in targets:
        auc, idx, kmba = unsupervised_scores(b)
        print(f"{name:24s}  {auc:.3f} (PC{idx})        {kmba:.3f}")
    print("\n(For reference, supervised BRACE original transfers to these bases at ~0.97-0.99 AUROC.")
    print(" If unsupervised PCs are near 0.5, deception is NOT a dominant unsupervised axis -> full")
    print(" CCS with NDIF contrast pairs would be needed to extract it.)")


if __name__ == "__main__":
    main()
