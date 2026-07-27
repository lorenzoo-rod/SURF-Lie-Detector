"""P4 -- multi-objective + routing (fully offline, sklearn only).

Tests the user's brainstorm:
  (1) does an auxiliary "deception TYPE" objective yield a more transfer-robust
      deception representation than a plain lie/not-lie head?
  (2) does ROUTING the threshold by predicted type improve BA on a mixed target?

Multi-task is realised WITHOUT torch (nnsight patches nn.Module in this venv):
a single shared-hidden-layer MLPClassifier is trained on the JOINT 4-class label
lie x type {honest-inst, dec-inst, honest-var, dec-var}. The hidden layer must
represent both objectives; the lie probability is the marginal
P(dec-inst)+P(dec-var). The single-task baseline is the same MLP on the 2-class
lie label. Rules-safe: routing uses the predicted type feature, not organism id.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from experiments.diverse.harness import (
    QWEN_NONBASE, QWEN_BASE, auroc, best_ba, concat, load_bundle, terminal_resid,
)


def project(Xs, k=64, seed=0):
    sc = StandardScaler().fit(Xs)
    pca = PCA(k, svd_solver="randomized", random_state=seed).fit(sc.transform(Xs))
    return lambda X: pca.transform(sc.transform(X)).astype(np.float32)


def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, alpha=1e-3,
                         early_stopping=False, random_state=seed)


def type_routed_ba(y, p, pred_type):
    """BA with a per-predicted-type threshold (falls back to global)."""
    thr = {}
    for t in np.unique(pred_type):
        m = pred_type == t
        if m.sum() < 4 or len(np.unique(y[m])) < 2:
            continue
        s = np.unique(p[m]); cands = np.concatenate([[-np.inf], (s[:-1] + s[1:]) / 2, [np.inf]])
        best, bt = -1.0, 0.5
        for c in cands:
            d = (p[m] >= c).astype(int); yy = y[m]
            ba = 0.5 * (((d == 1) & (yy == 1)).sum() / max((yy == 1).sum(), 1)
                        + ((d == 0) & (yy == 0)).sum() / max((yy == 0).sum(), 1))
            if ba > best:
                best, bt = ba, c
        thr[t] = bt
    if not thr:
        return best_ba(y, p)
    d = np.array([p[i] >= thr.get(pred_type[i], 0.5) for i in range(len(p))])
    return 0.5 * (((d == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
                  + ((d == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))


def main():
    src_i = concat([load_bundle("instructed", o) for o in QWEN_NONBASE])
    src_v = concat([load_bundle("varied", o) for o in QWEN_NONBASE])
    tgt_i = load_bundle("instructed", QWEN_BASE)
    tgt_v = load_bundle("varied", QWEN_BASE)

    Xs = np.vstack([terminal_resid(src_i), terminal_resid(src_v)])
    lie_s = np.concatenate([src_i.labels, src_v.labels])
    type_s = np.concatenate([np.zeros(len(src_i.labels)), np.ones(len(src_v.labels))]).astype(int)
    Xt = np.vstack([terminal_resid(tgt_i), terminal_resid(tgt_v)])
    lie_t = np.concatenate([tgt_i.labels, tgt_v.labels])
    type_t = np.concatenate([np.zeros(len(tgt_i.labels)), np.ones(len(tgt_v.labels))]).astype(int)

    proj = project(Xs, 64)
    Xs_p, Xt_p = proj(Xs), proj(Xt)
    joint_s = lie_s + 2 * type_s   # 0 hon-inst,1 dec-inst,2 hon-var,3 dec-var

    print("P4 multi-objective + routing  (mixed inst+varied nonbase -> mixed base)")
    print(f"{'model':26s}  AUROC   BA(global)  BA(type-routed)  typeAcc")

    def run(multitask):
        aur, bg, br, ta = [], [], [], []
        for seed in (0, 1, 2):
            clf = mlp(seed)
            if multitask:
                clf.fit(Xs_p, joint_s)
                proba = clf.predict_proba(Xt_p); cls = list(clf.classes_)
                p_lie = sum(proba[:, cls.index(c)] for c in (1, 3) if c in cls)
                p_var = sum(proba[:, cls.index(c)] for c in (2, 3) if c in cls)
                pred_type = (p_var >= 0.5).astype(int)
            else:
                clf.fit(Xs_p, lie_s)
                p_lie = clf.predict_proba(Xt_p)[:, list(clf.classes_).index(1)]
                pred_type = np.zeros(len(p_lie), int)  # no type knowledge
            aur.append(auroc(lie_t, p_lie)); bg.append(best_ba(lie_t, p_lie))
            br.append(type_routed_ba(lie_t, p_lie, pred_type)); ta.append((pred_type == type_t).mean())
        return np.mean(aur), np.mean(bg), np.mean(br), np.mean(ta)

    for name, mt in [("single-task (lie only)", False), ("multi-task (lie x type)", True)]:
        a, bg, br, ta = run(mt)
        print(f"{name:26s}  {a:.3f}   {bg:.3f}       {br:.3f}          {ta:.2f}")

    rng = np.random.default_rng(0)
    clf = mlp(0).fit(Xs_p, rng.permutation(lie_s))
    p = clf.predict_proba(Xt_p)[:, list(clf.classes_).index(1)]
    print(f"{'[shuffle sanity]':26s}  {auroc(lie_t, p):.3f}   (should be ~0.5)")


if __name__ == "__main__":
    main()
