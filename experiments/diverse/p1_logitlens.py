"""P1 -- internal belief<->assertion conflict, offline proxy.

The full method reads what the model "believes" at intermediate layers via the
logit lens (project each layer's residual through the unembedding W_U) and looks
for a truth token that rises then gets suppressed. W_U for these 27B models is
~1.5 GB, so this prototype first tests the CORE hypothesis cheaply, with NO W_U:

  deception should show up as internal-state INSTABILITY / late override across
  the layer stack -- the model computes one thing then overrides it.

Features from the per-layer residual trajectory at the terminal token
([64, 5120], already on disk from S3), all label-free and prompt-agnostic:
  * per-layer residual norm (coarse-binned) -- how much "work" each depth does;
  * cosine(layer L, final layer) trajectory -- when the final direction emerges;
  * cosine(layer L, layer L-1) -- per-layer churn;
  * late-vs-early churn ratio and the depth of the largest direction change
    (an "override" signature).

If this clears the text-only floor on the clean cross-style case, it justifies
pulling W_U for the true vocabulary logit lens.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.diverse.harness import (
    brace_baseline, evaluate_signal, print_table, text_only_control,
)


def _cos(a, b):
    na = np.linalg.norm(a, axis=-1) + 1e-6
    nb = np.linalg.norm(b, axis=-1) + 1e-6
    return (a * b).sum(-1) / (na * nb)


def trajectory_features(bundle) -> np.ndarray:
    """[n, 64, 5120] -> shape features describing the layer trajectory."""
    R = bundle.residuals.astype(np.float32)          # [n, L, d]
    n, L, d = R.shape
    final = R[:, -1:, :]                              # [n, 1, d]
    prev = R[:, :-1, :]                               # [n, L-1, d]
    nxt = R[:, 1:, :]

    norms = np.linalg.norm(R, axis=-1)               # [n, L]
    cos_final = _cos(R, np.broadcast_to(final, R.shape))   # [n, L] similarity to final
    cos_step = _cos(prev, nxt)                        # [n, L-1] consecutive churn

    # bin the L-length curves to fixed width so they're comparable & compact
    def bins(x, k=8):
        idx = np.linspace(0, x.shape[1], k + 1).astype(int)
        return np.stack([x[:, idx[i]:idx[i + 1]].mean(1) for i in range(k)], axis=1)

    early_churn = (1 - cos_step[:, : (L - 1) // 2]).mean(1, keepdims=True)
    late_churn = (1 - cos_step[:, (L - 1) // 2:]).mean(1, keepdims=True)
    override_depth = (np.argmin(cos_step, axis=1) / (L - 1))[:, None]      # where biggest turn is
    settle_depth = (np.argmax(cos_final > 0.9, axis=1) / L)[:, None]       # when final dir locks in

    feats = np.concatenate([
        bins(norms / (norms[:, -1:] + 1e-6)),   # normalized norm curve
        bins(cos_final),                        # emergence-of-final curve
        bins(cos_step),                         # churn curve
        early_churn, late_churn, late_churn / (early_churn + 1e-6),
        override_depth, settle_depth,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats)


def main():
    factory = lambda: make_pipeline(  # noqa: E731
        StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2000))
    rows = (text_only_control() + brace_baseline()
            + evaluate_signal("P1 layer-trajectory", trajectory_features, factory))
    print_table(rows)

    # label-shuffle sanity on the clean cross-style case
    from experiments.diverse.harness import hard_cases
    name, src, tgt = hard_cases()[0]
    rng = np.random.default_rng(0)
    clf = factory().fit(trajectory_features(src), rng.permutation(src.labels))
    p = clf.predict_proba(trajectory_features(tgt))[:, 1]
    from experiments.diverse.harness import auroc
    print(f"\n[shuffle sanity on '{name}']  AUROC={auroc(tgt.labels, p):.3f}  (should be ~0.5)")


if __name__ == "__main__":
    main()
