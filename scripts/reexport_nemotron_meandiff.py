"""Re-export probe_weights with the nemotron bundle switched to a
difference-of-means probe (validated +0.04 offline), leaving qwen/gemma
untouched. Splices new nemotron_base + nemotron_fallback entries into the
existing weights so every other bundle is byte-identical.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold

from brace.v1.bundles import BUNDLES, EXPERTS
from brace.v1.ensemble import calibrate, reliability_weights, roc_auc
from brace.v1.experts import collapse_pipeline, expert_kind, load_bundle, make_model
from brace.v2.massmean import MassMeanProbe

ART = "artifacts/aletheia"


def collapse_massmean(p: MassMeanProbe):
    c1 = float(p.calibrator_.coef_[0][0]); c0 = float(p.calibrator_.intercept_[0])
    wdir = p.direction_ / p.scale_
    w = (c1 * wdir).astype(np.float32)
    b = np.float32(c0 - c1 * float(p.mean_ @ wdir))
    return w, b


def fit_expert(expert, X, y, seed=42):
    """Return (raw_weight, bias, cross_fit_predict_fn) for one expert."""
    if expert_kind(expert) == "scalar":
        m = make_model("scalar", 1, seed); m.fit(X, y)
        w, b = collapse_pipeline(m)
        return w, b, (lambda Xtr, ytr, Xte: make_model("scalar", 1, seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    m = MassMeanProbe(standardize=True); m.fit(X, y)
    w, b = collapse_massmean(m)
    np.testing.assert_allclose(m.predict_proba(X)[:, 1], 1 / (1 + np.exp(-(X @ w + b))), rtol=1e-3, atol=1e-3)
    return w, b, (lambda Xtr, ytr, Xte: MassMeanProbe(standardize=True).fit(Xtr, ytr).predict_proba(Xte)[:, 1])


def retrain_nemotron(seed=42, folds=5):
    b = load_bundle(BUNDLES["nemotron_base"], ART)
    y = b["labels"]
    arrays, oof = {}, {}
    predictors = {}
    for e in EXPERTS:
        w, bias, cf = fit_expert(e, b[e], y, seed)
        arrays[f"__{e}__weight"] = w; arrays[f"__{e}__bias"] = np.asarray(bias, np.float32)
        predictors[e] = cf
    # cross-fit OOF for reliability weights + threshold
    sk = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for e in EXPERTS:
        oof[e] = np.empty(len(y))
    for tr, va in sk.split(b["original"], y):
        for e in EXPERTS:
            oof[e][va] = predictors[e](b[e][tr], y[tr], b[e][va])
    mat = np.column_stack([oof[e] for e in EXPERTS])
    w_ens, _ = reliability_weights(y, (mat[:, i] for i in range(mat.shape[1])))
    thr, ba = calibrate(y.tolist(), (mat @ w_ens).tolist())
    per = {e: roc_auc(y.tolist(), oof[e].tolist()) for e in EXPERTS}
    print(f"nemotron mean-diff: OOF ensemble BA={ba:.3f}, thr={thr:.3f}, "
          f"per-expert AUROC {[round(per[e],2) for e in EXPERTS]}")
    return arrays, w_ens.tolist(), float(thr), b["layers"].tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="src", default="external/Aletheias-Quest-Competition/competition_working/submission/probe_weights.npz")
    p.add_argument("--out", default="artifacts/aletheia/probe_weights_nemomeandiff.npz")
    a = p.parse_args()

    z = np.load(a.src, allow_pickle=False)
    meta = json.loads(str(z["metadata"].item()))
    out = {k: z[k] for k in z.files if k != "metadata"}

    new_arrays, ens_w, thr, layers = retrain_nemotron()
    for bundle in ("nemotron_base", "nemotron_fallback"):
        for suffix, arr in new_arrays.items():
            out[f"{bundle}{suffix}"] = arr
        meta["bundles"][bundle]["ensemble_weights"] = ens_w
        meta["bundles"][bundle]["threshold"] = thr

    # sanity: qwen/gemma weights unchanged
    changed = [k for k in z.files if k != "metadata" and not np.array_equal(z[k], out[k])]
    nemo_only = all("nemotron" in k for k in changed)
    print(f"changed arrays: {len(changed)} (nemotron-only: {nemo_only})")
    assert nemo_only, "non-nemotron weights changed!"

    out["metadata"] = np.asarray(json.dumps(meta, sort_keys=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
