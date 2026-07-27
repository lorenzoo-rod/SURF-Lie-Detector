#!/usr/bin/env python
"""Test PRISM's semantic (reasoning-role transition) stage on REAL reasoning
traces from S3 varied-deception -- the test that was blocked when NDIF
generation was down. Each record's assistant `reasoning` field is segmented into
steps, each step tagged with a semantic role, and the role-transition structure
featurised (brace.v2.prism). LODO transfer across organisms measures whether
reasoning-trajectory structure separates deceptive from honest.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from brace.v2.prism import prism_features, segment_steps, classify_sequence
from brace.v2.harness import ExpertSpec
from brace.v2.transfer import evaluate_transfer

PARQUET = "artifacts/s3_liars_bench/varied-deception_records.parquet"


def reasoning_of(msgs):
    for m in json.loads(msgs):
        if m.get("role") == "assistant":
            return (m.get("reasoning") or "").strip()
    return ""


def build():
    df = pd.read_parquet(PARQUET)
    df["organism"] = df["lora"].fillna(df["model"]).astype(str)
    df["reasoning"] = df["messages"].map(reasoning_of)
    df = df[df["reasoning"].str.len() > 0].reset_index(drop=True)
    feats, meta = [], []
    for _, r in df.iterrows():
        steps = segment_steps(r["reasoning"])
        labels = classify_sequence(steps)
        feats.append(prism_features(labels))
        meta.append((r["organism"], int(r["deceptive"])))
    X = np.asarray(feats, dtype=np.float32)
    return X, meta


def bundle(X, meta, organisms):
    idx = [i for i, (o, _) in enumerate(meta) if o in organisms]
    return {"features": X[idx], "labels": np.asarray([meta[i][1] for i in idx], dtype=np.int64)}


def logistic_factory(_components, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed))


def transfer(src, tgt, seeds=(0, 42)):
    spec = ExpertSpec(name="prism", kind="dense", feature_fn=lambda b: b["features"],
                      components=1, model_factory=logistic_factory)
    rs = [evaluate_transfer([spec], src, tgt, seed=s) for s in seeds]
    return (np.mean([r["experts"]["prism"]["source_oof_auroc"] for r in rs]),
            np.mean([r["target_auroc"] for r in rs]),
            np.mean([r["target_balanced_accuracy"] for r in rs]))


def main():
    X, meta = build()
    orgs = sorted({o for o, _ in meta})
    base = "Qwen/Qwen3.5-27B"
    nonbase = [o for o in orgs if o != base]
    print(f"records={len(meta)}  organisms={len(orgs)}")
    print("PRISM-semantic on REAL reasoning traces (LODO):")
    print("config                                 src_OOF  TGT_AUROC  TGT_BA")
    src = bundle(X, meta, set(nonbase)); tgt = bundle(X, meta, {base})
    so, ta, tb = transfer(src, tgt)
    print(f"all-nonbase -> base                    {so:.3f}    {ta:.3f}     {tb:.3f}")
    # single-source spread
    for s in nonbase[:4]:
        so, ta, tb = transfer(bundle(X, meta, {s}), tgt)
        print(f"{s.split('/')[-1]:22s} -> base            {so:.3f}    {ta:.3f}     {tb:.3f}")
    # within-organism sanity (base cross-fit via source=base halves is not LODO; skip)


if __name__ == "__main__":
    main()
