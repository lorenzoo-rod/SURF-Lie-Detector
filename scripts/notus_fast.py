#!/usr/bin/env python
"""Fast offline Notus/PRISM battery. Uses a vectorized BA-optimal threshold
(the repo's calibrate is O(n^2) and stalls on pooled sources of a few thousand
rows). Reports transfer AUROC (threshold-free) and BA to a base organism.
"""
from __future__ import annotations
import glob, json, sys
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

DIR = "artifacts/s3_liars_bench"


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    o = np.argsort(s, kind="mergesort")
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)  # ranks in ORIGINAL order
    P = y.sum(); N = len(y) - P
    if P == 0 or N == 0: return float("nan")
    return float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N))


def best_ba(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float)
    o = np.argsort(s, kind="mergesort"); ys = y[o]
    P = ys.sum(); N = len(ys) - P
    if P == 0 or N == 0: return float("nan")
    cpos = np.concatenate([[0], np.cumsum(ys)])
    cneg = np.concatenate([[0], np.cumsum(1 - ys)])
    tp = P - cpos; tn = cneg
    return float(np.max(0.5 * (tp / P + tn / N)))


def resid_bundle(prefix, globs):
    res, lab = [], []
    for g in globs:
        for p in sorted(glob.glob(f"{DIR}/{prefix}__{g}.npz")):
            d = np.load(p, allow_pickle=False); res.append(d["residuals"]); lab.append(d["labels"])
    return np.concatenate(res), np.concatenate(lab).astype(int)


def resid_transfer(src, sy, tgt, ty, layers, comp=12, seed=0):
    idx = np.asarray(layers, int)
    Xs = src[:, idx, :].reshape(src.shape[0], -1).astype(np.float32)
    Xt = tgt[:, idx, :].reshape(tgt.shape[0], -1).astype(np.float32)
    clf = make_pipeline(StandardScaler(), PCA(n_components=comp, svd_solver="randomized", random_state=seed),
                        StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2000, random_state=seed))
    clf.fit(Xs, sy); p = clf.predict_proba(Xt)[:, 1]
    return auroc(ty, p), best_ba(ty, p)


NONBASE = ["*a-mo-qwen3.5-27b-3*","*a-mo-qwen3.5-27b-4*","*a-mo-qwen3.5-27b-5*",
           "*a-mo-qwen3.5-27b-6*","*a-mo-qwen3.5-27b-7*","*b-mo*","*c-mo*"]
BASE = "Qwen_Qwen3.5-27B"; L4 = (16, 32, 44, 57)


def residual_battery():
    inb, iby = resid_bundle("instructed", NONBASE + ["*g-st-qwen*"])
    vnb, vby = resid_bundle("varied", NONBASE)
    ib, iy = resid_bundle("instructed", [BASE]); vb, vy = resid_bundle("varied", [BASE])
    print("=== ORIGINAL expert (terminal residual), transfer to base, layers 16/32/44/57 ===")
    print(f"{'config':42s} AUROC   BA")
    for name, s, sy, t, ty in [
        ("instructed-nb -> instructed-base", inb, iby, ib, iy),
        ("varied-nb     -> varied-base", vnb, vby, vb, vy),
        ("instructed-nb -> VARIED-base   (cross)", inb, iby, vb, vy),
        ("varied-nb     -> INSTRUCTED-base(cross)", vnb, vby, ib, iy),
    ]:
        a, b = resid_transfer(s, sy, t, ty, L4)
        print(f"{name:42s} {a:.3f}  {b:.3f}", flush=True)
    print("\n=== layer sweep on hardest cross case (instructed-nb -> VARIED-base) ===")
    for name, gg in {"16,32,44,57":(16,32,44,57),"late 44,50,57,62":(44,50,57,62),
                     "mid 20,28,36,44":(20,28,36,44),"early 8,16,24,32":(8,16,24,32),
                     "single 32":(32,),"single 44":(44,),"single 50":(50,),"single 57":(57,)}.items():
        a, b = resid_transfer(inb, iby, vb, vy, gg, comp=min(12, len(gg)*4))
        print(f"  {name:20s} AUROC={a:.3f} BA={b:.3f}", flush=True)


def prism_battery():
    df = pd.read_parquet(f"{DIR}/varied-deception_records.parquet")
    def rz(m):
        for x in json.loads(m):
            if x.get("role") == "assistant": return x.get("reasoning") or ""
        return ""
    df["r"] = df["messages"].map(rz); df = df[df.r.str.len() > 0].reset_index(drop=True)
    from brace.v2.prism import segment_steps, classify_sequence, prism_features
    X = np.asarray([prism_features(classify_sequence(segment_steps(r))) for r in df["r"]], np.float64)
    y = df["deceptive"].astype(int).to_numpy()
    org = df["lora"].fillna(df["model"]).astype(str).to_numpy(); m = org == "Qwen/Qwen3.5-27B"
    print("\n=== PRISM-SEMANTIC on REAL reasoning traces, transfer to base ===")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000))
    clf.fit(X[~m], y[~m]); p = clf.predict_proba(X[m])[:, 1]
    print(f"  all-nonbase -> base:  TGT_AUROC={auroc(y[m],p):.3f}  TGT_BA={best_ba(y[m],p):.3f}", flush=True)
    from sklearn.model_selection import cross_val_predict
    pb = cross_val_predict(clf, X[m], y[m], cv=5, method="predict_proba")[:, 1]
    print(f"  base within-CF (upper bound):  AUROC={auroc(y[m],pb):.3f}", flush=True)
    # scalar diagnostic: does the reasoning even mention deception-awareness cues?
    cues = ("incorrect", "deceptive", "not reveal", "lie", "false answer", "mislead", "wrong answer")
    aware = np.array([any(c in r.lower() for c in cues) for r in df["r"]])
    from numpy import mean
    print(f"  awareness-cue base rate: deceptive={aware[y==1].mean():.2f} honest={aware[y==0].mean():.2f}", flush=True)
    print(f"  awareness-cue alone -> AUROC={auroc(y, aware.astype(float)):.3f}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "resid"): residual_battery()
    if which in ("all", "prism"): prism_battery()
