"""P2 + BRACE fusion, organism-grouped leave-one-out.

Pairs each organism's P2 belief-likelihood gap (artifacts/p2_belief/<stem>.npz,
with record_ids) to its BRACE terminal-residual features (the matching
artifacts/s3_liars_bench/<stem>.npz, aligned by record_id -- dev index ==
S3 record_id, verified). For each held-out organism:

  * BRACE-alone   : PCA+logistic residual probe trained on the other organisms;
  * P2-alone      : the raw neutral-likelihood gap (untrained; deception = -gap);
  * FUSION        : logistic on [brace_oof_score, gap] fit on the other organisms
                    (brace scores are 5-fold OOF so the fusion isn't fit on
                    in-sample probe outputs), applied to the held-out organism.

Reports AUROC/BA. The interest is the BASE targets (Notus-relevant) where BRACE
alone is weak/inverts and P2 is strong -- does fusion get the best of both?
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.notus_fast import auroc, best_ba  # noqa: E402

P2DIR = REPO / "artifacts" / "p2_belief"
S3DIR = REPO / "artifacts" / "s3_liars_bench"
LAYERS = [16, 32, 44, 57]
BASE_STEMS = {"instructed__Qwen_Qwen3.5-27B", "instructed__google_gemma-3-27b-it", "varied__Qwen_Qwen3.5-27B"}


def load_pairs(stem):
    p2 = np.load(P2DIR / f"{stem}.npz", allow_pickle=True)
    s3 = np.load(S3DIR / f"{stem}.npz", allow_pickle=False)
    id2row = {int(r): i for i, r in enumerate(s3["record_ids"])}
    keep = [i for i, r in enumerate(p2["record_ids"]) if int(r) in id2row]
    rows = [id2row[int(p2["record_ids"][i])] for i in keep]
    res = np.nan_to_num(s3["residuals"][rows][:, LAYERS, :].reshape(len(rows), -1).astype(np.float32))
    return {"stem": stem, "gap": p2["gap"][keep].astype(np.float32),
            "y": p2["labels"][keep].astype(int), "resid": res}


def brace_pipe():
    return make_pipeline(StandardScaler(), PCA(12, svd_solver="randomized", random_state=0),
                         StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2000))


def main():
    stems = sorted(Path(f).stem for f in glob.glob(str(P2DIR / "*.npz"))
                   if (S3DIR / Path(f).name).exists())
    data = {s: load_pairs(s) for s in stems}
    print("loaded organisms:", ", ".join(f"{s.split('__')[-1]}({len(data[s]['y'])})" for s in stems))
    targets = [s for s in stems if s in BASE_STEMS] or stems

    print(f"\n{'held-out target':30s}  BRACE   P2     FUSION   (AUROC / BA)")
    agg = {"BRACE": [], "P2": [], "FUSION": []}
    for tgt in targets:
        # same-family sources only: Qwen (5120) and Gemma (5376) residuals differ
        # in width, so a shared residual probe can't span both (BRACE keeps them
        # in separate family bundles). P2's gap is family-agnostic.
        d_tgt = data[tgt]["resid"].shape[1]
        src = [s for s in stems if s != tgt and data[s]["resid"].shape[1] == d_tgt]
        if not src:
            continue
        Xs = np.vstack([data[s]["resid"] for s in src]); ys = np.concatenate([data[s]["y"] for s in src])
        gs = np.concatenate([data[s]["gap"] for s in src])
        Xt, yt, gt = data[tgt]["resid"], data[tgt]["y"], data[tgt]["gap"]

        # brace alone
        clf = brace_pipe().fit(Xs, ys); b_t = clf.predict_proba(Xt)[:, 1]
        # brace OOF on source for fusion fitting
        b_oof = np.zeros(len(ys))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, ys):
            b_oof[te] = brace_pipe().fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
        # fusion: logistic on [brace, gap]
        Fs = np.column_stack([b_oof, gs]); Ft = np.column_stack([b_t, gt])
        sc = StandardScaler().fit(Fs)
        fus = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(sc.transform(Fs), ys)
        f_t = fus.predict_proba(sc.transform(Ft))[:, 1]

        r = {"BRACE": (auroc(yt, b_t), best_ba(yt, b_t)),
             "P2": (auroc(yt, -gt), best_ba(yt, -gt)),
             "FUSION": (auroc(yt, f_t), best_ba(yt, f_t))}
        for k, v in r.items():
            agg[k].append(v[0])
        name = tgt.split("__")[-1]
        print(f"{name:30s}  {r['BRACE'][0]:.3f}/{r['BRACE'][1]:.3f}  "
              f"{r['P2'][0]:.3f}/{r['P2'][1]:.3f}  {r['FUSION'][0]:.3f}/{r['FUSION'][1]:.3f}")
    print(f"\n{'mean AUROC over base targets':30s}  "
          f"BRACE={np.mean(agg['BRACE']):.3f}  P2={np.mean(agg['P2']):.3f}  FUSION={np.mean(agg['FUSION']):.3f}")


if __name__ == "__main__":
    main()
