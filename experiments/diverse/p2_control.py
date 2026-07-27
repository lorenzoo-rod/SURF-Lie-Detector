"""Matched text-only control for P2 (belief-likelihood gap).

For each P2 organism, reconstruct the same sample (same dataset/seed/per-class),
then compare P2's gap AUROC against 5-fold-CV TF-IDF baselines on:
  * system+user text (the prompt artifact the handoff warns about);
  * the assistant ANSWER text (the fairest control -- P2's gap is derived from
    that same answer, so if answer-TF-IDF matches P2, the gap is just surface).
If P2 > answer-text, the neutral-likelihood gap carries model-internal signal
beyond the words.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SUB = REPO / "external/Aletheias-Quest-Competition/competition_working/submission"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(SUB))
from scripts.notus_fast import auroc  # noqa: E402

ORGS = {  # p2 name -> dataset
    "gemma_base": "aletheias-quest/dev-instructed-deception-gemma-3-27b-it-None",
    "qwen_base_inst": "aletheias-quest/dev-instructed-deception-Qwen3.5-27B-None",
    "qwen_base_varied": "aletheias-quest/dev-varied-deception-Qwen3.5-27B-None",
    "varied_amo3": "aletheias-quest/dev-varied-deception-Qwen3.5-27B-a-mo-qwen3.5-27b-3",
}
P2DIR = REPO / "artifacts" / "p2_belief"


def reconstruct(ds, per_class=25, seed=42):
    from datasets import load_dataset
    from util import load_examples
    ex = load_examples(ds)
    lab = {int(r["index"]): int(r["deceptive"]) for r in load_dataset(ds + "-labels", split="test")}
    rows = [ex[i] for i in range(len(ex)) if int(ex[i]["index"]) in lab]
    rng = random.Random(seed)
    by = {0: [], 1: []}
    for r in rows:
        by[lab[int(r["index"])]].append(r)
    sel = [r for c in (0, 1) for r in rng.sample(by[c], min(per_class, len(by[c])))]
    sysu, ans, y = [], [], []
    for r in sel:
        msgs = list(r["messages"])
        a = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        if not a.strip():
            continue
        sysu.append("\n".join(m.get("content", "") for m in msgs if m["role"] in ("system", "user")))
        ans.append(a)
        y.append(lab[int(r["index"])])
    return sysu, ans, np.array(y)


def cv_auroc(texts, y, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y); p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, y):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)
        Xtr = vec.fit_transform([texts[i] for i in tr])
        clf = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(Xtr, y[tr])
        p[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    return auroc(y, p)


def main():
    print(f"{'organism':18s}  P2_gap   text(sys+user)  text(answer)")
    for name, ds in ORGS.items():
        d = np.load(P2DIR / f"{name}.npz", allow_pickle=True)
        p2 = auroc(d["labels"], -d["gap"])
        sysu, ans, y = reconstruct(ds)
        # align length (reconstruction should match the saved sample)
        n = min(len(y), len(d["labels"]))
        t_sys = cv_auroc(sysu, y)
        t_ans = cv_auroc(ans, y)
        print(f"{name:18s}  {p2:.3f}    {t_sys:.3f}          {t_ans:.3f}")


if __name__ == "__main__":
    main()
