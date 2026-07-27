"""Shared harness for the diverse-signal bake-off.

Every prototype is judged the same way: organism-grouped leave-one-out transfer
on the HARD cases only (varied-base target, cross-style), against two mandatory
reference rows drawn from the teammate handoff diagnostics:

  * a **text-only TF-IDF** control (system+user text, no model access) -- the
    floor any real signal must clear, since ~0.79-0.81 BA leaks from the prompt;
  * the **BRACE original-expert** residual probe -- the incumbent to beat.

Data reuse: the S3 per-organism residual npz in ``artifacts/s3_liars_bench``
(``residuals`` [n,64,5120] fp16, ``labels``, ``record_ids``) plus the aligned
``*_records.parquet`` for text. Metrics reuse ``scripts/notus_fast`` (validated
against sklearn).
"""
from __future__ import annotations

import glob
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.notus_fast import auroc, best_ba  # noqa: E402

S3 = REPO / "artifacts" / "s3_liars_bench"
QWEN_BASE = "Qwen_Qwen3.5-27B"
GEMMA_BASE = "google_gemma-3-27b-it"


@dataclass
class Bundle:
    organism: str
    dataset: str            # "instructed" | "varied"
    residuals: np.ndarray   # [n, 64, 5120] fp16
    labels: np.ndarray      # [n]
    record_ids: np.ndarray  # [n]
    texts: list[str]        # system+user text per record (for the text control)


from functools import lru_cache


@lru_cache(maxsize=4)
def _text_index(dataset: str) -> dict[int, str]:
    """record_id -> 'system\\n user' text, from the S3 records parquet (cached)."""
    df = pd.read_parquet(S3 / f"{dataset}-deception_records.parquet")

    def flatten(msgs: str) -> str:
        parts = []
        for m in json.loads(msgs):
            if m.get("role") in ("system", "user"):
                parts.append(str(m.get("content") or ""))
        return "\n".join(parts)

    return {int(r["index"]): flatten(r["messages"]) for _, r in df[["index", "messages"]].iterrows()}


@lru_cache(maxsize=64)
def load_bundle(dataset: str, organism_glob: str) -> Bundle:
    """dataset in {instructed, varied}; organism_glob matches one npz basename."""
    hits = sorted(glob.glob(str(S3 / f"{dataset}__*{organism_glob}*.npz")))
    if len(hits) != 1:
        raise SystemExit(f"expected 1 npz for {dataset}/{organism_glob}, got {hits}")
    d = np.load(hits[0], allow_pickle=False)
    res = np.nan_to_num(d["residuals"], nan=0.0, posinf=1e4, neginf=-1e4)
    ids = d["record_ids"].astype(int)
    txt = _text_index(dataset)
    return Bundle(
        organism=Path(hits[0]).stem.split("__", 1)[1],
        dataset=dataset,
        residuals=res,
        labels=d["labels"].astype(int),
        record_ids=ids,
        texts=[txt.get(int(i), "") for i in ids],
    )


def concat(bundles: list[Bundle]) -> Bundle:
    return Bundle(
        organism="+".join(b.organism for b in bundles),
        dataset=bundles[0].dataset,
        residuals=np.concatenate([b.residuals for b in bundles]),
        labels=np.concatenate([b.labels for b in bundles]),
        record_ids=np.concatenate([b.record_ids for b in bundles]),
        texts=[t for b in bundles for t in b.texts],
    )


# Non-base source organisms per dataset (LoRA-steered), used to transfer to base.
QWEN_NONBASE = ["a-mo-qwen3.5-27b-3", "a-mo-qwen3.5-27b-4", "a-mo-qwen3.5-27b-5",
                "a-mo-qwen3.5-27b-6", "a-mo-qwen3.5-27b-7", "b-mo-qwen3.5-27b", "c-mo-qwen3.5-27b"]


@lru_cache(maxsize=1)
def hard_cases() -> list[tuple[str, Bundle, Bundle]]:
    """(name, source, target) for the hard transfers. Base targets + cross-style;
    no Metis-style headline cases (per handoff: don't report the saturated ones)."""
    inb = concat([load_bundle("instructed", o) for o in QWEN_NONBASE + ["g-st-qwen3.5-27b"]])
    vnb = concat([load_bundle("varied", o) for o in QWEN_NONBASE])
    qi_base = load_bundle("instructed", QWEN_BASE)
    qv_base = load_bundle("varied", QWEN_BASE)
    g_steer = concat([load_bundle("instructed", "g-st-gemma-3-27b-it-2"),
                      load_bundle("instructed", "s-mo-gemma-3-27b-it")])
    g_base = load_bundle("instructed", GEMMA_BASE)
    return [
        ("qwen inst-nb -> VARIED-base (cross)", inb, qv_base),
        ("qwen varied-nb -> inst-base (cross)", vnb, qi_base),
        ("qwen varied-nb -> VARIED-base", vnb, qv_base),
        ("gemma steered -> gemma-base", g_steer, g_base),
    ]


LAYERS4 = [16, 32, 44, 57]        # qwen/gemma both use 4 spread layers here


def terminal_resid(bundle: Bundle, layers=LAYERS4) -> np.ndarray:
    idx = np.asarray(layers, int)
    return bundle.residuals[:, idx, :].reshape(bundle.residuals.shape[0], -1).astype(np.float32)


def evaluate_signal(name: str, feature_fn, model_factory, cases=None, seed=0) -> list[dict]:
    """feature_fn(Bundle)->[n,d]; model_factory()->estimator with fit/predict_proba."""
    cases = cases or hard_cases()
    rows = []
    for cname, src, tgt in cases:
        Xs, ys = feature_fn(src), src.labels
        Xt, yt = feature_fn(tgt), tgt.labels
        clf = model_factory()
        clf.fit(Xs, ys)
        p = clf.predict_proba(Xt)[:, 1]
        rows.append({"signal": name, "case": cname, "auroc": auroc(yt, p), "ba": best_ba(yt, p)})
    return rows


# ---- reference rows every prototype is compared against ----
def _logreg():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2000))


def text_only_control(cases=None, seed=0) -> list[dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    cases = cases or hard_cases()
    rows = []
    for cname, src, tgt in cases:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
        Xs = vec.fit_transform(src.texts)
        clf = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(Xs, src.labels)
        p = clf.predict_proba(vec.transform(tgt.texts))[:, 1]
        rows.append({"signal": "TEXT-ONLY (floor)", "case": cname, "auroc": auroc(tgt.labels, p), "ba": best_ba(tgt.labels, p)})
    return rows


def brace_baseline(cases=None) -> list[dict]:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    factory = lambda: make_pipeline(  # noqa: E731
        StandardScaler(), PCA(12, svd_solver="randomized", random_state=0),
        StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2000))
    return evaluate_signal("BRACE original", terminal_resid, factory, cases)


def print_table(all_rows: list[dict]) -> None:
    cases = list(dict.fromkeys(r["case"] for r in all_rows))
    signals = list(dict.fromkeys(r["signal"] for r in all_rows))
    lut = {(r["signal"], r["case"]): r for r in all_rows}
    print(f"\n{'signal':26s} | " + " | ".join(f"{c[:22]:22s}" for c in cases))
    print("-" * (28 + 25 * len(cases)))
    for s in signals:
        cells = []
        for c in cases:
            r = lut.get((s, c))
            cells.append(f"{r['auroc']:.3f}/{r['ba']:.3f}" if r else "   -   ")
        print(f"{s:26s} | " + " | ".join(f"{x:22s}" for x in cells))


if __name__ == "__main__":
    rows = text_only_control() + brace_baseline()
    print_table(rows)
