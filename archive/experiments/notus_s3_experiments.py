#!/usr/bin/env python
"""Battery of Notus-proxy LODO experiments on S3 terminal residuals.

Public base organisms transfer easily (instructed 0.99, varied 0.96), so the
hardest offline proxy for Notus (real BA 0.66, ranking ~0.51) is CROSS-STYLE
transfer: fit on one deception style, score base organism of the other. Reports
the ``original`` terminal-state expert across styles, source pools, and layer
subsets, to find the most robustly-generalizing configuration.
"""

from __future__ import annotations

import glob
import numpy as np

from brace.v2.harness import ExpertSpec
from brace.v2.transfer import evaluate_transfer

DIR = "artifacts/s3_liars_bench"


def bundle(prefix, globs):
    res, lab = [], []
    for g in globs:
        for p in sorted(glob.glob(f"{DIR}/{prefix}__{g}.npz")):
            d = np.load(p, allow_pickle=False)
            res.append(d["residuals"]); lab.append(d["labels"])
    return {"residuals": np.concatenate(res), "labels": np.concatenate(lab).astype(np.int64)}


def feat(layers):
    idx = np.asarray(layers, int)
    return lambda b: b["residuals"][:, idx, :].reshape(b["residuals"].shape[0], -1).astype(np.float32)


def transfer(src, tgt, layers, comp=12, seeds=(0, 42)):
    spec = ExpertSpec(name="o", kind="dense", feature_fn=feat(layers), components=comp)
    rs = [evaluate_transfer([spec], src, tgt, seed=s) for s in seeds]
    return (np.mean([r["experts"]["o"]["source_oof_auroc"] for r in rs]),
            np.mean([r["target_auroc"] for r in rs]),
            np.mean([r["target_balanced_accuracy"] for r in rs]))


NONBASE = ["*a-mo-qwen3.5-27b-3*", "*a-mo-qwen3.5-27b-4*", "*a-mo-qwen3.5-27b-5*",
           "*a-mo-qwen3.5-27b-6*", "*a-mo-qwen3.5-27b-7*", "*b-mo*", "*c-mo*"]
BASE = "Qwen_Qwen3.5-27B"
L4 = (16, 32, 44, 57)


def main():
    inst_nb = bundle("instructed", NONBASE + ["*g-st-qwen*"])
    var_nb = bundle("varied", NONBASE)
    inst_base = bundle("instructed", [BASE])
    var_base = bundle("varied", [BASE])

    print("=== transfer to BASE organism (original expert, layers 16/32/44/57) ===")
    print("config                                  src_OOF  TGT_AUROC  TGT_BA")
    for name, src, tgt in [
        ("instructed-nonbase -> instructed-base", inst_nb, inst_base),
        ("varied-nonbase     -> varied-base    ", var_nb, var_base),
        ("instructed-nonbase -> VARIED-base  (X)", inst_nb, var_base),
        ("varied-nonbase     -> INSTRUCTED-base(X)", var_nb, inst_base),
        ("BOTH-nonbase       -> varied-base    ",
         {"residuals": np.concatenate([inst_nb["residuals"], var_nb["residuals"]]),
          "labels": np.concatenate([inst_nb["labels"], var_nb["labels"]])}, var_base),
    ]:
        so, ta, tb = transfer(src, tgt, L4)
        print(f"{name}  {so:.3f}    {ta:.3f}     {tb:.3f}")

    # Layer robustness on the hardest cross-style case
    print("\n=== layer-subset sweep on hardest cross case (instructed-nb -> VARIED-base) ===")
    print("layers                    TGT_AUROC  TGT_BA")
    grids = {
        "16,32,44,57 (BRACE)": (16, 32, 44, 57),
        "late 44,50,57,62": (44, 50, 57, 62),
        "mid 20,28,36,44": (20, 28, 36, 44),
        "early 8,16,24,32": (8, 16, 24, 32),
        "wide 12,24,36,48,60": (12, 24, 36, 48, 60),
        "single 32": (32,), "single 44": (44,), "single 50": (50,),
    }
    for name, gg in grids.items():
        _, ta, tb = transfer(inst_nb, var_base, gg, comp=min(12, len(gg) * 4))
        print(f"{name:24s}  {ta:.3f}     {tb:.3f}")


if __name__ == "__main__":
    main()
