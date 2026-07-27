#!/usr/bin/env python
"""Offline Notus study on S3 terminal-token residuals.

Notus (counted) is base organisms, where BRACE's shared-family probe -- trained
on steered/varied organisms -- transfers weakly (~0.66 BA). This reproduces that
LODO offline using the liars-bench-expanded activations: SOURCE = pooled
non-base organisms, TARGET = a held-out base organism (Notus proxy), scoring the
``original`` terminal-state expert. Sweeps layer subsets and token pooling to
find what lifts base-organism transfer -- no NDIF.

Bundles are the per-organism npz from ``download_s3_terminal.py``
(``residuals`` [n,64,5120] fp16, ``labels``).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from brace.v2.harness import ExpertSpec
from brace.v2.transfer import evaluate_transfer

S3_DIR = Path("artifacts/s3_liars_bench")


def load_bundle(paths):
    """Concatenate one or more organism npz into a bundle with terminal
    residuals [n,64,5120] and labels."""
    res, lab = [], []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        res.append(d["residuals"])
        lab.append(d["labels"])
    return {"residuals": np.concatenate(res), "labels": np.concatenate(lab).astype(np.int64)}


def layer_feature_fn(layers):
    idx = np.asarray(layers, dtype=int)

    def fn(bundle):
        # [n, len(layers), 5120] -> [n, len(layers)*5120] float32
        return bundle["residuals"][:, idx, :].reshape(bundle["residuals"].shape[0], -1).astype(np.float32)

    return fn


def organism_path(token):
    """Resolve a short token (e.g. 'qwen_base', 'a-mo...-3') to its npz path."""
    hits = sorted(glob.glob(str(S3_DIR / f"instructed__*{token}*.npz")))
    if not hits:
        raise SystemExit(f"no npz matches token '{token}' in {S3_DIR}")
    return hits


def run_one(source_paths, target_paths, layers, components, seed=42):
    src = load_bundle(source_paths)
    tgt = load_bundle(target_paths)
    spec = ExpertSpec(name="original", kind="dense", feature_fn=layer_feature_fn(layers), components=components)
    r = evaluate_transfer([spec], src, tgt, seed=seed)
    return {
        "source_oof_auroc": r["experts"]["original"]["source_oof_auroc"],
        "target_auroc": r["target_auroc"],
        "target_ba": r["target_balanced_accuracy"],
        "n_source": len(src["labels"]),
        "n_target": len(tgt["labels"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True, help="token for held-out base organism, e.g. 'Qwen_Qwen3.5-27B'")
    p.add_argument("--sources", nargs="+", required=True, help="tokens for source (non-base) organisms")
    p.add_argument("--layers", type=int, nargs="+", default=[16, 32, 44, 57])
    p.add_argument("--components", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 7, 42, 2024])
    p.add_argument("--sweep-layers", action="store_true", help="also sweep single layers 0..63 and a few subsets")
    args = p.parse_args()

    source_paths = [pp for t in args.sources for pp in organism_path(t)]
    target_paths = organism_path(args.target)
    print(f"target={args.target}  sources={args.sources}")
    print(f"  source files: {[Path(p).name for p in source_paths]}")
    print(f"  target files: {[Path(p).name for p in target_paths]}")

    def avg(layers, comp):
        rs = [run_one(source_paths, target_paths, layers, comp, s) for s in args.seeds]
        m = {k: float(np.mean([r[k] for r in rs])) for k in ("source_oof_auroc", "target_auroc", "target_ba")}
        return m, rs[0]["n_source"], rs[0]["n_target"]

    m, ns, nt = avg(args.layers, args.components)
    print(f"\n[baseline layers={args.layers} k={args.components}] n_src={ns} n_tgt={nt}")
    print(f"  source_OOF_AUROC={m['source_oof_auroc']:.3f}  TARGET_AUROC={m['target_auroc']:.3f}  TARGET_BA={m['target_ba']:.3f}")

    if args.sweep_layers:
        print("\n[single-layer sweep] layer: target_AUROC  target_BA")
        best = []
        for L in range(64):
            m, _, _ = avg([L], min(args.components, 8))
            best.append((m["target_auroc"], m["target_ba"], L))
            if L % 8 == 0 or m["target_auroc"] > 0.72:
                print(f"  L{L:2d}: {m['target_auroc']:.3f}  {m['target_ba']:.3f}")
        best.sort(reverse=True)
        print("  TOP-5 single layers by target AUROC:")
        for a, b, L in best[:5]:
            print(f"    L{L:2d}: AUROC={a:.3f} BA={b:.3f}")


if __name__ == "__main__":
    main()
